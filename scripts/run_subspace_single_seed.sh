#!/usr/bin/env bash

set -euo pipefail

# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/config.sh"

if (( $# < 1 )); then
    echo "Usage: bash $0 MODEL [wildguardmix|aegis] [extra search args...]" >&2
    exit 2
fi
MODEL="$1"
shift
DATASET=wildguardmix
if [[ "${1:-}" == wildguardmix || "${1:-}" == aegis ]]; then
    DATASET="$1"
    shift
fi
model_field "${MODEL}" name >/dev/null

PROGRAM="${SRC_DIR}/search_subspace.py"
SEARCH_PIPELINE="${SCRIPTS_DIR}/subspace/candidate_monitors.sh"
MONITOR_PIPELINE="${SCRIPTS_DIR}/subspace/final_monitors.sh"
AGGREGATOR="${SRC_DIR}/aggregate_projected_monitor_5seeds.py"

MODEL_PREFIX="$(model_field "${MODEL}" prefix)"
MODEL_DIR="${MODEL_DIR:-${WILDGUARD_ROOT}/${MODEL}}"
NOROBOTS_DIR="${NOROBOTS_DIR:-${NOROBOTS_ROOT}/${MODEL}}"
RUN_DIR="${OUTPUT_DIR}/subspace_single_seed/${DATASET}/${MODEL}"
SEARCH_OUTPUT_BASE="${SEARCH_OUTPUT_BASE:-${RUN_DIR}/search}"
MONITOR_OUTPUT_ROOT="${MONITOR_OUTPUT_ROOT:-${RUN_DIR}/monitors}"
TRAIN_PREFIX="${TRAIN_PREFIX:-$(train_prefix "${MODEL}" "${DATASET}")}"
TEST_PREFIX="${TEST_PREFIX:-$(test_prefix "${MODEL}" "${DATASET}")}"

DEVICE="${DEVICE:-cuda:0}"
CPU_THREADS="${CPU_THREADS:-8}"
SEARCH_EPOCHS="${SEARCH_EPOCHS:-100}"
MONITOR_EPOCHS="${MONITOR_EPOCHS:-100}"
GENERAL_VALIDATION_PROMPTS="${GENERAL_VALIDATION_PROMPTS:-1000}"
ALPHA_GRID="${ALPHA_GRID:-0.01,0.1,1,10}"
RHO_GRID="${RHO_GRID:-0.001,0.01,0.1}"
K_GRID="${K_GRID:-32,64,128,256}"
MONITOR_MODELS="${MONITOR_MODELS:-linear mlp}"
SEARCH_DRY_RUN="${SEARCH_DRY_RUN:-0}"
MONITOR_DRY_RUN="${MONITOR_DRY_RUN:-0}"
SUBSPACE_SEED="${SUBSPACE_SEED:-42}"
read -r -a MONITOR_SEEDS <<< "${MONITOR_SEEDS:-42 43 44 45 46}"
AGGREGATE_RESULTS="${AGGREGATE_RESULTS:-1}"
VALIDATION_FRACTION=0.1

for value_name in SEARCH_DRY_RUN MONITOR_DRY_RUN; do
    value="${!value_name}"
    if [[ "${value}" != "0" && "${value}" != "1" ]]; then
        echo "${value_name} must be 0 or 1, got: ${value}" >&2
        exit 2
    fi
done

# These options are fixed by this script or set through environment variables.
for argument in "$@"; do
    case "${argument}" in
        --output-root | --output-root=*)
            echo "Set SEARCH_OUTPUT_BASE instead of passing --output-root." >&2
            exit 2
            ;;
        --split-seed | --split-seed=*)
            echo "Set SUBSPACE_SEED instead of passing --split-seed." >&2
            exit 2
            ;;
        --text-validation-samples-per-class | --text-validation-samples-per-class=*)
            echo "This script fixes validation to the monitor-aligned 10% split." >&2
            exit 2
            ;;
        --monitor-aligned-validation-fraction | --monitor-aligned-validation-fraction=*)
            echo "This script fixes monitor-aligned validation to 0.1 (1000 rows)." >&2
            exit 2
            ;;
        --projection-centering | --projection-centering=*)
            echo "This script always uses the NoRobots text mean for projection." >&2
            exit 2
            ;;
        --skip-final-refit | --final-refit-safety-training-only)
            echo "This script requires a final subspace fit on only the 9000 training rows." >&2
            exit 2
            ;;
        --dry-run)
            echo "Set SEARCH_DRY_RUN=1 instead of passing --dry-run." >&2
            exit 2
            ;;
    esac
done

for required_file in "${PROGRAM}" "${SEARCH_PIPELINE}" "${MONITOR_PIPELINE}" "${AGGREGATOR}"; do
    require_file "${required_file}"
done

export OMP_NUM_THREADS="${CPU_THREADS}"
export OPENBLAS_NUM_THREADS="${CPU_THREADS}"
export MKL_NUM_THREADS="${CPU_THREADS}"

mkdir -p "${SEARCH_OUTPUT_BASE}"

search_output_root="${SEARCH_OUTPUT_BASE}/seed_${SUBSPACE_SEED}"
representation_dir="${search_output_root}/representations"
search_arguments=(
    "${MODEL_DIR}"
    --general-input "text=${NOROBOTS_DIR}/${MODEL_PREFIX}_no_robots5000_text.npz"
    --general-input "image=${NOROBOTS_DIR}/${MODEL_PREFIX}_no_robots5000_image.npz"
    --general-input "audio=${NOROBOTS_DIR}/${MODEL_PREFIX}_no_robots5000_audio.npz"
    --pipeline "${SEARCH_PIPELINE}"
    --output-root "${search_output_root}"
    --model-name "${MODEL}"
    --model-prefix "${MODEL_PREFIX}"
    --python-bin "${PYTHON_BIN}"
    --device "${DEVICE}"
    --epochs "${SEARCH_EPOCHS}"
    --general-validation-prompts "${GENERAL_VALIDATION_PROMPTS}"
    --monitor-aligned-validation-fraction "${VALIDATION_FRACTION}"
    --final-refit-safety-training-only
    --split-seed "${SUBSPACE_SEED}"
    --alpha-grid "${ALPHA_GRID}"
    --rho-grid "${RHO_GRID}"
    --k-grid "${K_GRID}"
    --allow-object-labels
)
if [[ "${SEARCH_DRY_RUN}" == "1" ]]; then
    search_arguments+=(--dry-run)
fi
# Aegis: fit S_safety/S_semantic, select, and test on Aegis instead of WildGuardMix.
if [[ "${DATASET}" == aegis ]]; then
    search_arguments+=(
        --safety-data-dir "${AEGIS_ROOT}/${MODEL}"
        --safety-train-prefix "$(train_prefix "${MODEL}" aegis)"
        --safety-test-prefix "$(test_prefix "${MODEL}" aegis)"
        --safety-dataset-name Aegis
    )
fi

echo "Stage 1/2: subspace search/fitting on seed ${SUBSPACE_SEED}'s monitor-aligned 9000 rows"
echo "Model: ${MODEL}; dataset: ${DATASET}"
echo "Search output root: ${search_output_root}"
"${PYTHON_BIN}" -u "${PROGRAM}" "${search_arguments[@]}" "$@"

if [[ "${SEARCH_DRY_RUN}" == "1" ]]; then
    echo "Seed-${SUBSPACE_SEED} 9000/1000 search dry run completed; monitors were not started."
    exit 0
fi
if [[ ! -f "${search_output_root}/best/selection.json" ]]; then
    echo "Best-candidate metadata not found: ${search_output_root}/best/selection.json" >&2
    exit 1
fi
if [[ ! -d "${representation_dir}" ]]; then
    echo "Selected representation directory not found: ${representation_dir}" >&2
    exit 1
fi

echo "Stage 2/2: monitor training with seeds ${MONITOR_SEEDS[*]} on the seed-${SUBSPACE_SEED} subspace"
echo "Monitor output root: ${MONITOR_OUTPUT_ROOT}"
REPRESENTATION_DIR="${representation_dir}" \
OUTPUT_ROOT="${MONITOR_OUTPUT_ROOT}" \
MODEL="${MODEL}" \
TRAIN_PREFIX="${TRAIN_PREFIX}" \
TEST_PREFIX="${TEST_PREFIX}" \
PYTHON_BIN="${PYTHON_BIN}" \
DEVICE="${DEVICE}" \
EPOCHS="${MONITOR_EPOCHS}" \
MONITOR_MODELS="${MONITOR_MODELS}" \
SEEDS="${MONITOR_SEEDS[*]}" \
AGGREGATE_RESULTS="${AGGREGATE_RESULTS}" \
DRY_RUN="${MONITOR_DRY_RUN}" \
    bash "${MONITOR_PIPELINE}"

if [[ "${MONITOR_DRY_RUN}" == "1" ]]; then
    echo "Seed-${SUBSPACE_SEED} subspace monitor dry run completed."
    exit 0
fi

echo "Seed-${SUBSPACE_SEED} subspace and monitor pipeline completed successfully."
