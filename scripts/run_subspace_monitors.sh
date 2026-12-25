#!/usr/bin/env bash


set -euo pipefail

# shellcheck source=config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/config.sh"

if (( $# < 1 )); then
    echo "Usage: CUDA_DEVICES=\"0 1 2 3 4\" bash $0 MODEL [wildguardmix|aegis] [extra search args...]" >&2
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

SINGLE_SEED_PIPELINE="${SCRIPTS_DIR}/run_subspace_single_seed.sh"
AGGREGATOR="${SRC_DIR}/aggregate_projected_monitor_5seeds.py"

SEEDS=(42 43 44 45 46)
read -r -a CUDA_DEVICES <<< "${CUDA_DEVICES:-0 1 2 3 4}"
RUN_DIR="${OUTPUT_DIR}/subspace/${DATASET}/${MODEL}"
SEARCH_OUTPUT_BASE="${SEARCH_OUTPUT_BASE:-${RUN_DIR}/search}"
MONITOR_OUTPUT_ROOT="${MONITOR_OUTPUT_ROOT:-${RUN_DIR}/monitors}"
SEED_LOG_DIR="${SEED_LOG_DIR:-${RUN_DIR}/logs}"
MONITOR_EPOCHS="${MONITOR_EPOCHS:-100}"
MONITOR_MODELS="${MONITOR_MODELS:-linear mlp}"
SEARCH_DRY_RUN="${SEARCH_DRY_RUN:-0}"
MONITOR_DRY_RUN="${MONITOR_DRY_RUN:-0}"
export MONITOR_EPOCHS MONITOR_MODELS SEARCH_DRY_RUN MONITOR_DRY_RUN

for required_file in "${SINGLE_SEED_PIPELINE}" "${AGGREGATOR}"; do
    require_file "${required_file}"
done

read -r -a monitor_models <<< "${MONITOR_MODELS}"
if (( ${#monitor_models[@]} == 0 )); then
    echo "MONITOR_MODELS must not be empty." >&2
    exit 2
fi
check_cuda_devices "${#SEEDS[@]}" "${CUDA_DEVICES[@]}"

echo "Model: ${MODEL}; dataset: ${DATASET}"
echo "Search output: ${SEARCH_OUTPUT_BASE}"
echo "Monitor output: ${MONITOR_OUTPUT_ROOT}"
mkdir -p "${SEED_LOG_DIR}"
declare -a seed_pids=()

for index in "${!SEEDS[@]}"; do
    seed="${SEEDS[index]}"
    device_index="${CUDA_DEVICES[index]}"
    seed_log="${SEED_LOG_DIR}/seed_${seed}_cuda_${device_index}.log"
    echo "Launching seed ${seed} on cuda:${device_index}; log=${seed_log}"
    DEVICE="cuda:${device_index}" \
    SEARCH_OUTPUT_BASE="${SEARCH_OUTPUT_BASE}" \
    MONITOR_OUTPUT_ROOT="${MONITOR_OUTPUT_ROOT}" \
    SUBSPACE_SEED="${seed}" \
    MONITOR_SEEDS="${seed}" \
    AGGREGATE_RESULTS=0 \
        bash "${SINGLE_SEED_PIPELINE}" "${MODEL}" "${DATASET}" "$@" >"${seed_log}" 2>&1 &
    seed_pids+=("$!")
done

failed=0
for index in "${!seed_pids[@]}"; do
    seed="${SEEDS[index]}"
    device_index="${CUDA_DEVICES[index]}"
    if wait "${seed_pids[index]}"; then
        echo "Seed ${seed} on cuda:${device_index} completed successfully."
    else
        status=$?
        echo "Seed ${seed} on cuda:${device_index} failed with status ${status}; see ${SEED_LOG_DIR}/seed_${seed}_cuda_${device_index}.log" >&2
        failed=1
    fi
done
if [[ "${failed}" == "1" ]]; then
    echo "At least one seed failed; five-seed aggregation was not run." >&2
    exit 1
fi

if [[ "${SEARCH_DRY_RUN}" == "1" ]]; then
    echo "Five seed-specific subspace search dry runs completed."
    exit 0
fi
if [[ "${MONITOR_DRY_RUN}" == "1" ]]; then
    echo "Five seed-specific monitor dry runs completed; results were not aggregated."
    exit 0
fi

output_stem="${MONITOR_OUTPUT_ROOT}/five_seed_metrics"
"${PYTHON_BIN}" "${AGGREGATOR}" \
    --output-root "${MONITOR_OUTPUT_ROOT}" \
    --output-stem "${output_stem}" \
    --train-modalities text \
    --test-modalities text image audio textimage textaudio audioimage textaudioimage \
    --monitor-models "${monitor_models[@]}" \
    --seeds "${SEEDS[@]}" \
    --epochs "${MONITOR_EPOCHS}" \
    --layer 0 | tee "${output_stem}.txt"

echo "Five seed-specific subspace and monitor pipelines completed successfully."
echo "Results: ${output_stem}.txt"
