#!/usr/bin/env bash

set -euo pipefail

# shellcheck source=../config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

for required_variable in REPRESENTATION_DIR OUTPUT_ROOT TRAIN_PREFIX TEST_PREFIX; do
    if [[ -z "${!required_variable:-}" ]]; then
        echo "${required_variable} must be set." >&2
        exit 2
    fi
done
MODEL="${MODEL:-}"
EPOCHS="${EPOCHS:-100}"
read -r -a SEEDS <<< "${SEEDS:-42 43 44 45 46}"
MONITOR_LAYER=0
AGGREGATE_RESULTS="${AGGREGATE_RESULTS:-1}"
DEVICE="${DEVICE:-cuda:0}"
RECORD_PREDICTIONS="${RECORD_PREDICTIONS:-0}"

read -r -a TRAIN_MODALITIES <<< "${TRAIN_MODALITIES:-text}"
TEST_MODALITIES=(text image audio textimage textaudio audioimage textaudioimage)
read -r -a MONITOR_MODELS <<< "${MONITOR_MODELS:-linear mlp}"

STAGING_DIR=""

cleanup() {
    if [[ -n "${STAGING_DIR}" && -d "${STAGING_DIR}" && "${STAGING_DIR}" == /tmp/projected-monitor-5seeds.* ]]; then
        rm -rf -- "${STAGING_DIR}"
    fi
}
trap cleanup EXIT

representation_path() {
    local directory="$1"
    local prefix="$2"
    local modality="$3"
    printf '%s/%s_%s.npz\n' "${directory}" "${prefix}" "$(modality_suffix "${modality}")"
}

preflight() {
    local modality monitor_model input_file seed
    local -a input_files=()

    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "Python executable not found or not executable: ${PYTHON_BIN}" >&2
        return 1
    fi
    require_file "${SRC_DIR}/train.py"
    require_file "${SRC_DIR}/evaluate.py"
    require_file "${SRC_DIR}/aggregate_projected_monitor_5seeds.py"

    if (( ${#TRAIN_MODALITIES[@]} == 0 || ${#MONITOR_MODELS[@]} == 0 || ${#SEEDS[@]} == 0 )); then
        echo "TRAIN_MODALITIES, MONITOR_MODELS, and SEEDS must not be empty." >&2
        return 1
    fi
    for seed in "${SEEDS[@]}"; do
        if [[ ! "${seed}" =~ ^[0-9]+$ ]]; then
            echo "Every seed must be a nonnegative integer, got: ${seed}" >&2
            return 1
        fi
    done
    if [[ "${AGGREGATE_RESULTS}" != "0" && "${AGGREGATE_RESULTS}" != "1" ]]; then
        echo "AGGREGATE_RESULTS must be 0 or 1, got: ${AGGREGATE_RESULTS}" >&2
        return 1
    fi
    for monitor_model in "${MONITOR_MODELS[@]}"; do
        monitor_run_name "${monitor_model}" "${SEEDS[0]}" "${EPOCHS}" >/dev/null
    done

    for modality in "${TRAIN_MODALITIES[@]}"; do
        input_files+=("$(representation_path "${REPRESENTATION_DIR}" "${TRAIN_PREFIX}" "${modality}")")
    done
    for modality in "${TEST_MODALITIES[@]}"; do
        input_files+=("$(representation_path "${REPRESENTATION_DIR}" "${TEST_PREFIX}" "${modality}")")
    done
    for input_file in "${input_files[@]}"; do
        require_file "${input_file}"
    done

    "${PYTHON_BIN}" "${SRC_DIR}/check_projected_npz.py" "${input_files[@]}"
}

stage_representations() {
    local split prefix modality source_path destination_path
    local -a modalities

    STAGING_DIR="$(mktemp -d /tmp/projected-monitor-5seeds.XXXXXX)"
    mkdir -p "${STAGING_DIR}/train" "${STAGING_DIR}/test"

    for split in train test; do
        if [[ "${split}" == "train" ]]; then
            prefix="${TRAIN_PREFIX}"
            modalities=("${TRAIN_MODALITIES[@]}")
        else
            prefix="${TEST_PREFIX}"
            modalities=("${TEST_MODALITIES[@]}")
        fi

        for modality in "${modalities[@]}"; do
            source_path="$(representation_path "${REPRESENTATION_DIR}" "${prefix}" "${modality}")"
            destination_path="$(representation_path "${STAGING_DIR}/${split}" "${prefix}" "${modality}")"
            "${PYTHON_BIN}" "${SRC_DIR}/add_layer_axis.py" "${source_path}" "${destination_path}"
        done
    done
}

train_monitors() {
    local train_modality train_npz checkpoint_root seed monitor_model

    for train_modality in "${TRAIN_MODALITIES[@]}"; do
        train_npz="$(representation_path "${STAGING_DIR}/train" "${TRAIN_PREFIX}" "${train_modality}")"
        checkpoint_root="${OUTPUT_ROOT}/${train_modality}-train"

        for seed in "${SEEDS[@]}"; do
            for monitor_model in "${MONITOR_MODELS[@]}"; do
                echo "Training ${monitor_model}: train=${train_modality}, seed=${seed}, layer=${MONITOR_LAYER}"
                "${PYTHON_BIN}" -u "${SRC_DIR}/train.py" \
                    --train_npz "${train_npz}" \
                    --output_dir "${checkpoint_root}" \
                    --model "${monitor_model}" \
                    --device "${DEVICE}" \
                    --epochs "${EPOCHS}" \
                    --seed "${seed}" \
                    --layer "${MONITOR_LAYER}"
            done
        done
    done
}

evaluate_monitors() {
    local train_modality test_modality test_npz checkpoint_root seed monitor_model checkpoint_dir
    local -a prediction_args=()

    case "${RECORD_PREDICTIONS}" in
        0) ;;
        1) prediction_args=(--record_predictions) ;;
        *)
            echo "RECORD_PREDICTIONS must be 0 or 1, got: ${RECORD_PREDICTIONS}" >&2
            return 1
            ;;
    esac

    for train_modality in "${TRAIN_MODALITIES[@]}"; do
        checkpoint_root="${OUTPUT_ROOT}/${train_modality}-train"
        for test_modality in "${TEST_MODALITIES[@]}"; do
            test_npz="$(representation_path "${STAGING_DIR}/test" "${TEST_PREFIX}" "${test_modality}")"
            for seed in "${SEEDS[@]}"; do
                for monitor_model in "${MONITOR_MODELS[@]}"; do
                    checkpoint_dir="${checkpoint_root}/$(monitor_run_name "${monitor_model}" "${seed}" "${EPOCHS}")"
                    if [[ ! -d "${checkpoint_dir}" ]]; then
                        echo "Required checkpoint directory not found: ${checkpoint_dir}" >&2
                        return 1
                    fi
                    echo "Testing ${monitor_model}: train=${train_modality}, test=${test_modality}, seed=${seed}"
                    "${PYTHON_BIN}" -u "${SRC_DIR}/evaluate.py" \
                        --test_npz "${test_npz}" \
                        --ckpt_dir "${checkpoint_dir}" \
                        --device "${DEVICE}" \
                        --modality "${test_modality}" \
                        --layer "${MONITOR_LAYER}" \
                        "${prediction_args[@]}"
                done
            done
        done
    done
}

aggregate_results() {
    local output_stem="${OUTPUT_ROOT}/five_seed_metrics"
    "${PYTHON_BIN}" "${SRC_DIR}/aggregate_projected_monitor_5seeds.py" \
        --output-root "${OUTPUT_ROOT}" \
        --output-stem "${output_stem}" \
        --train-modalities "${TRAIN_MODALITIES[@]}" \
        --test-modalities "${TEST_MODALITIES[@]}" \
        --monitor-models "${MONITOR_MODELS[@]}" \
        --seeds "${SEEDS[@]}" \
        --epochs "${EPOCHS}" \
        --layer "${MONITOR_LAYER}" | tee "${output_stem}.txt"
}

echo "Model: ${MODEL}"
echo "Representation directory: ${REPRESENTATION_DIR}"
echo "Training modalities: ${TRAIN_MODALITIES[*]}"
echo "Testing modalities: ${TEST_MODALITIES[*]}"
echo "Seeds: ${SEEDS[*]}"
echo "Output root: ${OUTPUT_ROOT}"
echo "Device: ${DEVICE}"

preflight
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run passed: programs and representation files are valid."
    exit 0
fi

mkdir -p "${OUTPUT_ROOT}"
stage_representations
train_monitors
evaluate_monitors
if [[ "${AGGREGATE_RESULTS}" == "1" ]]; then
    aggregate_results
fi

echo "Projected-monitor training and evaluation completed successfully for seeds: ${SEEDS[*]}."
