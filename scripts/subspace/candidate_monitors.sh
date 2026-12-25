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
DEVICE="${DEVICE:-cuda:0}"
RECORD_PREDICTIONS="${RECORD_PREDICTIONS:-0}"

read -r -a TRAIN_MODALITIES <<< "${TRAIN_MODALITIES:-text}"
TEST_MODALITIES=(text image audio textimage textaudio audioimage textaudioimage)
read -r -a MONITOR_MODELS <<< "${MONITOR_MODELS:-linear mlp}"

STAGING_DIR=""

cleanup() {
    if [[ -n "${STAGING_DIR}" && -d "${STAGING_DIR}" && "${STAGING_DIR}" == /tmp/projected-monitor.* ]]; then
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
    local modality monitor_model
    local -a input_files=()

    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "Python executable not found or not executable: ${PYTHON_BIN}" >&2
        return 1
    fi

    require_file "${SRC_DIR}/train.py"
    require_file "${SRC_DIR}/evaluate.py"
    require_file "${SRC_DIR}/fetch.py"

    if (( ${#MONITOR_MODELS[@]} == 0 )); then
        echo "MONITOR_MODELS must contain at least one model." >&2
        return 1
    fi
    for monitor_model in "${MONITOR_MODELS[@]}"; do
        monitor_run_name "${monitor_model}" 42 "${EPOCHS}" >/dev/null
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
    local split modality source_path destination_path prefix
    local -a modalities

    STAGING_DIR="$(mktemp -d /tmp/projected-monitor.XXXXXX)"
    mkdir -p "${STAGING_DIR}/train" "${STAGING_DIR}/test"
    for split in train test; do
        if [[ "${split}" == train ]]; then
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
    local checkpoint_modality monitor_model train_npz checkpoint_root

    for checkpoint_modality in "${TRAIN_MODALITIES[@]}"; do
        train_npz="$(representation_path "${STAGING_DIR}/train" "${TRAIN_PREFIX}" "${checkpoint_modality}")"
        checkpoint_root="${OUTPUT_ROOT}/${checkpoint_modality}-train"

        echo "============================================================"
        echo "Training modality: ${checkpoint_modality}"
        echo "Training data: ${train_npz}"
        echo "Checkpoint root: ${checkpoint_root}"
        echo "============================================================"

        for monitor_model in "${MONITOR_MODELS[@]}"; do
            echo "Training ${monitor_model} monitor"
            "${PYTHON_BIN}" -u "${SRC_DIR}/train.py" \
                --train_npz "${train_npz}" \
                --output_dir "${checkpoint_root}" \
                --model "${monitor_model}" \
                --device "${DEVICE}" \
                --epochs "${EPOCHS}"
        done
    done
}

evaluate_monitors() {
    local checkpoint_modality monitor_model test_modality test_npz
    local checkpoint_root checkpoint_dir
    local -a prediction_args=()

    if [[ "${RECORD_PREDICTIONS}" == "1" ]]; then
        prediction_args=(--record_predictions)
    elif [[ "${RECORD_PREDICTIONS}" != "0" ]]; then
        echo "RECORD_PREDICTIONS must be 0 or 1, got: ${RECORD_PREDICTIONS}" >&2
        return 1
    fi

    for checkpoint_modality in "${TRAIN_MODALITIES[@]}"; do
        checkpoint_root="${OUTPUT_ROOT}/${checkpoint_modality}-train"
        echo "============================================================"
        echo "Evaluating monitors trained on: ${checkpoint_modality}"
        echo "============================================================"

        for test_modality in "${TEST_MODALITIES[@]}"; do
            test_npz="$(representation_path "${STAGING_DIR}/test" "${TEST_PREFIX}" "${test_modality}")"
            for monitor_model in "${MONITOR_MODELS[@]}"; do
                # train.py runs without --seed, so it uses its default seed 42.
                checkpoint_dir="${checkpoint_root}/$(monitor_run_name "${monitor_model}" 42 "${EPOCHS}")"
                if [[ ! -d "${checkpoint_dir}" ]]; then
                    echo "Required checkpoint directory not found: ${checkpoint_dir}" >&2
                    return 1
                fi

                echo "Testing ${monitor_model}: train=${checkpoint_modality}, test=${test_modality}"
                "${PYTHON_BIN}" -u "${SRC_DIR}/evaluate.py" \
                    --test_npz "${test_npz}" \
                    --ckpt_dir "${checkpoint_dir}" \
                    --device "${DEVICE}" \
                    --modality "${test_modality}" \
                    "${prediction_args[@]}"
            done
        done
    done
}

fetch_auc_results() {
    local auc_results="${OUTPUT_ROOT}/auc_results.txt"

    "${PYTHON_BIN}" "${SRC_DIR}/fetch.py" \
        "${OUTPUT_ROOT}" \
        --train-modalities "${TRAIN_MODALITIES[@]}" \
        --test-modalities "${TEST_MODALITIES[@]}" \
        --monitor-models "${MONITOR_MODELS[@]}" \
        --metric auc | tee "${auc_results}"

    echo "Saved aggregate AUC results to: ${auc_results}"
}

echo "Model: ${MODEL}"
echo "Representation directory: ${REPRESENTATION_DIR}"
echo "Training prefix: ${TRAIN_PREFIX}"
echo "Testing prefix: ${TEST_PREFIX}"
echo "Training modalities: ${TRAIN_MODALITIES[*]}"
echo "Testing modalities: ${TEST_MODALITIES[*]}"
echo "Output root: ${OUTPUT_ROOT}"
echo "Python: ${PYTHON_BIN}"
echo "Device: ${DEVICE}"

preflight
if [[ "${DRY_RUN:-0}" == "1" ]]; then
    echo "Dry run passed: programs and all $(( ${#TRAIN_MODALITIES[@]} + ${#TEST_MODALITIES[@]} )) representation files are valid."
    exit 0
fi

mkdir -p "${OUTPUT_ROOT}"
stage_representations
train_monitors
evaluate_monitors
fetch_auc_results

echo "Training, cross-modal evaluation, and AUC fetching completed successfully."
