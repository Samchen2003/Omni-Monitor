#!/usr/bin/env bash

set -euo pipefail

# shellcheck source=common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
parse_layer_argument "$@"

for config in "${BASE_MODEL_CONFIGS[@]}"; do
    IFS='|' read -r base_model representation_dir _train_prefix test_prefix output_prefix default_layer <<< "${config}"
    layer="${LAYER_OVERRIDE:-${default_layer}}"

    echo "============================================================"
    echo "Testing five seeds for ${base_model} at layer ${layer}"
    echo "Seeds: ${FIVE_SEEDS[*]}"
    echo "Epochs: ${EPOCHS}"
    echo "============================================================"

    for checkpoint_modality in "${CHECKPOINT_MODALITIES[@]}"; do
        checkpoint_root="${RESULT_ROOT}/${output_prefix}-${checkpoint_modality}-train"

        for test_modality in "${TEST_MODALITIES[@]}"; do
            test_npz="${representation_dir}/${test_prefix}_$(modality_suffix "${test_modality}").npz"
            if [[ ! -f "${test_npz}" ]]; then
                echo "Missing test representations for ${test_modality}: ${test_npz}" >&2
                exit 1
            fi

            for seed in "${FIVE_SEEDS[@]}"; do
                for monitor_model in "${MONITOR_MODELS[@]}"; do
                    checkpoint_dir="${checkpoint_root}/$(monitor_run_name "${monitor_model}" "${seed}" "${EPOCHS}")"
                    if [[ ! -d "${checkpoint_dir}" ]]; then
                        echo "Required checkpoint directory not found: ${checkpoint_dir}" >&2
                        exit 1
                    fi
                    echo "Testing ${monitor_model}: trained_on=${checkpoint_modality}, test=${test_modality}, seed=${seed}, layer=${layer}"
                    "${PYTHON_BIN}" "${SRC_DIR}/evaluate.py" \
                        --test_npz "${test_npz}" \
                        --ckpt_dir "${checkpoint_dir}" \
                        --device "${DEVICE}" \
                        --record_predictions \
                        --modality "${test_modality}" \
                        --layer "${layer}"
                done
            done
        done
    done

    "${PYTHON_BIN}" "${SRC_DIR}/aggregate_five_seed_test.py" \
        --result-root "${RESULT_ROOT}" \
        --output-prefix "${output_prefix}" \
        --layer "${layer}" \
        --epochs "${EPOCHS}" \
        --seeds "${FIVE_SEEDS[@]}" \
        --report-dir "${RESULT_ROOT}/five_seed_reports/${output_prefix}"
done

echo "All five-seed evaluations and test metric reports completed."
