#!/usr/bin/env bash

set -euo pipefail

# shellcheck source=common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"
parse_layer_argument "$@"

for config in "${BASE_MODEL_CONFIGS[@]}"; do
    IFS='|' read -r base_model representation_dir train_prefix _test_prefix output_prefix default_layer <<< "${config}"
    layer="${LAYER_OVERRIDE:-${default_layer}}"
    dataset_path_prefix="${representation_dir}/${train_prefix}"

    echo "============================================================"
    echo "Training five seeds for ${base_model} at layer ${layer}"
    echo "Seeds: ${FIVE_SEEDS[*]}"
    echo "Epochs: ${EPOCHS}"
    echo "============================================================"

    for checkpoint_modality in "${CHECKPOINT_MODALITIES[@]}"; do
        suffix="$(modality_suffix "${checkpoint_modality}")"
        train_npz="${dataset_path_prefix}_${suffix}.npz"
        output_dir="${RESULT_ROOT}/${output_prefix}-${checkpoint_modality}-train"
        require_file "${train_npz}"

        for seed in "${FIVE_SEEDS[@]}"; do
            for monitor_model in "${MONITOR_MODELS[@]}"; do
                echo "Training ${monitor_model}: modality=${checkpoint_modality}, seed=${seed}, layer=${layer}"
                "${PYTHON_BIN}" -u "${SRC_DIR}/train.py" \
                    --train_npz "${train_npz}" \
                    --output_dir "${output_dir}" \
                    --model "${monitor_model}" \
                    --seed "${seed}" \
                    --epochs "${EPOCHS}" \
                    --layer "${layer}" \
                    --device "${DEVICE}"
            done
        done
    done
done

echo "All five-seed training runs completed."
