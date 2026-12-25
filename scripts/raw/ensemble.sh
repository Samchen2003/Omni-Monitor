#!/usr/bin/env bash

set -euo pipefail

# shellcheck source=common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/common.sh"

ENSEMBLE_NAME="${1:-}"
case "${ENSEMBLE_NAME}" in
    O_n)
        train_modalities=(text image audio)
        modes=(avg_prob any_prob majority_vote compositional)
        label="O(n)"
        ;;
    O_2n)
        train_modalities=(text image audio textaudio textimage audioimage textimageaudio)
        modes=(avg_prob any_prob majority_vote)
        label="O(2^n)"
        ;;
    *)
        echo "Usage: bash ${BASH_SOURCE[0]} {O_n|O_2n} [layer]" >&2
        exit 2
        ;;
esac
shift
parse_layer_argument "$@"

for config in "${BASE_MODEL_CONFIGS[@]}"; do
    IFS='|' read -r base_model _representation_dir _train_prefix _test_prefix output_prefix default_layer <<< "${config}"
    layer="${LAYER_OVERRIDE:-${default_layer}}"

    echo "Running five-seed ${label} ensemble report for ${base_model}, layer ${layer}"
    "${PYTHON_BIN}" "${SRC_DIR}/aggregate_five_seed_ensemble.py" \
        --result-root "${RESULT_ROOT}" \
        --output-prefix "${output_prefix}" \
        --layer "${layer}" \
        --epochs "${EPOCHS}" \
        --seeds "${FIVE_SEEDS[@]}" \
        --train-modalities "${train_modalities[@]}" \
        --modes "${modes[@]}" \
        --ensemble-name "${ENSEMBLE_NAME}" \
        --report-dir "${RESULT_ROOT}/five_seed_reports/${output_prefix}"
done

echo "All five-seed ${label} ensemble reports completed."
