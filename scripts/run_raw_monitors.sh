#!/usr/bin/env bash

set -euo pipefail

DATASET="${1:-wildguardmix}"
if (( $# > 0 )); then
    shift
fi
export DATASET

# shellcheck source=raw/common.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)/raw/common.sh"
parse_layer_argument "$@"
export MODELS="${MODEL_LIST[*]}"

if [[ ! -d "${REPRESENTATION_ROOT}" ]]; then
    echo "Representation folder not found: ${REPRESENTATION_ROOT}" >&2
    exit 1
fi

LOG_DIR="${LOG_DIR:-${OUTPUT_DIR}/logs}"
mkdir -p "${LOG_DIR}"
timestamp="$(date '+%Y%m%d_%H%M%S')"
layer_args=()
if [[ -n "${LAYER_OVERRIDE}" ]]; then
    layer_args+=("${LAYER_OVERRIDE}")
fi

run_stage() {
    local stage_name="$1"
    local description="$2"
    shift 2
    local log_path="${LOG_DIR}/raw_${DATASET}_${stage_name}_${timestamp}.log"

    echo "============================================================"
    echo "${description}"
    echo "Representations: ${REPRESENTATION_ROOT}"
    echo "Results: ${RESULT_ROOT}"
    echo "Models: ${MODEL_LIST[*]}"
    echo "Seeds: ${FIVE_SEEDS[*]}"
    echo "Epochs: ${EPOCHS}"
    echo "Log: ${log_path}"
    echo "Started: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"
    bash "$@" 2>&1 | tee "${log_path}"
    echo "Completed: ${description} ($(date '+%Y-%m-%d %H:%M:%S'))"
}

RAW_DIR="${SCRIPTS_DIR}/raw"
run_stage train "Training monitors with five random seeds" \
    "${RAW_DIR}/train.sh" "${layer_args[@]}"
run_stage test "Testing five seeds and aggregating per-modality metrics" \
    "${RAW_DIR}/test.sh" "${layer_args[@]}"
run_stage ensemble_O_n "Aggregating O(n) ensemble metrics over five seeds" \
    "${RAW_DIR}/ensemble.sh" O_n "${layer_args[@]}"
run_stage ensemble_O_2n "Aggregating O(2^n) ensemble metrics over five seeds" \
    "${RAW_DIR}/ensemble.sh" O_2n "${layer_args[@]}"

echo "Raw-feature pipeline completed successfully."
echo "Reports: ${RESULT_ROOT}/five_seed_reports"
echo "Stage logs: ${LOG_DIR}/raw_${DATASET}_*_${timestamp}.log"
