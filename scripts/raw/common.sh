#!/usr/bin/env bash

# shellcheck source=../config.sh
source "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/config.sh"

DATASET="${DATASET:-wildguardmix}"
dataset_root "${DATASET}" >/dev/null || return 1
REPRESENTATION_ROOT="$(dataset_root "${DATASET}")"
read -r -a MODEL_LIST <<< "${MODELS:-${ALL_MODELS[*]}}"
RESULT_ROOT="${RESULT_ROOT:-${OUTPUT_DIR}/raw_monitors/${DATASET}}"
DEVICE="${DEVICE:-cuda:0}"
export DATASET RESULT_ROOT DEVICE

# Monitors are trained on each of the seven modality combinations and tested
# on all seven.
CHECKPOINT_MODALITIES=(text audio image textaudio textimage audioimage textimageaudio)
TEST_MODALITIES=(text audio image textimage textaudio audioimage textaudioimage)
MONITOR_MODELS=(linear mlp)

FIVE_SEED_VALUES="${FIVE_SEED_VALUES:-42 43 44 45 46}"
read -r -a FIVE_SEEDS <<< "${FIVE_SEED_VALUES}"
EPOCHS="${EPOCHS:-100}"
export FIVE_SEED_VALUES EPOCHS

if [[ ! "${EPOCHS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "EPOCHS must be a positive integer; got: ${EPOCHS}" >&2
    return 1
fi
if (( ${#FIVE_SEEDS[@]} != 5 )); then
    echo "FIVE_SEED_VALUES must contain exactly five seeds; got: ${FIVE_SEED_VALUES}" >&2
    return 1
fi
declare -A _seen_seeds=()
for _seed in "${FIVE_SEEDS[@]}"; do
    if [[ ! "${_seed}" =~ ^[0-9]+$ ]]; then
        echo "Seeds must be non-negative integers; got: ${_seed}" >&2
        return 1
    fi
    if [[ -n "${_seen_seeds[${_seed}]:-}" ]]; then
        echo "Seeds must be distinct; duplicate: ${_seed}" >&2
        return 1
    fi
    _seen_seeds["${_seed}"]=1
done
unset _seen_seeds _seed

# One entry per model:
#   display name | representation folder | train prefix | test prefix | result tag | default layer
BASE_MODEL_CONFIGS=()
for _model in "${MODEL_LIST[@]}"; do
    model_field "${_model}" name >/dev/null || return 1
    BASE_MODEL_CONFIGS+=("$(model_field "${_model}" name)|${REPRESENTATION_ROOT}/${_model}|$(train_prefix "${_model}" "${DATASET}")|$(test_prefix "${_model}" "${DATASET}")|$(model_field "${_model}" tag)|$(model_field "${_model}" layer)")
done
unset _model

# Optional single argument: a layer that replaces every model's default layer.
parse_layer_argument() {
    LAYER_OVERRIDE="${1:-}"
    if (( $# > 1 )) || [[ -n "${LAYER_OVERRIDE}" && ! "${LAYER_OVERRIDE}" =~ ^[0-9]+$ ]]; then
        echo "Usage: bash ${BASH_SOURCE[1]} [layer]" >&2
        exit 2
    fi
}
