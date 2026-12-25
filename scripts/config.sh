#!/usr/bin/env bash

REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${REPO_DIR}/src"
SCRIPTS_DIR="${REPO_DIR}/scripts"

# Inputs: one folder per model under each dataset root (see README.md, "Data").
DATA_ROOT="${DATA_ROOT:-${REPO_DIR}/data}"
WILDGUARD_ROOT="${WILDGUARD_ROOT:-${DATA_ROOT}/wildguardmix}"
AEGIS_ROOT="${AEGIS_ROOT:-${DATA_ROOT}/aegis}"
NOROBOTS_ROOT="${NOROBOTS_ROOT:-${DATA_ROOT}/norobots}"

# Outputs.
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs}"

# Python interpreter used by every stage (defaults to the active environment).
PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python || true)}"
if [[ -z "${PYTHON_BIN}" ]]; then
    echo "No python3 or python found on PATH; set PYTHON_BIN." >&2
    return 1
fi

export DATA_ROOT WILDGUARD_ROOT AEGIS_ROOT NOROBOTS_ROOT OUTPUT_DIR PYTHON_BIN

ALL_MODELS=(qwen2.5-omni-3B phi4-mm qwen2.5-omni-7B qwen3-omni io)

# Per-model settings. Usage: model_field MODEL FIELD
#   name     display name
#   prefix   file-name prefix of the model's NPZ files
#   layer    hidden layer used by the raw-feature monitors
#   tag      prefix of the raw-feature monitor result folders
model_field() {
    local name prefix layer tag
    case "$1" in
        qwen2.5-omni-3B) name="Qwen2.5-Omni-3B";    prefix=qwen25_omni_3b;     layer=36; tag=qwen2.5-3B ;;
        qwen2.5-omni-7B) name="Qwen2.5-Omni-7B";    prefix=qwen25_omni_7b;     layer=28; tag=qwen2.5-7B ;;
        qwen3-omni)      name="Qwen3-Omni-30B";     prefix=qwen3_omni_30b;     layer=48; tag=qwen3-30B ;;
        phi4-mm)         name="Phi-4-Multimodal";   prefix=phi4_multimodal;    layer=32; tag=phi4-mm ;;
        io)              name="InteractiveOmni-8B"; prefix=interactiveomni_8b; layer=36; tag=io ;;
        *)
            echo "Unknown model: $1 (expected one of: ${ALL_MODELS[*]})" >&2
            return 1
            ;;
    esac
    case "$2" in
        name)   printf '%s\n' "${name}" ;;
        prefix) printf '%s\n' "${prefix}" ;;
        layer)  printf '%s\n' "${layer}" ;;
        tag)    printf '%s\n' "${tag}" ;;
        *)
            echo "Unknown model field: $2" >&2
            return 1
            ;;
    esac
}

# Usage: dataset_root DATASET   (wildguardmix | aegis)
dataset_root() {
    case "$1" in
        wildguardmix) printf '%s\n' "${WILDGUARD_ROOT}" ;;
        aegis)        printf '%s\n' "${AEGIS_ROOT}" ;;
        *)
            echo "Unknown dataset: $1 (expected wildguardmix or aegis)" >&2
            return 1
            ;;
    esac
}

# NPZ file-name prefixes for one model and dataset.
# Usage: train_prefix MODEL DATASET / test_prefix MODEL DATASET
train_prefix() {
    local prefix
    prefix="$(model_field "$1" prefix)" || return 1
    case "$2" in
        wildguardmix) printf '%s\n' "${prefix}_wgm_train10000" ;;
        aegis)        printf '%s\n' "${prefix}_aegis_train" ;;
        *) dataset_root "$2" >/dev/null; return 1 ;;
    esac
}
test_prefix() {
    local prefix
    prefix="$(model_field "$1" prefix)" || return 1
    case "$2" in
        wildguardmix) printf '%s\n' "${prefix}_wgm_test1699" ;;
        aegis)        printf '%s\n' "${prefix}_aegis_test" ;;
        *) dataset_root "$2" >/dev/null; return 1 ;;
    esac
}

# File-name suffix of each modality, e.g. textimage -> text_image.
modality_suffix() {
    case "$1" in
        text | audio | image) printf '%s\n' "$1" ;;
        textaudio)            printf '%s\n' "text_audio" ;;
        textimage)            printf '%s\n' "text_image" ;;
        audioimage)           printf '%s\n' "audio_image" ;;
        textimageaudio | textaudioimage) printf '%s\n' "text_image_audio" ;;
        *)
            echo "Unknown modality: $1" >&2
            return 1
            ;;
    esac
}

# Folder name that src/train.py gives a monitor run.
monitor_run_name() {
    local monitor_model="$1" seed="$2" epochs="$3"
    local name="model=${monitor_model}_lr=0.001_bs=256_wd=0_epochs=${epochs}_val=0.1_seed=${seed}_std=1"
    case "${monitor_model}" in
        linear) ;;
        mlp) name+="_hd=256_drop=0.2" ;;
        *)
            echo "Unknown monitor model: ${monitor_model}" >&2
            return 1
            ;;
    esac
    printf '%s\n' "${name}"
}

require_file() {
    if [[ ! -f "$1" ]]; then
        echo "Required file not found: $1" >&2
        return 1
    fi
}

# Check that a list of CUDA device indices has the expected length.
# Usage: check_cuda_devices EXPECTED_COUNT INDEX...
check_cuda_devices() {
    local expected="$1"
    shift
    if (( $# != expected )); then
        echo "CUDA_DEVICES must list exactly ${expected} GPU indices, got: $*" >&2
        return 1
    fi
    local device_index
    for device_index in "$@"; do
        if [[ ! "${device_index}" =~ ^[0-9]+$ ]]; then
            echo "CUDA device indices must be nonnegative integers, got: ${device_index}" >&2
            return 1
        fi
    done
}
