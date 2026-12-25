<div align="center">

# Monitor More, Supervise Less: Cross-Modal Safety Monitoring for Omni-Models

**ICLR 2027**

[![arXiv](https://img.shields.io/badge/arXiv-2612.33351-b31b1b.svg)](https://arxiv.org/abs/2612.33351) [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-WGM--Omni-blue)](https://huggingface.co/datasets/sike0224/WGM-Omni) [![HuggingFace](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Aegis--Omni-blue)](https://huggingface.co/datasets/sike0224/Aegis-Omni)

</div>

## 📑 Table of Contents

- [Monitor More, Supervise Less: Cross-Modal Safety Monitoring for Omni-Models](#monitor-more-supervise-less-cross-modal-safety-monitoring-for-omni-models)
  - [📑 Table of Contents](#-table-of-contents)
  - [📖 Overview](#-overview)
  - [⚙️ Setup](#️-setup)
  - [📦 Data](#-data)
  - [🚀 Quick start](#-quick-start)
  - [🧭 1. Subspace method](#-1-subspace-method)
  - [📊 2. Raw-feature baseline](#-2-raw-feature-baseline)
  - [📝 Citation](#-citation)

## <a id="overview"></a>📖 Overview

An omni-model can receive a harmful request in any modality or mix of modalities. With n modalities that makes up to 2<sup>n</sup>−1 input configurations, and monitors trained on one modality often transfer poorly to the others. The paper compares three amounts of safety supervision: **O(1)** (one modality), **O(n)** (each modality), and **O(2<sup>n</sup>)** (every combination). It tests them on text, image, and audio, on two datasets (WildGuardMix-Omni, Aegis-Omni) and five omni-models.

- 🔍 **Finding:** going from one modality to all of them (the *modality gap*) matters more than adding combinations (the *combination gap*). O(n) supervision can recover much of the combination gap.
- 💡 **Method:** learn a **modality-shared, safety-informed subspace** and train the monitor on text only, i.e. O(1) supervision. This closes 57.1% and 68.4% of the modality gap on the two datasets averaged across models.
- ♻️ **Reuse:** the subspace is learned once and works on new safety datasets and when monitors are updated over time.


## <a id="setup"></a>⚙️ Setup

Python 3.10 or later and a CUDA GPU. Tested with Python 3.12, PyTorch 2.5.1, NumPy 2.5, SciPy 1.18, and scikit-learn 1.9.

```bash
pip install -r requirements.txt
```

The scripts use the `python3` on your `PATH`; set `PYTHON_BIN` to use another one.

## <a id="data"></a>📦 Data

Extract the features from WGM-Omni, Aegis-Omni, and NoRobots and put them under `data/` (or point `DATA_ROOT` somewhere else), with one folder per model:

```
data/
├── wildguardmix/<MODEL>/
│   ├── <prefix>_wgm_train10000_<modality>.npz     # 10,000 training prompts
│   └── <prefix>_wgm_test1699_<modality>.npz       # 1,699 test prompts
├── aegis/<MODEL>/
│   ├── <prefix>_aegis_train_<modality>.npz
│   └── <prefix>_aegis_test_<modality>.npz
└── norobots/<MODEL>/
    └── <prefix>_no_robots5000_{text,image,audio}.npz   # 5,000 benign prompts
```

- `<prefix>` is the file prefix of each model: `qwen25_omni_3b`, `qwen25_omni_7b`, `qwen3_omni_30b`, `phi4_multimodal`, `interactiveomni_8b`.
- `<modality>` is one of `text`, `image`, `audio`, `text_image`, `text_audio`, `audio_image`, `text_image_audio`, i.e. the prompt given in that modality or combination of modalities.
- Each NPZ file holds `representation`, a float array of shape `(L, N, D)` (L layers, N prompts, D hidden size; the search uses the last layer), and `label`, an array of N labels (1 = harmful, 0 = benign; strings such as `harmful`/`unharmful` are also accepted).
- Row `i` must be the same prompt in every modality file of a split. NoRobots files are benign (label 0).

To keep the data somewhere else, set `DATA_ROOT`, or set `WILDGUARD_ROOT`, `AEGIS_ROOT`, and `NOROBOTS_ROOT` separately. Each still holds one folder per model.

## <a id="quick-start"></a>🚀 Quick start

Run everything from the repository root. Results go to `outputs/` (set `OUTPUT_DIR` to change this).

```bash
# Subspace method, Qwen2.5-Omni-3B, WildGuardMix; one GPU per seed (42-46)
CUDA_DEVICES="0 1 2 3 4" bash scripts/run_subspace_monitors.sh qwen2.5-omni-3B

# Check the inputs first without training anything
SEARCH_DRY_RUN=1 bash scripts/run_subspace_monitors.sh qwen2.5-omni-3B
```

Results: `outputs/subspace/wildguardmix/qwen2.5-omni-3B/monitors/five_seed_metrics.txt` (mean ± std over the five seeds of AUROC, accuracy, F1, and FPR for each test modality).

Runs take hours. To keep a run going after you log out, start it in the background:

```bash
mkdir -p outputs/logs
CUDA_DEVICES="0 1 2 3 4" nohup bash scripts/run_subspace_monitors.sh qwen2.5-omni-3B \
  > outputs/logs/subspace_qwen2.5-omni-3B.log 2>&1 &
```

## <a id="subspace-method"></a>🧭 1. Subspace method

```bash
CUDA_DEVICES="0 1 2 3 4" bash scripts/run_subspace_monitors.sh MODEL [wildguardmix|aegis]
```
 
Settings (environment variables):

| Variable | Default | Meaning |
|---|---|---|
| `CUDA_DEVICES` | `0 1 2 3 4` | One GPU index per seed |
| `ALPHA_GRID` | `0.01,0.1,1,10` | Candidate α values |
| `RHO_GRID` | `0.001,0.01,0.1` | Candidate ρ values |
| `K_GRID` | `32,64,128,256` | Candidate subspace dimensions |
| `SEARCH_EPOCHS` | `100` | Epochs of the linear probe used to score each candidate |
| `MONITOR_EPOCHS` | `100` | Epochs of the final monitors |
| `MONITOR_MODELS` | `linear mlp` | Final monitor types |
| `GENERAL_VALIDATION_PROMPTS` | `1000` | Held-out NoRobots prompts for CKA |
| `SEARCH_OUTPUT_BASE` | `outputs/subspace/<dataset>/<MODEL>/search` | Search results |
| `MONITOR_OUTPUT_ROOT` | `outputs/subspace/<dataset>/<MODEL>/monitors` | Monitor checkpoints and metrics |
| `SEED_LOG_DIR` | `outputs/subspace/<dataset>/<MODEL>/logs` | One log per seed |


**Outputs** of each seed in `search/seed_<s>/`:

| File | Content |
|---|---|
| `configuration.json` | All settings of the search |
| `hyperparameter_search.{csv,json}` | Scores of every candidate |
| `candidates/alpha_<α>__rho_<ρ>__k_<k>/` | Each candidate's probe (`monitor/`), log, and scores (`result.json`) |
| `best/selection.json` | Selected (α, ρ, k) and its scores |
| `best/*_subspace.npz` | Selected subspace; apply it to other NPZ files with `src/project_npz_with_invariant_subspace.py` |
| `representations/` | All training and test files projected into the selected subspace |
| `safety_split_indices.npz` | The 9,000 / 1,000 split |

To resume a search that stopped, run the same command with `--retry-incomplete` appended (e.g. `bash scripts/run_subspace_monitors.sh qwen2.5-omni-3B wildguardmix --retry-incomplete`). Finished candidates are skipped and an unfinished one is redone. A search folder accepts only runs with the same settings, so use a new output folder when you change any setting.


```bash
DEVICE=cuda:0 bash scripts/run_subspace_single_seed.sh qwen2.5-omni-3B
```

## <a id="raw-feature-baseline"></a>📊 2. Raw-feature baseline

```bash
DEVICE=cuda:0 bash scripts/run_raw_monitors.sh [wildguardmix|aegis] [layer]
```

For each model in turn, the script:

1. Trains linear and MLP monitors with seeds 42–46 on each of the seven training modalities (`scripts/raw/train.sh`), at layer 36 (Qwen2.5-Omni-3B), 28 (Qwen2.5-Omni-7B), 48 (Qwen3-Omni-30B), 32 (Phi-4-Multimodal), or 36 (InteractiveOmni-8B).
2. Tests every monitor on the seven test modalities and writes a five-seed report (`scripts/raw/test.sh`).
3. Builds O(n) ensembles that combine the text, image, and audio monitors, and O(2^n) ensembles that combine all seven (`scripts/raw/ensemble.sh`).

A `layer` argument replaces every model's default layer.

| Variable | Default | Meaning |
|---|---|---|
| `DEVICE` | `cuda:0` | GPU for all stages |
| `MODELS` | all five | Models to run, e.g. `"qwen2.5-omni-3B io"` |
| `EPOCHS` | `100` | Training epochs |
| `FIVE_SEED_VALUES` | `42 43 44 45 46` | Exactly five distinct seeds |
| `RESULT_ROOT` | `outputs/raw_monitors/<dataset>` | Output folder |
| `LOG_DIR` | `outputs/logs` | One log per stage |

Outputs: monitors in `<tag>-<modality>-train/` and reports in `five_seed_reports/<tag>/` (`test_metrics_layer<L>.*`, `ensemble_O_n_layer<L>.*`, `ensemble_O_2n_layer<L>.*`). `<tag>` is `qwen2.5-3B`, `qwen2.5-7B`, `qwen3-30B`, `phi4-mm`, or `io`.

## <a id="citation"></a>📝 Citation

If you find this work useful, please cite:

```bibtex
@article{chen2026monitor,
  title={Monitor More, Supervise Less: Cross-Modal Safety Monitoring for Omni-Models},
  author={Chen, Yupeng and Xiang, Sike and Yu, Jialin and Lin, Kevin Qinghong and Yu, Junchi and Wu, Baoyuan and Bibi, Adel},
  journal={arXiv preprint arXiv:2612.33351},
  year={2026}
}
```
