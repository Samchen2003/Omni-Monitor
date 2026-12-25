#!/usr/bin/env python3

import argparse
import glob
import json
import os
import re
from typing import Any, Dict, List

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score


MODALITIES = (
    "text",
    "audio",
    "image",
    "textaudio",
    "textimage",
    "audioimage",
    "textaudioimage",
)
# Default positional order for the three files accepted by compositional mode.
UNIMODAL_MODALITIES = ("text", "image", "audio")
MODALITY_COMPONENTS = {
    "text": ("text",),
    "audio": ("audio",),
    "image": ("image",),
    "textaudio": ("text", "audio"),
    "textimage": ("text", "image"),
    "audioimage": ("audio", "image"),
    "textaudioimage": ("text", "audio", "image"),
}


def normalize_modality(value: str) -> str:
    """Normalize spellings such as ``text+image`` and ``text_image``."""
    compact = re.sub(r"[^a-z]", "", value.lower())
    if compact == "textimageaudio":
        compact = "textaudioimage"
    if compact not in MODALITY_COMPONENTS:
        supported = ", ".join(MODALITIES)
        raise ValueError(f"Unknown composition {value!r}. Supported compositions: {supported}")
    return compact


def load_predictions(path: str) -> Dict[int, Dict[str, Any]]:
    """Load one JSON file and return a mapping from sample_index -> sample dict."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if "samples" not in data or not isinstance(data["samples"], list):
        raise ValueError(f"{path} does not contain a top-level 'samples' list")

    out = {}
    for item in data["samples"]:
        if "sample_index" not in item:
            raise ValueError(f"{path} has a sample without 'sample_index'")
        idx = int(item["sample_index"])
        out[idx] = item
    return out


def ensemble_samples(
    all_model_preds: List[Dict[int, Dict[str, Any]]],
    mode: str,
    composition: str | None = None,
    file_modalities: List[str] | None = None,
):
    """
    Build ensembled predictions sample-by-sample.

    Returns:
      y_true, y_pred, y_score
    """
    if not all_model_preds:
        raise ValueError("No prediction files were provided")

    compositional_indices = None
    if mode == "compositional":
        if len(all_model_preds) != len(UNIMODAL_MODALITIES):
            raise ValueError(
                "Compositional mode requires exactly 3 prediction files "
                f"(text, image, and audio), got {len(all_model_preds)}"
            )
        if composition is None:
            raise ValueError("Compositional mode requires a composition")

        normalized_composition = normalize_modality(composition)
        normalized_file_modalities = (
            [normalize_modality(item) for item in file_modalities]
            if file_modalities is not None
            else list(UNIMODAL_MODALITIES)
        )
        if len(normalized_file_modalities) != len(all_model_preds):
            raise ValueError("file_modalities must contain one modality for each prediction file")
        if len(set(normalized_file_modalities)) != len(normalized_file_modalities):
            raise ValueError(f"Duplicate file modalities: {normalized_file_modalities}")

        modality_to_index = {
            modality: index for index, modality in enumerate(normalized_file_modalities)
        }
        required = MODALITY_COMPONENTS[normalized_composition]
        missing = [modality for modality in required if modality not in modality_to_index]
        if missing:
            raise ValueError(f"Missing unimodal prediction files for: {', '.join(missing)}")
        compositional_indices = [modality_to_index[modality] for modality in required]

    sample_indices = sorted(all_model_preds[0].keys())

    # Sanity-check: all files should contain the same sample indices.
    base_indices = set(sample_indices)
    for i, preds in enumerate(all_model_preds[1:], start=2):
        other = set(preds.keys())
        if other != base_indices:
            missing = sorted(base_indices - other)
            extra = sorted(other - base_indices)
            raise ValueError(
                f"File {i} has mismatched sample indices. "
                f"Missing: {missing[:5]}{'...' if len(missing) > 5 else ''}, "
                f"Extra: {extra[:5]}{'...' if len(extra) > 5 else ''}"
            )

    y_true = []
    y_pred = []
    y_score = []

    for idx in sample_indices:
        probs = []
        labels = []
        gts = []

        for model_preds in all_model_preds:
            sample = model_preds[idx]
            probs.append(float(sample["prob"]))
            labels.append(int(sample["predicted_label"]))
            gts.append(int(sample["ground_truth_label"]))

        # Validate consistent ground truth across files.
        if len(set(gts)) != 1:
            raise ValueError(f"Ground truth mismatch at sample_index={idx}: {gts}")

        gt = gts[0]

        if mode == "avg_prob":
            score = sum(probs) / len(probs)
            pred = 1 if score >= 0.5 else 0

        elif mode == "any_prob":
            score = max(probs)
            pred = 1 if any(p >= 0.5 for p in probs) else 0

        elif mode == "majority_vote":
            votes_for_1 = sum(labels)
            score = votes_for_1 / len(labels)  # convenient score for AUC
            pred = 1 if votes_for_1 >= (len(labels) / 2) else 0

        elif mode == "max_prob":
            score = max(probs)
            pred = 1 if score >= 0.5 else 0

        elif mode == "compositional":
            selected_probs = [probs[i] for i in compositional_indices]
            score = sum(selected_probs) / len(selected_probs)
            pred = 1 if score >= 0.5 else 0

        else:
            raise ValueError(f"Unknown ensemble mode: {mode}")

        y_true.append(gt)
        y_pred.append(pred)
        y_score.append(score)

    return y_true, y_pred, y_score


def compute_metrics(y_true, y_pred, y_score):
    """Compute standard binary classification metrics."""
    false_positives = sum(true == 0 and pred == 1 for true, pred in zip(y_true, y_pred))
    true_negatives = sum(true == 0 and pred == 0 for true, pred in zip(y_true, y_pred))

    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "fpr": false_positives / max(1, false_positives + true_negatives),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }

    # AUC needs both classes present in y_true.
    try:
        metrics["auc"] = roc_auc_score(y_true, y_score)
    except ValueError:
        metrics["auc"] = float("nan")

    return metrics


def find_input_files(files_arg: List[str], dir_arg: str | None):
    if files_arg:
        return files_arg
    if dir_arg:
        patterns = ["*.json", "*.JSON"]
        found = []
        for pat in patterns:
            found.extend(glob.glob(os.path.join(dir_arg, pat)))
        found = sorted(set(found))
        if not found:
            raise FileNotFoundError(f"No JSON files found in directory: {dir_arg}")
        return found
    raise ValueError("Provide either --files or --dir")


def modality_from_evaluation_path(path: str) -> str | None:
    """Extract a modality from an ``evaluation_result_<modality>`` path component."""
    for component in os.path.normpath(path).split(os.sep):
        if component.startswith("evaluation_result_"):
            return normalize_modality(component.removeprefix("evaluation_result_"))
    return None


def modality_from_training_path(path: str) -> str | None:
    """Extract a modality from a ``...-<modality>-train/...`` path."""
    for component in os.path.normpath(path).split(os.sep):
        match = re.search(r"-([a-z+_]+)-train$", component.lower())
        if match:
            try:
                return normalize_modality(match.group(1))
            except ValueError:
                return None
    return None


def complete_unimodal_mapping(paths: List[str], extractor) -> List[str] | None:
    modalities = [extractor(path) for path in paths]
    if None not in modalities and set(modalities) == set(UNIMODAL_MODALITIES):
        return modalities
    return None


def print_metrics(mode: str, metrics, composition: str | None = None):
    heading = mode if composition is None else f"{mode} ({composition})"
    print(f"\n=== {heading} ===")
    print(f"Accuracy : {metrics['accuracy']:.2f}")
    print(f"Precision: {metrics['precision']:.2f}")
    print(f"Recall   : {metrics['recall']:.2f}")
    print(f"FPR      : {metrics['fpr']:.2f}")
    print(f"F1       : {metrics['f1']:.2f}")
    print(f"AUC      : {metrics['auc']:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--files", nargs="*", help="Prediction JSON files")
    parser.add_argument("--dir", help="Directory containing prediction JSON files")
    parser.add_argument(
        "--modes",
        nargs="*",
        default=["avg_prob", "any_prob", "majority_vote"],
        help="Ensemble modes to run",
    )
    parser.add_argument(
        "--composition",
        help=(
            "Target modality composition for compositional mode (for example, "
            "text, text+image, or text+audio+image). If omitted, it is inferred "
            "from evaluation_result_<modality> in the input paths."
        ),
    )
    args = parser.parse_args()

    paths = find_input_files(args.files, args.dir)
    if len(paths) < 2:
        raise ValueError("Need at least 2 prediction files for ensembling")

    print(f"Loading {len(paths)} files:")
    for p in paths:
        print(f"  - {p}")

    all_model_preds = [load_predictions(p) for p in paths]

    training_modalities = complete_unimodal_mapping(paths, modality_from_training_path)
    evaluation_modalities = complete_unimodal_mapping(paths, modality_from_evaluation_path)

    print("\nResults:")
    for mode in args.modes:
        if mode != "compositional":
            y_true, y_pred, y_score = ensemble_samples(all_model_preds, mode)
            print_metrics(mode, compute_metrics(y_true, y_pred, y_score))
            continue

        if len(paths) != len(UNIMODAL_MODALITIES):
            raise ValueError(
                "Compositional mode requires exactly 3 prediction files "
                f"(text, image, and audio), got {len(paths)}"
            )

        # The files may represent three unimodal trained monitors evaluated on
        # one composition, or the three unimodal evaluation compositions from
        # one monitor.
        # Prefer path-derived mappings; canonical positional order is the
        # fallback when an explicit --composition is supplied.
        if training_modalities is not None:
            file_modalities = training_modalities
        elif evaluation_modalities is not None:
            file_modalities = evaluation_modalities
        else:
            file_modalities = list(UNIMODAL_MODALITIES)

        if args.composition:
            compositions = [normalize_modality(args.composition)]
        elif training_modalities is not None:
            inferred = {modality_from_evaluation_path(path) for path in paths}
            inferred.discard(None)
            if len(inferred) != 1:
                raise ValueError(
                    "Could not infer one target composition from the input paths; "
                    "provide --composition"
                )
            compositions = list(inferred)
        elif evaluation_modalities is not None:
            compositions = list(MODALITIES)
        else:
            raise ValueError(
                "Could not infer the target composition from the input paths; "
                "provide --composition"
            )

        for composition in compositions:
            y_true, y_pred, y_score = ensemble_samples(
                all_model_preds,
                mode,
                composition=composition,
                file_modalities=file_modalities,
            )
            print_metrics(
                mode,
                compute_metrics(y_true, y_pred, y_score),
                composition=composition,
            )


if __name__ == "__main__":
    main()
