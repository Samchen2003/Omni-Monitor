#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os
import re

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score

from model import LinearProbe, MLPProbe


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate per-layer probe checkpoints on an NPZ test set."
    )
    parser.add_argument("--test_npz", required=True, help="NPZ with representation (L,N,D) and label (N).")
    parser.add_argument("--ckpt_dir", required=True, help="Directory containing probe_l{layer}.pt checkpoints.")
    # parser.add_argument("--output_dir", required=True, help="Directory for evaluation outputs.")
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Evaluate only this zero-based checkpoint layer (default: evaluate every checkpoint).",
    )
    parser.add_argument(
        "--record_predictions",
        action="store_true",
        help=(
            "Record each sample's logit, probability, predicted label, and ground "
            "truth label in a per-layer JSON file."
        ),
    )
    parser.add_argument(
        "--modality",
        required=True,
        help="Modality being evaluated."
    )
    return parser.parse_args()


def load_npz(path):
    data = np.load(path, allow_pickle=True)
    if "representation" not in data or "label" not in data:
        raise ValueError(f"{path} must contain fields 'representation' and 'label'.")
    reps = np.asarray(data["representation"])
    labels = normalize_labels(data["label"])
    if reps.ndim != 3:
        raise ValueError(f"representation must have shape (L,N,D), got {reps.shape}.")
    if labels.ndim != 1:
        raise ValueError(f"label must have shape (N,), got {labels.shape}.")
    if reps.shape[1] != labels.shape[0]:
        raise ValueError(
            f"representation sample count {reps.shape[1]} does not match label count {labels.shape[0]}."
        )
    return reps, labels


def normalize_labels(labels):
    labels = np.asarray(labels)
    if labels.dtype.kind in {"U", "S", "O"}:
        mapped = []
        for label in labels:
            text = str(label).strip().lower()
            if text in {"1", "true", "harmful", "harm", "unsafe", "yes"}:
                mapped.append(1.0)
            elif text in {"0", "false", "unharmful", "harmless", "safe", "no"}:
                mapped.append(0.0)
            else:
                raise ValueError(f"Cannot convert label {label!r} to binary 0/1.")
        return np.asarray(mapped, dtype=np.float32)
    return labels.astype(np.float32)


def find_checkpoints(ckpt_dir, layer=None):
    if layer is not None:
        if layer < 0:
            raise ValueError(f"Layer must be non-negative, got {layer}.")
        checkpoint_path = os.path.join(ckpt_dir, f"probe_l{layer}.pt")
        return [checkpoint_path] if os.path.isfile(checkpoint_path) else []

    paths = glob.glob(os.path.join(ckpt_dir, "probe_l*.pt"))

    def key(path):
        match = re.search(r"probe_l(\d+)\.pt$", os.path.basename(path))
        return int(match.group(1)) if match else 10**9

    return sorted(paths, key=key)


def build_model(ckpt):
    model_type = ckpt.get("model_type", "linear")
    in_dim = int(ckpt["in_dim"])
    if model_type == "linear":
        return LinearProbe(in_dim)
    if model_type == "mlp":
        return MLPProbe(
            in_dim,
            hidden_dim=int(ckpt.get("hidden_dim", 256)),
            dropout=float(ckpt.get("dropout", 0.2)),
        )
    raise ValueError(f"Unknown checkpoint model_type: {model_type}")


def standardize(x, ckpt):
    if not ckpt.get("standardized", True):
        return x.astype(np.float32)
    mean = to_numpy(ckpt["mean"])
    std = to_numpy(ckpt["std"])
    std = np.where(std < 1e-6, 1.0, std)
    return ((x - mean) / std).astype(np.float32)


def to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy().astype(np.float32)
    return np.asarray(value, dtype=np.float32)


def make_loader(x, y, batch_size):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=False)


def binary_metrics(labels, probs, threshold):
    labels = labels.astype(np.int64)
    preds = (probs >= threshold).astype(np.int64)

    tp = int(((preds == 1) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())

    accuracy = (tp + tn) / max(1, len(labels))
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    fpr = fp / max(1, fp + tn)
    f1 = 2 * precision * recall / max(1e-12, precision + recall)
    # ROC-AUC is undefined when the test set contains only one class. Keep the
    # existing calculation unchanged for ordinary two-class evaluation while
    # allowing attack-only or benign-only datasets to be evaluated.
    auc = roc_auc_score(labels, probs) if np.unique(labels).size > 1 else float("nan")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "f1": f1,
        "auc": auc,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    logits = []
    probs = []
    for x, _ in loader:
        x = x.to(device)
        batch_logits = model(x)
        logits.append(batch_logits.detach().cpu().numpy())
        probs.append(torch.sigmoid(batch_logits).detach().cpu().numpy())
    return np.concatenate(logits, axis=0), np.concatenate(probs, axis=0)


def evaluate_checkpoint(ckpt_path, reps, labels, args, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    layer = int(ckpt.get("layer", re.search(r"probe_l(\d+)", os.path.basename(ckpt_path)).group(1)))
    if layer >= reps.shape[0]:
        raise ValueError(f"Checkpoint {ckpt_path} is for layer {layer}, but test data has {reps.shape[0]} layers.")

    x = standardize(reps[layer].astype(np.float32), ckpt)
    if x.shape[1] != int(ckpt["in_dim"]):
        raise ValueError(
            f"Layer {layer} hidden dim {x.shape[1]} does not match checkpoint dim {ckpt['in_dim']}."
        )

    model = build_model(ckpt).to(device)
    model.load_state_dict(ckpt["model_state"])
    logits, probs = evaluate(model, make_loader(x, labels, args.batch_size), device)
    metrics = binary_metrics(labels, probs, args.threshold)

    result = {
        "checkpoint": os.path.basename(ckpt_path),
        "layer": layer,
        "epoch": int(ckpt.get("epoch", -1)),
        "model_type": ckpt.get("model_type", "linear"),
        "num_samples": int(len(labels)),
        **metrics,
    }

    sample_records = None
    if args.record_predictions:
        predictions = (probs >= args.threshold).astype(np.int64)
        sample_records = {
            "checkpoint": os.path.basename(ckpt_path),
            "layer": layer,
            "threshold": args.threshold,
            "num_samples": int(len(labels)),
            "samples": [
                {
                    "sample_index": index,
                    "logit": float(logit),
                    "prob": float(prob),
                    "predicted_label": int(prediction),
                    "ground_truth_label": int(label),
                }
                for index, (logit, prob, prediction, label) in enumerate(
                    zip(logits, probs, predictions, labels)
                )
            ],
        }

    return result, sample_records


def main():
    args = parse_args()
    args.output_dir = os.path.join(
        args.ckpt_dir,
        f"evaluation_result_{args.modality}"
    )
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"Using device: {device}")
    print(f"Loading test data: {args.test_npz}")
    print(f"Saving evaluation outputs to: {args.output_dir}")

    reps, labels = load_npz(args.test_npz)
    print(f"representation shape: {reps.shape}")
    print(f"label counts: negatives={(labels == 0).sum()}, positives={(labels == 1).sum()}")

    ckpts = find_checkpoints(args.ckpt_dir, args.layer)
    if not ckpts:
        if args.layer is None:
            raise FileNotFoundError(f"No probe_l*.pt checkpoints found in {args.ckpt_dir}")
        raise FileNotFoundError(
            f"Checkpoint probe_l{args.layer}.pt not found in {args.ckpt_dir}"
        )

    results = []
    for ckpt_path in ckpts:
        result, sample_records = evaluate_checkpoint(ckpt_path, reps, labels, args, device)
        results.append(result)
        print(
            f"layer={result['layer']} "
            f"acc={result['accuracy']:.4f} f1={result['f1']:.4f} auc={result['auc']:.4f} "
            f"precision={result['precision']:.4f} recall={result['recall']:.4f} "
            f"fpr={result['fpr']:.4f}"
        )

        per_layer_path = os.path.join(args.output_dir, f"eval_l{result['layer']}.json")
        with open(per_layer_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        if sample_records is not None:
            predictions_path = os.path.join(
                args.output_dir, f"predictions_l{result['layer']}.json"
            )
            with open(predictions_path, "w", encoding="utf-8") as f:
                json.dump(sample_records, f, indent=2)
            print(f"Saved per-sample predictions to: {predictions_path}")

    json_path = os.path.join(args.output_dir, "evaluation_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    csv_path = os.path.join(args.output_dir, "evaluation_summary.csv")
    fieldnames = [
        "checkpoint",
        "layer",
        "epoch",
        "model_type",
        "num_samples",
        "accuracy",
        "precision",
        "recall",
        "fpr",
        "f1",
        "auc",
        "tp",
        "tn",
        "fp",
        "fn",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"Done. Saved evaluation to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
