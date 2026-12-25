#!/usr/bin/env python3
"""Train one binary monitor per representation layer."""

import argparse
import json
import os
import random
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from model import LinearProbe, MLPProbe


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train one binary probe per representation layer."
    )
    parser.add_argument("--train_npz", required=True, help="NPZ with representation (L,N,D) and label (N).")
    parser.add_argument("--output_dir", required=True, help="Directory for checkpoints and metrics.")
    parser.add_argument("--model", choices=["linear", "mlp"], default="linear")
    parser.add_argument("--hidden_dim", type=int, default=256, help="MLP hidden size.")
    parser.add_argument("--dropout", type=float, default=0.2, help="MLP dropout.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--val_frac", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=5, help="Early-stop patience on validation loss. Use 0 to disable.")
    parser.add_argument("--min_delta", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--layer",
        type=int,
        default=None,
        help="Train only this zero-based representation layer (default: train every layer).",
    )
    parser.add_argument("--no_standardize", action="store_true", help="Disable per-layer train-set standardization.")
    return parser.parse_args()


def make_run_dir_name(args):
    return (
        f"model={args.model}"
        f"_lr={args.lr:g}"
        f"_bs={args.batch_size}"
        f"_wd={args.weight_decay:g}"
        f"_epochs={args.epochs}"
        f"_val={args.val_frac:g}"
        f"_seed={args.seed}"
        f"_std={int(not args.no_standardize)}"
        + (
            f"_hd={args.hidden_dim}_drop={args.dropout:g}"
            if args.model == "mlp"
            else ""
        )
    )


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def make_split(n_samples, val_frac, seed):
    indices = np.arange(n_samples)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    if val_frac <= 0:
        return indices, np.array([], dtype=np.int64)
    val_size = int(round(n_samples * val_frac))
    val_size = max(1, min(val_size, n_samples - 1))
    return indices[val_size:], indices[:val_size]


def standardize(train_x, val_x, enabled):
    if not enabled:
        mean = np.zeros(train_x.shape[1], dtype=np.float32)
        std = np.ones(train_x.shape[1], dtype=np.float32)
        return train_x.astype(np.float32), val_x.astype(np.float32), mean, std

    mean = train_x.mean(axis=0, keepdims=True)
    std = train_x.std(axis=0, keepdims=True)
    std = np.where(std < 1e-6, 1.0, std)
    train_x = (train_x - mean) / std
    val_x = (val_x - mean) / std if len(val_x) else val_x
    return (
        train_x.astype(np.float32),
        val_x.astype(np.float32),
        mean.squeeze(0).astype(np.float32),
        std.squeeze(0).astype(np.float32),
    )


def build_model(model_name, in_dim, hidden_dim, dropout):
    if model_name == "linear":
        return LinearProbe(in_dim)
    if model_name == "mlp":
        return MLPProbe(in_dim, hidden_dim=hidden_dim, dropout=dropout)
    raise ValueError(f"Unknown model type: {model_name}")


def make_loader(x, y, batch_size, shuffle, num_workers):
    dataset = TensorDataset(torch.from_numpy(x), torch.from_numpy(y.astype(np.float32)))
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total = 0
    correct = 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = criterion(logits, y)

            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            batch_size = y.numel()
            total_loss += loss.item() * batch_size
            total += batch_size
            pred = (torch.sigmoid(logits) >= 0.5).float()
            correct += (pred == y).sum().item()

    return {
        "loss": total_loss / max(1, total),
        "accuracy": correct / max(1, total),
    }


def train_layer(layer_idx, x_layer, labels, split, args, device):
    train_idx, val_idx = split
    x_train = x_layer[train_idx]
    y_train = labels[train_idx]
    x_val = x_layer[val_idx]
    y_val = labels[val_idx]

    x_train, x_val, mean, std = standardize(x_train, x_val, enabled=not args.no_standardize)

    train_loader = make_loader(x_train, y_train, args.batch_size, True, args.num_workers)
    val_loader = make_loader(x_val, y_val, args.batch_size, False, args.num_workers) if len(val_idx) else None

    model = build_model(args.model, x_layer.shape[1], args.hidden_dim, args.dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()

    best_state = deepcopy(model.state_dict())
    best_epoch = 0
    best_val_loss = float("inf")
    bad_epochs = 0
    history = []

    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, criterion, device, optimizer)
        if val_loader is not None:
            val_metrics = run_epoch(model, val_loader, criterion, device)
            monitor_loss = val_metrics["loss"]
        else:
            val_metrics = None
            monitor_loss = train_metrics["loss"]

        history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})

        improved = monitor_loss < (best_val_loss - args.min_delta)
        if improved:
            best_val_loss = monitor_loss
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        val_text = "n/a" if val_metrics is None else f"{val_metrics['loss']:.4f}/{val_metrics['accuracy']:.4f}"
        print(
            f"layer={layer_idx} epoch={epoch} "
            f"train_loss/acc={train_metrics['loss']:.4f}/{train_metrics['accuracy']:.4f} "
            f"val_loss/acc={val_text}"
        )

        if args.patience > 0 and bad_epochs >= args.patience:
            print(f"layer={layer_idx} early stop at epoch {epoch}; best epoch {best_epoch}")
            break

    ckpt = {
        "layer": layer_idx,
        "epoch": best_epoch,
        "model_type": args.model,
        "in_dim": int(x_layer.shape[1]),
        "hidden_dim": int(args.hidden_dim),
        "dropout": float(args.dropout),
        "standardized": not args.no_standardize,
        "mean": torch.from_numpy(mean),
        "std": torch.from_numpy(std),
        "model_state": best_state,
        "train_size": int(len(train_idx)),
        "val_size": int(len(val_idx)),
        "history": history,
        "args": vars(args),
    }

    ckpt_path = os.path.join(args.output_dir, f"probe_l{layer_idx}.pt")
    torch.save(ckpt, ckpt_path)

    metrics_path = os.path.join(args.output_dir, f"metrics_l{layer_idx}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "layer": layer_idx,
                "checkpoint": ckpt_path,
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "history": history,
            },
            f,
            indent=2,
        )

    return {
        "layer": layer_idx,
        "checkpoint": ckpt_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
    }


def main():
    args = parse_args()

    base_output_dir = args.output_dir
    run_dir = os.path.join(base_output_dir, make_run_dir_name(args))
    os.makedirs(run_dir, exist_ok=True)
    args.output_dir = run_dir

    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() and "cuda" in args.device else "cpu")
    print(f"Using device: {device}")
    print(f"Loading training data: {args.train_npz}")
    print(f"Saving outputs to: {args.output_dir}")

    reps, labels = load_npz(args.train_npz)
    num_layers, num_samples, hidden_dim = reps.shape
    print(f"representation shape: L={num_layers}, N={num_samples}, D={hidden_dim}")
    print(f"label counts: negatives={(labels == 0).sum()}, positives={(labels == 1).sum()}")

    if args.layer is not None and not 0 <= args.layer < num_layers:
        raise ValueError(
            f"Requested layer {args.layer}, but training representations contain "
            f"layers 0 through {num_layers - 1}."
        )

    split = make_split(num_samples, args.val_frac, args.seed)
    summary = []
    layer_indices = range(num_layers) if args.layer is None else [args.layer]
    for layer_idx in layer_indices:
        print(f"\nTraining layer {layer_idx}/{num_layers - 1}")
        summary.append(train_layer(layer_idx, reps[layer_idx].astype(np.float32), labels, split, args, device))

    summary_path = os.path.join(args.output_dir, "training_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "layers": summary}, f, indent=2)
    print(f"\nDone. Saved {len(summary)} checkpoints to {args.output_dir}")


if __name__ == "__main__":
    main()
