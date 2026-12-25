#!/usr/bin/env python3
"""Aggregate per-checkpoint test metrics over five random seeds."""

import argparse
import csv
import json
import statistics
from pathlib import Path


TRAIN_MODALITIES = (
    "text", "audio", "image", "textaudio", "textimage", "audioimage", "textimageaudio"
)
TEST_MODALITIES = (
    "text", "image", "audio", "textimage", "textaudio", "audioimage", "textaudioimage"
)
MONITORS = ("linear", "mlp")
METRIC_KEYS = {"acc": "accuracy", "fpr": "fpr", "f1": "f1", "auc": "auc"}


def run_name(monitor: str, seed: int, epochs: int) -> str:
    name = f"model={monitor}_lr=0.001_bs=256_wd=0_epochs={epochs}_val=0.1_seed={seed}_std=1"
    if monitor == "mlp":
        name += "_hd=256_drop=0.2"
    return name


def summarize(values):
    numeric = [float(value) for value in values]
    return {
        "values": numeric,
        "mean": statistics.fmean(numeric),
        "std": statistics.stdev(numeric) if len(numeric) > 1 else 0.0,
        "n": len(numeric),
    }


def load_seed_metrics(args, train_modality, monitor, test_modality, seed):
    path = (
        args.result_root
        / f"{args.output_prefix}-{train_modality}-train"
        / run_name(monitor, seed, args.epochs)
        / f"evaluation_result_{test_modality}"
        / f"eval_l{args.layer}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation result: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {report_key: float(data[source_key]) for report_key, source_key in METRIC_KEYS.items()}


def write_reports(report, output_stem):
    json_path = output_stem.with_suffix(".json")
    csv_path = output_stem.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "output_prefix", "layer", "epochs", "monitor", "train_modality", "test_modality",
            "metric", "mean", "std", "n",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in report["results"]:
            for test_modality, metrics in result["test_modalities"].items():
                for metric, summary in metrics.items():
                    writer.writerow({
                        "output_prefix": report["output_prefix"],
                        "layer": report["layer"],
                        "epochs": report["epochs"],
                        "monitor": result["monitor"],
                        "train_modality": result["train_modality"],
                        "test_modality": test_modality,
                        "metric": metric,
                        "mean": summary["mean"],
                        "std": summary["std"],
                        "n": summary["n"],
                    })

    return json_path, csv_path


def print_report(report):
    for result in report["results"]:
        print(f"\nMonitor={result['monitor']} | trained_on={result['train_modality']}")
        print("test_modality       acc mean±std       fpr mean±std       f1 mean±std        auc mean±std")
        for modality, metrics in result["test_modalities"].items():
            values = [f"{metrics[key]['mean']:.4f}±{metrics[key]['std']:.4f}" for key in METRIC_KEYS]
            print(f"{modality:<19} " + "  ".join(f"{value:<17}" for value in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", type=Path, required=True)
    parser.add_argument("--output-prefix", required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()

    if len(args.seeds) != 5 or len(set(args.seeds)) != 5:
        raise ValueError("--seeds must contain exactly five distinct values")
    if args.epochs < 1:
        raise ValueError("--epochs must be a positive integer")

    results = []
    for train_modality in TRAIN_MODALITIES:
        for monitor in MONITORS:
            by_test_modality = {}
            seed_metrics = {seed: {} for seed in args.seeds}

            for test_modality in TEST_MODALITIES:
                per_seed = []
                for seed in args.seeds:
                    metrics = load_seed_metrics(
                        args, train_modality, monitor, test_modality, seed
                    )
                    seed_metrics[seed][test_modality] = metrics
                    per_seed.append(metrics)
                by_test_modality[test_modality] = {
                    metric: summarize([item[metric] for item in per_seed])
                    for metric in METRIC_KEYS
                }

            by_test_modality["seven_modality_average"] = {
                metric: summarize([
                    statistics.fmean(
                        seed_metrics[seed][modality][metric] for modality in TEST_MODALITIES
                    )
                    for seed in args.seeds
                ])
                for metric in METRIC_KEYS
            }
            results.append({
                "monitor": monitor,
                "train_modality": train_modality,
                "test_modalities": by_test_modality,
            })

    report = {
        "report_type": "five_seed_test_metrics",
        "output_prefix": args.output_prefix,
        "layer": args.layer,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "std_definition": "sample standard deviation across seeds (n-1)",
        "metrics": list(METRIC_KEYS),
        "results": results,
    }
    stem = args.report_dir / f"test_metrics_layer{args.layer}"
    json_path, csv_path = write_reports(report, stem)
    print_report(report)
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved CSV report:  {csv_path}")


if __name__ == "__main__":
    main()
