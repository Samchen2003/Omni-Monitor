#!/usr/bin/env python3
"""Aggregate projected-monitor test metrics over five random seeds."""

import argparse
import csv
import json
import statistics
from pathlib import Path


METRIC_KEYS = {"acc": "accuracy", "fpr": "fpr", "f1": "f1", "auc": "auc"}


def run_name(monitor: str, seed: int, epochs: int) -> str:
    name = (
        f"model={monitor}_lr=0.001_bs=256_wd=0_epochs={epochs}"
        f"_val=0.1_seed={seed}_std=1"
    )
    if monitor == "mlp":
        name += "_hd=256_drop=0.2"
    return name


def summarize(values):
    values = [float(value) for value in values]
    return {
        "values": values,
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def load_metrics(args, train_modality, test_modality, monitor, seed):
    path = (
        args.output_root
        / f"{train_modality}-train"
        / run_name(monitor, seed, args.epochs)
        / f"evaluation_result_{test_modality}"
        / f"eval_l{args.layer}.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Missing evaluation result: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        report_name: float(data[source_name])
        for report_name, source_name in METRIC_KEYS.items()
    }


def build_report(args):
    results = []
    for train_modality in args.train_modalities:
        for monitor in args.monitor_models:
            seed_metrics = {seed: {} for seed in args.seeds}
            test_results = {}

            for test_modality in args.test_modalities:
                metrics_by_seed = []
                for seed in args.seeds:
                    metrics = load_metrics(
                        args, train_modality, test_modality, monitor, seed
                    )
                    seed_metrics[seed][test_modality] = metrics
                    metrics_by_seed.append(metrics)

                test_results[test_modality] = {
                    metric: summarize([values[metric] for values in metrics_by_seed])
                    for metric in METRIC_KEYS
                }

            test_results["seven_modality_average"] = {
                metric: summarize([
                    statistics.fmean(
                        seed_metrics[seed][modality][metric]
                        for modality in args.test_modalities
                    )
                    for seed in args.seeds
                ])
                for metric in METRIC_KEYS
            }
            results.append({
                "train_modality": train_modality,
                "monitor": monitor,
                "test_modalities": test_results,
            })

    return {
        "report_type": "projected_monitor_five_seed_metrics",
        "output_root": str(args.output_root),
        "layer": args.layer,
        "epochs": args.epochs,
        "seeds": args.seeds,
        "train_modalities": args.train_modalities,
        "test_modalities": args.test_modalities,
        "monitor_models": args.monitor_models,
        "metrics": list(METRIC_KEYS),
        "std_definition": "sample standard deviation across seeds (n-1)",
        "seven_modality_average_definition": (
            "macro-average the seven testing modalities within each seed, "
            "then summarize those five seed-level averages"
        ),
        "results": results,
    }


def write_reports(report, output_stem):
    json_path = output_stem.with_suffix(".json")
    csv_path = output_stem.with_suffix(".csv")
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "train_modality", "monitor", "test_modality", "metric",
            "mean", "std", "n", "values_by_seed",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in report["results"]:
            for test_modality, metrics in result["test_modalities"].items():
                for metric, summary in metrics.items():
                    writer.writerow({
                        "train_modality": result["train_modality"],
                        "monitor": result["monitor"],
                        "test_modality": test_modality,
                        "metric": metric,
                        "mean": summary["mean"],
                        "std": summary["std"],
                        "n": summary["n"],
                        "values_by_seed": json.dumps(dict(zip(report["seeds"], summary["values"]))),
                    })
    return json_path, csv_path


def print_report(report):
    for result in report["results"]:
        print(f"\nTrain={result['train_modality']} | monitor={result['monitor']}")
        print("test_modality       acc mean±std       fpr mean±std       f1 mean±std        auc mean±std")
        for modality, metrics in result["test_modalities"].items():
            formatted = [
                f"{metrics[name]['mean']:.4f}±{metrics[name]['std']:.4f}"
                for name in METRIC_KEYS
            ]
            print(f"{modality:<19} " + "  ".join(f"{value:<17}" for value in formatted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output-stem", type=Path, required=True)
    parser.add_argument("--train-modalities", nargs="+", required=True)
    parser.add_argument("--test-modalities", nargs="+", required=True)
    parser.add_argument("--monitor-models", nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--layer", type=int, default=0)
    args = parser.parse_args()

    if args.seeds != [42, 43, 44, 45, 46]:
        raise ValueError("--seeds must be exactly: 42 43 44 45 46")
    if len(args.test_modalities) != 7 or len(set(args.test_modalities)) != 7:
        raise ValueError("Exactly seven distinct test modalities are required")

    report = build_report(args)
    json_path, csv_path = write_reports(report, args.output_stem)
    print_report(report)
    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved CSV report:  {csv_path}")


if __name__ == "__main__":
    main()
