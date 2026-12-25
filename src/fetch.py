#!/usr/bin/env python3
"""Print monitor metrics for selected train and test modalities."""

import argparse
import json
from pathlib import Path


ALL_MODALITIES = (
    "text",
    "image",
    "audio",
    "textimage",
    "textaudio",
    "audioimage",
    "textaudioimage",
)
DEFAULT_METRIC = "auc"
MONITOR_MODELS = ("linear", "mlp")
DISPLAY_DECIMALS = 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Print metrics from <output-root>/<train-modality>-train for the "
            "requested train and test modalities."
        )
    )
    parser.add_argument(
        "directory",
        type=Path,
        help="Output root containing <modality>-train directories",
    )
    parser.add_argument(
        "--train-modalities",
        nargs="+",
        required=True,
        choices=ALL_MODALITIES,
        help="Training-modality result directories to fetch",
    )
    parser.add_argument(
        "--test-modalities",
        nargs="+",
        default=list(ALL_MODALITIES),
        choices=ALL_MODALITIES,
        help="Evaluation modalities to print (default: all seven)",
    )
    parser.add_argument(
        "--monitor-models",
        nargs="+",
        default=list(MONITOR_MODELS),
        choices=MONITOR_MODELS,
        help="Monitor architectures to fetch (default: linear and mlp)",
    )
    parser.add_argument(
        "--layer",
        "-l",
        type=int,
        default=None,
        help="Layer index (default: last layer shared by all selected runs)",
    )
    parser.add_argument(
        "--metric",
        "-m",
        default=DEFAULT_METRIC,
        help=f"Metric name in each evaluation JSON (default: {DEFAULT_METRIC})",
    )
    args = parser.parse_args()

    for option in ("train_modalities", "test_modalities", "monitor_models"):
        values = getattr(args, option)
        if len(values) != len(set(values)):
            parser.error(f"--{option.replace('_', '-')} must not contain duplicates")

    return args


def find_model_dirs(train_dir: Path, model: str) -> list[Path]:
    model_dirs = sorted(path for path in train_dir.glob(f"model={model}*") if path.is_dir())
    if not model_dirs:
        raise FileNotFoundError(f"No 'model={model}*' directories found in {train_dir}")
    return model_dirs


def checkpoint_layers(model_dir: Path) -> set[int]:
    layers = set()
    for checkpoint_path in model_dir.glob("probe_l*.pt"):
        layer_text = checkpoint_path.stem.removeprefix("probe_l")
        if layer_text.isdigit():
            layers.add(int(layer_text))
    return layers


def select_last_layer(model_dirs: list[Path]) -> int:
    shared_layers: set[int] | None = None
    for model_dir in model_dirs:
        layers = checkpoint_layers(model_dir)
        shared_layers = layers if shared_layers is None else shared_layers & layers

    if not shared_layers:
        directories = ", ".join(str(path) for path in model_dirs)
        raise FileNotFoundError(
            f"No probe_l*.pt checkpoint layer is shared by all selected runs: {directories}"
        )
    return max(shared_layers)


def print_model_metrics(
    model_dir: Path,
    layer: int,
    metric: str,
    test_modalities: list[str],
) -> None:
    print(f"\nModel: {model_dir.name}")
    print("-" * 40)
    label_width = max(*(len(modality) for modality in test_modalities), len("average"))
    metric_values: list[float] = []

    for modality in test_modalities:
        json_path = model_dir / f"evaluation_result_{modality}" / f"eval_l{layer}.json"
        try:
            with json_path.open(encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError as error:
            raise FileNotFoundError(f"Evaluation result not found: {json_path}") from error

        if metric not in data:
            raise KeyError(f"Metric '{metric}' not found in {json_path}")
        metric_value = float(data[metric])
        # The table reports each modality to two decimal places.  Average
        # those reported values, rather than the higher-precision JSON values,
        # so the displayed seven entries reproduce the displayed average.
        reported_value = float(f"{metric_value:.{DISPLAY_DECIMALS}f}")
        metric_values.append(reported_value)
        print(
            f"{modality:<{label_width}}: "
            f"{reported_value:.{DISPLAY_DECIMALS}f}"
        )

    average = sum(metric_values) / len(metric_values)
    print(
        f"{'average':<{label_width}}: "
        f"{average:.{DISPLAY_DECIMALS}f}"
    )


def main() -> None:
    args = parse_args()
    if not args.directory.is_dir():
        raise NotADirectoryError(f"Output root not found: {args.directory}")

    runs: list[tuple[str, list[Path]]] = []
    all_model_dirs: list[Path] = []
    for train_modality in args.train_modalities:
        train_dir = args.directory / f"{train_modality}-train"
        if not train_dir.is_dir():
            raise NotADirectoryError(f"Training result directory not found: {train_dir}")
        model_dirs = [
            model_dir
            for model in args.monitor_models
            for model_dir in find_model_dirs(train_dir, model)
        ]
        runs.append((train_modality, model_dirs))
        all_model_dirs.extend(model_dirs)

    layer = args.layer if args.layer is not None else select_last_layer(all_model_dirs)
    print(f"Layer: {layer}")
    print(f"Metric: {args.metric}")
    print(f"Directory: {args.directory}")

    for train_modality, model_dirs in runs:
        print("=" * 60)
        print(f"Monitor training modality: {train_modality}")
        print("=" * 60)
        for model_dir in model_dirs:
            print_model_metrics(model_dir, layer, args.metric, args.test_modalities)


if __name__ == "__main__":
    main()
