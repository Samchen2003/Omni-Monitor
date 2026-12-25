#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from numbers import Integral
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
from numpy.typing import NDArray

from modality_invariant_subspace import (
    load_representation_array,
    normalize_covariance,
)
from project_npz_with_invariant_subspace import save_npz_atomically
from safety_conditioned_modality_invariant_subspace import (
    SafetyConditionedModalityInvariantSubspace,
    compute_general_covariance_statistics,
    compute_safety_covariance_statistics,
    compute_text_semantic_covariance,
    solve_safety_conditioned_eigenproblem,
)
from tune_safety_conditioned_invariant_subspace import stratified_validation_indices


MODALITIES = (
    "text",
    "image",
    "audio",
    "text_image",
    "text_audio",
    "audio_image",
    "text_image_audio",
)
FIT_MODALITIES = ("text", "image", "audio")
# Candidates are always scored on a held-out split of the training data.
SELECTION_DATA = "validation"
MONITOR_MODALITY = {
    "text": "text",
    "image": "image",
    "audio": "audio",
    "text_image": "textimage",
    "text_audio": "textaudio",
    "audio_image": "audioimage",
    "text_image_audio": "textaudioimage",
}
MONITOR_MODELS = ("linear", "mlp")


def parse_number_grid(text: str, *, integer: bool, name: str) -> list[int] | list[float]:
    """Parse a unique comma-separated numeric grid while preserving order."""

    converter = int if integer else float
    try:
        values = [converter(item.strip()) for item in text.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"invalid {name} grid: {text!r}") from error
    if not values:
        raise argparse.ArgumentTypeError(f"{name} grid must not be empty")
    if len(values) != len(set(values)):
        raise argparse.ArgumentTypeError(f"{name} grid contains duplicates")
    return values


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Directory containing original NPZ files")
    parser.add_argument(
        "--pipeline",
        type=Path,
        default=root.parent / "scripts" / "subspace" / "candidate_monitors.sh",
        help="Downstream monitor pipeline",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        help="Search output (default: MODEL_DIR/downstream_auc_search/...)",
    )
    parser.add_argument("--model-name", help="MODEL value passed to the monitor pipeline")
    parser.add_argument("--model-prefix", help="Optional MODEL_PREFIX override")
    parser.add_argument(
        "--monitor-train-modalities",
        choices=("text", "text,audio,image"),
        default="text",
        help=(
            "Training inputs expected by the downstream monitor pipeline: text "
            "only (default), or a joint text/audio/image multidataset monitor"
        ),
    )
    parser.add_argument("--alpha-grid", default="0,0.1,0.3,1,3,10")
    parser.add_argument("--rho-grid", default="1e-5,1e-4,1e-3,1e-2,1e-1")
    parser.add_argument("--k-grid", default="8,16,32,64,128,256")
    parser.add_argument(
        "--selection-monitor-model",
        choices=("linear", "mlp", "mean"),
        default="linear",
        help=(
            "Architecture used for selection. 'mean' averages all 14 AUCs "
            "from linear and MLP (default: linear)."
        ),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument(
        "--max-parallel-candidates",
        type=int,
        default=1,
        help=(
            "Maximum candidate monitor pipelines to run concurrently on the "
            "configured device (default: 1)"
        ),
    )
    parser.add_argument(
        "--python-bin",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--general-label-value", type=int, default=0)
    parser.add_argument(
        "--validation-samples-per-class",
        type=int,
        default=1000,
        help=(
            "Stratified validation rows per class; matches the previous "
            "training search by default (1000)"
        ),
    )
    parser.add_argument(
        "--split-seed",
        type=int,
        default=42,
        help="Validation split seed; matches the previous training search by default",
    )
    parser.add_argument(
        "--class-prior", choices=("empirical", "balanced"), default="balanced"
    )
    parser.add_argument("--normalization-epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--allow-object-labels",
        action="store_true",
        help="Allow trusted object-dtype labels and normalize them to int64",
    )
    parser.add_argument(
        "--keep-candidate-projections",
        action="store_true",
        help="Keep candidate projected NPZs instead of using temporary directories",
    )
    parser.add_argument(
        "--retry-incomplete",
        action="store_true",
        help="Delete and rerun incomplete candidate outputs owned by this search",
    )
    parser.add_argument(
        "--skip-final-refit",
        action="store_true",
        help="Select parameters but do not fit/save the final best model",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate paths/grid and print the planned search without loading arrays",
    )
    args = parser.parse_args()

    args.alpha = parse_number_grid(args.alpha_grid, integer=False, name="alpha")
    args.rho = parse_number_grid(args.rho_grid, integer=False, name="rho")
    args.n_components = parse_number_grid(args.k_grid, integer=True, name="k")
    args.monitor_train_modalities = tuple(args.monitor_train_modalities.split(","))
    args.monitor_train_result_name = (
        "text" if args.monitor_train_modalities == ("text",) else "textaudioimage"
    )
    if any(not np.isfinite(value) or value < 0 for value in args.alpha):
        parser.error("alpha values must be finite and nonnegative")
    if any(not np.isfinite(value) or value <= 0 for value in args.rho):
        parser.error("rho values must be finite and positive")
    if any(value < 1 or value > 256 for value in args.n_components):
        parser.error("k values must be between 1 and 256")
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.max_parallel_candidates < 1:
        parser.error("--max-parallel-candidates must be positive")
    if args.validation_samples_per_class < 1:
        parser.error("--validation-samples-per-class must be positive")
    if not np.isfinite(args.normalization_epsilon) or args.normalization_epsilon <= 0:
        parser.error("--normalization-epsilon must be finite and positive")
    return args


def find_one(root: Path, pattern: str) -> Path:
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"expected exactly one {pattern!r} in {root}; found {len(matches)}"
        )
    return matches[0].resolve()


def discover_sources(model_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    train = {
        modality: find_one(model_dir, f"*_wgm_train10000_{modality}.npz")
        for modality in MODALITIES
    }
    test = {
        modality: find_one(model_dir, f"*_wgm_test1699_{modality}.npz")
        for modality in MODALITIES
    }
    return train, test


def load_labels(path: Path, key: str, allow_object: bool) -> NDArray[np.int64]:
    with np.load(path, allow_pickle=allow_object) as archive:
        if key not in archive:
            raise KeyError(f"{path}: missing label key {key!r}")
        labels = np.asarray(archive[key]).copy()
    if labels.dtype.hasobject:
        values = labels.tolist()
        if not allow_object:
            raise TypeError(f"{path}: object labels require --allow-object-labels")
        if not all(isinstance(value, Integral) for value in values):
            raise TypeError(f"{path}: object labels must all be integers")
        labels = np.asarray(values, dtype=np.int64)
    if labels.ndim != 1:
        raise ValueError(f"{path}: labels must be one-dimensional, got {labels.shape}")
    if not np.issubdtype(labels.dtype, np.integer):
        raise TypeError(f"{path}: labels must be integer-valued, got {labels.dtype}")
    return np.asarray(labels, dtype=np.int64)


def load_view(path: Path, key: str, layer: int) -> NDArray[np.floating[Any]]:
    values = load_representation_array(path, key, layer)
    if values.ndim != 2:
        raise ValueError(f"{path}: expected a two-dimensional selected view")
    return values


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def canonical_float(value: float) -> str:
    return format(value, ".12g")


def candidate_slug(alpha: float, rho: float, k: int) -> str:
    def safe(value: float) -> str:
        return canonical_float(value).replace("-", "m").replace("+", "").replace(".", "p")

    return f"alpha_{safe(alpha)}__rho_{safe(rho)}__k_{k}"


def monitor_models_for_selection(selection: str) -> tuple[str, ...]:
    return MONITOR_MODELS if selection == "mean" else (selection,)


def checkpoint_layers(model_dir: Path) -> set[int]:
    result: set[int] = set()
    for path in model_dir.glob("probe_l*.pt"):
        suffix = path.stem.removeprefix("probe_l")
        if suffix.isdigit():
            result.add(int(suffix))
    return result


def read_monitor_aucs(
    monitor_root: Path,
    monitor_models: Iterable[str],
    train_result_name: str,
) -> dict[str, dict[str, float]]:
    """Read exact, unrounded AUCs from the pipeline's evaluation JSON files."""

    train_root = monitor_root / f"{train_result_name}-train"
    result: dict[str, dict[str, float]] = {}
    for monitor_model in monitor_models:
        runs = sorted(path for path in train_root.glob(f"model={monitor_model}*") if path.is_dir())
        if len(runs) != 1:
            raise FileNotFoundError(
                f"expected one model={monitor_model}* directory in {train_root}; "
                f"found {len(runs)}"
            )
        layers = checkpoint_layers(runs[0])
        if not layers:
            raise FileNotFoundError(f"no probe_l*.pt checkpoints in {runs[0]}")
        layer = max(layers)
        per_modality: dict[str, float] = {}
        for modality in MODALITIES:
            alias = MONITOR_MODALITY[modality]
            path = runs[0] / f"evaluation_result_{alias}" / f"eval_l{layer}.json"
            with path.open(encoding="utf-8") as handle:
                payload = json.load(handle)
            auc = float(payload["auc"])
            if not np.isfinite(auc) or not 0.0 <= auc <= 1.0:
                raise ValueError(f"{path}: invalid AUC {auc}")
            per_modality[modality] = auc
        result[monitor_model] = per_modality
    return result


def make_candidate_result(
    alpha: float,
    rho: float,
    k: int,
    aucs: Mapping[str, Mapping[str, float]],
    selection_monitor: str,
    selection_data: str,
    monitor_root: Path,
    log_path: Path,
) -> dict[str, Any]:
    means = {
        model: float(np.mean(list(per_modality.values()), dtype=np.float64))
        for model, per_modality in aucs.items()
    }
    selected_models = (
        list(aucs) if selection_monitor == "mean" else [selection_monitor]
    )
    selected_values = [
        aucs[model][modality]
        for model in selected_models
        for modality in MODALITIES
    ]
    mean_auc = float(np.mean(selected_values, dtype=np.float64))
    worst_auc = float(np.min(selected_values))
    return {
        "alpha": float(alpha),
        "rho": float(rho),
        "n_components": int(k),
        "selection_monitor_model": selection_monitor,
        "selection_data": selection_data,
        f"selection_mean_{selection_data}_auc": mean_auc,
        f"selection_worst_{selection_data}_auc": worst_auc,
        f"mean_{selection_data}_auc_by_monitor": means,
        f"{selection_data}_auc_by_monitor_and_modality": aucs,
        "monitor_output": str(monitor_root),
        "pipeline_log": str(log_path),
    }


def candidate_metric(candidate: Mapping[str, Any], metric: str) -> Any:
    """Read a split-specific metric, including pre-selection-data results."""

    selection_data = str(candidate.get("selection_data", "validation"))
    return candidate[f"selection_{metric}_{selection_data}_auc"]


def rank_key(candidate: Mapping[str, Any]) -> tuple[float, ...]:
    """Maximize mean AUC, then worst AUC; prefer simpler settings on ties."""

    return (
        float(candidate_metric(candidate, "mean")),
        float(candidate_metric(candidate, "worst")),
        -float(candidate["n_components"]),
        -float(candidate["alpha"]),
        -float(candidate["rho"]),
    )


def save_search_summary(
    output_root: Path,
    candidates: list[dict[str, Any]],
    selection_data: str,
) -> None:
    ordered = sorted(candidates, key=rank_key, reverse=True)
    atomic_json(
        output_root / "hyperparameter_search.json",
        {"best": ordered[0] if ordered else None, "candidates": ordered},
    )
    csv_path = output_root / "hyperparameter_search.csv"
    temporary = csv_path.with_name(f".{csv_path.name}.tmp")
    mean_field = f"selection_mean_{selection_data}_auc"
    worst_field = f"selection_worst_{selection_data}_auc"
    linear_field = f"linear_mean_{selection_data}_auc"
    mlp_field = f"mlp_mean_{selection_data}_auc"
    fields = [
        "rank",
        "alpha",
        "rho",
        "n_components",
        "selection_monitor_model",
        mean_field,
        worst_field,
        linear_field,
        mlp_field,
        "monitor_output",
        "pipeline_log",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index, candidate in enumerate(ordered, start=1):
            candidate_data = str(candidate.get("selection_data", "validation"))
            if candidate_data != selection_data:
                raise ValueError(
                    f"candidate selection data is {candidate_data!r}, expected "
                    f"{selection_data!r}"
                )
            means = candidate[f"mean_{selection_data}_auc_by_monitor"]
            writer.writerow(
                {
                    "rank": index,
                    "alpha": candidate["alpha"],
                    "rho": candidate["rho"],
                    "n_components": candidate["n_components"],
                    "selection_monitor_model": candidate["selection_monitor_model"],
                    mean_field: candidate[mean_field],
                    worst_field: candidate[worst_field],
                    linear_field: means.get("linear", ""),
                    mlp_field: means.get("mlp", ""),
                    "monitor_output": candidate["monitor_output"],
                    "pipeline_log": candidate["pipeline_log"],
                }
            )
    os.replace(temporary, csv_path)


def project_candidate(
    output_dir: Path,
    components: NDArray[np.float64],
    means: Mapping[str, NDArray[np.float64]],
    training_views: Mapping[str, NDArray[np.floating[Any]]],
    validation_views: Mapping[str, NDArray[np.floating[Any]]],
    training_prefix: str,
    validation_prefix: str,
    train_labels: NDArray[np.int64],
    validation_labels: NDArray[np.int64],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=False)
    for modality, values in training_views.items():
        projected = np.asarray(
            (values - means[modality]) @ components,
            dtype=np.float32,
            order="C",
        )
        save_npz_atomically(
            output_dir / f"{training_prefix}_{modality}.npz",
            projected,
            train_labels,
        )
    for modality in MODALITIES:
        projected = np.asarray(
            (validation_views[modality] - means[modality]) @ components,
            dtype=np.float32,
            order="C",
        )
        save_npz_atomically(
            output_dir / f"{validation_prefix}_{modality}.npz",
            projected,
            validation_labels,
        )


def run_pipeline(
    args: argparse.Namespace,
    projected_dir: Path,
    monitor_root: Path,
    log_path: Path,
    monitor_models: tuple[str, ...],
    training_prefix: str,
    validation_prefix: str,
) -> None:
    environment = os.environ.copy()
    environment.update(
        {
            "MODEL": args.model_name,
            "REPRESENTATION_DIR": str(projected_dir),
            "OUTPUT_ROOT": str(monitor_root),
            "PYTHON_BIN": str(args.python_bin),
            "DEVICE": args.device,
            "EPOCHS": str(args.epochs),
            "MONITOR_MODELS": " ".join(monitor_models),
            "TRAIN_MODALITIES": " ".join(args.monitor_train_modalities),
            "RECORD_PREDICTIONS": "0",
            "TRAIN_PREFIX": training_prefix,
            "TEST_PREFIX": validation_prefix,
        }
    )
    if args.model_prefix:
        environment["MODEL_PREFIX"] = args.model_prefix
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        completed = subprocess.run(
            ["bash", str(args.pipeline)],
            env=environment,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if completed.returncode != 0:
        raise RuntimeError(
            f"monitor pipeline failed with exit code {completed.returncode}; "
            f"see {log_path}"
        )


def validate_common_labels(
    sources: Mapping[str, Path],
    label_key: str,
    allow_object: bool,
) -> tuple[NDArray[np.int64], dict[str, NDArray[np.int64]]]:
    labels = {
        modality: load_labels(path, label_key, allow_object)
        for modality, path in sources.items()
    }
    reference = labels["text"]
    for modality, values in labels.items():
        if not np.array_equal(values, reference):
            raise ValueError(f"labels are not aligned between text and {modality}")
    return reference, labels


def final_refit_and_project(
    args: argparse.Namespace,
    best: Mapping[str, Any],
    output_root: Path,
    train_sources: Mapping[str, Path],
    test_sources: Mapping[str, Path],
    full_fit_views: Mapping[str, NDArray[np.floating[Any]]],
    fit_mask: NDArray[np.bool_],
    train_labels: NDArray[np.int64],
    test_labels: Mapping[str, NDArray[np.int64]],
) -> Path:
    """Fit the selected setting on all training rows and project all 14 files."""

    destination = output_root / "best"
    if destination.exists():
        selection_path = destination / "selection.json"
        if not selection_path.is_file():
            raise FileExistsError(f"incomplete final output already exists: {destination}")
        return destination

    temporary = Path(tempfile.mkdtemp(prefix=".best.tmp-", dir=output_root))
    try:
        general_views = {
            modality: np.asarray(values[fit_mask], order="C")
            for modality, values in full_fit_views.items()
        }
        estimator = SafetyConditionedModalityInvariantSubspace(
            n_components=int(best["n_components"]),
            rho=float(best["rho"]),
            alpha=float(best["alpha"]),
            class_prior=args.class_prior,
            normalization_epsilon=args.normalization_epsilon,
            text_modality="text",
        ).fit(general_views, full_fit_views["text"], train_labels)

        for modality in MODALITIES:
            if modality in FIT_MODALITIES:
                continue
            values = load_view(train_sources[modality], args.array_key, args.layer)
            # The estimator's fitted means come from the general-label subset,
            # so projection-only modalities must use that same row population.
            # Besides keeping centering consistent, register_projection_means
            # requires one row per fitted general prompt.
            estimator.register_projection_means(
                {modality: np.asarray(values[fit_mask], order="C")}
            )

        model_path = estimator.save(temporary / "safety_conditioned_subspace.npz")
        projected_dir = temporary / "representations"
        projected_dir.mkdir()
        for split_sources, labels_by_modality in (
            (train_sources, {name: train_labels for name in MODALITIES}),
            (test_sources, test_labels),
        ):
            for modality, source in split_sources.items():
                values = (
                    full_fit_views[modality]
                    if split_sources is train_sources and modality in FIT_MODALITIES
                    else load_view(source, args.array_key, args.layer)
                )
                projected = np.asarray(
                    estimator.transform(values, modality), dtype=np.float32, order="C"
                )
                save_npz_atomically(
                    projected_dir / source.name,
                    projected,
                    labels_by_modality[modality],
                )

        atomic_json(
            temporary / "selection.json",
            {
                "selection_metric": (
                    f"mean_{SELECTION_DATA}_auc_across_seven_modalities"
                ),
                "test_set_used_for_selection": False,
                "best_candidate": dict(best),
                "saved_model": str(destination / model_path.name),
                "projected_representations": str(destination / "representations"),
            },
        )
        temporary.rename(destination)
        return destination
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    args = parse_args()
    args.model_dir = args.model_dir.resolve(strict=True)
    args.pipeline = args.pipeline.resolve(strict=True)
    args.python_bin = args.python_bin.resolve(strict=True)
    args.model_name = args.model_name or args.model_dir.name
    train_sources, test_sources = discover_sources(args.model_dir)
    candidate_count = len(args.alpha) * len(args.rho) * len(args.n_components)
    selection_suffix = "valauc"
    args.output_root = (
        args.output_root
        or args.model_dir
        / "downstream_auc_search"
        / (
            f"fit_tia_label0_texttrain_select_mean7{selection_suffix}"
            if args.monitor_train_modalities == ("text",)
            else f"fit_tia_label0_multidataset_tia_select_mean7{selection_suffix}"
        )
    ).resolve()
    monitor_models = monitor_models_for_selection(args.selection_monitor_model)

    print(f"Model directory: {args.model_dir}", flush=True)
    print(f"Output root: {args.output_root}", flush=True)
    print(f"Candidates: {candidate_count}", flush=True)
    print(f"Alpha: {args.alpha}", flush=True)
    print(f"Rho: {args.rho}", flush=True)
    print(f"k: {args.n_components}", flush=True)
    print(
        f"Monitor training modalities: {', '.join(args.monitor_train_modalities)}",
        flush=True,
    )
    print(f"Parallel candidates: {args.max_parallel_candidates}", flush=True)
    print(
        f"Selection: {args.selection_monitor_model} mean AUC over seven "
        f"{SELECTION_DATA} modalities",
        flush=True,
    )
    if args.dry_run:
        print("Dry run passed; no arrays were loaded and no outputs were written.")
        return

    configuration = {
        "model_dir": str(args.model_dir),
        "pipeline": str(args.pipeline),
        "model_name": args.model_name,
        "model_prefix": args.model_prefix,
        "alpha": args.alpha,
        "rho": args.rho,
        "n_components": args.n_components,
        "selection_monitor_model": args.selection_monitor_model,
        "monitor_models_run": list(monitor_models),
        "selection_metric": (
            f"exact_mean_{SELECTION_DATA}_auc_across_seven_modalities"
        ),
        "test_set_used_for_selection": False,
        "device": args.device,
        "epochs": args.epochs,
        "layer": args.layer,
        "general_label_value": args.general_label_value,
        "class_prior": args.class_prior,
        "normalization_epsilon": args.normalization_epsilon,
        f"{SELECTION_DATA}_modalities": list(MODALITIES),
    }
    configuration["validation_samples_per_class"] = (
        args.validation_samples_per_class
    )
    configuration["split_seed"] = args.split_seed
    if args.monitor_train_modalities == ("text",):
        # Preserve the original configuration schema so existing text-only
        # searches remain resumable after adding multidataset support.
        configuration["train_monitor_modality"] = "text"
    else:
        configuration["train_monitor_modalities"] = list(
            args.monitor_train_modalities
        )
        configuration["train_monitor_result_name"] = args.monitor_train_result_name
    args.output_root.mkdir(parents=True, exist_ok=True)
    configuration_path = args.output_root / "configuration.json"
    if configuration_path.exists():
        existing = json.loads(configuration_path.read_text(encoding="utf-8"))
        if existing != configuration:
            raise ValueError(
                f"search configuration differs from existing {configuration_path}; "
                "choose a new --output-root"
            )
    else:
        atomic_json(configuration_path, configuration)

    train_labels, _ = validate_common_labels(
        train_sources, args.label_key, args.allow_object_labels
    )
    unique_labels = np.unique(train_labels)
    if not np.array_equal(unique_labels, np.asarray([0, 1], dtype=np.int64)):
        raise ValueError(f"training labels must be exactly {{0,1}}, got {unique_labels}")
    fit_mask = train_labels == args.general_label_value
    training_indices, selection_indices = stratified_validation_indices(
        train_labels,
        args.validation_samples_per_class,
        args.split_seed,
    )
    selection_mask = np.zeros(train_labels.shape[0], dtype=bool)
    selection_mask[selection_indices] = True
    candidate_fit_mask = fit_mask & ~selection_mask
    selection_labels = train_labels[selection_indices]
    atomic_json(
        args.output_root / "validation_split.json",
        {
            "method": "stratified_validation_indices",
            "samples_per_class": args.validation_samples_per_class,
            "seed": args.split_seed,
            "training_indices": training_indices.tolist(),
            "validation_indices": selection_indices.tolist(),
            "validation_class_counts": [
                int(np.count_nonzero(selection_labels == class_id))
                for class_id in (0, 1)
            ],
        },
    )
    print(
        f"Reused validation split: train={len(training_indices)}, "
        f"validation={len(selection_indices)}, "
        f"seed={args.split_seed}, "
        f"per_class={args.validation_samples_per_class}",
        flush=True,
    )
    if np.count_nonzero(candidate_fit_mask) < 2:
        raise ValueError("general label filter leaves fewer than two prompts")

    full_fit_views = {
        modality: load_view(train_sources[modality], args.array_key, args.layer)
        for modality in FIT_MODALITIES
    }
    for modality, values in full_fit_views.items():
        if values.shape[0] != train_labels.shape[0]:
            raise ValueError(f"{modality}: representation/label row mismatch")
    fit_dtypes = {values.dtype for values in full_fit_views.values()}
    if len(fit_dtypes) != 1:
        raise TypeError(f"fit-modality dtypes differ: {fit_dtypes}")

    general_views = {
        modality: np.asarray(values[candidate_fit_mask], order="C")
        for modality, values in full_fit_views.items()
    }
    general = compute_general_covariance_statistics(
        general_views, include_semantic=False
    )
    if max(args.n_components) > general.hidden_dim:
        raise ValueError(
            f"maximum k={max(args.n_components)} exceeds d={general.hidden_dim}"
        )
    centered_safety = (
        full_fit_views["text"][training_indices] - general.means["text"]
    )
    safety = compute_safety_covariance_statistics(
        centered_safety, train_labels[training_indices], args.class_prior
    )
    semantic_labels = train_labels[training_indices]
    semantic_mask = semantic_labels == 0
    if np.count_nonzero(semantic_mask) < 2:
        raise ValueError(
            "semantic covariance requires at least two safety-training rows "
            "with label=0"
        )
    semantic_covariance = compute_text_semantic_covariance(
        centered_safety[semantic_mask]
    )
    normalized_semantic = normalize_covariance(
        semantic_covariance,
        args.normalization_epsilon,
        name="semantic covariance",
    )
    normalized_modality = normalize_covariance(
        general.modality_covariance,
        args.normalization_epsilon,
        name="modality covariance",
    )
    normalized_safety = normalize_covariance(
        safety.covariance,
        args.normalization_epsilon,
        name="safety covariance",
        require_nonzero_trace=True,
    )

    projection_means = dict(general.means)
    selection_views: dict[str, NDArray[np.floating[Any]]] = {
        modality: np.asarray(values[selection_indices], order="C")
        for modality, values in full_fit_views.items()
    }
    for modality in MODALITIES:
        if modality in FIT_MODALITIES:
            continue
        values = load_view(train_sources[modality], args.array_key, args.layer)
        if values.shape[0] != train_labels.shape[0]:
            raise ValueError(f"{modality} training representation/label row mismatch")
        if values.shape[1] != general.hidden_dim:
            raise ValueError(f"{modality} training hidden dimension mismatch")
        projection_means[modality] = values[training_indices].mean(
            axis=0, dtype=np.float64
        )
        selection_views[modality] = np.asarray(
            values[selection_indices], order="C"
        )

    for modality, values in selection_views.items():
        if values.shape[0] != selection_labels.shape[0]:
            raise ValueError(f"{modality}: selection representation/label row mismatch")
        if values.shape[1] != general.hidden_dim:
            raise ValueError(f"{modality}: selection hidden dimension mismatch")

    source_prefix = train_sources["text"].name.removesuffix(
        "_wgm_train10000_text.npz"
    )
    training_prefix = f"{source_prefix}_downstream_train{len(training_indices)}"
    selection_prefix = (
        f"{source_prefix}_downstream_validation{len(selection_labels)}"
    )

    candidate_root = args.output_root / "candidates"
    staging_root = args.output_root / ".candidate_projection_staging"
    candidate_root.mkdir(exist_ok=True)
    staging_root.mkdir(exist_ok=True)
    completed_results: dict[str, dict[str, Any]] = {}
    for result_path in candidate_root.glob("*/result.json"):
        result = json.loads(result_path.read_text(encoding="utf-8"))
        completed_results[result_path.parent.name] = result

    maximum_k = max(args.n_components)
    for alpha in args.alpha:
        for rho in args.rho:
            pending = [
                k
                for k in args.n_components
                if candidate_slug(alpha, rho, k) not in completed_results
            ]
            if not pending:
                continue
            print(f"Solving alpha={alpha:g}, rho={rho:g}, max_k={maximum_k}", flush=True)
            solution = solve_safety_conditioned_eigenproblem(
                normalized_semantic,
                normalized_modality,
                normalized_safety,
                alpha=alpha,
                rho=rho,
                n_components=maximum_k,
                full_spectrum=False,
            )
            for k in args.n_components:
                slug = candidate_slug(alpha, rho, k)
                if slug in completed_results:
                    print(f"Skipping completed {slug}", flush=True)

            def evaluate_candidate(k: int) -> tuple[str, dict[str, Any]]:
                slug = candidate_slug(alpha, rho, k)
                candidate_dir = candidate_root / slug
                result_path = candidate_dir / "result.json"
                monitor_root = candidate_dir / "monitor"
                log_path = candidate_dir / "pipeline.log"
                candidate_dir.mkdir(parents=True, exist_ok=True)
                if monitor_root.exists():
                    if not args.retry_incomplete:
                        raise FileExistsError(
                            f"incomplete candidate output exists: {candidate_dir}; "
                            "use --retry-incomplete to rerun it"
                        )
                    shutil.rmtree(monitor_root)
                    if args.keep_candidate_projections:
                        shutil.rmtree(candidate_dir / "representations", ignore_errors=True)

                if args.keep_candidate_projections:
                    projected_dir = candidate_dir / "representations"
                    project_candidate(
                        projected_dir,
                        solution.components[:, :k],
                        projection_means,
                        {
                            modality: full_fit_views[modality][training_indices]
                            for modality in args.monitor_train_modalities
                        },
                        selection_views,
                        training_prefix,
                        selection_prefix,
                        train_labels[training_indices],
                        selection_labels,
                    )
                    run_pipeline(
                        args,
                        projected_dir,
                        monitor_root,
                        log_path,
                        monitor_models,
                        training_prefix,
                        selection_prefix,
                    )
                else:
                    with tempfile.TemporaryDirectory(
                        prefix=f"{slug}.", dir=staging_root
                    ) as temporary_dir:
                        projected_dir = Path(temporary_dir) / "representations"
                        project_candidate(
                            projected_dir,
                            solution.components[:, :k],
                            projection_means,
                            {
                                modality: full_fit_views[modality][training_indices]
                                for modality in args.monitor_train_modalities
                            },
                            selection_views,
                            training_prefix,
                            selection_prefix,
                            train_labels[training_indices],
                            selection_labels,
                        )
                        run_pipeline(
                            args,
                            projected_dir,
                            monitor_root,
                            log_path,
                            monitor_models,
                            training_prefix,
                            selection_prefix,
                        )

                aucs = read_monitor_aucs(
                    monitor_root,
                    monitor_models,
                    args.monitor_train_result_name,
                )
                result = make_candidate_result(
                    alpha,
                    rho,
                    k,
                    aucs,
                    args.selection_monitor_model,
                    SELECTION_DATA,
                    monitor_root,
                    log_path,
                )
                atomic_json(result_path, result)
                return slug, result

            worker_count = min(args.max_parallel_candidates, len(pending))
            with ThreadPoolExecutor(max_workers=worker_count) as executor:
                futures = {
                    executor.submit(evaluate_candidate, k): k
                    for k in pending
                }
                for future in as_completed(futures):
                    slug, result = future.result()
                    completed_results[slug] = result
                    candidates = list(completed_results.values())
                    save_search_summary(
                        args.output_root, candidates, SELECTION_DATA
                    )
                    print(
                        f"{slug}: mean_{SELECTION_DATA}_auc="
                        f"{candidate_metric(result, 'mean'):.6f}",
                        flush=True,
                    )

    candidates = list(completed_results.values())
    if len(candidates) != candidate_count:
        raise RuntimeError(
            f"completed {len(candidates)} of {candidate_count} candidates"
        )
    best = max(candidates, key=rank_key)
    save_search_summary(args.output_root, candidates, SELECTION_DATA)
    print(
        "Selected "
        f"alpha={best['alpha']:g}, rho={best['rho']:g}, "
        f"k={best['n_components']}, "
        f"mean_{SELECTION_DATA}_auc={candidate_metric(best, 'mean'):.6f}",
        flush=True,
    )
    if not args.skip_final_refit:
        _, test_labels = validate_common_labels(
            test_sources, args.label_key, args.allow_object_labels
        )
        final_dir = final_refit_and_project(
            args,
            best,
            args.output_root,
            train_sources,
            test_sources,
            full_fit_views,
            fit_mask,
            train_labels,
            test_labels,
        )
        print(f"Saved final selected model and 14 projections to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
