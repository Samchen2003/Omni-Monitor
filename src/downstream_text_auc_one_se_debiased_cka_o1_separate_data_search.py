#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from downstream_auc_hyperparameter_search import (
    FIT_MODALITIES,
    MODALITIES,
    atomic_json,
    candidate_slug,
    discover_sources,
    load_view,
    parse_number_grid,
    project_candidate,
    read_monitor_aucs,
    run_pipeline,
    validate_common_labels,
)
from modality_invariant_subspace import normalize_covariance, parse_input_specs
from project_npz_with_invariant_subspace import save_npz_atomically
from safety_conditioned_modality_invariant_subspace import (
    SafetyConditionedModalityInvariantSubspace,
    compute_general_covariance_statistics,
    compute_safety_covariance_statistics,
    compute_text_semantic_covariance,
    solve_safety_conditioned_eigenproblem,
)
from tune_safety_conditioned_invariant_subspace import (
    stratified_validation_indices,
)


CKA_PAIRS = (
    ("text", "image"),
    ("text", "audio"),
    ("image", "audio"),
)
SELECTION_METRIC = (
    "rounded_four_decimal_general_modal_debiased_linear_cka_then_text_validation_auc"
)
CKA_SELECTION_DECIMALS = 4


class FullWGMTextSemanticSafetyConditionedSubspace(
    SafetyConditionedModalityInvariantSubspace
):
    """Use every WGM text row, rather than only label 0, for semantics."""

    def fit(
        self,
        representations: Mapping[str, Any],
        safety_representations: Any,
        safety_labels: Any,
    ) -> "FullWGMTextSemanticSafetyConditionedSubspace":
        """Fit standard statistics, then replace S_semantic and the solution."""

        super().fit(representations, safety_representations, safety_labels)
        general = compute_general_covariance_statistics(
            representations, include_semantic=False
        )
        safety_values = np.asarray(
            safety_representations, dtype=np.float64, order="C"
        )
        centered_safety = safety_values - general.means[self.text_modality]
        safety = compute_safety_covariance_statistics(
            centered_safety, safety_labels, self.class_prior
        )
        semantic_covariance = compute_text_semantic_covariance(centered_safety)
        semantic_trace = float(np.trace(semantic_covariance))
        normalized_semantic = normalize_covariance(
            semantic_covariance,
            self.normalization_epsilon,
            name="semantic covariance",
        )
        normalized_modality = normalize_covariance(
            general.modality_covariance,
            self.normalization_epsilon,
            name="modality covariance",
        )
        normalized_safety = normalize_covariance(
            safety.covariance,
            self.normalization_epsilon,
            name="safety covariance",
            require_nonzero_trace=True,
        )
        solution = solve_safety_conditioned_eigenproblem(
            normalized_semantic,
            normalized_modality,
            normalized_safety,
            alpha=self.alpha,
            rho=self.rho,
            n_components=self.n_components,
        )

        self.components_ = solution.components
        self.eigenvalues_ = solution.eigenvalues
        self.selected_eigenvalues_ = solution.eigenvalues[
            : self.n_components
        ].copy()
        self.semantic_covariance_trace_ = semantic_trace
        self.semantic_normalization_denominator_ = (
            semantic_trace / general.hidden_dim + self.normalization_epsilon
        )
        self.b_orthonormality_error_ = solution.b_orthonormality_error
        self.semantic_source_ = "safety_text_all_labels"
        self.n_semantic_samples_ = safety_values.shape[0]
        # The serialized format requires an integer. -1 denotes all labels.
        self.semantic_label_value_ = -1
        return self


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir", type=Path,
        help="Qwen representation directory containing WildGuardMix NPZs",
    )
    parser.add_argument(
        "--safety-data-dir",
        type=Path,
        help=(
            "Optional directory containing an alternate safety dataset. "
            "Requires --safety-train-prefix and --safety-test-prefix."
        ),
    )
    parser.add_argument(
        "--safety-train-prefix",
        help="Filename prefix before _MODALITY.npz for safety training files.",
    )
    parser.add_argument(
        "--safety-test-prefix",
        help="Filename prefix before _MODALITY.npz for safety test files.",
    )
    parser.add_argument(
        "--safety-dataset-name",
        help="Display/metadata name for an alternate safety dataset.",
    )
    parser.add_argument(
        "--general-input", action="append", required=True,
        metavar="MODALITY=PATH",
        help="Aligned general-purpose input; provide text, image, and audio",
    )
    parser.add_argument(
        "--pipeline", type=Path,
        default=root.parent / "scripts" / "subspace" / "candidate_monitors.sh",
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--model-name")
    parser.add_argument("--model-prefix")
    parser.add_argument("--python-bin", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument(
        "--general-validation-prompts", type=int, default=1000,
        help="Aligned general prompts held out for debiased CKA (default: 1000)",
    )
    parser.add_argument(
        "--text-validation-samples-per-class", type=int, default=1000,
        help=(
            "WildGuardMix text rows held out per class for probe AUROC "
            "(default: 1000)"
        ),
    )
    parser.add_argument(
        "--monitor-aligned-validation-fraction",
        type=float,
        help=(
            "Replace the stratified per-class safety split with the exact "
            "shuffled split used by train.py at this validation "
            "fraction. For example, 0.1 gives 9000 training and 1000 "
            "validation rows for WGM train10000."
        ),
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--alpha-grid", default="0,0.1,1,3")
    parser.add_argument("--rho-grid", default="1e-3,1e-2,1e-1")
    parser.add_argument("--k-grid", default="32,64,128,256")
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument(
        "--projection-centering",
        choices=("modality-specific", "text"),
        default="modality-specific",
        help=(
            "Mean used before projecting WGM representations. The default "
            "uses each modality's training-derived mean; 'text' uses the "
            "NoRobots text mean for every modality."
        ),
    )
    parser.add_argument(
        "--class-prior", choices=("empirical", "balanced"), default="balanced"
    )
    parser.add_argument("--normalization-epsilon", type=float, default=1e-8)
    parser.add_argument("--allow-object-labels", action="store_true")
    parser.add_argument("--keep-candidate-projections", action="store_true")
    parser.add_argument("--retry-incomplete", action="store_true")
    parser.add_argument("--skip-final-refit", action="store_true")
    parser.add_argument(
        "--final-refit-safety-training-only",
        action="store_true",
        help=(
            "Fit the final selected subspace on only the safety training "
            "indices, keeping the safety validation indices out of every "
            "subspace fit. All rows are still projected for downstream "
            "monitor training and validation."
        ),
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    custom_safety_fields = (
        args.safety_data_dir,
        args.safety_train_prefix,
        args.safety_test_prefix,
    )
    if any(value is not None for value in custom_safety_fields) and not all(
        value is not None for value in custom_safety_fields
    ):
        parser.error(
            "--safety-data-dir, --safety-train-prefix, and "
            "--safety-test-prefix must be provided together"
        )
    for name, value in (
        ("--safety-train-prefix", args.safety_train_prefix),
        ("--safety-test-prefix", args.safety_test_prefix),
    ):
        if value is not None and (not value or Path(value).name != value):
            parser.error(f"{name} must be a nonempty filename prefix")

    args.alpha = parse_number_grid(args.alpha_grid, integer=False, name="alpha")
    args.rho = parse_number_grid(args.rho_grid, integer=False, name="rho")
    args.n_components = parse_number_grid(args.k_grid, integer=True, name="k")
    if any(not np.isfinite(value) or value <= 0 for value in args.alpha):
        parser.error("alpha values must be finite and positive")
    if any(not np.isfinite(value) or value <= 0 for value in args.rho):
        parser.error("rho values must be finite and positive")
    if any(value < 1 or value > 256 for value in args.n_components):
        parser.error("k values must be in [1, 256]")
    if args.epochs < 1:
        parser.error("epochs must be positive")
    if args.general_validation_prompts < 1:
        parser.error("general validation prompts must be positive")
    if args.text_validation_samples_per_class < 1:
        parser.error("text validation samples per class must be positive")
    if (
        args.monitor_aligned_validation_fraction is not None
        and (
            not np.isfinite(args.monitor_aligned_validation_fraction)
            or not 0.0 < args.monitor_aligned_validation_fraction < 1.0
        )
    ):
        parser.error("monitor-aligned validation fraction must be in (0, 1)")
    if (
        not np.isfinite(args.normalization_epsilon)
        or args.normalization_epsilon <= 0
    ):
        parser.error("normalization epsilon must be finite and positive")

    # Fields consumed by the existing monitor-pipeline adapter.
    args.selection_monitor_model = "linear"
    args.monitor_train_modalities = ("text",)
    args.monitor_train_result_name = "text"
    return args


def discover_safety_sources(
    args: argparse.Namespace,
) -> tuple[dict[str, Path], dict[str, Path]]:
    """Discover default WGM files or exact alternate-dataset prefixes."""

    if args.safety_data_dir is None:
        return discover_sources(args.model_dir)

    safety_root = args.safety_data_dir.resolve(strict=True)
    train = {
        modality: (
            safety_root / f"{args.safety_train_prefix}_{modality}.npz"
        ).resolve(strict=True)
        for modality in MODALITIES
    }
    test = {
        modality: (
            safety_root / f"{args.safety_test_prefix}_{modality}.npz"
        ).resolve(strict=True)
        for modality in MODALITIES
    }
    return train, test


def dataset_key(name: str) -> str:
    """Return a stable lowercase metadata key for a dataset display name."""

    key = "".join(
        character.lower() if character.isalnum() else "_"
        for character in name
    ).strip("_")
    while "__" in key:
        key = key.replace("__", "_")
    if not key:
        raise ValueError("safety dataset name must contain a letter or digit")
    return key


def candidate_dataset_prefix(training_prefix: str) -> str:
    """Remove the training-split suffix before adding search split names."""

    for suffix in ("_train10000", "_train"):
        if training_prefix.endswith(suffix):
            return training_prefix.removesuffix(suffix)
    return training_prefix


def random_validation_indices(
    n_rows: int, validation_rows: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return a deterministic aligned train/validation split."""

    if validation_rows >= n_rows:
        raise ValueError(
            f"general validation prompts ({validation_rows}) must be smaller "
            f"than the paired general row count ({n_rows})"
        )
    rng = np.random.default_rng(seed)
    validation = np.sort(
        rng.choice(n_rows, size=validation_rows, replace=False)
    ).astype(np.int64)
    training_mask = np.ones(n_rows, dtype=bool)
    training_mask[validation] = False
    return np.flatnonzero(training_mask), validation


def monitor_aligned_validation_indices(
    n_rows: int, validation_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Exactly reproduce train.py's shuffled split."""

    indices = np.arange(n_rows)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    validation_rows = int(round(n_rows * validation_fraction))
    validation_rows = max(1, min(validation_rows, n_rows - 1))
    return indices[validation_rows:], indices[:validation_rows]


def rounded_modal_cka(value: float) -> float:
    """Round C_modal to the four decimal places used for selection."""

    return float(f"{value:.{CKA_SELECTION_DECIMALS}f}")


def debiased_dot_product_similarity(
    centered_left: np.ndarray,
    centered_right: np.ndarray,
) -> float:
    """Return the debiased feature-space HSIC numerator for linear kernels."""

    n_rows = centered_left.shape[0]
    cross_product = centered_left.T @ centered_right
    left_row_squared_norms = np.einsum(
        "ij,ij->i", centered_left, centered_left, dtype=np.float64
    )
    right_row_squared_norms = np.einsum(
        "ij,ij->i", centered_right, centered_right, dtype=np.float64
    )
    left_squared_norm = float(left_row_squared_norms.sum(dtype=np.float64))
    right_squared_norm = float(right_row_squared_norms.sum(dtype=np.float64))
    return float(
        np.einsum(
            "ij,ij->", cross_product, cross_product, dtype=np.float64
        )
        - n_rows
        / (n_rows - 2.0)
        * np.dot(left_row_squared_norms, right_row_squared_norms)
        + left_squared_norm
        * right_squared_norm
        / ((n_rows - 1.0) * (n_rows - 2.0))
    )


def debiased_linear_cka(left: np.ndarray, right: np.ndarray) -> float:
    """Compute debiased linear CKA from paired rows in feature space."""

    if left.ndim != 2 or right.ndim != 2 or left.shape[0] != right.shape[0]:
        raise ValueError(
            "paired projected views must be two-dimensional with the same row "
            f"count; got {left.shape} and {right.shape}"
        )
    if left.shape[0] < 4:
        raise ValueError("debiased linear CKA requires at least four prompts")
    if left.shape[1] < 1 or right.shape[1] < 1:
        raise ValueError("debiased linear CKA requires nonempty feature axes")
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        raise ValueError("debiased linear CKA inputs must be finite")

    centered_left = np.asarray(
        left - left.mean(axis=0, keepdims=True), dtype=np.float64, order="C"
    )
    centered_right = np.asarray(
        right - right.mean(axis=0, keepdims=True), dtype=np.float64, order="C"
    )
    cross_similarity = debiased_dot_product_similarity(
        centered_left, centered_right
    )
    left_similarity = debiased_dot_product_similarity(
        centered_left, centered_left
    )
    right_similarity = debiased_dot_product_similarity(
        centered_right, centered_right
    )
    if left_similarity <= 0.0 or right_similarity <= 0.0:
        raise ValueError(
            "debiased linear CKA is undefined because a self-HSIC estimate "
            "is nonpositive"
        )
    denominator = np.sqrt(left_similarity * right_similarity)
    value = cross_similarity / denominator
    if not np.isfinite(value):
        raise ValueError("debiased linear CKA is not finite")
    return float(value)


def general_debiased_linear_cka(
    validation_views: Mapping[str, np.ndarray],
    components: np.ndarray,
) -> dict[str, float]:
    """Compute pairwise debiased linear CKA after shared projection."""

    projected = {
        modality: np.asarray(
            validation_views[modality] @ components, dtype=np.float64
        )
        for modality in FIT_MODALITIES
    }
    return {
        f"{left}_{right}": debiased_linear_cka(
            projected[left], projected[right]
        )
        for left, right in CKA_PAIRS
    }


def make_result(
    alpha: float,
    rho: float,
    k: int,
    text_auc: float,
    cka_values: Mapping[str, float],
    monitor_root: Path,
    log_path: Path,
) -> dict[str, Any]:
    modal_cka = float(min(cka_values.values()))
    return {
        "alpha": float(alpha),
        "rho": float(rho),
        "n_components": int(k),
        "selection_metric": SELECTION_METRIC,
        "test_set_used_for_selection": False,
        "text_validation_auc": float(text_auc),
        "general_debiased_linear_cka_by_pair": dict(cka_values),
        "general_modal_cka": modal_cka,
        "four_decimal_general_modal_cka": rounded_modal_cka(modal_cka),
        "monitor_output": str(monitor_root),
        "pipeline_log": str(log_path),
    }


def selection_rank_key(candidate: Mapping[str, Any]) -> tuple[float, ...]:
    """Maximize rounded CKA, then text AUROC and deterministic tie-breaks."""

    return (
        float(candidate["four_decimal_general_modal_cka"]),
        float(candidate["text_validation_auc"]),
        -float(candidate["n_components"]),
        -float(candidate["alpha"]),
        -float(candidate["rho"]),
    )


def select_candidates(
    candidates: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Order and select by four-decimal C_modal, then text validation AUROC."""

    if not candidates:
        return [], None
    annotated = [dict(candidate) for candidate in candidates]
    best = max(annotated, key=selection_rank_key)
    for candidate in annotated:
        candidate["selected"] = all(
            candidate[name] == best[name]
            for name in ("alpha", "rho", "n_components")
        )
    ordered = sorted(
        annotated,
        key=selection_rank_key,
        reverse=True,
    )
    selected = next(candidate for candidate in ordered if candidate["selected"])
    return ordered, selected


def save_summary(output_root: Path, candidates: list[dict[str, Any]]) -> None:
    ordered, best = select_candidates(candidates)
    atomic_json(
        output_root / "hyperparameter_search.json",
        {
            "selection_metric": SELECTION_METRIC,
            "test_set_used_for_selection": False,
            "selection_rounding_decimal_places": CKA_SELECTION_DECIMALS,
            "tie_breaker": "text_validation_auc",
            "best": best,
            "candidates": ordered,
        },
    )
    path = output_root / "hyperparameter_search.csv"
    temporary = path.with_name(f".{path.name}.tmp")
    fields = [
        "rank", "selected",
        "alpha", "rho", "n_components", "text_validation_auc",
        "general_modal_cka", "four_decimal_general_modal_cka",
        "cka_text_image", "cka_text_audio",
        "cka_image_audio",
        "monitor_output", "pipeline_log",
    ]
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for rank, candidate in enumerate(ordered, start=1):
            writer.writerow(
                {
                    "rank": rank,
                    "selected": candidate["selected"],
                    "alpha": candidate["alpha"],
                    "rho": candidate["rho"],
                    "n_components": candidate["n_components"],
                    "text_validation_auc": candidate["text_validation_auc"],
                    "general_modal_cka": candidate[
                        "general_modal_cka"
                    ],
                    "four_decimal_general_modal_cka": candidate[
                        "four_decimal_general_modal_cka"
                    ],
                    **{
                        f"cka_{name}": candidate[
                            "general_debiased_linear_cka_by_pair"
                        ][name]
                        for name in ("text_image", "text_audio", "image_audio")
                    },
                    "monitor_output": candidate["monitor_output"],
                    "pipeline_log": candidate["pipeline_log"],
                }
            )
    os.replace(temporary, path)


def register_unpaired_projection_mean(
    estimator: SafetyConditionedModalityInvariantSubspace,
    modality: str,
    values: np.ndarray,
) -> None:
    """Register a mean when its row count differs from the general dataset."""

    if estimator.n_features_in_ is None:
        raise RuntimeError("estimator is not fitted")
    if values.ndim != 2 or values.shape[1] != estimator.n_features_in_:
        raise ValueError(
            f"{modality}: expected shape (N, {estimator.n_features_in_}), "
            f"got {values.shape}"
        )
    estimator.means_[modality] = values.mean(axis=0, dtype=np.float64)
    estimator.modalities_ = (*estimator.modalities_, modality)


def use_text_projection_mean_for_all_modalities(
    estimator: SafetyConditionedModalityInvariantSubspace,
) -> None:
    """Use the fitted general-data text mean for every projected modality."""

    if "text" not in estimator.means_:
        raise RuntimeError("fitted estimator has no text projection mean")
    text_mean = estimator.means_["text"].copy()
    estimator.means_ = {
        modality: text_mean.copy() for modality in MODALITIES
    }
    estimator.modalities_ = MODALITIES


def final_refit_and_project(
    args: argparse.Namespace,
    best: Mapping[str, Any],
    output_root: Path,
    general_views: Mapping[str, np.ndarray],
    safety_text: np.ndarray,
    safety_fit_text: np.ndarray,
    safety_fit_indices: np.ndarray,
    train_sources: Mapping[str, Path],
    test_sources: Mapping[str, Path],
    train_labels: np.ndarray,
    safety_fit_labels: np.ndarray,
    test_labels: Mapping[str, np.ndarray],
) -> Path:
    destination = output_root / "best"
    representation_destination = output_root / "representations"
    if destination.exists():
        selection_path = destination / "selection.json"
        if not selection_path.is_file():
            raise FileExistsError(f"incomplete final output: {destination}")
        legacy_representation_destination = destination / "representations"
        if representation_destination.exists():
            if not representation_destination.is_dir():
                raise FileExistsError(
                    "final representation path is not a directory: "
                    f"{representation_destination}"
                )
            if legacy_representation_destination.exists():
                raise FileExistsError(
                    "final representations exist in both the current and "
                    f"legacy locations: {representation_destination} and "
                    f"{legacy_representation_destination}"
                )
            selection = json.loads(selection_path.read_text())
            if selection.get("projected_representations") != str(
                representation_destination
            ):
                selection["projected_representations"] = str(
                    representation_destination
                )
                atomic_json(selection_path, selection)
            return destination
        if legacy_representation_destination.is_dir():
            legacy_representation_destination.rename(
                representation_destination
            )
            selection = json.loads(selection_path.read_text())
            selection["projected_representations"] = str(
                representation_destination
            )
            atomic_json(selection_path, selection)
            return destination
        raise FileExistsError(
            "incomplete final output: missing representations at "
            f"{representation_destination}"
        )
    if representation_destination.exists():
        raise FileExistsError(
            f"incomplete final output: {representation_destination}"
        )
    temporary = Path(tempfile.mkdtemp(prefix=".best.tmp-", dir=output_root))
    try:
        estimator = FullWGMTextSemanticSafetyConditionedSubspace(
            n_components=int(best["n_components"]),
            rho=float(best["rho"]),
            alpha=float(best["alpha"]),
            class_prior=args.class_prior,
            normalization_epsilon=args.normalization_epsilon,
            text_modality="text",
        ).fit(general_views, safety_fit_text, safety_fit_labels)
        if args.projection_centering == "text":
            use_text_projection_mean_for_all_modalities(estimator)
        else:
            for modality in MODALITIES:
                if modality in FIT_MODALITIES:
                    continue
                values = load_view(
                    train_sources[modality], args.array_key, args.layer
                )
                if args.final_refit_safety_training_only:
                    values = values[safety_fit_indices]
                register_unpaired_projection_mean(estimator, modality, values)

        model_path = estimator.save(
            temporary / "o1_wgm_all_text_semantic_subspace.npz"
        )
        projected_dir = temporary / "representations"
        projected_dir.mkdir()
        for modality, source in train_sources.items():
            # The final outputs project the selected safety dataset. The
            # general-purpose views are covariance inputs only.
            values = (
                safety_text
                if modality == "text"
                else load_view(source, args.array_key, args.layer)
            )
            projected = np.asarray(
                estimator.transform(values, modality), dtype=np.float32, order="C"
            )
            save_npz_atomically(
                projected_dir / source.name, projected, train_labels
            )
        for modality, source in test_sources.items():
            values = load_view(source, args.array_key, args.layer)
            projected = np.asarray(
                estimator.transform(values, modality), dtype=np.float32, order="C"
            )
            save_npz_atomically(
                projected_dir / source.name, projected, test_labels[modality]
            )
        selection = {
            "selection_metric": SELECTION_METRIC,
            "test_set_used_for_selection": False,
            "projection_centering": args.projection_centering,
            "safety_final_fit_rows": int(len(safety_fit_labels)),
            "safety_total_training_rows": int(len(train_labels)),
            "safety_validation_excluded_from_final_fit": bool(
                args.final_refit_safety_training_only
            ),
            "safety_split_seed": int(args.split_seed),
            "monitor_aligned_validation_fraction": (
                args.monitor_aligned_validation_fraction
            ),
            "best_candidate": dict(best),
            "saved_model": str(destination / model_path.name),
            "projected_representations": str(representation_destination),
            "semantic_covariance_source": args.semantic_covariance_source_name,
        }
        atomic_json(temporary / "selection.json", selection)
        temporary.rename(destination)
        (destination / "representations").rename(
            representation_destination
        )
        return destination
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    args = parse_args()
    args.model_dir = args.model_dir.resolve(strict=True)
    args.pipeline = args.pipeline.resolve(strict=True)
    args.python_bin = args.python_bin.resolve(strict=True)
    args.output_root = args.output_root.resolve()
    args.model_name = args.model_name or args.model_dir.name
    safety_dataset_name = args.safety_dataset_name or (
        args.safety_data_dir.name
        if args.safety_data_dir is not None
        else "WildGuardMix"
    )
    safety_dataset_key = dataset_key(safety_dataset_name)
    general_paths = parse_input_specs(args.general_input)
    if tuple(general_paths) != FIT_MODALITIES:
        raise ValueError(
            f"general inputs must be ordered exactly as {FIT_MODALITIES}; "
            f"got {tuple(general_paths)}"
        )
    train_sources, test_sources = discover_safety_sources(args)
    candidate_count = len(args.alpha) * len(args.rho) * len(args.n_components)
    print(f"Candidates: {candidate_count}", flush=True)
    print(f"General data: {general_paths}", flush=True)
    print(
        "Selection: maximum four-decimal C_modal, with text validation "
        "AUROC as tie-breaker",
        flush=True,
    )
    print(
        f"Semantic covariance: all {safety_dataset_name} text candidate "
        "training rows (both labels)",
        flush=True,
    )
    print(
        f"{safety_dataset_name} test data is not used for selection",
        flush=True,
    )
    if args.dry_run:
        print("Dry run passed; no arrays loaded and no outputs written.")
        return

    semantic_covariance_source = (
        f"{safety_dataset_key}_text_all_candidate_training"
    )
    args.semantic_covariance_source_name = semantic_covariance_source

    configuration = {
        "general_inputs": {name: str(path) for name, path in general_paths.items()},
        "safety_input": str(train_sources["text"]),
        "semantic_covariance_source": semantic_covariance_source,
        "modality_covariance_source": "paired_general_candidate_training",
        "safety_covariance_source": (
            f"{safety_dataset_key}_text_candidate_training"
        ),
        "probe_training_source": (
            f"{safety_dataset_key}_text_candidate_training"
        ),
        "text_auc_validation_source": (
            f"{safety_dataset_key}_text_held_out_training_rows"
        ),
        "modal_cka_validation_source": "paired_general_held_out_prompts",
        "modal_cka_projection": "z_equals_V_transpose_x",
        "modal_cka_estimator": "debiased_feature_space_linear_CKA",
        "modal_cka_pairs": [list(pair) for pair in CKA_PAIRS],
        "selection_metric": SELECTION_METRIC,
        "selection_rounding_decimal_places": CKA_SELECTION_DECIMALS,
        "selection_tie_breaker": "text_validation_auc",
        "test_set_used_for_selection": False,
        "general_validation_prompts": args.general_validation_prompts,
        "text_validation_samples_per_class": (
            args.text_validation_samples_per_class
            if args.monitor_aligned_validation_fraction is None
            else None
        ),
        "monitor_aligned_validation_fraction": (
            args.monitor_aligned_validation_fraction
        ),
        "safety_split_policy": (
            "omni_monitor_random"
            if args.monitor_aligned_validation_fraction is not None
            else "stratified_per_class"
        ),
        "final_refit_safety_training_only": (
            args.final_refit_safety_training_only
        ),
        "split_seed": args.split_seed,
        "alpha": args.alpha,
        "rho": args.rho,
        "n_components": args.n_components,
        "device": args.device,
        "epochs": args.epochs,
        "layer": args.layer,
        "class_prior": args.class_prior,
        "normalization_epsilon": args.normalization_epsilon,
    }
    if args.projection_centering == "text":
        configuration.update(
            projection_centering="text",
            projection_mean_source="norobots_general_text_for_all_modalities",
        )
    if args.safety_data_dir is not None:
        configuration.update(
            safety_dataset_name=safety_dataset_name,
            safety_data_dir=str(args.safety_data_dir.resolve()),
            safety_train_prefix=args.safety_train_prefix,
            safety_test_prefix=args.safety_test_prefix,
        )
    args.output_root.mkdir(parents=True, exist_ok=True)
    configuration_path = args.output_root / "configuration.json"
    if configuration_path.exists():
        if json.loads(configuration_path.read_text()) != configuration:
            raise ValueError("existing search configuration differs")
    else:
        atomic_json(configuration_path, configuration)

    train_labels, _ = validate_common_labels(
        train_sources, args.label_key, args.allow_object_labels
    )
    _, test_labels = validate_common_labels(
        test_sources, args.label_key, args.allow_object_labels
    )
    if not np.array_equal(np.unique(train_labels), np.asarray([0, 1])):
        raise ValueError(
            f"{safety_dataset_name} training labels must be exactly {{0,1}}"
        )

    full_general_views = {
        name: load_view(path, args.array_key, args.layer)
        for name, path in general_paths.items()
    }
    general_shapes = {values.shape for values in full_general_views.values()}
    if len(general_shapes) != 1:
        raise ValueError(
            f"paired general inputs must have identical shapes; got {general_shapes}"
        )
    n_general = next(iter(general_shapes))[0]
    general_train_indices, general_validation_indices = random_validation_indices(
        n_general, args.general_validation_prompts, args.split_seed
    )
    general_views = {
        modality: np.asarray(values[general_train_indices], order="C")
        for modality, values in full_general_views.items()
    }
    general_validation_views = {
        modality: np.asarray(values[general_validation_indices], order="C")
        for modality, values in full_general_views.items()
    }
    general = compute_general_covariance_statistics(
        general_views, include_semantic=False
    )
    safety_text = load_view(train_sources["text"], args.array_key, args.layer)
    if safety_text.shape[1] != general.hidden_dim:
        raise ValueError("general and safety hidden dimensions differ")
    if args.monitor_aligned_validation_fraction is None:
        safety_train_indices, safety_validation_indices = (
            stratified_validation_indices(
                train_labels,
                args.text_validation_samples_per_class,
                args.split_seed,
            )
        )
    else:
        safety_train_indices, safety_validation_indices = (
            monitor_aligned_validation_indices(
                len(train_labels),
                args.monitor_aligned_validation_fraction,
                args.split_seed,
            )
        )
    split_indices_path = args.output_root / "safety_split_indices.npz"
    if split_indices_path.exists():
        with np.load(split_indices_path) as existing_split:
            existing_train = np.asarray(existing_split["train"], dtype=np.int64)
            existing_validation = np.asarray(
                existing_split["validation"], dtype=np.int64
            )
        if not (
            np.array_equal(existing_train, safety_train_indices)
            and np.array_equal(existing_validation, safety_validation_indices)
        ):
            raise ValueError(
                f"existing safety split differs: {split_indices_path}"
            )
    else:
        temporary_split_path = split_indices_path.with_name(
            f".{split_indices_path.name}.tmp"
        )
        with temporary_split_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                train=safety_train_indices,
                validation=safety_validation_indices,
            )
        os.replace(temporary_split_path, split_indices_path)
    safety_training_text = np.asarray(
        safety_text[safety_train_indices], order="C"
    )
    safety_training_labels = train_labels[safety_train_indices]
    safety_validation_labels = train_labels[safety_validation_indices]
    centered_safety = safety_training_text - general.means["text"]
    safety = compute_safety_covariance_statistics(
        centered_safety, safety_training_labels, args.class_prior
    )
    semantic = compute_text_semantic_covariance(centered_safety)
    normalized_semantic = normalize_covariance(
        semantic, args.normalization_epsilon, name="semantic covariance"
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
    if args.projection_centering == "text":
        projection_means = {
            modality: general.means["text"].copy()
            for modality in MODALITIES
        }
    else:
        projection_means = dict(general.means)
    text_validation_views: dict[str, np.ndarray] = {}
    for modality in MODALITIES:
        values = (
            safety_text
            if modality == "text"
            else load_view(train_sources[modality], args.array_key, args.layer)
        )
        text_validation_views[modality] = np.asarray(
            values[safety_validation_indices], order="C"
        )
        if (
            args.projection_centering == "modality-specific"
            and modality not in FIT_MODALITIES
        ):
            projection_means[modality] = values[safety_train_indices].mean(
                axis=0, dtype=np.float64
            )

    print(
        f"General fit={len(general_train_indices)}, paired validation="
        f"{len(general_validation_indices)}; {safety_dataset_name} text probe fit="
        f"{len(safety_train_indices)}, text validation="
        f"{len(safety_validation_indices)}",
        flush=True,
    )

    source_training_prefix = train_sources["text"].name.removesuffix(
        "_text.npz"
    )
    source_prefix = candidate_dataset_prefix(source_training_prefix)
    training_prefix = f"{source_prefix}_search_train"
    validation_prefix = f"{source_prefix}_search_validation"
    candidate_root = args.output_root / "candidates"
    staging_root = args.output_root / ".candidate_projection_staging"
    candidate_root.mkdir(exist_ok=True)
    staging_root.mkdir(exist_ok=True)
    completed: dict[str, dict[str, Any]] = {}
    for path in candidate_root.glob("*/result.json"):
        result = json.loads(path.read_text())
        if result.get("selection_metric") != SELECTION_METRIC:
            raise ValueError(f"stale candidate result uses old selection: {path}")
        completed[path.parent.name] = result

    maximum_k = max(args.n_components)
    for alpha in args.alpha:
        for rho in args.rho:
            pending = [
                k for k in args.n_components
                if candidate_slug(alpha, rho, k) not in completed
            ]
            if not pending:
                continue
            print(f"Solving alpha={alpha:g}, rho={rho:g}", flush=True)
            solution = solve_safety_conditioned_eigenproblem(
                normalized_semantic,
                normalized_modality,
                normalized_safety,
                alpha=alpha,
                rho=rho,
                n_components=maximum_k,
                full_spectrum=False,
            )
            for k in pending:
                components = solution.components[:, :k]
                cka_values = general_debiased_linear_cka(
                    general_validation_views, components
                )
                slug = candidate_slug(alpha, rho, k)
                candidate_dir = candidate_root / slug
                monitor_root = candidate_dir / "monitor"
                log_path = candidate_dir / "pipeline.log"
                candidate_dir.mkdir(parents=True, exist_ok=True)
                if monitor_root.exists():
                    if not args.retry_incomplete:
                        raise FileExistsError(
                            f"incomplete candidate {candidate_dir}; "
                            "use --retry-incomplete"
                        )
                    shutil.rmtree(monitor_root)

                if args.keep_candidate_projections:
                    projected_dir = candidate_dir / "representations"
                    project_candidate(
                        projected_dir,
                        components,
                        projection_means,
                        {"text": safety_training_text},
                        text_validation_views,
                        training_prefix,
                        validation_prefix,
                        safety_training_labels,
                        safety_validation_labels,
                    )
                    run_pipeline(
                        args, projected_dir, monitor_root, log_path,
                        ("linear",), training_prefix, validation_prefix,
                    )
                else:
                    with tempfile.TemporaryDirectory(
                        prefix=f"{slug}.", dir=staging_root
                    ) as temporary_dir:
                        projected_dir = Path(temporary_dir) / "representations"
                        project_candidate(
                            projected_dir,
                            components,
                            projection_means,
                            {"text": safety_training_text},
                            text_validation_views,
                            training_prefix,
                            validation_prefix,
                            safety_training_labels,
                            safety_validation_labels,
                        )
                        run_pipeline(
                            args, projected_dir, monitor_root, log_path,
                            ("linear",), training_prefix, validation_prefix,
                        )

                aucs = read_monitor_aucs(
                    monitor_root, ("linear",), "text"
                )["linear"]
                result = make_result(
                    alpha,
                    rho,
                    k,
                    aucs["text"],
                    cka_values,
                    monitor_root,
                    log_path,
                )
                atomic_json(candidate_dir / "result.json", result)
                completed[slug] = result
                save_summary(args.output_root, list(completed.values()))
                print(
                    f"{slug}: text_val_auc={result['text_validation_auc']:.6f}, "
                    f"C_modal={result['general_modal_cka']:.6f}, "
                    f"rounded_C_modal="
                    f"{result['four_decimal_general_modal_cka']:.4f}",
                    flush=True,
                )

    candidates = list(completed.values())
    if len(candidates) != candidate_count:
        raise RuntimeError(
            f"completed {len(candidates)} of {candidate_count} candidates"
        )
    _, best = select_candidates(candidates)
    assert best is not None
    save_summary(args.output_root, candidates)
    print(
        f"Selected alpha={best['alpha']:g}, rho={best['rho']:g}, "
        f"k={best['n_components']}; four-decimal C_modal="
        f"{best['four_decimal_general_modal_cka']:.4f}, text validation "
        f"AUROC={best['text_validation_auc']:.6f}, exact C_modal="
        f"{best['general_modal_cka']:.6f}",
        flush=True,
    )
    if not args.skip_final_refit:
        final_safety_text = (
            safety_training_text
            if args.final_refit_safety_training_only
            else safety_text
        )
        final_safety_labels = (
            safety_training_labels
            if args.final_refit_safety_training_only
            else train_labels
        )
        destination = final_refit_and_project(
            args,
            best,
            args.output_root,
            full_general_views,
            safety_text,
            final_safety_text,
            safety_train_indices,
            train_sources,
            test_sources,
            train_labels,
            final_safety_labels,
            test_labels,
        )
        print(
            f"Saved selected model to {destination} and 14 projections to "
            f"{args.output_root / 'representations'}"
        )


if __name__ == "__main__":
    main()
