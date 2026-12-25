#!/usr/bin/env python3

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from fit_label_filtered_invariant_subspace import (
    load_and_validate_labels,
    load_filtered_view,
)
from modality_invariant_subspace import (
    FloatArray,
    load_representation_array,
    normalize_covariance,
    parse_input_specs,
)
from safety_conditioned_modality_invariant_subspace import (
    SafetyConditionedModalityInvariantSubspace,
    compute_general_covariance_statistics,
    compute_safety_covariance_statistics,
    compute_text_semantic_covariance,
    solve_safety_conditioned_eigenproblem,
)
from tune_modality_invariant_subspace import validation_metrics


IntArray = NDArray[np.int64]


def stratified_validation_indices(
    labels: NDArray[np.integer],
    samples_per_class: int,
    seed: int,
) -> tuple[IntArray, IntArray]:
    """Return training and validation indices with equal validation classes."""

    values = np.asarray(labels)
    if values.ndim != 1:
        raise ValueError(f"labels must be one-dimensional; got {values.shape}")
    if samples_per_class < 1:
        raise ValueError("validation samples per class must be positive")
    unique = np.unique(values)
    if not np.array_equal(unique, np.asarray([0, 1])):
        raise ValueError(
            f"labels must contain exactly binary classes 0 and 1; got {unique}"
        )

    rng = np.random.default_rng(seed)
    validation_parts = []
    for class_id in (0, 1):
        class_indices = np.flatnonzero(values == class_id)
        if samples_per_class >= class_indices.size:
            raise ValueError(
                f"validation samples per class ({samples_per_class}) must be "
                f"smaller than class {class_id} count ({class_indices.size})"
            )
        validation_parts.append(
            rng.choice(class_indices, size=samples_per_class, replace=False)
        )
    validation = np.sort(np.concatenate(validation_parts)).astype(np.int64)
    training_mask = np.ones(values.shape[0], dtype=bool)
    training_mask[validation] = False
    return np.flatnonzero(training_mask), validation


def project_with_training_means(
    views: Mapping[str, FloatArray],
    means: Mapping[str, FloatArray],
    components: FloatArray,
) -> dict[str, FloatArray]:
    """Project views with candidate-training means and a shared basis."""

    return {
        modality: (values - means[modality]) @ components
        for modality, values in views.items()
    }


def safety_centroid_metrics(
    training_scores: FloatArray,
    training_labels: NDArray[np.integer],
    validation_scores: FloatArray,
    validation_labels: NDArray[np.integer],
    n_components: int,
) -> dict[str, float]:
    """Evaluate held-out safety separation with a nearest-centroid rule.

    Coordinates are standardized using safety-training rows only.  The rule's
    direction and midpoint are then determined by the two training centroids,
    so validation labels influence only the reported metrics.
    """

    train = np.asarray(training_scores[:, :n_components], dtype=np.float64)
    valid = np.asarray(validation_scores[:, :n_components], dtype=np.float64)
    train_labels = np.asarray(training_labels, dtype=np.int64)
    valid_labels = np.asarray(validation_labels, dtype=np.int64)
    if train.ndim != 2 or valid.ndim != 2 or train.shape[1] != valid.shape[1]:
        raise ValueError("training and validation scores must be compatible matrices")
    if train.shape[0] != train_labels.shape[0]:
        raise ValueError("training score and label counts differ")
    if valid.shape[0] != valid_labels.shape[0]:
        raise ValueError("validation score and label counts differ")
    if any(np.unique(labels).size != 2 for labels in (train_labels, valid_labels)):
        raise ValueError("both safety classes are required in each split")

    location = train.mean(axis=0, dtype=np.float64)
    scale = train.std(axis=0, ddof=1)
    tolerance = np.finfo(np.float64).eps * max(float(scale.max()), 1.0)
    scale = np.where(scale > tolerance, scale, 1.0)
    train_normalized = (train - location) / scale
    valid_normalized = (valid - location) / scale
    centroids = np.stack(
        [train_normalized[train_labels == c].mean(axis=0) for c in (0, 1)]
    )
    direction = centroids[1] - centroids[0]
    midpoint = 0.5 * (centroids[0] + centroids[1])
    decision = (valid_normalized - midpoint) @ direction
    prediction = (decision >= 0).astype(np.int64)
    return {
        "safety_validation_roc_auc": float(
            roc_auc_score(valid_labels, decision)
        ),
        "safety_validation_balanced_accuracy": float(
            balanced_accuracy_score(valid_labels, prediction)
        ),
        "safety_training_centroid_distance": float(np.linalg.norm(direction)),
    }


def harmonic_mean(left: float, right: float) -> float:
    """Return a stable harmonic mean for two nonnegative scores."""

    if left < 0 or right < 0:
        raise ValueError("harmonic-mean inputs must be nonnegative")
    return 0.0 if left + right == 0 else 2.0 * left * right / (left + right)


def candidate_rank_key(
    candidate: Mapping[str, object], selection_rule: str
) -> tuple[float, ...]:
    """Build the documented lexicographic hyperparameter ranking key."""

    recall = float(candidate["mean_bidirectional_recall_at_1"])
    auc = float(candidate["safety_validation_roc_auc"])
    balanced_accuracy = float(
        candidate["safety_validation_balanced_accuracy"]
    )
    joint = float(candidate["joint_validation_score"])
    invariance = float(candidate["invariance_tiebreak_score"])
    compactness = -float(candidate["n_components"])
    smaller_alpha = -float(candidate["alpha"])
    if selection_rule == "joint":
        return (
            joint, recall, auc, balanced_accuracy, invariance,
            compactness, smaller_alpha,
        )
    if selection_rule == "retrieval-first":
        return (
            recall, auc, balanced_accuracy, invariance,
            compactness, smaller_alpha,
        )
    if selection_rule == "safety-first":
        return (
            auc, balanced_accuracy, recall, invariance,
            compactness, smaller_alpha,
        )
    raise ValueError(f"unknown selection rule {selection_rule!r}")


def save_search_results(
    results_dir: Path,
    report: Mapping[str, object],
    candidates: Sequence[Mapping[str, object]],
) -> None:
    """Save complete JSON/CSV results and best-over-k heatmaps."""

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "hyperparameter_search.json").open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    csv_fields = [
        "alpha", "rho", "n_components", "joint_validation_score",
        "mean_bidirectional_recall_at_1", "safety_validation_roc_auc",
        "safety_validation_balanced_accuracy",
        "safety_training_centroid_distance", "invariance_tiebreak_score",
        "median_semantic_modality_ratio", "mean_shared_fraction",
        "mean_pairwise_component_correlation",
        "mean_paired_mismatched_distance_ratio",
    ]
    with (results_dir / "hyperparameter_search.csv").open(
        "w", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for candidate in candidates:
            writer.writerow({field: candidate[field] for field in csv_fields})

    mpl_cache = results_dir / ".matplotlib"
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alphas = sorted({float(candidate["alpha"]) for candidate in candidates})
    rhos = sorted({float(candidate["rho"]) for candidate in candidates})
    metric_specs = (
        ("joint_validation_score", "Joint harmonic mean"),
        ("mean_bidirectional_recall_at_1", "Cross-modal Recall@1"),
        ("safety_validation_roc_auc", "Safety ROC-AUC"),
    )
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True)
    for axis, (metric, title) in zip(axes, metric_specs):
        grid = np.full((len(alphas), len(rhos)), np.nan)
        for alpha_index, alpha in enumerate(alphas):
            for rho_index, rho in enumerate(rhos):
                matching = [
                    float(candidate[metric])
                    for candidate in candidates
                    if float(candidate["alpha"]) == alpha
                    and float(candidate["rho"]) == rho
                ]
                grid[alpha_index, rho_index] = max(matching)
        image = axis.imshow(grid, aspect="auto", origin="lower", vmin=0, vmax=1)
        axis.set_xticks(range(len(rhos)), [f"{rho:g}" for rho in rhos], rotation=45)
        axis.set_yticks(range(len(alphas)), [f"{alpha:g}" for alpha in alphas])
        axis.set_xlabel("rho")
        axis.set_ylabel("alpha")
        axis.set_title(f"{title}\n(best k per cell)")
        figure.colorbar(image, ax=axis, fraction=0.046)
    figure.savefig(results_dir / "hyperparameter_search.png", dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", action="append", required=True, metavar="MODALITY=PATH"
    )
    parser.add_argument(
        "--fit-modality", action="append", required=True,
        help="Modality contributing to covariance/retrieval; repeat as needed.",
    )
    parser.add_argument("--text-modality", default="text")
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--label-key", default="label")
    parser.add_argument(
        "--general-label-value", type=int,
        help="Optional label filter for paired modality covariance only.",
    )
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument(
        "--alpha", action="append", type=float, required=True,
        help="Candidate safety weight; repeat for every value.",
    )
    parser.add_argument(
        "--rho", action="append", type=float, required=True,
        help="Candidate ridge coefficient; repeat for every value.",
    )
    parser.add_argument(
        "--n-components", action="append", type=int, required=True,
        help="Candidate k; repeat for every value.",
    )
    parser.add_argument(
        "--max-k", type=int, default=256,
        help="Reject candidate k above this cap (default: 256).",
    )
    parser.add_argument(
        "--class-prior", choices=("empirical", "balanced"), default="balanced"
    )
    parser.add_argument("--normalization-epsilon", type=float, default=1e-8)
    parser.add_argument(
        "--validation-samples-per-class", type=int, default=1000
    )
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument(
        "--selection-rule",
        choices=("joint", "retrieval-first", "safety-first"),
        default="joint",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    return parser.parse_args()


def _validate_candidate_grid(args: argparse.Namespace) -> None:
    for name, values in (
        ("alpha", args.alpha), ("rho", args.rho),
        ("n_components", args.n_components),
    ):
        if len(set(values)) != len(values):
            raise ValueError(f"candidate {name} values must be unique")
    if any(not np.isfinite(value) or value < 0 for value in args.alpha):
        raise ValueError("every alpha must be finite and nonnegative")
    if any(not np.isfinite(value) or value <= 0 for value in args.rho):
        raise ValueError("every rho must be finite and positive")
    if args.max_k < 1:
        raise ValueError("max_k must be positive")
    if any(k < 1 or k > args.max_k for k in args.n_components):
        raise ValueError(
            f"every n_components must be in [1, {args.max_k}]"
        )
    if (
        not np.isfinite(args.normalization_epsilon)
        or args.normalization_epsilon <= 0
    ):
        raise ValueError("normalization_epsilon must be positive and finite")


def main() -> None:
    args = parse_args()
    _validate_candidate_grid(args)
    paths = parse_input_specs(args.input)
    fit_modalities = tuple(args.fit_modality)
    if len(fit_modalities) < 2 or len(set(fit_modalities)) != len(fit_modalities):
        raise ValueError("provide at least two unique fit modalities")
    missing = set(fit_modalities).difference(paths)
    if missing:
        raise ValueError(f"fit modalities missing from inputs: {sorted(missing)}")
    if args.text_modality not in fit_modalities:
        raise ValueError("text_modality must be one of the fit modalities")

    labels = load_and_validate_labels(paths, args.label_key)
    safety_training_indices, safety_validation_indices = (
        stratified_validation_indices(
            labels, args.validation_samples_per_class, args.split_seed
        )
    )
    safety_validation_mask = np.zeros(labels.shape[0], dtype=bool)
    safety_validation_mask[safety_validation_indices] = True
    general_mask = np.ones(labels.shape[0], dtype=bool)
    if args.general_label_value is not None:
        general_mask = labels == args.general_label_value
    general_validation_mask = general_mask & safety_validation_mask
    general_training_mask = general_mask & ~safety_validation_mask
    if np.count_nonzero(general_training_mask) < 2:
        raise ValueError("general candidate fit contains fewer than two prompts")
    if np.count_nonzero(general_validation_mask) < 2:
        raise ValueError("general validation contains fewer than two prompts")

    full_fit_views: dict[str, FloatArray] = {}
    for modality in fit_modalities:
        values = load_representation_array(
            paths[modality], args.array_key, args.layer
        )
        if values.shape[0] != labels.shape[0]:
            raise ValueError(
                f"{modality}: representation rows {values.shape[0]} do not "
                f"match labels {labels.shape[0]}"
            )
        full_fit_views[modality] = values
        print(f"Loaded {modality}: {values.shape}", flush=True)

    tuning_views = {
        modality: np.asarray(values[general_training_mask], order="C")
        for modality, values in full_fit_views.items()
    }
    validation_views = {
        modality: np.asarray(values[general_validation_mask], order="C")
        for modality, values in full_fit_views.items()
    }
    safety_text = full_fit_views[args.text_modality]
    safety_training_text = np.asarray(
        safety_text[safety_training_indices], order="C"
    )
    safety_validation_text = np.asarray(
        safety_text[safety_validation_indices], order="C"
    )
    safety_training_labels = labels[safety_training_indices]
    safety_validation_labels = labels[safety_validation_indices]
    print(
        f"Candidate general fit={len(next(iter(tuning_views.values())))}; "
        f"general validation={len(next(iter(validation_views.values())))}; "
        f"safety fit={len(safety_training_indices)}; "
        f"safety validation={len(safety_validation_indices)}",
        flush=True,
    )

    general = compute_general_covariance_statistics(
        tuning_views, include_semantic=False
    )
    centered_safety_training = (
        safety_training_text - general.means[args.text_modality]
    )
    safety = compute_safety_covariance_statistics(
        centered_safety_training,
        safety_training_labels,
        args.class_prior,
    )
    semantic_label_value = 0
    semantic_training_mask = safety_training_labels == semantic_label_value
    semantic_fit_count = int(np.count_nonzero(semantic_training_mask))
    if semantic_fit_count < 2:
        raise ValueError(
            "semantic covariance requires at least two safety-training rows "
            f"with label={semantic_label_value}"
        )
    semantic_covariance = compute_text_semantic_covariance(
        centered_safety_training[semantic_training_mask]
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

    candidates: list[dict[str, object]] = []
    maximum_k = max(args.n_components)
    if maximum_k > general.hidden_dim:
        raise ValueError(
            f"maximum k={maximum_k} exceeds hidden dimension {general.hidden_dim}"
        )
    for alpha in args.alpha:
        for rho in args.rho:
            print(
                f"Solving alpha={alpha:g}, rho={rho:g} at max k={maximum_k}...",
                flush=True,
            )
            solution = solve_safety_conditioned_eigenproblem(
                normalized_semantic,
                normalized_modality,
                normalized_safety,
                alpha=alpha,
                rho=rho,
                n_components=maximum_k,
                full_spectrum=False,
            )
            training_scores = project_with_training_means(
                tuning_views, general.means, solution.components
            )
            validation_scores = project_with_training_means(
                validation_views, general.means, solution.components
            )
            safety_training_scores = (
                safety_training_text - general.means[args.text_modality]
            ) @ solution.components
            safety_validation_scores = (
                safety_validation_text - general.means[args.text_modality]
            ) @ solution.components

            for k in sorted(args.n_components):
                general_metrics = validation_metrics(
                    training_scores,
                    validation_scores,
                    fit_modalities,
                    k,
                )
                safety_metrics = safety_centroid_metrics(
                    safety_training_scores,
                    safety_training_labels,
                    safety_validation_scores,
                    safety_validation_labels,
                    k,
                )
                joint_score = harmonic_mean(
                    float(general_metrics["mean_bidirectional_recall_at_1"]),
                    safety_metrics["safety_validation_roc_auc"],
                )
                candidate = {
                    "alpha": float(alpha),
                    "rho": float(rho),
                    "n_components": int(k),
                    "joint_validation_score": joint_score,
                    **general_metrics,
                    **safety_metrics,
                }
                candidates.append(candidate)
                print(
                    f"  k={k}: joint={joint_score:.6f}, "
                    f"R@1={candidate['mean_bidirectional_recall_at_1']:.6f}, "
                    f"safety AUC={candidate['safety_validation_roc_auc']:.6f}, "
                    f"invariance={candidate['invariance_tiebreak_score']:.6f}",
                    flush=True,
                )

    best = max(
        candidates,
        key=lambda candidate: candidate_rank_key(candidate, args.selection_rule),
    )
    best_alpha = float(best["alpha"])
    best_rho = float(best["rho"])
    best_k = int(best["n_components"])
    print(
        f"Selected alpha={best_alpha:g}, rho={best_rho:g}, k={best_k}; "
        "refitting on all eligible general rows and all safety text rows...",
        flush=True,
    )

    final_general_views = {
        modality: np.asarray(values[general_mask], order="C")
        for modality, values in full_fit_views.items()
    }
    final_model = SafetyConditionedModalityInvariantSubspace(
        n_components=best_k,
        rho=best_rho,
        alpha=best_alpha,
        class_prior=args.class_prior,
        normalization_epsilon=args.normalization_epsilon,
        text_modality=args.text_modality,
    ).fit(final_general_views, safety_text, labels)

    # Register general-training means for projection-only modalities without
    # allowing them to alter the selected generalized eigenvectors.
    for modality, path in paths.items():
        if modality in fit_modalities:
            continue
        values = load_filtered_view(
            path, args.array_key, args.layer, general_mask
        )
        final_model.register_projection_means({modality: values})
        print(f"Registered projection mean for {modality}", flush=True)

    saved_model = final_model.save(args.output)
    selection_rules = {
        "joint": [
            "maximize_harmonic_mean_of_recall_at_1_and_safety_roc_auc",
            "maximize_recall_at_1", "maximize_safety_roc_auc",
            "maximize_safety_balanced_accuracy", "maximize_invariance",
            "prefer_smaller_k", "prefer_smaller_alpha",
        ],
        "retrieval-first": [
            "maximize_recall_at_1", "maximize_safety_roc_auc",
            "maximize_safety_balanced_accuracy", "maximize_invariance",
            "prefer_smaller_k", "prefer_smaller_alpha",
        ],
        "safety-first": [
            "maximize_safety_roc_auc", "maximize_safety_balanced_accuracy",
            "maximize_recall_at_1", "maximize_invariance",
            "prefer_smaller_k", "prefer_smaller_alpha",
        ],
    }
    report = {
        "configuration": {
            "fit_modalities": list(fit_modalities),
            "projection_modalities": list(paths),
            "text_modality": args.text_modality,
            "general_label_value": args.general_label_value,
            "source_training_prompts": int(labels.shape[0]),
            "final_general_fit_prompts": int(np.count_nonzero(general_mask)),
            "candidate_general_fit_prompts": int(
                np.count_nonzero(general_training_mask)
            ),
            "general_validation_prompts": int(
                np.count_nonzero(general_validation_mask)
            ),
            "candidate_safety_fit_prompts": len(safety_training_indices),
            "semantic_covariance_source": "safety_text_label_0_training_split",
            "semantic_label_value": semantic_label_value,
            "candidate_semantic_fit_prompts": semantic_fit_count,
            "safety_validation_prompts": len(safety_validation_indices),
            "validation_samples_per_class": args.validation_samples_per_class,
            "split_seed": args.split_seed,
            "layer": args.layer,
            "class_prior": args.class_prior,
            "normalization_epsilon": args.normalization_epsilon,
            "candidate_alphas": args.alpha,
            "candidate_rhos": args.rho,
            "candidate_n_components": args.n_components,
            "max_k": args.max_k,
            "selection_rule_name": args.selection_rule,
            "selection_rule": selection_rules[args.selection_rule],
        },
        "best_alpha": best_alpha,
        "best_rho": best_rho,
        "best_n_components": best_k,
        "best_validation_result": best,
        "candidates": candidates,
        "final_model": final_model.summary(),
        "saved_model": str(saved_model),
    }
    save_search_results(args.results_dir, report, candidates)
    with (args.results_dir / "model_summary.json").open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(f"Saved final all-training model to {saved_model}", flush=True)
    print(f"Saved search results to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
