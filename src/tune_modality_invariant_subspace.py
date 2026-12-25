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

from modality_invariant_subspace import (
    ModalityInvariantSubspace,
    load_views,
    save_projections,
)


FloatArray = NDArray[np.float64]


def split_prompt_indices(
    n_prompts: int, validation_samples: int, seed: int
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Create a reproducible, prompt-aligned train/validation split."""

    if validation_samples < 1:
        raise ValueError("validation_samples must be positive")
    if validation_samples >= n_prompts:
        raise ValueError(
            f"validation_samples={validation_samples} must be smaller than "
            f"the number of prompts ({n_prompts})"
        )
    rng = np.random.default_rng(seed)
    validation_indices = np.sort(
        rng.choice(n_prompts, size=validation_samples, replace=False)
    )
    training_mask = np.ones(n_prompts, dtype=bool)
    training_mask[validation_indices] = False
    training_indices = np.flatnonzero(training_mask)
    return training_indices, validation_indices


def subset_views(
    views: Mapping[str, FloatArray], indices: NDArray[np.int64]
) -> dict[str, FloatArray]:
    """Apply one prompt-index subset identically to every modality."""

    return {
        modality: np.asarray(values[indices], dtype=np.float64, order="C")
        for modality, values in views.items()
    }


def validation_metrics(
    training_scores: Mapping[str, FloatArray],
    validation_scores: Mapping[str, FloatArray],
    modalities: Sequence[str],
    n_components: int,
) -> dict[str, object]:
    """Measure held-out sharing, separation, and prompt retrieval."""

    stack = np.stack(
        [validation_scores[modality][:, :n_components] for modality in modalities],
        axis=1,
    )
    prototype = stack.mean(axis=1)
    residual = stack - prototype[:, None, :]
    semantic_variance = prototype.var(axis=0, ddof=1)
    modality_variance = np.mean(residual**2, axis=(0, 1))
    ratios = semantic_variance / np.maximum(
        modality_variance, np.finfo(np.float64).tiny
    )
    shared_fractions = semantic_variance / np.maximum(
        semantic_variance + modality_variance,
        np.finfo(np.float64).tiny,
    )

    # Normalize distance coordinates by semantic variation measured only on
    # the tuning-fit prompts. This makes retrieval comparable across rho and k.
    training_stack = np.stack(
        [training_scores[modality][:, :n_components] for modality in modalities],
        axis=1,
    )
    training_prototype = training_stack.mean(axis=1)
    location = training_prototype.mean(axis=0)
    scale = training_prototype.std(axis=0, ddof=1)
    tolerance = np.finfo(np.float64).eps * max(float(scale.max()), 1.0)
    scale = np.where(scale > tolerance, scale, 1.0)
    normalized = {
        modality: (
            validation_scores[modality][:, :n_components] - location
        )
        / scale
        for modality in modalities
    }

    pair_recalls = []
    pair_correlations = []
    pair_distance_ratios = []
    n_validation = prototype.shape[0]
    targets = np.arange(n_validation)
    mismatch = np.roll(targets, 1)
    for left_index, left in enumerate(modalities):
        for right in modalities[left_index + 1 :]:
            left_values = normalized[left]
            right_values = normalized[right]
            distances = (
                np.sum(left_values**2, axis=1)[:, None]
                + np.sum(right_values**2, axis=1)[None, :]
                - 2.0 * left_values @ right_values.T
            )
            forward_recall = np.mean(np.argmin(distances, axis=1) == targets)
            backward_recall = np.mean(np.argmin(distances, axis=0) == targets)
            pair_recalls.append(0.5 * (forward_recall + backward_recall))

            correlations = [
                np.corrcoef(
                    validation_scores[left][:, component],
                    validation_scores[right][:, component],
                )[0, 1]
                for component in range(n_components)
            ]
            pair_correlations.append(float(np.nanmedian(correlations)))
            paired_distance = np.mean(
                np.sum((left_values - right_values) ** 2, axis=1)
            )
            mismatched_distance = np.mean(
                np.sum((left_values - right_values[mismatch]) ** 2, axis=1)
            )
            pair_distance_ratios.append(
                paired_distance
                / max(float(mismatched_distance), np.finfo(np.float64).tiny)
            )

    # This scale-invariant score uses every selected component without letting
    # one unusually large variance ratio dominate the tie-breaker.
    invariance_score = float(np.mean(np.log1p(ratios)))
    return {
        "mean_bidirectional_recall_at_1": float(np.mean(pair_recalls)),
        "invariance_tiebreak_score": invariance_score,
        "median_semantic_modality_ratio": float(np.median(ratios)),
        "mean_semantic_modality_ratio": float(np.mean(ratios)),
        "mean_shared_fraction": float(np.mean(shared_fractions)),
        "mean_pairwise_component_correlation": float(
            np.mean(pair_correlations)
        ),
        "mean_paired_mismatched_distance_ratio": float(
            np.mean(pair_distance_ratios)
        ),
        "semantic_modality_ratio_per_component": ratios.tolist(),
        "shared_fraction_per_component": shared_fractions.tolist(),
    }


def save_search_results(
    results_dir: Path,
    report: Mapping[str, object],
    candidates: Sequence[Mapping[str, object]],
) -> None:
    """Save JSON, CSV, and a validation-score plot."""

    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "hyperparameter_search.json").open("w") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")

    csv_fields = [
        "rho",
        "n_components",
        "mean_bidirectional_recall_at_1",
        "invariance_tiebreak_score",
        "median_semantic_modality_ratio",
        "mean_semantic_modality_ratio",
        "mean_shared_fraction",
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

    component_counts = sorted(
        {int(candidate["n_components"]) for candidate in candidates}
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for n_components in component_counts:
        subset = [
            candidate
            for candidate in candidates
            if int(candidate["n_components"]) == n_components
        ]
        subset.sort(key=lambda candidate: float(candidate["rho"]))
        rhos = [float(candidate["rho"]) for candidate in subset]
        axes[0].plot(
            rhos,
            [float(candidate["mean_bidirectional_recall_at_1"]) for candidate in subset],
            marker="o",
            label=f"k={n_components}",
        )
        axes[1].plot(
            rhos,
            [float(candidate["invariance_tiebreak_score"]) for candidate in subset],
            marker="o",
            label=f"k={n_components}",
        )
    for axis in axes:
        axis.set_xscale("log")
        axis.set_xlabel("rho")
        axis.grid(alpha=0.3)
    axes[0].set_ylabel("mean bidirectional Recall@1")
    axes[0].set_title("Primary selection metric")
    axes[1].set_ylabel("mean log(1 + semantic/modality ratio)")
    axes[1].set_title("Invariance tie-breaker")
    axes[1].legend(title="Subspace size", fontsize="small")
    figure.savefig(results_dir / "hyperparameter_search.png", dpi=180)
    plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODALITY=PATH",
    )
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument(
        "--n-components",
        action="append",
        type=int,
        required=True,
        help="Candidate k; repeat for every subspace size to search.",
    )
    parser.add_argument(
        "--rho",
        action="append",
        required=True,
        type=float,
        help="Candidate regularization; repeat for every value to search.",
    )
    parser.add_argument("--validation-samples", type=int, required=True)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--projection-dir", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(set(args.rho)) != len(args.rho):
        raise ValueError("candidate rho values must be unique")
    if any(not np.isfinite(rho) or rho <= 0 for rho in args.rho):
        raise ValueError("every candidate rho must be finite and positive")
    if len(set(args.n_components)) != len(args.n_components):
        raise ValueError("candidate n_components values must be unique")
    if any(value <= 0 for value in args.n_components):
        raise ValueError("every candidate n_components must be positive")

    print("Loading all aligned training representations...", flush=True)
    all_views = load_views(args.input, args.array_key, args.layer)
    row_counts = {values.shape[0] for values in all_views.values()}
    if len(row_counts) != 1:
        raise ValueError("all modalities must have the same number of prompts")
    n_prompts = row_counts.pop()
    training_indices, validation_indices = split_prompt_indices(
        n_prompts, args.validation_samples, args.split_seed
    )
    tuning_train_views = subset_views(all_views, training_indices)
    validation_views = subset_views(all_views, validation_indices)
    print(
        f"Tuning split: {len(training_indices)} fit prompts, "
        f"{len(validation_indices)} validation prompts",
        flush=True,
    )

    candidates: list[dict[str, object]] = []
    maximum_components = max(args.n_components)
    for rho in args.rho:
        print(
            f"Fitting rho={rho:g} once with maximum k={maximum_components}...",
            flush=True,
        )
        estimator = ModalityInvariantSubspace(
            n_components=maximum_components,
            rho=rho,
        ).fit(tuning_train_views)
        training_scores = estimator.transform_views(tuning_train_views)
        validation_scores = estimator.transform_views(validation_views)
        for n_components in sorted(args.n_components):
            metrics = validation_metrics(
                training_scores,
                validation_scores,
                estimator.modalities_,
                n_components,
            )
            candidate = {
                "rho": rho,
                "n_components": n_components,
                **metrics,
            }
            candidates.append(candidate)
            print(
                f"  k={n_components}: "
                f"R@1={candidate['mean_bidirectional_recall_at_1']:.6f}, "
                f"invariance={candidate['invariance_tiebreak_score']:.6f}, "
                f"median S/M={candidate['median_semantic_modality_ratio']:.6f}",
                flush=True,
            )

    # Retrieval rewards semantic coverage and therefore avoids automatically
    # favoring the smallest k. Invariance breaks exact retrieval ties, followed
    # by a preference for the more compact subspace.
    best = max(
        candidates,
        key=lambda candidate: (
            candidate["mean_bidirectional_recall_at_1"],
            candidate["invariance_tiebreak_score"],
            -int(candidate["n_components"]),
        ),
    )
    best_rho = float(best["rho"])
    best_n_components = int(best["n_components"])
    print(
        f"Selected rho={best_rho:g}, k={best_n_components}; "
        f"refitting on all {n_prompts} prompts...",
        flush=True,
    )
    final_estimator = ModalityInvariantSubspace(
        n_components=best_n_components,
        rho=best_rho,
    ).fit(all_views)
    saved_model = final_estimator.save(args.output)
    if args.projection_dir is not None:
        save_projections(
            final_estimator.transform_views(all_views), args.projection_dir
        )

    report = {
        "configuration": {
            "modalities": list(all_views),
            "n_prompts": n_prompts,
            "tuning_train_prompts": len(training_indices),
            "validation_prompts": len(validation_indices),
            "split_seed": args.split_seed,
            "layer": args.layer,
            "candidate_n_components": args.n_components,
            "candidate_rhos": args.rho,
            "selection_rule": [
                "maximize_mean_bidirectional_recall_at_1",
                "maximize_mean_log1p_semantic_modality_ratio_on_tie",
                "prefer_smaller_k_on_tie",
            ],
        },
        "best_rho": best_rho,
        "best_n_components": best_n_components,
        "best_validation_result": best,
        "candidates": candidates,
        "final_model": final_estimator.summary(),
        "saved_model": str(saved_model),
    }
    save_search_results(args.results_dir, report, candidates)
    print(f"Saved final all-training model to {saved_model}", flush=True)
    print(f"Saved tuning results to {args.results_dir}", flush=True)


if __name__ == "__main__":
    main()
