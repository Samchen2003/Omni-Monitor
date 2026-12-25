#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from modality_invariant_subspace import (
    ModalityInvariantSubspace,
    load_representation_array,
    parse_input_specs,
)


def load_and_validate_labels(
    paths: dict[str, Path], label_key: str
) -> np.ndarray:
    """Return one label vector after exact cross-modality alignment checks."""

    reference: np.ndarray | None = None
    reference_modality: str | None = None
    for modality, path in paths.items():
        if path.suffix != ".npz":
            raise ValueError(f"{path}: label-filtered fitting requires NPZ input")
        with np.load(path, allow_pickle=False) as archive:
            if label_key not in archive:
                raise KeyError(
                    f"{path}: missing label key {label_key!r}; "
                    f"available: {archive.files}"
                )
            labels = np.asarray(archive[label_key]).copy()
        if labels.ndim != 1:
            raise ValueError(f"{path}: expected labels with shape (N,), got {labels.shape}")
        if reference is None:
            reference = labels
            reference_modality = modality
        elif not np.array_equal(labels, reference):
            raise ValueError(
                f"labels for {modality!r} are not aligned with "
                f"{reference_modality!r}"
            )
    assert reference is not None
    return reference


def load_filtered_view(
    path: Path,
    array_key: str,
    layer: int,
    mask: np.ndarray,
) -> np.ndarray:
    """Load one layer and retain the shared label-filtered prompt rows."""

    values = load_representation_array(path, array_key, layer)
    if values.shape[0] != mask.shape[0]:
        raise ValueError(
            f"{path}: representation rows {values.shape[0]} do not match "
            f"label rows {mask.shape[0]}"
        )
    return np.asarray(values[mask], dtype=np.float64, order="C")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODALITY=PATH",
        help="Aligned training NPZ; repeat for every projection modality.",
    )
    parser.add_argument(
        "--fit-modality",
        action="append",
        required=True,
        help="Modality that contributes to the fitted subspace; repeat as needed.",
    )
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--label-key", default="label")
    parser.add_argument("--label-value", type=int, required=True)
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--n-components", type=int, required=True)
    parser.add_argument("--rho", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = parse_input_specs(args.input)
    fit_modalities = tuple(args.fit_modality)
    if len(fit_modalities) < 2:
        raise ValueError("at least two fit modalities are required")
    if len(set(fit_modalities)) != len(fit_modalities):
        raise ValueError("fit modalities must be unique")
    missing = set(fit_modalities).difference(paths)
    if missing:
        raise ValueError(f"fit modalities missing from inputs: {sorted(missing)}")

    labels = load_and_validate_labels(paths, args.label_key)
    mask = labels == args.label_value
    selected_count = int(mask.sum())
    if selected_count < 2:
        raise ValueError(
            f"label {args.label_value} selects only {selected_count} prompts"
        )
    print(
        f"Selected {selected_count}/{labels.shape[0]} aligned training prompts "
        f"with {args.label_key} == {args.label_value}",
        flush=True,
    )

    fit_views = {}
    for modality in fit_modalities:
        fit_views[modality] = load_filtered_view(
            paths[modality], args.array_key, args.layer, mask
        )
        print(f"Loaded filtered fit view {modality}: {fit_views[modality].shape}", flush=True)

    estimator = ModalityInvariantSubspace(
        n_components=args.n_components,
        rho=args.rho,
    ).fit(fit_views)

    # Register each additional mean independently to keep peak memory bounded.
    for modality, path in paths.items():
        if modality in fit_modalities:
            continue
        values = load_filtered_view(path, args.array_key, args.layer, mask)
        estimator.register_projection_means({modality: values})
        print(
            f"Registered label-filtered projection mean for {modality}: "
            f"{values.shape}",
            flush=True,
        )

    saved_path = estimator.save(args.output)
    summary = {
        **estimator.summary(),
        "label_filter": {
            "label_key": args.label_key,
            "label_value": args.label_value,
            "source_training_prompts": int(labels.shape[0]),
            "selected_training_prompts": selected_count,
        },
        "saved_model": str(saved_path),
    }
    args.summary_json.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_json.open("w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved label-filtered projection model to {saved_path}", flush=True)


if __name__ == "__main__":
    main()
