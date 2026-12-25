#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import tempfile
from numbers import Integral
from pathlib import Path

import numpy as np

from modality_invariant_subspace import (
    ModalityInvariantSubspace,
    load_representation_array,
    parse_input_specs,
)


def save_npz_atomically(
    output_path: Path,
    representation: np.ndarray,
    labels: np.ndarray,
) -> None:
    """Create one compressed NPZ without exposing a partial output file."""

    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            dir=output_path.parent,
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez_compressed(
                handle,
                representation=representation,
                label=labels,
            )
        # output_path was checked for existence immediately before this call.
        # os.link gives us no-overwrite creation semantics on the same file
        # system; the private temporary file is removed afterward.
        os.link(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODALITY=PATH",
        help="Source NPZ; repeat once per modality.",
    )
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--label-key", default="label")
    parser.add_argument(
        "--allow-object-labels",
        action="store_true",
        help=(
            "Allow trusted NPZ sources whose labels use NumPy object dtype. "
            "Every value must be an integer and is normalized to int64 in "
            "the output; never enable this for an untrusted pickle source."
        ),
    )
    parser.add_argument("--layer", type=int, default=-1)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dtype",
        choices=("float32", "float64"),
        default="float32",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    estimator = ModalityInvariantSubspace.load(args.model)
    paths = parse_input_specs(args.input)
    unknown = set(paths).difference(estimator.modalities_)
    if unknown:
        raise ValueError(
            f"input modalities absent from fitted model: {sorted(unknown)}"
        )

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    output_dtype = np.dtype(args.output_dtype)

    for modality, source_path in paths.items():
        source_path = source_path.resolve(strict=True)
        if source_path.suffix != ".npz":
            raise ValueError(f"{source_path}: expected an NPZ source")
        output_path = output_dir / source_path.name
        if output_path.resolve() == source_path:
            raise ValueError(
                f"refusing to overwrite source NPZ: {source_path}"
            )
        if output_path.exists():
            raise FileExistsError(
                f"refusing to overwrite existing projected NPZ: {output_path}"
            )

        representations = load_representation_array(
            source_path,
            args.array_key,
            args.layer,
        )
        with np.load(
            source_path,
            allow_pickle=args.allow_object_labels,
        ) as archive:
            if args.label_key not in archive:
                raise KeyError(
                    f"{source_path}: missing label key {args.label_key!r}"
                )
            labels = np.asarray(archive[args.label_key]).copy()
        if labels.dtype.hasobject:
            values = labels.tolist()
            if not all(isinstance(value, Integral) for value in values):
                raise TypeError(
                    f"{source_path}: object labels must all be integers"
                )
            labels = np.asarray(values, dtype=np.int64)
        if labels.ndim != 1 or labels.shape[0] != representations.shape[0]:
            raise ValueError(
                f"{source_path}: label shape {labels.shape} does not match "
                f"representation shape {representations.shape}"
            )

        projected = estimator.transform(representations, modality)
        projected = np.asarray(projected, dtype=output_dtype, order="C")
        save_npz_atomically(output_path, projected, labels)
        print(
            f"Saved {output_path}: representation={projected.shape} "
            f"{projected.dtype}, label={labels.shape} {labels.dtype}",
            flush=True,
        )


if __name__ == "__main__":
    main()
