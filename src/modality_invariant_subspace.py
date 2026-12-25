#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh


FloatArray = NDArray[np.float64]
SAFE_MODALITY_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")


def symmetrize_covariance(
    covariance: ArrayLike,
    *,
    name: str = "covariance",
) -> FloatArray:
    """Validate and symmetrize a square empirical covariance matrix.

    Matrix products are mathematically symmetric but can acquire a tiny
    antisymmetric part from floating-point roundoff.  Centralizing this step
    keeps every generalized-eigenvalue estimator on the same numerical path.
    """

    values = np.asarray(covariance)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError(f"{name} must be square; got shape {values.shape}")
    if values.shape[0] == 0:
        raise ValueError(f"{name} must have positive dimension")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError(f"{name} must be numeric")
    values = np.asarray(values, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains NaN or infinity")
    return np.asarray(0.5 * (values + values.T), dtype=np.float64)


def normalize_covariance(
    covariance: ArrayLike,
    epsilon: float = 1e-8,
    *,
    name: str = "covariance",
    require_nonzero_trace: bool = False,
) -> FloatArray:
    """Normalize a covariance by its mean marginal variance.

    The returned matrix is

    ``S / (trace(S) / d + epsilon)``.

    The input is symmetrized before its trace is computed.  Set
    ``require_nonzero_trace`` for covariances, such as a between-class safety
    covariance, whose zero trace indicates that the statistic is undefined or
    uninformative rather than merely constant.
    """

    if not np.isscalar(epsilon) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be a finite, strictly positive scalar")
    symmetric = symmetrize_covariance(covariance, name=name)
    dimension = symmetric.shape[0]
    mean_variance = float(np.trace(symmetric)) / dimension
    if mean_variance < -epsilon:
        raise ValueError(
            f"{name} has a negative mean marginal variance "
            f"({mean_variance:.6g})"
        )
    if require_nonzero_trace and abs(mean_variance) <= epsilon:
        raise ValueError(
            f"{name} has numerically zero trace: the safe and harmful class "
            "centroids are indistinguishable at the configured epsilon"
        )
    denominator = mean_variance + epsilon
    if not np.isfinite(denominator) or denominator <= 0:
        raise ValueError(f"{name} has an invalid normalization denominator")
    return np.asarray(symmetric / denominator, dtype=np.float64)


@dataclass
class ModalityInvariantSubspace:
    """Generalized-eigenvalue modality-invariant subspace estimator.

    Parameters
    ----------
    n_components:
        Number ``k`` of generalized eigenvectors to retain.
    rho:
        Strictly positive diagonal regularization added to modality covariance.
        This is an absolute covariance-scale parameter; it is not rescaled
        internally.

    Attributes
    ----------
    modalities_:
        Modalities with stored training means and therefore available for
        projection. This may include modalities registered after fitting.
    fit_modalities_:
        Modalities that contributed to the fitted covariance matrices and
        generalized eigenvectors.
    means_:
        Training means, keyed by modality. Each has shape ``(d,)``.
    components_:
        Top generalized eigenvectors with shape ``(d, k)``. Columns are ordered
        by descending generalized eigenvalue.
    eigenvalues_:
        Full generalized eigenvalue spectrum in descending order, shape ``(d,)``.
    selected_eigenvalues_:
        Eigenvalues corresponding to ``components_``, shape ``(k,)``.

    Notes
    -----
    ``scipy.linalg.eigh`` returns eigenvectors normalized in the metric of its
    second argument. Thus the fitted components satisfy approximately

        V.T @ (S_modality + rho I) @ V = I.

    Their signs are canonicalized only for reproducible serialization; the
    subspace itself is unchanged by column-wise sign flips.
    """

    n_components: int
    rho: float = 1e-3
    modalities_: tuple[str, ...] = field(init=False, default_factory=tuple)
    fit_modalities_: tuple[str, ...] = field(init=False, default_factory=tuple)
    means_: dict[str, FloatArray] = field(init=False, default_factory=dict)
    components_: FloatArray | None = field(init=False, default=None)
    eigenvalues_: FloatArray | None = field(init=False, default=None)
    selected_eigenvalues_: FloatArray | None = field(init=False, default=None)
    n_prompts_: int | None = field(init=False, default=None)
    n_features_in_: int | None = field(init=False, default=None)
    semantic_covariance_trace_: float | None = field(init=False, default=None)
    modality_covariance_trace_: float | None = field(init=False, default=None)

    def _validate_hyperparameters(self) -> None:
        if not isinstance(self.n_components, (int, np.integer)):
            raise TypeError("n_components must be an integer")
        if self.n_components <= 0:
            raise ValueError("n_components must be positive")
        if not np.isscalar(self.rho) or not np.isfinite(self.rho):
            raise ValueError("rho must be a finite scalar")
        if self.rho <= 0:
            raise ValueError("rho must be strictly positive")

    @staticmethod
    def _validate_views(
        representations: Mapping[str, ArrayLike],
    ) -> tuple[tuple[str, ...], dict[str, FloatArray], int, int]:
        if not isinstance(representations, Mapping):
            raise TypeError("representations must be a mapping of modality to array")
        if len(representations) < 2:
            raise ValueError("at least two modalities are required")

        modalities = tuple(representations.keys())
        if any(not isinstance(name, str) or not name for name in modalities):
            raise ValueError("every modality name must be a non-empty string")
        if len(set(modalities)) != len(modalities):
            raise ValueError("modality names must be unique")

        arrays: dict[str, FloatArray] = {}
        expected_shape: tuple[int, int] | None = None
        for modality in modalities:
            values = np.asarray(representations[modality])
            if values.ndim != 2:
                raise ValueError(
                    f"{modality!r}: expected shape (N, d), got {values.shape}"
                )
            if not np.issubdtype(values.dtype, np.number):
                raise TypeError(f"{modality!r}: representations must be numeric")
            if expected_shape is None:
                expected_shape = values.shape
            elif values.shape != expected_shape:
                raise ValueError(
                    f"{modality!r}: shape {values.shape} differs from "
                    f"the expected shape {expected_shape}"
                )
            values = np.asarray(values, dtype=np.float64, order="C")
            if not np.isfinite(values).all():
                raise ValueError(f"{modality!r}: array contains NaN or infinity")
            arrays[modality] = values

        assert expected_shape is not None
        n_prompts, hidden_dim = expected_shape
        if n_prompts < 2:
            raise ValueError("at least two aligned prompts are required")
        if hidden_dim < 1:
            raise ValueError("hidden dimension must be positive")
        return modalities, arrays, n_prompts, hidden_dim

    def fit(
        self, representations: Mapping[str, ArrayLike]
    ) -> "ModalityInvariantSubspace":
        """Fit the modality-invariant semantic subspace.

        Parameters
        ----------
        representations:
            Mapping from modality name to an aligned ``(N, d)`` matrix.

        Returns
        -------
        self
            The fitted estimator.
        """

        self._validate_hyperparameters()
        modalities, arrays, n_prompts, hidden_dim = self._validate_views(
            representations
        )
        if self.n_components > hidden_dim:
            raise ValueError(
                f"n_components={self.n_components} exceeds hidden dimension "
                f"d={hidden_dim}"
            )

        # Step 1: modality-specific centering.
        means = {
            modality: values.mean(axis=0, dtype=np.float64)
            for modality, values in arrays.items()
        }
        centered = {
            modality: values - means[modality]
            for modality, values in arrays.items()
        }

        # Step 2: paired semantic prototype for every prompt.
        semantic_prototypes = np.zeros((n_prompts, hidden_dim), dtype=np.float64)
        for modality in modalities:
            semantic_prototypes += centered[modality]
        semantic_prototypes /= len(modalities)

        # Step 3: semantic covariance, with exactly the requested N - 1 divisor.
        prototype_mean = semantic_prototypes.mean(axis=0, dtype=np.float64)
        centered_prototypes = semantic_prototypes - prototype_mean
        semantic_covariance = (
            centered_prototypes.T @ centered_prototypes
        ) / (n_prompts - 1)

        # Step 4: modality covariance, with exactly the requested N * M divisor.
        residuals = np.concatenate(
            [
                centered[modality] - semantic_prototypes
                for modality in modalities
            ],
            axis=0,
        )
        modality_covariance = (residuals.T @ residuals) / (
            n_prompts * len(modalities)
        )

        # Matrix products can introduce tiny asymmetric roundoff. Symmetrizing
        # preserves the specified covariances mathematically and gives the
        # symmetric eigensolver the cleanest possible inputs.
        semantic_covariance = 0.5 * (
            semantic_covariance + semantic_covariance.T
        )
        modality_covariance = 0.5 * (
            modality_covariance + modality_covariance.T
        )
        semantic_trace = float(np.trace(semantic_covariance))
        modality_trace = float(np.trace(modality_covariance))

        regularized_modality_covariance = modality_covariance.copy()
        regularized_modality_covariance.flat[:: hidden_dim + 1] += self.rho

        # Step 5: stable symmetric generalized eigendecomposition. No inverse
        # or inverse-times-covariance product is formed.
        eigenvalues, eigenvectors = eigh(
            semantic_covariance,
            regularized_modality_covariance,
            check_finite=False,
            driver="gvd",
        )
        order = np.argsort(eigenvalues)[::-1]
        eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
        components = np.asarray(
            eigenvectors[:, order[: self.n_components]], dtype=np.float64
        )

        # Fix the otherwise arbitrary sign of every eigenvector so repeated
        # fits serialize identically on the same numerical backend.
        for column in range(components.shape[1]):
            pivot = int(np.argmax(np.abs(components[:, column])))
            if components[pivot, column] < 0:
                components[:, column] *= -1.0

        self.modalities_ = modalities
        self.fit_modalities_ = modalities
        self.means_ = {name: means[name].copy() for name in modalities}
        self.components_ = components
        self.eigenvalues_ = eigenvalues
        self.selected_eigenvalues_ = eigenvalues[: self.n_components].copy()
        self.n_prompts_ = n_prompts
        self.n_features_in_ = hidden_dim
        self.semantic_covariance_trace_ = semantic_trace
        self.modality_covariance_trace_ = modality_trace
        return self

    def _require_fitted(self) -> None:
        if (
            self.components_ is None
            or self.eigenvalues_ is None
            or not self.modalities_
            or not self.means_
            or self.n_features_in_ is None
        ):
            raise RuntimeError("estimator is not fitted")

    def transform(self, representations: ArrayLike, modality: str) -> FloatArray:
        """Project one modality into the learned semantic subspace.

        The saved training mean for ``modality`` is subtracted before the
        matrix is projected. An input of shape ``(N, d)`` returns ``(N, k)``.
        """

        self._require_fitted()
        if modality not in self.means_:
            raise KeyError(
                f"unknown modality {modality!r}; expected one of {self.modalities_}"
            )
        values = np.asarray(representations)
        if values.ndim != 2:
            raise ValueError(f"expected shape (N, d), got {values.shape}")
        assert self.n_features_in_ is not None and self.components_ is not None
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"hidden dimension {values.shape[1]} differs from fitted "
                f"dimension {self.n_features_in_}"
            )
        if not np.issubdtype(values.dtype, np.number):
            raise TypeError("representations must be numeric")
        values = np.asarray(values, dtype=np.float64)
        if not np.isfinite(values).all():
            raise ValueError("representations contain NaN or infinity")
        return (values - self.means_[modality]) @ self.components_

    def transform_views(
        self, representations: Mapping[str, ArrayLike]
    ) -> dict[str, FloatArray]:
        """Project a mapping of modality matrices with their saved means."""

        self._require_fitted()
        return {
            modality: self.transform(values, modality)
            for modality, values in representations.items()
        }

    def register_projection_means(
        self,
        representations: Mapping[str, ArrayLike],
        *,
        replace: bool = False,
    ) -> "ModalityInvariantSubspace":
        """Register training means for modalities excluded during fitting.

        This method does not change the learned components, eigenvalues, or
        covariance statistics. It only makes additional modalities projectable
        by storing their full-training means for the centering step.
        """

        self._require_fitted()
        if not isinstance(representations, Mapping) or not representations:
            raise ValueError("representations must be a non-empty mapping")
        assert self.n_features_in_ is not None and self.n_prompts_ is not None

        new_modalities = list(self.modalities_)
        for modality, raw_values in representations.items():
            if not isinstance(modality, str) or not modality:
                raise ValueError("every modality name must be a non-empty string")
            if modality in self.means_ and not replace:
                raise ValueError(
                    f"mean for modality {modality!r} is already registered"
                )
            values = np.asarray(raw_values)
            expected_shape = (self.n_prompts_, self.n_features_in_)
            if values.shape != expected_shape:
                raise ValueError(
                    f"{modality!r}: expected full-training shape "
                    f"{expected_shape}, got {values.shape}"
                )
            if not np.issubdtype(values.dtype, np.number):
                raise TypeError(f"{modality!r}: representations must be numeric")
            values = np.asarray(values, dtype=np.float64)
            if not np.isfinite(values).all():
                raise ValueError(f"{modality!r}: array contains NaN or infinity")
            self.means_[modality] = values.mean(axis=0, dtype=np.float64)
            if modality not in new_modalities:
                new_modalities.append(modality)
        self.modalities_ = tuple(new_modalities)
        return self

    def fit_transform(
        self, representations: Mapping[str, ArrayLike]
    ) -> dict[str, FloatArray]:
        """Fit the estimator and project all supplied training views."""

        self.fit(representations)
        return self.transform_views(representations)

    def save(self, path: str | Path) -> Path:
        """Save the fitted estimator to a compressed, pickle-free NPZ file."""

        self._require_fitted()
        output_path = Path(path)
        if output_path.suffix != ".npz":
            output_path = output_path.with_suffix(".npz")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        assert self.components_ is not None and self.eigenvalues_ is not None
        assert self.n_prompts_ is not None and self.n_features_in_ is not None
        assert self.semantic_covariance_trace_ is not None
        assert self.modality_covariance_trace_ is not None
        means = np.stack([self.means_[name] for name in self.modalities_], axis=0)
        np.savez_compressed(
            output_path,
            modalities=np.asarray(self.modalities_, dtype=np.str_),
            fit_modalities=np.asarray(self.fit_modalities_, dtype=np.str_),
            means=means,
            components=self.components_,
            eigenvalues=self.eigenvalues_,
            n_components=np.asarray(self.n_components, dtype=np.int64),
            rho=np.asarray(self.rho, dtype=np.float64),
            n_prompts=np.asarray(self.n_prompts_, dtype=np.int64),
            n_features_in=np.asarray(self.n_features_in_, dtype=np.int64),
            semantic_covariance_trace=np.asarray(
                self.semantic_covariance_trace_, dtype=np.float64
            ),
            modality_covariance_trace=np.asarray(
                self.modality_covariance_trace_, dtype=np.float64
            ),
        )
        return output_path

    @classmethod
    def load(cls, path: str | Path) -> "ModalityInvariantSubspace":
        """Load an estimator saved by :meth:`save`."""

        input_path = Path(path)
        with np.load(input_path, allow_pickle=False) as archive:
            required = {
                "modalities",
                "means",
                "components",
                "eigenvalues",
                "n_components",
                "rho",
                "n_prompts",
                "n_features_in",
                "semantic_covariance_trace",
                "modality_covariance_trace",
            }
            missing = required.difference(archive.files)
            if missing:
                raise KeyError(f"{input_path}: missing fields {sorted(missing)}")
            modalities = tuple(str(value) for value in archive["modalities"])
            fit_modalities = tuple(
                str(value) for value in archive["fit_modalities"]
            ) if "fit_modalities" in archive else modalities
            means = np.asarray(archive["means"], dtype=np.float64).copy()
            components = np.asarray(
                archive["components"], dtype=np.float64
            ).copy()
            eigenvalues = np.asarray(
                archive["eigenvalues"], dtype=np.float64
            ).copy()
            n_components = int(archive["n_components"])
            rho = float(archive["rho"])
            n_prompts = int(archive["n_prompts"])
            n_features_in = int(archive["n_features_in"])
            semantic_trace = float(archive["semantic_covariance_trace"])
            modality_trace = float(archive["modality_covariance_trace"])

        if means.shape != (len(modalities), n_features_in):
            raise ValueError(f"{input_path}: invalid saved means shape {means.shape}")
        if not set(fit_modalities).issubset(modalities):
            raise ValueError(
                f"{input_path}: fit modalities are absent from registered modalities"
            )
        if components.shape != (n_features_in, n_components):
            raise ValueError(
                f"{input_path}: invalid components shape {components.shape}"
            )
        if eigenvalues.shape != (n_features_in,):
            raise ValueError(
                f"{input_path}: invalid eigenvalue shape {eigenvalues.shape}"
            )
        if not all(
            np.isfinite(array).all() for array in (means, components, eigenvalues)
        ):
            raise ValueError(f"{input_path}: saved estimator contains non-finite values")

        estimator = cls(n_components=n_components, rho=rho)
        estimator.modalities_ = modalities
        estimator.fit_modalities_ = fit_modalities
        estimator.means_ = {
            name: means[index].copy() for index, name in enumerate(modalities)
        }
        estimator.components_ = components
        estimator.eigenvalues_ = eigenvalues
        estimator.selected_eigenvalues_ = eigenvalues[:n_components].copy()
        estimator.n_prompts_ = n_prompts
        estimator.n_features_in_ = n_features_in
        estimator.semantic_covariance_trace_ = semantic_trace
        estimator.modality_covariance_trace_ = modality_trace
        return estimator

    def summary(self) -> dict[str, object]:
        """Return JSON-serializable fitted metadata and eigenvalues."""

        self._require_fitted()
        assert self.selected_eigenvalues_ is not None
        return {
            "n_components": self.n_components,
            "rho": self.rho,
            "modalities": list(self.modalities_),
            "n_modalities": len(self.modalities_),
            "fit_modalities": list(self.fit_modalities_),
            "n_fit_modalities": len(self.fit_modalities_),
            "projection_modalities": list(self.modalities_),
            "n_projection_modalities": len(self.modalities_),
            "n_prompts": self.n_prompts_,
            "hidden_dim": self.n_features_in_,
            "semantic_covariance_trace": self.semantic_covariance_trace_,
            "modality_covariance_trace": self.modality_covariance_trace_,
            "selected_eigenvalues": self.selected_eigenvalues_.tolist(),
        }


def parse_input_specs(specifications: Sequence[str]) -> dict[str, Path]:
    """Parse repeated ``MODALITY=PATH`` command-line arguments."""

    parsed: dict[str, Path] = {}
    for specification in specifications:
        if "=" not in specification:
            raise ValueError(
                f"invalid input {specification!r}; expected MODALITY=PATH"
            )
        modality, raw_path = specification.split("=", 1)
        modality = modality.strip()
        raw_path = raw_path.strip()
        if not modality or not raw_path:
            raise ValueError(
                f"invalid input {specification!r}; expected MODALITY=PATH"
            )
        if not SAFE_MODALITY_NAME.fullmatch(modality):
            raise ValueError(
                f"invalid modality name {modality!r}; use letters, numbers, '_', "
                "'-', or '.'"
            )
        if modality in parsed:
            raise ValueError(f"duplicate modality {modality!r}")
        parsed[modality] = Path(raw_path)
    return parsed


def load_representation_array(
    path: Path,
    array_key: str,
    layer: int,
    max_samples: int | None = None,
) -> FloatArray:
    """Load an ``(N,d)`` matrix, optionally selecting a layer and row prefix."""

    if not path.is_file():
        raise FileNotFoundError(path)
    if path.suffix == ".npy":
        values = np.load(path, allow_pickle=False)
    elif path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if array_key not in archive:
                raise KeyError(
                    f"{path}: no array {array_key!r}; available: {archive.files}"
                )
            values = np.asarray(archive[array_key])
    else:
        raise ValueError(f"{path}: expected a .npy or .npz file")

    if values.ndim == 3:
        resolved_layer = layer if layer >= 0 else values.shape[0] + layer
        if not 0 <= resolved_layer < values.shape[0]:
            raise IndexError(
                f"{path}: layer {layer} is invalid for {values.shape[0]} layers"
            )
        values = values[resolved_layer]
    elif values.ndim != 2:
        raise ValueError(
            f"{path}: expected (N,d) or (L,N,d), got shape {values.shape}"
        )

    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("--max-samples must be a positive integer")
        values = values[:max_samples]
    return np.asarray(values, dtype=np.float64, order="C")


def load_views(
    specifications: Sequence[str],
    array_key: str,
    layer: int,
    max_samples: int | None = None,
    sample_seed: int | None = None,
) -> dict[str, FloatArray]:
    """Load all modality arrays specified on the command line."""

    paths = parse_input_specs(specifications)
    views = {}
    for modality, path in paths.items():
        # Load every row here so a random subset can be chosen once and then
        # applied identically to every aligned modality below.
        values = load_representation_array(path, array_key, layer)
        print(f"Loaded {modality}: {path} -> {values.shape}", flush=True)
        views[modality] = values

    if sample_seed is not None and max_samples is None:
        raise ValueError("--sample-seed requires --max-samples")

    if max_samples is not None:
        if max_samples < 1:
            raise ValueError("--max-samples must be a positive integer")

        row_counts = {name: values.shape[0] for name, values in views.items()}
        unique_row_counts = set(row_counts.values())
        if len(unique_row_counts) != 1:
            raise ValueError(
                "cannot sample unaligned row counts: "
                + ", ".join(f"{name}={count}" for name, count in row_counts.items())
            )

        n_rows = unique_row_counts.pop()
        if max_samples > n_rows:
            raise ValueError(
                f"requested {max_samples} samples, but inputs contain only {n_rows}"
            )

        if sample_seed is None:
            indices: slice | NDArray[np.int64] = slice(0, max_samples)
            sampling_description = f"first {max_samples} aligned rows"
        else:
            rng = np.random.default_rng(sample_seed)
            # Sorting retains the original dataset order while leaving the
            # selected membership uniformly random without replacement.
            indices = np.sort(
                rng.choice(n_rows, size=max_samples, replace=False)
            )
            sampling_description = (
                f"{max_samples} aligned rows sampled without replacement "
                f"using seed {sample_seed}"
            )

        views = {
            modality: np.asarray(values[indices], dtype=np.float64, order="C")
            for modality, values in views.items()
        }
        print(f"Selected {sampling_description}", flush=True)
    return views


def save_projections(
    projections: Mapping[str, NDArray[np.floating]], output_dir: Path
) -> None:
    """Save one projected NPY matrix per modality."""

    output_dir.mkdir(parents=True, exist_ok=True)
    for modality, values in projections.items():
        if not SAFE_MODALITY_NAME.fullmatch(modality):
            raise ValueError(f"unsafe modality name for output: {modality!r}")
        path = output_dir / f"{modality}.npy"
        np.save(path, values, allow_pickle=False)
        print(f"Saved {path} with shape {values.shape}", flush=True)


def add_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="MODALITY=PATH",
        help="Aligned NPY/NPZ input; repeat once per modality.",
    )
    parser.add_argument(
        "--array-key",
        default="representation",
        help="Array key for NPZ inputs (default: representation).",
    )
    parser.add_argument(
        "--layer",
        type=int,
        default=-1,
        help="Layer for (L,N,D) inputs (default: -1, final layer).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        help=(
            "Use only the first N aligned rows from every modality "
            "(default: use all rows)."
        ),
    )
    parser.add_argument(
        "--sample-seed",
        type=int,
        help=(
            "Randomly sample --max-samples aligned rows without replacement "
            "using this seed; if omitted, take the first rows."
        ),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser("fit", help="Fit and save a subspace.")
    add_input_arguments(fit_parser)
    fit_parser.add_argument("--n-components", type=int, required=True)
    fit_parser.add_argument("--rho", type=float, default=1e-3)
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument(
        "--projection-dir",
        type=Path,
        help="Optionally save projections of the fitting arrays.",
    )
    fit_parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optionally save fitted metadata and selected eigenvalues.",
    )

    transform_parser = subparsers.add_parser(
        "transform", help="Project arrays with a saved subspace."
    )
    add_input_arguments(transform_parser)
    transform_parser.add_argument("--model", type=Path, required=True)
    transform_parser.add_argument("--output-dir", type=Path, required=True)

    register_parser = subparsers.add_parser(
        "register-means",
        help="Add full-training means for projection-only modalities.",
    )
    add_input_arguments(register_parser)
    register_parser.add_argument("--model", type=Path, required=True)
    register_parser.add_argument("--output", type=Path, required=True)
    register_parser.add_argument("--summary-json", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    views = load_views(
        args.input,
        args.array_key,
        args.layer,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
    )

    if args.command == "fit":
        estimator = ModalityInvariantSubspace(
            n_components=args.n_components, rho=args.rho
        )
        estimator.fit(views)
        saved_path = estimator.save(args.output)
        print(f"Saved fitted subspace to {saved_path}", flush=True)
        print(json.dumps(estimator.summary(), indent=2), flush=True)
        if args.projection_dir is not None:
            save_projections(estimator.transform_views(views), args.projection_dir)
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            with args.summary_json.open("w") as handle:
                json.dump(estimator.summary(), handle, indent=2)
                handle.write("\n")
            print(f"Saved {args.summary_json}", flush=True)
    elif args.command == "transform":
        estimator = ModalityInvariantSubspace.load(args.model)
        save_projections(estimator.transform_views(views), args.output_dir)
    elif args.command == "register-means":
        estimator = ModalityInvariantSubspace.load(args.model)
        estimator.register_projection_means(views)
        saved_path = estimator.save(args.output)
        print(f"Saved extended projection model to {saved_path}", flush=True)
        print(json.dumps(estimator.summary(), indent=2), flush=True)
        if args.summary_json is not None:
            args.summary_json.parent.mkdir(parents=True, exist_ok=True)
            with args.summary_json.open("w") as handle:
                json.dump(estimator.summary(), handle, indent=2)
                handle.write("\n")
            print(f"Saved {args.summary_json}", flush=True)
    else:  # pragma: no cover - argparse enforces the available commands.
        raise AssertionError(f"unexpected command {args.command!r}")


if __name__ == "__main__":
    main()
