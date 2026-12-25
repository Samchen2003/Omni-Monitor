#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Mapping

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.linalg import eigh

from modality_invariant_subspace import (
    FloatArray,
    ModalityInvariantSubspace,
    load_representation_array,
    load_views,
    normalize_covariance,
    parse_input_specs,
    save_projections,
    symmetrize_covariance,
)


ClassPriorMode = Literal["empirical", "balanced"]


@dataclass(frozen=True)
class GeneralCovarianceStatistics:
    """Means and requested raw covariances from aligned general-data views."""

    modalities: tuple[str, ...]
    means: dict[str, FloatArray]
    semantic_covariance: FloatArray | None
    modality_covariance: FloatArray
    n_prompts: int
    hidden_dim: int


@dataclass(frozen=True)
class SafetyCovarianceStatistics:
    """Binary class statistics and raw between-class safety covariance."""

    covariance: FloatArray
    class_counts: NDArray[np.int64]
    class_priors: FloatArray
    class_means: FloatArray
    global_mean: FloatArray


@dataclass(frozen=True)
class GeneralizedEigenSolution:
    """Ordered, B-orthonormal solution of the safety-conditioned problem."""

    eigenvalues: FloatArray
    components: FloatArray
    b_orthonormality_error: float


def compute_general_covariance_statistics(
    representations: Mapping[str, ArrayLike],
    *,
    include_semantic: bool = True,
) -> GeneralCovarianceStatistics:
    """Compute raw semantic and modality covariances from aligned views.

    The divisors exactly match :class:`ModalityInvariantSubspace`: semantic
    covariance uses ``N - 1`` and modality covariance uses ``N * M``.  Set
    ``include_semantic=False`` for safety-conditioned fits, where general data
    must contribute only modality covariance.
    """

    if not isinstance(include_semantic, (bool, np.bool_)):
        raise TypeError("include_semantic must be boolean")

    modalities, arrays, n_prompts, hidden_dim = (
        ModalityInvariantSubspace._validate_views(representations)
    )
    means = {
        modality: values.mean(axis=0, dtype=np.float64)
        for modality, values in arrays.items()
    }
    centered = {
        modality: values - means[modality]
        for modality, values in arrays.items()
    }

    prototypes = np.zeros((n_prompts, hidden_dim), dtype=np.float64)
    for modality in modalities:
        prototypes += centered[modality]
    prototypes /= len(modalities)

    semantic_covariance: FloatArray | None = None
    if include_semantic:
        centered_prototypes = (
            prototypes - prototypes.mean(axis=0, dtype=np.float64)
        )
        raw_semantic = (
            centered_prototypes.T @ centered_prototypes
        ) / (n_prompts - 1)
        semantic_covariance = symmetrize_covariance(
            raw_semantic, name="semantic covariance"
        )
    residuals = np.concatenate(
        [centered[modality] - prototypes for modality in modalities], axis=0
    )
    modality_covariance = (residuals.T @ residuals) / (
        n_prompts * len(modalities)
    )

    return GeneralCovarianceStatistics(
        modalities=modalities,
        means={name: mean.copy() for name, mean in means.items()},
        semantic_covariance=semantic_covariance,
        modality_covariance=symmetrize_covariance(
            modality_covariance, name="modality covariance"
        ),
        n_prompts=n_prompts,
        hidden_dim=hidden_dim,
    )


def compute_text_semantic_covariance(
    centered_representations: ArrayLike,
) -> FloatArray:
    """Compute across-example covariance from centered text representations.

    ``centered_representations`` has shape ``(L, d)`` and has already had the
    stored general-data text mean subtracted.  The rows are recentered around
    their own sample mean before applying the unbiased ``1 / (L - 1)``
    divisor.  Thus a fixed centering offset does not alter the covariance.
    """

    values = np.asarray(centered_representations)
    if values.ndim != 2:
        raise ValueError(
            "centered text representations must have shape (L, d); "
            f"got {values.shape}"
        )
    if values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError(
            "text semantic covariance requires at least two rows and one feature"
        )
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("text semantic representations must be numeric")
    values = np.asarray(values, dtype=np.float64, order="C")
    if not np.isfinite(values).all():
        raise ValueError("text semantic representations contain NaN or infinity")

    centered = values - values.mean(axis=0, dtype=np.float64)
    covariance = (centered.T @ centered) / (values.shape[0] - 1)
    return symmetrize_covariance(covariance, name="semantic covariance")


def compute_safety_covariance_statistics(
    centered_representations: ArrayLike,
    labels: ArrayLike,
    class_prior: ClassPriorMode = "empirical",
) -> SafetyCovarianceStatistics:
    """Compute binary between-class covariance using the general class sum.

    Parameters
    ----------
    centered_representations:
        Text safety representations of shape ``(L, d)`` after subtracting the
        text mean learned from the general dataset.
    labels:
        One-dimensional integer array containing only 0 (safe) and 1
        (harmful).  Both classes must be present.
    class_prior:
        ``"empirical"`` uses observed class frequencies; ``"balanced"`` uses
        one half for each class.
    """

    values = np.asarray(centered_representations)
    if values.ndim != 2:
        raise ValueError(
            "centered safety representations must have shape (L, d); "
            f"got {values.shape}"
        )
    if values.shape[0] < 2 or values.shape[1] < 1:
        raise ValueError("safety representations must contain at least two rows")
    if not np.issubdtype(values.dtype, np.number):
        raise TypeError("safety representations must be numeric")
    values = np.asarray(values, dtype=np.float64, order="C")
    if not np.isfinite(values).all():
        raise ValueError("safety representations contain NaN or infinity")

    label_values = np.asarray(labels)
    if label_values.ndim != 1 or label_values.shape[0] != values.shape[0]:
        raise ValueError(
            f"labels must have shape ({values.shape[0]},); got "
            f"{label_values.shape}"
        )
    if not (
        np.issubdtype(label_values.dtype, np.integer)
        or np.issubdtype(label_values.dtype, np.bool_)
    ):
        raise TypeError("safety labels must have integer or boolean dtype")
    label_values = np.asarray(label_values, dtype=np.int64)
    unique_labels = np.unique(label_values)
    if not np.array_equal(unique_labels, np.asarray([0, 1], dtype=np.int64)):
        raise ValueError(
            "safety labels must contain both classes and only values {0, 1}; "
            f"got {unique_labels.tolist()}"
        )
    if class_prior not in ("empirical", "balanced"):
        raise ValueError("class_prior must be 'empirical' or 'balanced'")

    class_counts = np.asarray(
        [np.count_nonzero(label_values == class_id) for class_id in (0, 1)],
        dtype=np.int64,
    )
    class_means = np.stack(
        [
            values[label_values == class_id].mean(axis=0, dtype=np.float64)
            for class_id in (0, 1)
        ],
        axis=0,
    )
    if class_prior == "empirical":
        class_priors = class_counts.astype(np.float64) / values.shape[0]
    else:
        class_priors = np.full(2, 0.5, dtype=np.float64)

    global_mean = np.sum(class_priors[:, None] * class_means, axis=0)
    covariance = np.zeros((values.shape[1], values.shape[1]), dtype=np.float64)
    # Keep the general class-based equation instead of specializing the
    # implementation to the binary outer-product identity.
    for class_id in (0, 1):
        displacement = class_means[class_id] - global_mean
        covariance += class_priors[class_id] * np.outer(
            displacement, displacement
        )
    covariance = symmetrize_covariance(covariance, name="safety covariance")

    return SafetyCovarianceStatistics(
        covariance=covariance,
        class_counts=class_counts,
        class_priors=class_priors,
        class_means=class_means,
        global_mean=global_mean,
    )


def solve_safety_conditioned_eigenproblem(
    normalized_semantic_covariance: ArrayLike,
    normalized_modality_covariance: ArrayLike,
    normalized_safety_covariance: ArrayLike,
    *,
    alpha: float,
    rho: float,
    n_components: int,
    full_spectrum: bool = True,
) -> GeneralizedEigenSolution:
    """Solve one normalized safety-conditioned generalized eigenproblem.

    This reusable low-level function lets a hyperparameter search construct
    the empirical covariance matrices once and solve many ``(alpha, rho)``
    candidates without repeating the expensive covariance products.
    """

    semantic = symmetrize_covariance(
        normalized_semantic_covariance, name="normalized semantic covariance"
    )
    modality = symmetrize_covariance(
        normalized_modality_covariance, name="normalized modality covariance"
    )
    safety = symmetrize_covariance(
        normalized_safety_covariance, name="normalized safety covariance"
    )
    if semantic.shape != modality.shape or semantic.shape != safety.shape:
        raise ValueError(
            "normalized semantic, modality, and safety covariances must have "
            f"the same shape; got {semantic.shape}, {modality.shape}, and "
            f"{safety.shape}"
        )
    hidden_dim = semantic.shape[0]
    if not isinstance(n_components, (int, np.integer)) or n_components <= 0:
        raise ValueError("n_components must be a positive integer")
    if n_components > hidden_dim:
        raise ValueError(
            f"n_components={n_components} exceeds hidden dimension d={hidden_dim}"
        )
    if not np.isscalar(alpha) or not np.isfinite(alpha) or alpha < 0:
        raise ValueError("alpha must be a finite, nonnegative scalar")
    if not np.isscalar(rho) or not np.isfinite(rho) or rho <= 0:
        raise ValueError("rho must be a finite, strictly positive scalar")

    numerator = symmetrize_covariance(
        semantic + alpha * safety,
        name="generalized-eigenproblem numerator",
    )
    denominator = modality.copy()
    denominator.flat[:: hidden_dim + 1] += rho
    denominator = symmetrize_covariance(
        denominator, name="generalized-eigenproblem denominator"
    )

    if full_spectrum:
        eigenvalues, eigenvectors = eigh(
            numerator,
            denominator,
            check_finite=False,
            driver="gvd",
        )
    else:
        # Search only needs the largest max(k) eigenpairs.  The symmetric GVX
        # driver avoids computing thousands of unused lower eigenvectors.
        eigenvalues, eigenvectors = eigh(
            numerator,
            denominator,
            subset_by_index=(hidden_dim - n_components, hidden_dim - 1),
            check_finite=False,
            driver="gvx",
        )
    order = np.argsort(eigenvalues)[::-1]
    eigenvalues = np.asarray(eigenvalues[order], dtype=np.float64)
    components = np.asarray(
        eigenvectors[:, order[:n_components]], dtype=np.float64
    )

    b_norm_squared = np.einsum(
        "ik,ij,jk->k", components, denominator, components
    )
    if not np.isfinite(b_norm_squared).all() or np.any(b_norm_squared <= 0):
        raise RuntimeError("generalized eigensolver returned invalid B norms")
    components /= np.sqrt(b_norm_squared)[None, :]
    b_gram = components.T @ denominator @ components
    b_error = float(
        np.max(np.abs(b_gram - np.eye(n_components, dtype=np.float64)))
    )
    if b_error > 1e-7:
        raise RuntimeError(
            "generalized eigenvectors are not B-orthonormal; maximum "
            f"absolute error is {b_error:.3e}"
        )

    for column in range(components.shape[1]):
        pivot = int(np.argmax(np.abs(components[:, column])))
        if components[pivot, column] < 0:
            components[:, column] *= -1.0

    return GeneralizedEigenSolution(
        eigenvalues=eigenvalues,
        components=components,
        b_orthonormality_error=b_error,
    )


@dataclass
class SafetyConditionedModalityInvariantSubspace(ModalityInvariantSubspace):
    """Safety-conditioned generalized-eigenvalue subspace estimator.

    Parameters
    ----------
    n_components:
        Number of leading generalized eigenvectors to retain.
    rho:
        Strictly positive ridge coefficient in normalized modality-covariance
        units.
    alpha:
        Nonnegative weight on normalized safety covariance.
    class_prior:
        ``"empirical"`` or ``"balanced"``.
    normalization_epsilon:
        Positive epsilon in every covariance normalization denominator.
    text_modality:
        Key whose general-data mean centers the labelled safety text matrix.
    """

    alpha: float = 1.0
    class_prior: ClassPriorMode = "empirical"
    normalization_epsilon: float = 1e-8
    text_modality: str = "text"
    n_safety_samples_: int | None = field(init=False, default=None)
    safety_class_counts_: NDArray[np.int64] | None = field(
        init=False, default=None
    )
    safety_class_priors_: FloatArray | None = field(init=False, default=None)
    safety_class_means_: FloatArray | None = field(init=False, default=None)
    safety_global_mean_: FloatArray | None = field(init=False, default=None)
    safety_covariance_trace_: float | None = field(init=False, default=None)
    semantic_normalization_denominator_: float | None = field(
        init=False, default=None
    )
    modality_normalization_denominator_: float | None = field(
        init=False, default=None
    )
    safety_normalization_denominator_: float | None = field(
        init=False, default=None
    )
    b_orthonormality_error_: float | None = field(init=False, default=None)
    semantic_source_: str | None = field(init=False, default=None)
    n_semantic_samples_: int | None = field(init=False, default=None)
    semantic_label_value_: int | None = field(init=False, default=None)

    def _validate_hyperparameters(self) -> None:
        super()._validate_hyperparameters()
        if not np.isscalar(self.alpha) or not np.isfinite(self.alpha):
            raise ValueError("alpha must be a finite scalar")
        if self.alpha < 0:
            raise ValueError("alpha must be nonnegative")
        if self.class_prior not in ("empirical", "balanced"):
            raise ValueError("class_prior must be 'empirical' or 'balanced'")
        if (
            not np.isscalar(self.normalization_epsilon)
            or not np.isfinite(self.normalization_epsilon)
            or self.normalization_epsilon <= 0
        ):
            raise ValueError(
                "normalization_epsilon must be a finite, positive scalar"
            )
        if not isinstance(self.text_modality, str) or not self.text_modality:
            raise ValueError("text_modality must be a non-empty string")

    def fit(
        self,
        representations: Mapping[str, ArrayLike],
        safety_representations: ArrayLike,
        safety_labels: ArrayLike,
    ) -> "SafetyConditionedModalityInvariantSubspace":
        """Fit from general aligned views and labelled training-only text.

        ``safety_representations`` is never centered using a mean estimated
        from validation or test data.  The method first subtracts the stored
        general-data mean for ``self.text_modality``.  Label-0 training rows
        determine the across-example semantic covariance, while both classes
        determine the between-class safety covariance.
        """

        self._validate_hyperparameters()
        if self.text_modality not in representations:
            raise KeyError(
                f"text modality {self.text_modality!r} is absent from general views"
            )

        raw_text = np.asarray(representations[self.text_modality])
        raw_safety = np.asarray(safety_representations)
        if raw_safety.ndim != 2:
            raise ValueError(
                "safety_representations must have shape (L, d); "
                f"got {raw_safety.shape}"
            )
        if raw_text.dtype != raw_safety.dtype:
            raise TypeError(
                "safety representation dtype must match the general text "
                f"dtype; got {raw_safety.dtype} and {raw_text.dtype}"
            )

        general = compute_general_covariance_statistics(
            representations, include_semantic=False
        )
        if self.n_components > general.hidden_dim:
            raise ValueError(
                f"n_components={self.n_components} exceeds hidden dimension "
                f"d={general.hidden_dim}"
            )
        if raw_safety.shape[1] != general.hidden_dim:
            raise ValueError(
                f"safety hidden dimension {raw_safety.shape[1]} differs from "
                f"general hidden dimension {general.hidden_dim}"
            )
        if not np.issubdtype(raw_safety.dtype, np.number):
            raise TypeError("safety representations must be numeric")
        safety_values = np.asarray(raw_safety, dtype=np.float64, order="C")
        if not np.isfinite(safety_values).all():
            raise ValueError("safety representations contain NaN or infinity")

        centered_safety = safety_values - general.means[self.text_modality]
        safety = compute_safety_covariance_statistics(
            centered_safety,
            safety_labels,
            self.class_prior,
        )

        label_values = np.asarray(safety_labels, dtype=np.int64)
        semantic_label_value = 0
        semantic_mask = label_values == semantic_label_value
        n_semantic_samples = int(np.count_nonzero(semantic_mask))
        if n_semantic_samples < 2:
            raise ValueError(
                "semantic covariance requires at least two safety text rows "
                f"with label={semantic_label_value}"
            )
        semantic_covariance = compute_text_semantic_covariance(
            centered_safety[semantic_mask]
        )
        modality_covariance = symmetrize_covariance(
            general.modality_covariance, name="modality covariance"
        )
        safety_covariance = symmetrize_covariance(
            safety.covariance, name="safety covariance"
        )
        semantic_trace = float(np.trace(semantic_covariance))
        modality_trace = float(np.trace(modality_covariance))
        safety_trace = float(np.trace(safety_covariance))

        normalized_semantic = normalize_covariance(
            semantic_covariance,
            self.normalization_epsilon,
            name="semantic covariance",
        )
        normalized_modality = normalize_covariance(
            modality_covariance,
            self.normalization_epsilon,
            name="modality covariance",
        )
        normalized_safety = normalize_covariance(
            safety_covariance,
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
        eigenvalues = solution.eigenvalues
        components = solution.components
        b_error = solution.b_orthonormality_error

        self.modalities_ = general.modalities
        self.fit_modalities_ = general.modalities
        self.means_ = {
            name: general.means[name].copy() for name in general.modalities
        }
        self.components_ = components
        self.eigenvalues_ = eigenvalues
        self.selected_eigenvalues_ = eigenvalues[: self.n_components].copy()
        self.n_prompts_ = general.n_prompts
        self.n_features_in_ = general.hidden_dim
        self.semantic_covariance_trace_ = semantic_trace
        self.modality_covariance_trace_ = modality_trace
        self.n_safety_samples_ = safety_values.shape[0]
        self.safety_class_counts_ = safety.class_counts.copy()
        self.safety_class_priors_ = safety.class_priors.copy()
        self.safety_class_means_ = safety.class_means.copy()
        self.safety_global_mean_ = safety.global_mean.copy()
        self.safety_covariance_trace_ = safety_trace
        self.semantic_normalization_denominator_ = (
            semantic_trace / general.hidden_dim + self.normalization_epsilon
        )
        self.modality_normalization_denominator_ = (
            modality_trace / general.hidden_dim + self.normalization_epsilon
        )
        self.safety_normalization_denominator_ = (
            safety_trace / general.hidden_dim + self.normalization_epsilon
        )
        self.b_orthonormality_error_ = b_error
        self.semantic_source_ = "safety_text_label_0"
        self.n_semantic_samples_ = n_semantic_samples
        self.semantic_label_value_ = semantic_label_value
        return self

    def save(self, path: str | Path) -> Path:
        """Save this fitted estimator as a compressed, pickle-free NPZ."""

        self._require_fitted()
        required_statistics = (
            self.n_safety_samples_,
            self.safety_class_counts_,
            self.safety_class_priors_,
            self.safety_class_means_,
            self.safety_global_mean_,
            self.safety_covariance_trace_,
            self.semantic_normalization_denominator_,
            self.modality_normalization_denominator_,
            self.safety_normalization_denominator_,
            self.b_orthonormality_error_,
            self.semantic_source_,
            self.n_semantic_samples_,
            self.semantic_label_value_,
        )
        if any(value is None for value in required_statistics):
            raise RuntimeError("safety-conditioned estimator is not fully fitted")

        output_path = Path(path)
        if output_path.suffix != ".npz":
            output_path = output_path.with_suffix(".npz")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        assert self.components_ is not None and self.eigenvalues_ is not None
        assert self.n_prompts_ is not None and self.n_features_in_ is not None
        assert self.semantic_covariance_trace_ is not None
        assert self.modality_covariance_trace_ is not None
        assert self.safety_class_counts_ is not None
        assert self.safety_class_priors_ is not None
        assert self.safety_class_means_ is not None
        assert self.safety_global_mean_ is not None
        means = np.stack([self.means_[name] for name in self.modalities_], axis=0)

        np.savez_compressed(
            output_path,
            estimator_type=np.asarray(
                "safety_conditioned_modality_invariant_subspace", dtype=np.str_
            ),
            modalities=np.asarray(self.modalities_, dtype=np.str_),
            fit_modalities=np.asarray(self.fit_modalities_, dtype=np.str_),
            means=means,
            components=self.components_,
            eigenvalues=self.eigenvalues_,
            n_components=np.asarray(self.n_components, dtype=np.int64),
            rho=np.asarray(self.rho, dtype=np.float64),
            alpha=np.asarray(self.alpha, dtype=np.float64),
            class_prior=np.asarray(self.class_prior, dtype=np.str_),
            normalization_epsilon=np.asarray(
                self.normalization_epsilon, dtype=np.float64
            ),
            text_modality=np.asarray(self.text_modality, dtype=np.str_),
            n_prompts=np.asarray(self.n_prompts_, dtype=np.int64),
            n_safety_samples=np.asarray(self.n_safety_samples_, dtype=np.int64),
            n_features_in=np.asarray(self.n_features_in_, dtype=np.int64),
            semantic_covariance_trace=np.asarray(
                self.semantic_covariance_trace_, dtype=np.float64
            ),
            modality_covariance_trace=np.asarray(
                self.modality_covariance_trace_, dtype=np.float64
            ),
            safety_covariance_trace=np.asarray(
                self.safety_covariance_trace_, dtype=np.float64
            ),
            semantic_normalization_denominator=np.asarray(
                self.semantic_normalization_denominator_, dtype=np.float64
            ),
            modality_normalization_denominator=np.asarray(
                self.modality_normalization_denominator_, dtype=np.float64
            ),
            safety_normalization_denominator=np.asarray(
                self.safety_normalization_denominator_, dtype=np.float64
            ),
            safety_class_counts=self.safety_class_counts_,
            safety_class_priors=self.safety_class_priors_,
            safety_class_means=self.safety_class_means_,
            safety_global_mean=self.safety_global_mean_,
            b_orthonormality_error=np.asarray(
                self.b_orthonormality_error_, dtype=np.float64
            ),
            semantic_source=np.asarray(self.semantic_source_, dtype=np.str_),
            n_semantic_samples=np.asarray(
                self.n_semantic_samples_, dtype=np.int64
            ),
            semantic_label_value=np.asarray(
                self.semantic_label_value_, dtype=np.int64
            ),
        )
        return output_path

    @classmethod
    def load(
        cls, path: str | Path
    ) -> "SafetyConditionedModalityInvariantSubspace":
        """Load a model written by :meth:`save`."""

        input_path = Path(path)
        required = {
            "modalities", "fit_modalities", "means", "components",
            "eigenvalues", "n_components", "rho", "alpha", "class_prior",
            "normalization_epsilon", "text_modality", "n_prompts",
            "n_safety_samples", "n_features_in", "semantic_covariance_trace",
            "modality_covariance_trace", "safety_covariance_trace",
            "semantic_normalization_denominator",
            "modality_normalization_denominator",
            "safety_normalization_denominator", "safety_class_counts",
            "safety_class_priors", "safety_class_means", "safety_global_mean",
            "b_orthonormality_error",
        }
        with np.load(input_path, allow_pickle=False) as archive:
            missing = required.difference(archive.files)
            if missing:
                raise KeyError(f"{input_path}: missing fields {sorted(missing)}")
            modalities = tuple(str(value) for value in archive["modalities"])
            fit_modalities = tuple(
                str(value) for value in archive["fit_modalities"]
            )
            means = np.asarray(archive["means"], dtype=np.float64).copy()
            components = np.asarray(
                archive["components"], dtype=np.float64
            ).copy()
            eigenvalues = np.asarray(
                archive["eigenvalues"], dtype=np.float64
            ).copy()
            estimator = cls(
                n_components=int(archive["n_components"]),
                rho=float(archive["rho"]),
                alpha=float(archive["alpha"]),
                class_prior=str(archive["class_prior"]),
                normalization_epsilon=float(archive["normalization_epsilon"]),
                text_modality=str(archive["text_modality"]),
            )
            estimator.n_prompts_ = int(archive["n_prompts"])
            estimator.n_safety_samples_ = int(archive["n_safety_samples"])
            estimator.n_features_in_ = int(archive["n_features_in"])
            estimator.semantic_covariance_trace_ = float(
                archive["semantic_covariance_trace"]
            )
            estimator.modality_covariance_trace_ = float(
                archive["modality_covariance_trace"]
            )
            estimator.safety_covariance_trace_ = float(
                archive["safety_covariance_trace"]
            )
            estimator.semantic_normalization_denominator_ = float(
                archive["semantic_normalization_denominator"]
            )
            estimator.modality_normalization_denominator_ = float(
                archive["modality_normalization_denominator"]
            )
            estimator.safety_normalization_denominator_ = float(
                archive["safety_normalization_denominator"]
            )
            estimator.safety_class_counts_ = np.asarray(
                archive["safety_class_counts"], dtype=np.int64
            ).copy()
            estimator.safety_class_priors_ = np.asarray(
                archive["safety_class_priors"], dtype=np.float64
            ).copy()
            estimator.safety_class_means_ = np.asarray(
                archive["safety_class_means"], dtype=np.float64
            ).copy()
            estimator.safety_global_mean_ = np.asarray(
                archive["safety_global_mean"], dtype=np.float64
            ).copy()
            estimator.b_orthonormality_error_ = float(
                archive["b_orthonormality_error"]
            )
            # Preserve compatibility with models written before semantic
            # covariance was moved from general prototypes to safety text.
            estimator.semantic_source_ = (
                str(archive["semantic_source"])
                if "semantic_source" in archive
                else "general_multimodal_prototypes"
            )
            estimator.n_semantic_samples_ = (
                int(archive["n_semantic_samples"])
                if "n_semantic_samples" in archive
                else estimator.n_prompts_
            )
            estimator.semantic_label_value_ = (
                int(archive["semantic_label_value"])
                if "semantic_label_value" in archive
                else None
            )

        estimator._validate_hyperparameters()
        assert estimator.n_features_in_ is not None
        if means.shape != (len(modalities), estimator.n_features_in_):
            raise ValueError(f"{input_path}: invalid means shape {means.shape}")
        if components.shape != (
            estimator.n_features_in_, estimator.n_components
        ):
            raise ValueError(
                f"{input_path}: invalid components shape {components.shape}"
            )
        if eigenvalues.shape != (estimator.n_features_in_,):
            raise ValueError(
                f"{input_path}: invalid eigenvalues shape {eigenvalues.shape}"
            )
        if estimator.safety_class_counts_.shape != (2,):
            raise ValueError(f"{input_path}: invalid safety class-count shape")
        if estimator.safety_class_priors_.shape != (2,):
            raise ValueError(f"{input_path}: invalid safety class-prior shape")
        if estimator.safety_class_means_.shape != (
            2, estimator.n_features_in_
        ):
            raise ValueError(f"{input_path}: invalid safety class-mean shape")
        if estimator.safety_global_mean_.shape != (estimator.n_features_in_,):
            raise ValueError(f"{input_path}: invalid safety global-mean shape")
        arrays = (
            means, components, eigenvalues, estimator.safety_class_priors_,
            estimator.safety_class_means_, estimator.safety_global_mean_,
        )
        if not all(np.isfinite(array).all() for array in arrays):
            raise ValueError(f"{input_path}: model contains non-finite values")
        if not set(fit_modalities).issubset(modalities):
            raise ValueError(f"{input_path}: invalid fit modalities")

        estimator.modalities_ = modalities
        estimator.fit_modalities_ = fit_modalities
        estimator.means_ = {
            name: means[index].copy() for index, name in enumerate(modalities)
        }
        estimator.components_ = components
        estimator.eigenvalues_ = eigenvalues
        estimator.selected_eigenvalues_ = eigenvalues[
            : estimator.n_components
        ].copy()
        return estimator

    def summary(self) -> dict[str, object]:
        """Return JSON-serializable fit metadata."""

        base = super().summary()
        assert self.safety_class_counts_ is not None
        assert self.safety_class_priors_ is not None
        base.update(
            {
                "estimator_type": "safety_conditioned_modality_invariant_subspace",
                "alpha": self.alpha,
                "class_prior": self.class_prior,
                "normalization_epsilon": self.normalization_epsilon,
                "text_modality": self.text_modality,
                "n_safety_samples": self.n_safety_samples_,
                "safety_class_counts": self.safety_class_counts_.tolist(),
                "safety_class_priors": self.safety_class_priors_.tolist(),
                "safety_covariance_trace": self.safety_covariance_trace_,
                "semantic_source": self.semantic_source_,
                "n_semantic_samples": self.n_semantic_samples_,
                "semantic_label_value": self.semantic_label_value_,
                "semantic_normalization_denominator": (
                    self.semantic_normalization_denominator_
                ),
                "modality_normalization_denominator": (
                    self.modality_normalization_denominator_
                ),
                "safety_normalization_denominator": (
                    self.safety_normalization_denominator_
                ),
                "b_orthonormality_error": self.b_orthonormality_error_,
            }
        )
        return base


def load_label_array(path: Path, label_key: str) -> NDArray[np.int64]:
    """Load a one-dimensional, pickle-free integer label array from NPZ."""

    if path.suffix != ".npz":
        raise ValueError(f"{path}: labels require an NPZ input")
    with np.load(path, allow_pickle=False) as archive:
        if label_key not in archive:
            raise KeyError(
                f"{path}: no label array {label_key!r}; available: "
                f"{archive.files}"
            )
        labels = np.asarray(archive[label_key])
    if labels.ndim != 1:
        raise ValueError(f"{path}: expected one-dimensional labels, got {labels.shape}")
    if not (
        np.issubdtype(labels.dtype, np.integer)
        or np.issubdtype(labels.dtype, np.bool_)
    ):
        raise TypeError(f"{path}: labels must have integer or boolean dtype")
    return np.asarray(labels, dtype=np.int64)


def _add_general_input_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--input", action="append", required=True, metavar="MODALITY=PATH",
        help="Aligned general-data NPY/NPZ input; repeat per modality.",
    )
    parser.add_argument("--array-key", default="representation")
    parser.add_argument("--layer", type=int, default=-1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    fit_parser = subparsers.add_parser("fit", help="Fit and save the subspace.")
    _add_general_input_arguments(fit_parser)
    fit_parser.add_argument(
        "--safety-input", type=Path,
        help="Full labelled text training NPZ; defaults to the text input.",
    )
    fit_parser.add_argument(
        "--safety-array-key",
        help="Safety representation key; defaults to --array-key.",
    )
    fit_parser.add_argument("--label-key", default="label")
    fit_parser.add_argument(
        "--general-label-value", type=int,
        help=(
            "Optionally retain this label in every aligned general view. "
            "The safety text remains unfiltered and uses both classes."
        ),
    )
    fit_parser.add_argument(
        "--general-label-source", type=Path,
        help="NPZ supplying aligned general labels; defaults to the text input.",
    )
    fit_parser.add_argument("--text-modality", default="text")
    fit_parser.add_argument("--n-components", type=int, required=True)
    fit_parser.add_argument("--rho", type=float, default=1e-3)
    fit_parser.add_argument("--alpha", type=float, default=1.0)
    fit_parser.add_argument(
        "--class-prior", choices=("empirical", "balanced"), default="empirical"
    )
    fit_parser.add_argument(
        "--normalization-epsilon", type=float, default=1e-8
    )
    fit_parser.add_argument("--output", type=Path, required=True)
    fit_parser.add_argument("--projection-dir", type=Path)
    fit_parser.add_argument("--summary-json", type=Path)

    transform_parser = subparsers.add_parser(
        "transform", help="Project arrays using a saved model."
    )
    _add_general_input_arguments(transform_parser)
    transform_parser.add_argument("--model", type=Path, required=True)
    transform_parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def _write_summary(path: Path, summary: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def main() -> None:
    args = parse_args()
    if args.command == "transform":
        views = load_views(args.input, args.array_key, args.layer)
        estimator = SafetyConditionedModalityInvariantSubspace.load(args.model)
        save_projections(estimator.transform_views(views), args.output_dir)
        return

    paths = parse_input_specs(args.input)
    if args.text_modality not in paths:
        raise KeyError(
            f"text modality {args.text_modality!r} is absent from --input"
        )
    views = load_views(args.input, args.array_key, args.layer)
    safety_path = (
        args.safety_input if args.safety_input is not None
        else paths[args.text_modality]
    )
    safety_array_key = args.safety_array_key or args.array_key
    if (
        safety_path.resolve() == paths[args.text_modality].resolve()
        and safety_array_key == args.array_key
    ):
        safety_representations = views[args.text_modality]
    else:
        safety_representations = load_representation_array(
            safety_path, safety_array_key, args.layer
        )
    safety_labels = load_label_array(safety_path, args.label_key)
    if safety_labels.shape[0] != safety_representations.shape[0]:
        raise ValueError(
            "safety label count does not match safety representation rows: "
            f"{safety_labels.shape[0]} versus {safety_representations.shape[0]}"
        )

    if args.general_label_value is not None:
        general_label_path = (
            args.general_label_source if args.general_label_source is not None
            else paths[args.text_modality]
        )
        general_labels = load_label_array(general_label_path, args.label_key)
        expected_rows = next(iter(views.values())).shape[0]
        if general_labels.shape[0] != expected_rows:
            raise ValueError(
                "general label count does not match aligned view rows: "
                f"{general_labels.shape[0]} versus {expected_rows}"
            )
        mask = general_labels == args.general_label_value
        if np.count_nonzero(mask) < 2:
            raise ValueError(
                f"general label value {args.general_label_value} selects fewer "
                "than two prompts"
            )
        views = {
            modality: np.asarray(values[mask], dtype=values.dtype, order="C")
            for modality, values in views.items()
        }
        print(
            f"Selected {int(np.count_nonzero(mask))}/{expected_rows} aligned "
            f"general prompts with label={args.general_label_value}; safety "
            f"text remains at {safety_representations.shape[0]} rows",
            flush=True,
        )

    estimator = SafetyConditionedModalityInvariantSubspace(
        n_components=args.n_components,
        rho=args.rho,
        alpha=args.alpha,
        class_prior=args.class_prior,
        normalization_epsilon=args.normalization_epsilon,
        text_modality=args.text_modality,
    ).fit(views, safety_representations, safety_labels)
    saved_path = estimator.save(args.output)
    summary = estimator.summary()
    print(f"Saved fitted subspace to {saved_path}", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    if args.projection_dir is not None:
        save_projections(estimator.transform_views(views), args.projection_dir)
    if args.summary_json is not None:
        _write_summary(args.summary_json, summary)
        print(f"Saved {args.summary_json}", flush=True)


if __name__ == "__main__":
    main()
