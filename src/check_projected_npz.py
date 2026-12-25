#!/usr/bin/env python3

import sys

import numpy as np

feature_dims = set()
for path in sys.argv[1:]:
    with np.load(path, allow_pickle=True) as data:
        if "representation" not in data or "label" not in data:
            raise ValueError(f"{path} must contain 'representation' and 'label'")
        representation = np.asarray(data["representation"])
        label = np.asarray(data["label"])

    if representation.ndim == 2:
        sample_count, feature_dim = representation.shape
    elif representation.ndim == 3:
        _, sample_count, feature_dim = representation.shape
    else:
        raise ValueError(
            f"{path}: representation must have shape (N,D) or (L,N,D), "
            f"got {representation.shape}"
        )
    if label.ndim != 1 or len(label) != sample_count:
        raise ValueError(
            f"{path}: label shape {label.shape} does not match {sample_count} samples"
        )
    feature_dims.add(feature_dim)
    print(f"Validated {path}: representation={representation.shape}, label={label.shape}")

if len(feature_dims) != 1:
    raise ValueError(f"All train/test feature dimensions must match, got {feature_dims}")
