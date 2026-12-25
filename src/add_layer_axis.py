#!/usr/bin/env python3

import sys

import numpy as np

source, destination = sys.argv[1:]
with np.load(source, allow_pickle=True) as data:
    payload = {key: data[key] for key in data.files}

representation = np.asarray(payload["representation"])
if representation.ndim == 2:
    representation = representation[np.newaxis, :, :]
elif representation.ndim != 3:
    raise ValueError(f"Unsupported representation shape in {source}: {representation.shape}")
payload["representation"] = representation
np.savez_compressed(destination, **payload)
print(f"Staged {source} -> {destination}: {representation.shape}")
