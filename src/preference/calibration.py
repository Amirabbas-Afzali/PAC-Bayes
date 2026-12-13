"""Unlabelled calibration prompts X_cal: same generator as S, disjoint from S and from the test set.

Lamb et al. use the whole training pool as S and keep the test split for testing, so X_cal must come
from elsewhere. Only Aegis 2.0 has a spare split (validation). For the others there is no choice yet
that leaves both S and the test set intact; see CALIBRATION_SOURCES.
"""

import numpy as np
from datasets import load_dataset

from utils.data import AEGIS, _not_redacted, _not_too_long

CALIBRATION_SOURCES = {
    AEGIS: "validation",  # same generator (Mistral-7B-v0.1) and filters as Lamb's train/test
}


def load_calibration(dataset_name: str, n: int | None = None, seed: int = 0):
    """The calibration rows (labels present in the data but never read), at most n of them."""
    if dataset_name not in CALIBRATION_SOURCES:
        raise NotImplementedError(
            f"No calibration split decided for {dataset_name}; Lamb et al. use all of its "
            "training pool as S. Decide where X_cal comes from first."
        )
    ds = load_dataset(dataset_name, split=CALIBRATION_SOURCES[dataset_name])
    ds = ds.filter(lambda ex: _not_redacted(ex) and _not_too_long(ex))
    if n is not None and n < len(ds):
        idx = np.random.default_rng(seed).choice(len(ds), size=n, replace=False)
        ds = ds.select(sorted(idx.tolist()))
    return ds
