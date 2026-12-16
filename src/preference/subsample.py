"""A smaller training pool S for the data-limited setting: a fixed random subset of Lamb's pool.

The subset depends only on (pool size, n, subsample_seed), never on labels or a trained model, so the
bound on it is an ordinary bound for a sample of size n from D. Nested: with one seed, the subset of
size n is contained in the subset of any larger size, so runs at different n share examples.
The test set and the calibration prompts are untouched.
"""

import numpy as np


def subsample_indices(pool_size: int, n: int, seed: int = 0) -> list[int]:
    if not 0 < n <= pool_size:
        raise ValueError(f"n must be in [1, {pool_size}], got {n}")
    perm = np.random.default_rng(seed).permutation(pool_size)
    return sorted(perm[:n].tolist())


def subsample_pool(pool, n: int | None, seed: int = 0):
    """The first n of a seeded permutation of the pool (in pool order), or the pool if n is None."""
    if n is None or n >= len(pool):
        return pool
    return pool.select(subsample_indices(len(pool), n, seed))


def heldout_indices(pool_size: int, n: int, seed: int = 0) -> list[int]:
    """The pool examples NOT in subsample_indices(pool_size, n, seed): an independent sample from
    the same distribution as S, of size pool_size - n, for checking a certificate."""
    chosen = set(subsample_indices(pool_size, n, seed))
    return [i for i in range(pool_size) if i not in chosen]


def reserve_split(pool_size: int, reserve: int, seed: int = 0) -> tuple[list[int], list[int]]:
    """A fixed reserve at the tail of the same seeded permutation that subsample_indices takes S from
    (its first n). Returns (reporting, fresh): the first half is labelled held-out data for reporting,
    the second half unlabelled prompts for the disagreement bound. Disjoint from S for every
    n <= pool_size - reserve, and the same for every n, so an n-sweep shares them."""
    if not 0 < reserve < pool_size:
        raise ValueError(f"reserve must be in [1, {pool_size - 1}], got {reserve}")
    perm = np.random.default_rng(seed).permutation(pool_size)
    tail = perm[pool_size - reserve:]
    half = reserve // 2
    return sorted(tail[:half].tolist()), sorted(tail[half:].tolist())
