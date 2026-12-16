"""The data-limited pools: fixed, nested, and the same in run_pipeline.py and run_brier_bounds.py."""

import ast
import os

import pytest
from datasets import Dataset

from preference.subsample import subsample_indices, subsample_pool

SRC = os.path.join(os.path.dirname(__file__), "..", "src")


def test_subsample_is_fixed_nested_and_sized():
    pool = Dataset.from_dict({"i": list(range(1000))})
    small, big = subsample_pool(pool, 100, 0), subsample_pool(pool, 400, 0)
    assert len(small) == 100 and len(big) == 400
    assert set(small["i"]) <= set(big["i"])  # nested
    assert small["i"] == subsample_pool(pool, 100, 0)["i"]  # deterministic
    assert small["i"] != subsample_pool(pool, 100, 1)["i"]  # seed matters
    assert subsample_pool(pool, None) is pool and subsample_pool(pool, 5000) is pool
    with pytest.raises(ValueError):
        subsample_indices(10, 0)


@pytest.mark.parametrize("script", ["run_pipeline.py", "run_brier_bounds.py"])
def test_scripts_subsample_right_after_loading(script):
    """Both scripts must apply the same subsample to the pool, or the Brier bound uses another S."""
    tree = ast.parse(open(os.path.join(SRC, script)).read())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", None) == "subsample_pool"]
    assert len(calls) == 1


def test_heldout_is_the_exact_complement():
    from preference.subsample import heldout_indices

    s = set(subsample_indices(1000, 300, 4))
    h = heldout_indices(1000, 300, 4)
    assert len(h) == 700 and not (s & set(h)) and s | set(h) == set(range(1000))
    assert h == sorted(h)


def test_reserve_is_disjoint_from_every_s_and_split_in_two():
    from preference.subsample import reserve_split, subsample_indices

    pool, reserve, seed = 1000, 100, 3
    rep, fresh = reserve_split(pool, reserve, seed)
    assert len(rep) == 50 and len(fresh) == 50 and not set(rep) & set(fresh)
    for n in (10, 300, pool - reserve):
        s = set(subsample_indices(pool, n, seed))
        assert not s & set(rep) and not s & set(fresh)
    assert reserve_split(pool, reserve, seed) == (rep, fresh)  # fixed
    assert reserve_split(pool, reserve, seed + 1) != (rep, fresh)  # depends on the seed


def test_reporting_heldout_uses_the_reserve():
    import project_certify as pc
    from preference.subsample import reserve_split

    cfg = {"n_train": 200, "subsample_seed": 1, "reserve": 100}
    assert pc.reporting_heldout(cfg, 1000, None) == reserve_split(1000, 100, 1)[0]
    assert len(pc.reporting_heldout(cfg, 1000, 20)) == 20
