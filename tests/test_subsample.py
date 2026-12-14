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
