"""Shared helpers. Run from the repo root: python -m pytest tests"""
import os
import random
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

GROUP = "agents.Group004"


def import_or_skip(module, names=()):
    """Import `module` (and check `names` exist) or skip with the real error."""
    import importlib
    try:
        mod = importlib.import_module(module)
    except Exception as e:  # noqa: BLE001 - we want the reason in the skip text
        pytest.skip(f"{module} does not import: {type(e).__name__}: {e}")
    for n in names:
        if not hasattr(mod, n):
            pytest.skip(f"{module} has no {n} yet")
    return mod


def random_game_moves(n, rng):
    """A random order of all n*n cells (a full random game, ends at the first win)."""
    cells = [(r, c) for r in range(n) for c in range(n)]
    rng.shuffle(cells)
    return cells


@pytest.fixture
def rng():
    return random.Random(12345)
