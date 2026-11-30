"""The SOLUTIONS must pass their own checks, so students can trust them."""

import importlib.util
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent


def load(name):
    """Import a solution file by path (the folder name isn't a Python package)."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "solutions" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_exercise1_uses_half_the_work_and_is_correct():
    mod = load("exercise1_efficient_l2")
    data = [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [0.0, 1.0]]
    table, calls = mod.l2_table_efficient(data)
    assert calls == 6
    assert table[0, 1] == 5.0 and np.allclose(table, table.T)


def test_exercise2_lengths_are_one():
    mod = load("exercise2_verify_normalized")
    lengths = mod.lengths_after_normalising(np.random.default_rng(0).normal(size=(4, 768)) * 50)
    assert np.allclose(lengths, 1.0)


def test_exercise3_picks_matching_direction_not_longest():
    mod = load("exercise3_query_search")
    docs = np.array([[1.0, 0.1], [0.1, 1.0], [-1.0, 0.0]])
    assert mod.best_document(np.array([[0.2, 50.0]]), docs) == 1
    # Long decoy in the wrong direction must not win:
    docs2 = np.array([[1.0, 0.0], [90.0, 80.0]])
    assert mod.best_document(np.array([[1.0, 0.0]]), docs2) == 0
