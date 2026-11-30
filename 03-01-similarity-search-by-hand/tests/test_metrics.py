"""
Tests for similarity/metrics.py.

Three kinds of test, from simplest to strongest:
  1. KNOWN ANSWERS      - maths you can do on paper (3-4-5 triangle...).
  2. PROPERTIES         - rules that must always hold (symmetry, range, ...).
  3. CROSS-CHECK        - our code must match scipy, a trusted library.
Run:  uv run pytest -v
"""

import numpy as np
import pytest
from scipy.spatial.distance import cdist

from similarity import metrics


# ----------------------------------------------------------- 1. known answers
def test_l2_345_triangle():
    assert metrics.l2_distance([0, 0], [3, 4]) == 5.0


def test_dot_product_by_hand():
    assert metrics.dot_product([1, 2, 3], [4, 5, 6]) == 32  # 4 + 10 + 18


def test_norm_345():
    assert metrics.l2_norm([3, 4]) == 5.0


def test_cosine_same_direction_ignores_length():
    assert metrics.cosine_similarity([1, 0], [30, 0]) == pytest.approx(1.0)


def test_cosine_perpendicular_is_zero():
    assert metrics.cosine_similarity([1, 0], [0, 5]) == pytest.approx(0.0)


def test_cosine_opposite_is_minus_one():
    assert metrics.cosine_similarity([1, 2], [-1, -2]) == pytest.approx(-1.0)


def test_cosine_distance_of_identical_vectors_is_zero():
    assert metrics.cosine_distance([1, 2, 3], [1, 2, 3]) == pytest.approx(0.0)


def test_dot_distance_is_negative_dot():
    assert metrics.dot_distance([1, 2], [3, 4]) == -11


def test_cosine_of_zero_vector_raises():
    with pytest.raises(ValueError):
        metrics.cosine_similarity([0, 0], [1, 1])


# ------------------------------------------------------------- 2. properties
def test_symmetry(toy):
    for fn in (metrics.l2_distance, metrics.dot_product, metrics.cosine_similarity):
        assert fn(toy[0], toy[2]) == pytest.approx(fn(toy[2], toy[0]))


def test_l2_to_self_is_zero(toy):
    assert metrics.l2_distance(toy[0], toy[0]) == 0.0


def test_dot_to_self_is_not_zero(toy):
    assert metrics.dot_product(toy[0], toy[0]) == 14.0  # 1 + 4 + 9


def test_cosine_always_between_minus_one_and_one():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = rng.normal(size=8), rng.normal(size=8)
        assert -1.0 - 1e-9 <= metrics.cosine_similarity(a, b) <= 1.0 + 1e-9


def test_normalised_vectors_have_length_one(toy):
    assert np.allclose(metrics.norms(metrics.normalize(toy)), 1.0)


def test_normalize_zero_vector_raises():
    with pytest.raises(ValueError):
        metrics.normalize([[0.0, 0.0]])


def test_dot_of_normalised_equals_cosine(toy):
    unit = metrics.normalize(toy)
    assert np.allclose(unit @ unit.T, metrics.cosine_matrix(toy, toy))


# ---------------------------------------------- 3. loops == numpy == scipy
def test_pairwise_loops_match_vectorised_l2(toy):
    assert np.allclose(metrics.pairwise_matrix(toy, metrics.l2_distance), metrics.l2_matrix(toy, toy))


def test_pairwise_loops_match_vectorised_dot(toy):
    assert np.allclose(metrics.pairwise_matrix(toy, metrics.dot_product), metrics.dot_matrix(toy, toy))


def test_pairwise_loops_match_vectorised_cosine(toy):
    assert np.allclose(metrics.pairwise_matrix(toy, metrics.cosine_similarity), metrics.cosine_matrix(toy, toy))


def test_l2_matches_scipy():
    rng = np.random.default_rng(2)
    a, b = rng.normal(size=(5, 768)), rng.normal(size=(7, 768))  # 768 = nomic-embed-text size
    assert np.allclose(metrics.l2_matrix(a, b), cdist(a, b, "euclidean"))


def test_cosine_distance_matches_scipy():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(5, 768)), rng.normal(size=(7, 768))
    assert np.allclose(1 - metrics.cosine_matrix(a, b), cdist(a, b, "cosine"))


def test_l2_matrix_never_returns_nan_for_identical_rows():
    v = np.random.default_rng(4).normal(size=(3, 768))
    assert not np.isnan(metrics.l2_matrix(v, v)).any()


# --------------------------------------------------------------- 4. search
def test_search_cosine_finds_same_direction_despite_length():
    docs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert metrics.search([[100.0, 1.0]], docs, "cosine", k=1)[0][0] == 0


def test_search_l2_prefers_smallest_distance():
    docs = np.array([[0.0, 0.0], [10.0, 10.0]])
    assert metrics.search([[1.0, 1.0]], docs, "l2", k=1)[0][0] == 0


def test_search_returns_k_results_sorted_best_first():
    docs = np.array([[1.0, 0.0], [0.7, 0.7], [0.0, 1.0]])
    result = metrics.search([[1.0, 0.0]], docs, "cosine", k=3)
    assert [i for i, _ in result] == [0, 1, 2]
    scores = [s for _, s in result]
    assert scores == sorted(scores, reverse=True)


def test_search_unknown_metric_raises():
    with pytest.raises(ValueError):
        metrics.search([[1.0, 0.0]], np.eye(2), "manhattan")


def test_dot_product_is_fooled_by_length_but_cosine_is_not():
    """The big lesson of the lab: a long, slightly-off arrow beats a short, perfect one on dot."""
    docs = np.array([[1.0, 0.0],      # perfect direction match, short
                     [50.0, 30.0]])   # roughly the same way, but very long
    query = [[1.0, 0.0]]
    assert metrics.search(query, docs, "dot", k=1)[0][0] == 1      # dot picks the long one
    assert metrics.search(query, docs, "cosine", k=1)[0][0] == 0   # cosine picks the true match
