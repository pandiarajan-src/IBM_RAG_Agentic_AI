"""
EXERCISE 2 - Prove that normalised vectors really have length 1.

Run:  uv run python exercises/exercise2_verify_normalized.py
Solution: solutions/exercise2_verify_normalized.py

BACKGROUND
Normalising divides each vector by its own length, so every vector becomes an
arrow exactly 1 unit long. Cosine similarity relies on this: after normalising,
the plain dot product IS the cosine similarity.

YOUR TASK: write `lengths_after_normalising` so it returns the length of each
normalised row. If normalise() works, every number should be (almost) 1.0.
"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from similarity.metrics import norms, normalize


def lengths_after_normalising(matrix):
    unit_vectors = normalize(matrix)
    # TODO: return the L2 length of EVERY row of `unit_vectors`.
    # HINT 1: similarity.metrics already has a function called `norms`.
    # HINT 2: or do it from scratch: np.sqrt(np.sum(unit_vectors ** 2, axis=1))
    raise NotImplementedError("replace this line with your answer")


if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)            # fixed seed -> same numbers every run
    messy = rng.normal(size=(4, 768)) * [[1], [10], [100], [0.01]]  # wildly different sizes
    print("BEFORE normalising:", np.round(norms(messy), 3))

    lengths = lengths_after_normalising(messy)
    print("AFTER  normalising:", np.round(lengths, 6))
    assert np.allclose(lengths, 1.0), "every length should be 1.0"
    print("PASSED - exercise 2 complete!")
