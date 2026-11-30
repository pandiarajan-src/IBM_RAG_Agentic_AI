"""SOLUTION to Exercise 2 - run with: uv run python solutions/exercise2_verify_normalized.py"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from similarity.metrics import norms, normalize


def lengths_after_normalising(matrix):
    unit_vectors = normalize(matrix)
    # The length of a vector is its L2 norm. Square, sum along each row, square-root.
    return np.sqrt(np.sum(unit_vectors ** 2, axis=1))   # same as norms(unit_vectors)


if __name__ == "__main__":
    rng = np.random.default_rng(seed=0)
    messy = rng.normal(size=(4, 768)) * [[1], [10], [100], [0.01]]
    print("BEFORE normalising:", np.round(norms(messy), 3))
    print("AFTER  normalising:", np.round(lengths_after_normalising(messy), 6))
