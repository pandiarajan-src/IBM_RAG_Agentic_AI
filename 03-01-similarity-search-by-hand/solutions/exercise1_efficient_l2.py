"""SOLUTION to Exercise 1 - run with: uv run python solutions/exercise1_efficient_l2.py"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from similarity.metrics import l2_distance


def l2_table_efficient(vectors):
    n = len(vectors)
    table = np.zeros((n, n))   # zeros already cover the diagonal (distance to self = 0)
    calls = 0

    for i in range(n):
        for j in range(n):
            if j > i:  # upper triangle only: each unordered pair is visited ONCE
                value = l2_distance(vectors[i], vectors[j])
                calls += 1
                table[i, j] = value
                table[j, i] = value  # mirror: distance(a, b) == distance(b, a)

    return table, calls


if __name__ == "__main__":
    data = [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [0.0, 1.0]]
    table, calls = l2_table_efficient(data)
    print(np.round(table, 3))
    print("calculations used:", calls, "(naive way: 16)")
