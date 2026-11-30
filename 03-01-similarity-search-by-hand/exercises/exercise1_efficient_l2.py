"""
EXERCISE 1 - Make the L2 table cheaper to build.

Run:  uv run python exercises/exercise1_efficient_l2.py
Stuck? Peek at solutions/exercise1_efficient_l2.py (try for 10 minutes first!).

THE PROBLEM
A naive loop computes all N x N distances. That wastes work in two ways:
  (a) distance(a, a) is ALWAYS 0 - no need to calculate it.
  (b) distance(a, b) == distance(b, a) - calculate once, copy to the mirror cell.
For 4 vectors the naive way does 16 calculations; the smart way needs only 6.

YOUR TASK: fill in the TODO below so that each distance is computed at most once.
"""

import pathlib
import sys

# Lets `from similarity...` work when you run this file from the exercises/ (or solutions/) folder:
# we add the lab's top folder to Python's import search path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import numpy as np

from similarity.metrics import l2_distance


def l2_table_efficient(vectors):
    n = len(vectors)
    table = np.zeros((n, n))   # starts as all zeros, so the diagonal is already right (a)
    calls = 0                  # we count calculations so you can check your saving

    for i in range(n):
        for j in range(n):
            # TODO: only compute when j is ABOVE the diagonal (j > i), using
            #       l2_distance(vectors[i], vectors[j]), and add 1 to `calls`.
            #       Then ALSO store the same value in table[j, i] (the mirror cell).
            # HINT: you only need an `if j > i:` block with ~3 lines inside.
            pass

    return table, calls


# ---------------------------------------------------------------- self-check
if __name__ == "__main__":
    data = [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [0.0, 1.0]]
    table, calls = l2_table_efficient(data)
    print(np.round(table, 3))
    print("calculations used:", calls)

    assert calls == 6, f"expected 6 calculations (4*3/2), you used {calls}"
    assert table[0, 1] == 5.0 and table[1, 0] == 5.0, "distance (0,0)->(3,4) must be 5 in both cells"
    assert np.allclose(table, table.T), "table must be symmetric"
    assert np.all(np.diag(table) == 0), "diagonal must be 0"
    print("PASSED - exercise 1 complete!")
