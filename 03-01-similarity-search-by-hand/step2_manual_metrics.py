"""
STEP 2 - Compute every metric BY HAND on a small table, then check the shortcut.

Run:  uv run python step2_manual_metrics.py

We take four 3-D vectors and build the N x N "who is close to whom" tables:
   (a) with slow Python loops (you can read every step in similarity/metrics.py)
   (b) with fast numpy matrix maths
and prove both give the same answer.
"""

import numpy as np

from similarity import metrics

# Four vectors with 3 numbers each. Think of them as 4 documents with 3 features.
vectors = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 4.0, 6.0],    # same direction as row 0, but exactly 2x longer!
    [3.0, 2.0, 1.0],
    [-1.0, -2.0, -3.0], # exact OPPOSITE of row 0
])
np.set_printoptions(precision=3, suppress=True)  # print numbers tidily

# ------------------------------------------------------------------ 1. L2 distance
print("1) L2 DISTANCE table (smaller = closer; diagonal is 0: a vector vs itself)")
l2_loops = metrics.pairwise_matrix(vectors, metrics.l2_distance)     # by hand
l2_fast = metrics.l2_matrix(vectors, vectors)                        # numpy
print(l2_loops)
print("   loops == numpy ?", np.allclose(l2_loops, l2_fast), "\n")

# --------------------------------------------------------------- 2. Dot product
print("2) DOT PRODUCT table (bigger = more similar; diagonal is NOT 0)")
dot_loops = metrics.pairwise_matrix(vectors, metrics.dot_product)
dot_fast = metrics.dot_matrix(vectors, vectors)                      # vectors @ vectors.T
print(dot_loops)
print("   loops == numpy ?", np.allclose(dot_loops, dot_fast), "\n")

# ------------------------------------------------------- 3. Cosine (two routes)
print("3) COSINE SIMILARITY table (bigger = more similar; range -1 .. +1)")
cos_loops = metrics.pairwise_matrix(vectors, metrics.cosine_similarity)
cos_fast = metrics.cosine_matrix(vectors, vectors)
print(cos_loops)
print("   loops == numpy ?", np.allclose(cos_loops, cos_fast), "\n")

# ------------------------------------------------ 4. Normalisation = the shortcut
print("4) THE SHORTCUT: normalise first, then cosine is just a dot product")
unit = metrics.normalize(vectors)
print("   lengths after normalising:", metrics.norms(unit), "(all 1.0)")
print("   unit @ unit.T == cosine table ?", np.allclose(unit @ unit.T, cos_fast), "\n")

# ------------------------------------------------------------ 5. Read the results
print("5) READ THE RESULTS")
print(f"   Row 0 vs row 1 (same direction, 2x longer): cosine = {cos_fast[0, 1]:.3f}  -> identical direction")
print(f"   ...but L2 distance = {l2_fast[0, 1]:.3f} and dot = {dot_fast[0, 1]:.1f}: length mattered there.")
print(f"   Row 0 vs row 3 (opposite): cosine = {cos_fast[0, 3]:.3f} -> pointing opposite ways")
print()
print("   Cosine DISTANCE = 1 - similarity:")
print(1 - cos_fast)
print("   Dot DISTANCE = -dot (flip sign so smaller = closer):")
print(-dot_fast)
