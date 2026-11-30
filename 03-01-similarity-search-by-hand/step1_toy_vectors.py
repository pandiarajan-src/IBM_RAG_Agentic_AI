"""
STEP 1 - Build intuition with tiny 2-D vectors (no models, no downloads).

Run:  uv run python step1_toy_vectors.py

Real embeddings have hundreds of dimensions (768 here) - impossible to picture. Here we use 2-D
vectors (points on a sheet of paper) so you can check every number yourself.
Everything we learn here works identically in 768 dimensions.

THE BIG IDEA: the three metrics can DISAGREE, because they measure different things.
"""

from similarity.metrics import cosine_similarity, dot_product, l2_distance

# Picture each vector as an arrow from the origin (0, 0).
#
#     y
#     ^
#   3 |  C (0,3)
#     |
#   2 |
#     |
#   1 |
#     +--A(1,0)--B(3,0)--->  x      A and B point the SAME way; B is 3x longer.
#                                   C points at right angles (straight up).
vectors = {
    "A": [1.0, 0.0],  # short arrow pointing right
    "B": [3.0, 0.0],  # long arrow pointing right (same direction as A)
    "C": [0.0, 3.0],  # long arrow pointing up   (different direction)
}

print("Vectors:", vectors)
print()


def show(first, second):
    """Print all three metrics for one pair of arrows."""
    a, b = vectors[first], vectors[second]
    print(f"{first} vs {second}:")
    print(f"   L2 distance        = {l2_distance(a, b):6.3f}   (smaller = closer)")
    print(f"   dot product        = {dot_product(a, b):6.3f}   (bigger  = more similar)")
    print(f"   cosine similarity  = {cosine_similarity(a, b):6.3f}   (bigger  = more similar, max 1)")
    print()


show("A", "B")   # same direction, different length
show("A", "C")   # different direction
show("B", "C")   # different direction, both long

print("=" * 70)
print("WHAT TO NOTICE")
print("=" * 70)
print(
    """
1. A vs B point the SAME way, yet L2 says they are 2.0 apart (they are not at
   the same spot). Cosine says 1.0 = PERFECT match. Cosine ignores length.

2. The dot product of A.B is 3.0 but B.C is 0.0: perpendicular arrows score 0
   no matter how long they are.

3. TRY IT: change B to [30.0, 0.0] and re-run. L2 explodes and the dot product
   jumps to 30, but cosine(A, B) is STILL 1.0. In text search, 'length' often
   just reflects things like sentence length - usually NOT what we mean by
   "similar" - which is why cosine is the most popular choice.

4. The catch: if you NORMALISE vectors (make all lengths 1), then dot product
   and cosine similarity become the SAME number, and L2 distance ranks things
   in the same order too. Step 2 shows this.
"""
)
