"""
metrics.py - every similarity / distance metric in this lab, written two ways.

    FLAVOUR 1 - "by hand": plain Python loops. Slow, but you can SEE the maths.
    FLAVOUR 2 - "vectorised": numpy matrix maths. Fast, and what real systems use.

Both flavours must give the same answer. The tests in tests/ prove that.

ANALOGY - think of every vector as an ARROW drawn from the origin:
    * L2 distance    = the length of the string you'd need to join the two arrow TIPS.
    * dot product    = "how much do the arrows point the same way, scaled by how long they are".
    * cosine         = ONLY "do they point the same way?" - arrow length is ignored.

Vocabulary:
    similarity -> BIGGER number = MORE alike   (dot product, cosine similarity)
    distance   -> SMALLER number = MORE alike  (L2, dot distance, cosine distance)
"""

import math

import numpy as np


# =====================================================================================
# FLAVOUR 1: BY HAND (pure Python, one pair of vectors at a time)
# =====================================================================================

def l2_distance(a, b):
    """
    L2 (Euclidean) distance = straight-line distance between two points.

        L2(a, b) = sqrt( (a1-b1)^2 + (a2-b2)^2 + ... + (an-bn)^2 )

    Steps: subtract each pair of numbers -> square it (so negatives don't cancel
    positives) -> add them all up -> square root.
    Result is always >= 0. It is 0 only when a and b are identical.
    """
    # zip(a, b) walks both vectors together: (a1,b1), (a2,b2), ...
    squared_sum = sum((x - y) ** 2 for x, y in zip(a, b))
    return math.sqrt(squared_sum)


def dot_product(a, b):
    """
    Dot product = multiply matching numbers, then add them up.

        a . b = a1*b1 + a2*b2 + ... + an*bn

    Bigger => more similar. BUT it grows with vector LENGTH too: a long arrow
    pointing roughly your way can beat a short arrow pointing exactly your way.
    Not limited to -1..1 (unless the vectors are normalised, see below).
    """
    return sum(x * y for x, y in zip(a, b))


def dot_distance(a, b):
    """
    Dot product turned into a "distance" by flipping the sign.

    Why? Many search tools (and the 'smaller = closer' rule) only understand
    distances. Negating means the MOST similar pair gets the SMALLEST (most
    negative) number. Negative distances look odd but the ranking is correct.
    """
    return -dot_product(a, b)


def l2_norm(a):
    """
    L2 norm = the LENGTH (magnitude) of one vector = distance from the origin.

        ||a|| = sqrt( a1^2 + a2^2 + ... + an^2 )

    This is Pythagoras' theorem extended to n dimensions.
    """
    return math.sqrt(sum(x * x for x in a))


def cosine_similarity(a, b):
    """
    Cosine similarity = the cosine of the ANGLE between the two arrows.

        cos(a, b) = (a . b) / ( ||a|| * ||b|| )

    Dividing by both lengths removes the effect of length, leaving pure direction:
        +1 -> same direction (very similar)
         0 -> at right angles (unrelated)
        -1 -> opposite directions
    """
    norm_a, norm_b = l2_norm(a), l2_norm(b)
    if norm_a == 0 or norm_b == 0:
        # A zero-length arrow has no direction, so the angle is undefined.
        raise ValueError("cosine similarity is undefined for a zero vector")
    return dot_product(a, b) / (norm_a * norm_b)


def cosine_distance(a, b):
    """Cosine distance = 1 - cosine similarity. 0 = same direction, 2 = opposite."""
    return 1.0 - cosine_similarity(a, b)


def pairwise_matrix(vectors, fn):
    """
    Apply a two-vector function `fn` to EVERY pair in `vectors` -> an N x N table.

    table[i][j] = fn(vectors[i], vectors[j])

    All three metrics are symmetric: fn(a, b) == fn(b, a). So we only compute the
    upper triangle (j >= i) and mirror it - half the work. (This is the idea behind
    Exercise 1.)
    """
    n = len(vectors)
    table = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):  # j starts at i: skip the lower triangle
            value = fn(vectors[i], vectors[j])
            table[i, j] = value
            table[j, i] = value  # mirror into the lower triangle
    return table


# =====================================================================================
# FLAVOUR 2: VECTORISED (numpy - whole tables in one line, no Python loops)
# =====================================================================================

def as_matrix(x):
    """Make sure x is a 2-D float array: rows = vectors, columns = dimensions."""
    return np.atleast_2d(np.asarray(x, dtype=np.float64))


def norms(matrix):
    """
    L2 norm (length) of EVERY row at once.

    matrix ** 2          -> square each number
    np.sum(..., axis=1)  -> add up ACROSS each row (axis=1 means "along columns")
    np.sqrt(...)         -> square root
    Returns a 1-D array with one length per vector.
    """
    return np.sqrt(np.sum(as_matrix(matrix) ** 2, axis=1))


def normalize(matrix):
    """
    Scale every vector to length exactly 1 (a "unit vector"). Direction is kept.

    ANALOGY: shrink or stretch every arrow until they are all 1 cm long.
    reshape(-1, 1) turns the norms [n1, n2, n3] into a column so numpy can divide
    each ROW by its own norm ("broadcasting").
    """
    matrix = as_matrix(matrix)
    lengths = norms(matrix).reshape(-1, 1)
    if np.any(lengths == 0):
        raise ValueError("cannot normalise a zero vector")
    return matrix / lengths


def dot_matrix(left, right):
    """
    All dot products between every row of `left` and every row of `right`.

    `@` is matrix multiplication. (n x d) @ (d x m) = (n x m).
    `right.T` is the transpose (swap rows and columns) so the shapes line up.
    Entry [i, j] = dot( left[i], right[j] ).
    """
    return as_matrix(left) @ as_matrix(right).T


def cosine_matrix(left, right):
    """
    Cosine similarity between every pair. KEY TRICK: normalise first, then it is
    just a dot product, because the "divide by lengths" step is already done.
    """
    return normalize(left) @ normalize(right).T


def l2_matrix(left, right):
    """
    L2 distance between every pair, without Python loops.

    Uses the identity   ||a - b||^2 = ||a||^2 + ||b||^2 - 2 (a . b)
    so we can reuse one fast matrix multiplication for the cross term.
    """
    left, right = as_matrix(left), as_matrix(right)
    left_sq = np.sum(left ** 2, axis=1).reshape(-1, 1)   # column  (n x 1)
    right_sq = np.sum(right ** 2, axis=1).reshape(1, -1)  # row     (1 x m)
    squared = left_sq + right_sq - 2.0 * (left @ right.T)
    # Floating-point rounding can leave tiny negatives like -1e-16 -> clip to 0
    # so sqrt() never sees a negative number.
    return np.sqrt(np.clip(squared, 0.0, None))


# =====================================================================================
# SEARCH: turn a score table into a ranking
# =====================================================================================

# name -> (function that scores query rows vs document rows, is a BIGGER score better?)
METRICS = {
    "l2": (l2_matrix, False),          # distance: smaller is better
    "dot": (dot_matrix, True),         # similarity: bigger is better
    "cosine": (cosine_matrix, True),   # similarity: bigger is better
}


def search(query_vector, doc_matrix, metric="cosine", k=3):
    """
    Return the top-k most similar documents as a list of (doc_index, score).

    This is brute-force search: score the query against EVERY document, sort, and
    keep the best k. Simple and exact; production systems use smarter indexes
    (see PRODUCTION.md).
    """
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; choose from {sorted(METRICS)}")
    score_fn, bigger_is_better = METRICS[metric]

    scores = score_fn(query_vector, doc_matrix)[0]  # [0] -> our single query's row
    order = np.argsort(scores)                      # argsort sorts SMALL -> BIG
    if bigger_is_better:
        order = order[::-1]                         # flip so the biggest is first
    return [(int(i), float(scores[i])) for i in order[:k]]
