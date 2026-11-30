"""Shared test fixtures. Tests use tiny hand-made vectors: no model, no network, instant."""

import numpy as np
import pytest


@pytest.fixture
def toy():
    # Row 1 is row 0 doubled (same direction); row 3 is row 0 reversed (opposite).
    return np.array([
        [1.0, 2.0, 3.0],
        [2.0, 4.0, 6.0],
        [3.0, 2.0, 1.0],
        [-1.0, -2.0, -3.0],
    ])
