import numpy as np
from conformalts import metrics as m

def test_coverage():
    assert m.coverage(np.array([1, 2, 3, 4]), np.array([0, 0, 0, 0]), np.array([2, 2, 2, 2])) == 0.5

def test_mean_width():
    assert m.mean_width(np.array([0, 1]), np.array([2, 4])) == 2.5

def test_pinball_median_is_half_abs_error():
    y = np.array([1.0, 3.0]); q = np.array([2.0, 2.0])
    assert abs(m.pinball_loss(y, q, 0.5) - 0.5) < 1e-9

# TODO (Week 1): add a test for interval_score using a hand-computed example.
