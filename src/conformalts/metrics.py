"""Week 1. Implement with NumPy."""

def coverage(y, lo, hi):
    """Fraction of y inside [lo, hi]."""
    raise NotImplementedError


def mean_width(lo, hi):
    """Average interval width."""
    raise NotImplementedError


def interval_score(y, lo, hi, alpha):
    """Winkler interval score (lower is better). See docs/metrics.md."""
    raise NotImplementedError


def pinball_loss(y, q_pred, tau):
    """Quantile (pinball) loss at level tau."""
    raise NotImplementedError


def rolling_coverage(y, lo, hi, window=200):
    """Coverage over a sliding window."""
    raise NotImplementedError
