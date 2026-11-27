"""Week 1."""

def load_series(name):
    """Load one of the datasets in docs/datasets.md."""
    raise NotImplementedError


def walk_forward_splits(n, train_size, cal_size, test_size, step):
    """Yield (train_idx, cal_idx, test_idx) with no leakage."""
    raise NotImplementedError
