"""Weeks 1-3. Implement from the papers."""

def split_conformal(cal_residuals, y_pred, alpha):
    """Week 1. Return (lo, hi). Mind the (n+1) correction."""
    raise NotImplementedError


def cqr(q_lo_cal, q_hi_cal, y_cal, q_lo_test, q_hi_test, alpha):
    """Week 2. Romano et al. 2019."""
    raise NotImplementedError


def aci(y, y_pred, alpha, gamma, window):
    """Week 3. Gibbs and Candes 2021. Online update of alpha_t."""
    raise NotImplementedError


def enbpi(X_train, y_train, X_test, y_test, fit_fn, B, alpha):
    """Week 3. Xu and Xie 2021."""
    raise NotImplementedError
