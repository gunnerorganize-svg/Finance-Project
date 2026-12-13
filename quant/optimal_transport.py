"""1-D Wasserstein-2 distance and McCann displacement interpolation."""
from __future__ import annotations

import numpy as np
from scipy.stats import gaussian_kde

_U = (np.arange(2000) + 0.5) / 2000


def quantiles(samples, u=_U):
    return np.quantile(np.asarray(samples, float), u)


def wasserstein2(a, b):
    """W2 between two empirical distributions (1-D: L2 distance of quantile fns)."""
    return float(np.sqrt(np.mean((quantiles(a) - quantiles(b)) ** 2)))


def geodesic_samples(a, b, t):
    """Points distributed as the W2 geodesic mu_t between a (t=0) and b (t=1)."""
    return (1 - t) * quantiles(a) + t * quantiles(b)


def geodesic_density(a, b, t, grid):
    return gaussian_kde(geodesic_samples(a, b, t))(grid)
