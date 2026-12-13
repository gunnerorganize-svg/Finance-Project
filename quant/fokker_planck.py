"""Fokker-Planck PDF evolution for dX = mu(x) dt + sigma dW.

With `barrier` set, the boundary is absorbing, so the surviving mass at time t is
P(running max < barrier). That is the honest link between a diffusion and
"probability the high of day stays below a level"."""
from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def solve_fokker_planck(x, t, p0, sigma, drift=None, barrier=None):
    """Crank-Nicolson solve on grid x for times t (uniform). Returns p[t, x]."""
    x = np.asarray(x, float)
    dx = x[1] - x[0]
    dt = t[1] - t[0]
    mu = np.zeros_like(x) if drift is None else np.asarray(drift(x), float)
    D = 0.5 * sigma**2
    n = len(x)
    # L p = -d/dx(mu p) + D d2p/dx2 (central differences)
    main = np.full(n, -2 * D / dx**2)
    upper = D / dx**2 - mu[1:] / (2 * dx)
    lower = D / dx**2 + mu[:-1] / (2 * dx)
    L = sparse.diags([lower, main, upper], [-1, 0, 1], format="csc")
    eye = sparse.identity(n, format="csc")
    A = splu((eye - 0.5 * dt * L).tocsc())
    B = (eye + 0.5 * dt * L).tocsr()
    dead = np.zeros(n, bool)
    dead[[0, -1]] = True
    if barrier is not None:
        dead |= x >= barrier
    p = np.where(dead, 0.0, np.asarray(p0, float))
    out = np.empty((len(t), n))
    out[0] = p
    for i in range(1, len(t)):
        p = A.solve(B @ p)
        p[dead] = 0.0
        out[i] = p
    return out


def survival(p, x):
    """Total probability mass at each time (P(not yet absorbed))."""
    return np.trapezoid(p, x, axis=1)


def max_quantile(sigma_T, q):
    """q-quantile of the running max of driftless BM over a horizon with total
    stdev sigma_T: P(max <= a) = 2 Phi(a / sigma_T) - 1."""
    from scipy.stats import norm
    return sigma_T * norm.ppf((1 + np.asarray(q)) / 2)
