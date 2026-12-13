"""Kyle's lambda (price impact per unit signed flow) and a univariate
exponential Hawkes process (simulation + maximum likelihood)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def tick_rule_sign(prices):
    """+1 / -1 trade sign from price changes; zero changes inherit the last sign."""
    d = np.sign(np.diff(np.asarray(prices, float), prepend=np.nan))
    s = pd.Series(np.where(d == 0, np.nan, d)).ffill().fillna(1.0)
    return s.to_numpy()


def kyle_lambda(dprice, signed_volume, window=30):
    """Rolling OLS slope of price change on signed volume (with intercept)."""
    dp = pd.Series(np.asarray(dprice, float))
    q = pd.Series(np.asarray(signed_volume, float))
    cov = dp.rolling(window).cov(q)
    var = q.rolling(window).var()
    return (cov / var).to_numpy()


def simulate_hawkes(mu, alpha, beta, T, seed=None):
    """Ogata thinning. Intensity: mu + alpha*beta*sum exp(-beta (t - t_i)).
    alpha is the branching ratio (must be < 1 for stationarity)."""
    rng = np.random.default_rng(seed)
    t, excite, events = 0.0, 0.0, []
    while True:
        lam_bar = mu + excite
        w = rng.exponential(1.0 / lam_bar)
        t += w
        if t > T:
            break
        excite *= np.exp(-beta * w)
        if rng.uniform() * lam_bar <= mu + excite:
            events.append(t)
            excite += alpha * beta
    return np.array(events)


def hawkes_intensity(events, grid, mu, alpha, beta):
    lam = np.full(len(grid), mu, float)
    for ti in events:
        m = grid >= ti
        lam[m] += alpha * beta * np.exp(-beta * (grid[m] - ti))
    return lam


def hawkes_loglik(params, events, T):
    mu, alpha, beta = params
    ev = np.asarray(events)
    A = np.zeros(len(ev))
    for i in range(1, len(ev)):
        A[i] = np.exp(-beta * (ev[i] - ev[i - 1])) * (1.0 + A[i - 1])
    lam = mu + alpha * beta * A
    comp = mu * T + alpha * np.sum(1.0 - np.exp(-beta * (T - ev)))
    return np.sum(np.log(lam)) - comp


def fit_hawkes(events, T):
    events = np.asarray(events)
    x0 = [0.5 * len(events) / T, 0.5, 1.0]
    res = minimize(lambda p: -hawkes_loglik(p, events, T), x0, method="L-BFGS-B",
                   bounds=[(1e-8, None), (1e-6, 0.999), (1e-4, None)])
    mu, alpha, beta = res.x
    return {"mu": mu, "alpha": alpha, "beta": beta, "branching_ratio": alpha,
            "loglik": -res.fun, "converged": bool(res.success)}
