"""GARCH(1,1) by maximum likelihood, multi-step variance forecasts, Wilder ATR."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _filter(r, mu, omega, alpha, beta):
    e = r - mu
    h = np.empty_like(r)
    h[0] = np.var(r)
    for t in range(1, len(r)):
        h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
    return e, h


def fit_garch11(returns):
    """Fit r_t = mu + e_t, h_t = omega + alpha e_{t-1}^2 + beta h_{t-1}.

    `returns` are plain decimal returns; fitting is done in percent for
    numerical stability and results are converted back to decimal units.
    """
    r = np.asarray(returns, float) * 100.0
    var = np.var(r)

    def nll(p):
        mu, omega, alpha, beta = p
        if alpha + beta >= 0.9999:
            return 1e10
        _, h = _filter(r, mu, omega, alpha, beta)
        e = r - mu
        return 0.5 * np.sum(np.log(2 * np.pi * h) + e * e / h)

    x0 = [r.mean(), 0.05 * var, 0.08, 0.90]
    bounds = [(None, None), (1e-8, 10 * var), (1e-6, 0.5), (1e-6, 0.9999)]
    res = minimize(nll, x0, method="L-BFGS-B", bounds=bounds)
    mu, omega, alpha, beta = res.x
    e, h = _filter(r, mu, omega, alpha, beta)
    h_next = omega + alpha * e[-1] ** 2 + beta * h[-1]
    return {
        "mu": mu / 100, "omega": omega / 1e4, "alpha": alpha, "beta": beta,
        "persistence": alpha + beta,
        "long_run_vol": float(np.sqrt(omega / max(1 - alpha - beta, 1e-12)) / 100),
        "cond_vol": np.sqrt(h) / 100, "next_vol": float(np.sqrt(h_next) / 100),
        "loglik": -res.fun, "converged": bool(res.success),
    }


def garch_filter(returns, params):
    """Run fitted params over new data. Returns the one-step-ahead vol forecast
    for each day: element t uses information through t-1 only."""
    r = np.asarray(returns, float)
    mu, omega, a, b = params["mu"], params["omega"], params["alpha"], params["beta"]
    h = np.empty(len(r) + 1)
    h[0] = omega / max(1 - a - b, 1e-12)
    for t in range(len(r)):
        h[t + 1] = omega + a * (r[t] - mu) ** 2 + b * h[t]
    return np.sqrt(h[:-1]), float(np.sqrt(h[-1]))


def garch_forecast_cone(params, horizon, z=2.0):
    """Per-step variance forecast and cumulative +/- z sigma cone."""
    a, b, omega = params["alpha"], params["beta"], params["omega"]
    lr = omega / max(1 - a - b, 1e-12)
    h1 = params["next_vol"] ** 2
    steps = np.arange(1, horizon + 1)
    h = lr + (a + b) ** (steps - 1) * (h1 - lr)
    cum = np.sqrt(np.cumsum(h))
    return {"step_vol": np.sqrt(h), "upper": z * cum, "lower": -z * cum, "steps": steps}


def wilder_atr(high, low, close, n=14):
    high, low, close = (pd.Series(np.asarray(x, float)) for x in (high, low, close))
    prev = close.shift(1)
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / n, adjust=False).mean().to_numpy()
