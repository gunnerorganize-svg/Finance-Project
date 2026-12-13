"""SABR implied volatility (Hagan 2002), smile calibration, and Dupire local
volatility from an implied-variance surface (Gatheral's total-variance form)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm


def sabr_vol(K, F, T, alpha, beta, rho, nu):
    """Hagan lognormal SABR implied vol. K may be an array."""
    K = np.asarray(K, dtype=float)
    one_b = 1.0 - beta
    FK = F * K
    log_fk = np.log(F / K)
    fk_pow = FK ** (one_b / 2.0)
    z = (nu / alpha) * fk_pow * log_fk
    sq = np.sqrt(1.0 - 2.0 * rho * z + z * z)
    xz = np.log((sq + z - rho) / (1.0 - rho))
    small = np.abs(z) < 1e-7
    z_over_x = np.where(small, 1.0 - 0.5 * rho * z, z / np.where(small, 1.0, xz))
    denom = fk_pow * (1.0 + one_b**2 / 24.0 * log_fk**2 + one_b**4 / 1920.0 * log_fk**4)
    corr = 1.0 + (
        one_b**2 / 24.0 * alpha**2 / FK**one_b
        + rho * beta * nu * alpha / (4.0 * fk_pow)
        + (2.0 - 3.0 * rho**2) / 24.0 * nu**2
    ) * T
    return alpha / denom * z_over_x * corr


def fit_sabr(K, vols, F, T, beta=0.7, x0=(0.2, -0.3, 0.5)):
    """Calibrate (alpha, rho, nu) to a market smile with beta fixed."""
    K, vols = np.asarray(K, float), np.asarray(vols, float)

    def resid(p):
        a, r, n = p
        return sabr_vol(K, F, T, a, beta, r, n) - vols

    atm = np.interp(F, K, vols) if K.min() <= F <= K.max() else vols.mean()
    start = (atm * F ** (1 - beta), x0[1], x0[2])
    res = least_squares(resid, start, bounds=([1e-6, -0.999, 1e-6], [5.0, 0.999, 10.0]))
    a, r, n = res.x
    return {"alpha": a, "beta": beta, "rho": r, "nu": n,
            "rmse": float(np.sqrt(np.mean(res.fun**2)))}


def sabr_surface(k_grid, T_grid, alpha, beta, rho, nu, F=1.0):
    """Implied vol on a (T, k) grid, k = log(K/F). Same params at all tenors."""
    K = F * np.exp(np.asarray(k_grid))
    return np.vstack([sabr_vol(K, F, T, alpha, beta, rho, nu) for T in T_grid])


def dupire_local_vol(k_grid, T_grid, implied_vol):
    """Local vol from implied vol on a (T, k) grid (zero rates, k = log-moneyness).

    sigma_loc^2 = dw/dT / [1 - k/w w_k + 1/4(-1/4 - 1/w + k^2/w^2) w_k^2 + 1/2 w_kk]
    with w = sigma_imp^2 T. Points where the surface admits arbitrage
    (negative numerator or denominator) come back as NaN rather than a fake spike.
    """
    k = np.asarray(k_grid, float)
    T = np.asarray(T_grid, float)
    w = implied_vol**2 * T[:, None]
    w_T = np.gradient(w, T, axis=0)
    w_k = np.gradient(w, k, axis=1)
    w_kk = np.gradient(w_k, k, axis=1)
    kk = k[None, :]
    denom = (1.0 - kk / w * w_k
             + 0.25 * (-0.25 - 1.0 / w + kk**2 / w**2) * w_k**2
             + 0.5 * w_kk)
    lv2 = w_T / denom
    bad = (denom <= 0) | (w_T < 0) | ~np.isfinite(lv2)
    return np.sqrt(np.where(bad, np.nan, lv2))


def bs_greeks(S, K, T, sigma, r=0.0, q=0.0, call=True):
    """Black-Scholes delta, gamma, vega, vanna, charm (per year)."""
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    pdf = norm.pdf(d1)
    disc_q = np.exp(-q * T)
    delta = disc_q * (norm.cdf(d1) if call else norm.cdf(d1) - 1.0)
    gamma = disc_q * pdf / (S * sigma * sqT)
    vega = S * disc_q * pdf * sqT
    vanna = -disc_q * pdf * d2 / sigma
    charm_core = disc_q * pdf * (2 * (r - q) * T - d2 * sigma * sqT) / (2 * T * sigma * sqT)
    charm = (q * disc_q * norm.cdf(d1) - charm_core) if call else (-q * disc_q * norm.cdf(-d1) - charm_core)
    return {"delta": delta, "gamma": gamma, "vega": vega, "vanna": vanna, "charm": charm}
