"""Backtest 'buy vol when it is cheap': delta-hedged ATM straddles held to expiry.

Long a delta-hedged straddle earns roughly vega * (realized - implied) over its life,
so the signal question is: when IV looks cheap versus trailing realized vol,
does realized vol over the NEXT window actually exceed the IV you paid?
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from .vol_analytics import bs_price, bs_vega


def hedged_straddle_pnl(path, iv, r=0.0, cost_frac=0.01, hedge_cost_bps=0.5):
    """Long one ATM straddle (K = path[0]) expiring at path[-1], delta-hedged at every
    close with BS delta at the entry IV. Returns per-share P&L, premium and entry vega.
    cost_frac: round-trip option cost as a fraction of premium.
    hedge_cost_bps: cost per $ of stock traded when re-hedging."""
    S = np.asarray(path, float)
    n = len(S) - 1
    K = S[0]
    T = (n - np.arange(n)) / 252.0
    prem = bs_price(S[0], K, T[0], iv, r, 0, True) + bs_price(S[0], K, T[0], iv, r, 0, False)
    d1 = (np.log(S[:-1] / K) + (r + 0.5 * iv**2) * T) / (iv * np.sqrt(T))
    delta = 2 * norm.cdf(d1) - 1
    hedge_pnl = -np.sum(delta * np.diff(S))
    trades = np.abs(np.diff(np.concatenate([[0.0], delta, [0.0]]))) * np.concatenate([S, ])[: n + 1]
    costs = cost_frac * prem + hedge_cost_bps / 1e4 * trades.sum()
    payoff = abs(S[-1] - K)
    vega = 2 * bs_vega(S[0], K, T[0], iv, r, 0)
    return payoff - prem + hedge_pnl - costs, prem, vega


def build_trades(close, iv, horizon=21, iv_shift=0.0, **kw):
    """One trade per day: enter at close t with IV iv[t] (+ iv_shift), hold `horizon` days.
    Every signal column uses only information available at t."""
    close = pd.Series(close, dtype=float)
    iv = pd.Series(iv, dtype=float).reindex(close.index) + iv_shift
    r = np.log(close).diff()
    rv20 = r.rolling(20).std() * np.sqrt(252)
    rv5 = r.rolling(5).std() * np.sqrt(252)
    fwd = r.shift(-1).rolling(horizon).std().shift(-(horizon - 1)) * np.sqrt(252)
    pct = iv.rolling(252, min_periods=120).apply(lambda s: (s[:-1] <= s[-1]).mean(), raw=True)
    rows = []
    vals = close.to_numpy()
    for i in range(len(close) - horizon):
        if not (np.isfinite(iv.iloc[i]) and np.isfinite(rv20.iloc[i])):
            continue
        pnl, prem, vega = hedged_straddle_pnl(vals[i:i + horizon + 1], iv.iloc[i], **kw)
        rows.append({"date": close.index[i], "iv": iv.iloc[i], "rv20": rv20.iloc[i], "rv5": rv5.iloc[i],
                     "fwd_rv": fwd.iloc[i], "iv_pct": pct.iloc[i], "pnl": pnl, "premium": prem,
                     "vega": vega, "pnl_pct": pnl / prem, "pnl_volpts": pnl / vega})
    t = pd.DataFrame(rows).set_index("date")
    t["ivrv"] = t["iv"] / t["rv20"]
    t["edge"] = t["vega"] * 100 * (t["iv"] - t["rv20"]) * 100  # $ per 1-lot, edge-surface units
    t["rv_accel"] = t["rv5"] / t["rv20"]
    return t


def block_bootstrap_mean(x, block=21, n_boot=4000, seed=0):
    """Mean and 90% CI with circular block bootstrap (handles overlapping trades)."""
    x = np.asarray(pd.Series(x).dropna(), float)
    n = len(x)
    if n < 2 * block:
        return x.mean() if n else np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n, (n_boot, nb))
    idx = (starts[:, :, None] + np.arange(block)) % n
    means = x[idx.reshape(n_boot, -1)[:, :n]].mean(axis=1)
    return x.mean(), *np.percentile(means, [5, 95])


def signal_table(trades, signals, col="pnl_pct", block=21):
    rows = []
    for name, mask in signals.items():
        sub = trades.loc[mask.reindex(trades.index).fillna(False).astype(bool), col]
        m, lo, hi = block_bootstrap_mean(sub, block)
        rows.append({"signal": name, "days": len(sub), "share_of_days": len(sub) / len(trades),
                     "mean": m, "ci90_lo": lo, "ci90_hi": hi, "hit_rate": (sub > 0).mean(),
                     "median": sub.median()})
    return pd.DataFrame(rows)


def managed_straddle(close, high, low, iv, i, tenor=21, hold=10, tp=1.0, side_cost=0.005,
                     iv_shift=0.0, r=0.0):
    """Unhedged long ATM straddle bought at close i (tenor trading days to expiry), managed
    like Gunner trades: resting take-profit at +tp of premium checked against each day's
    intraday high/low (priced at that day's IV), else marked at the close on the time stop.
    Returns P&L as a fraction of premium (after entry and exit costs) and the exit day."""
    K = close[i]
    sig0 = iv[i] + iv_shift
    prem = bs_price(K, K, tenor / 252, sig0, r, 0, True) + bs_price(K, K, tenor / 252, sig0, r, 0, False)
    paid = prem * (1 + side_cost)
    target = paid * (1 + tp)
    for j in range(1, hold + 1):
        T = (tenor - j) / 252
        sig = iv[i + j] + iv_shift
        if T <= 0:
            val = abs(close[i + j] - K)
            return (val * (1 - side_cost) - paid) / paid, j
        best = max(bs_price(S, K, T, sig, r, 0, True) + bs_price(S, K, T, sig, r, 0, False)
                   for S in (high[i + j], low[i + j]))
        if np.isfinite(tp) and best >= target:
            return tp, j
        if j == hold:
            val = bs_price(close[i + j], K, T, sig, r, 0, True) + bs_price(close[i + j], K, T, sig, r, 0, False)
            return (val * (1 - side_cost) - paid) / paid, j
    return np.nan, hold


def outcome_buckets(x, tp=None):
    """Most-likely-return buckets: 25-point bands of % risk, the take-profit as its own outcome."""
    x = pd.Series(x).dropna()
    out = {}
    if tp is not None:
        hit = np.isclose(x, tp)
        out[f"+{tp:.0%} TP"] = hit.mean()
        x_rest = x[~hit]
    else:
        x_rest = x
    edges = np.arange(-1.0, 3.01, 0.25)
    for a, b in zip(edges[:-1], edges[1:]):
        if tp is not None and a >= tp:
            break
        p = ((x_rest >= a) & (x_rest < b)).sum() / len(x)
        if p > 0:
            out[f"{a:+.0%} to {b:+.0%}"] = p
    return pd.Series(out)


def managed_call(close, high, low, iv, i, tenor=21, hold=21, tp=1.0, delta=0.5, side_cost=0.01,
                 iv_shift=0.0, r=0.0):
    """Long call at the given entry delta, bought at close i, take-profit at +tp of premium
    checked against each day's intraday high (priced at that day's IV), else marked at the
    close on the time stop (or expiry). Returns P&L as a fraction of premium after costs."""
    S0 = close[i]
    sig0 = iv[i] + iv_shift
    T0 = tenor / 252
    K = S0 * np.exp(-norm.ppf(delta) * sig0 * np.sqrt(T0) + (r + 0.5 * sig0**2) * T0)
    paid = bs_price(S0, K, T0, sig0, r, 0, True) * (1 + side_cost)
    target = paid * (1 + tp)
    for j in range(1, hold + 1):
        T = (tenor - j) / 252
        if T <= 0:
            return (max(close[i + j] - K, 0) * (1 - side_cost) - paid) / paid
        sig = iv[i + j] + iv_shift
        if np.isfinite(tp) and bs_price(high[i + j], K, T, sig, r, 0, True) >= target:
            return tp
        if j == hold:
            return (bs_price(close[i + j], K, T, sig, r, 0, True) * (1 - side_cost) - paid) / paid
    return np.nan
