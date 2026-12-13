"""High-of-day / low-of-day zones and an out-of-sample calibration backtest.

A zone labelled q (e.g. 0.9) claims: on q of days the session high stays at or
below the upper edge (and the low at or above the lower edge). The backtest
measures whether that is true, against simple baselines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fokker_planck import max_quantile
from .garch import fit_garch11, garch_filter, wilder_atr


def hod_lod_bands(open_, sigma_day, q):
    """Reflection-principle bands: open * exp(+/- quantile of running max)."""
    a = max_quantile(np.asarray(sigma_day, float), q)
    return open_ * np.exp(a), open_ * np.exp(-a)


def backtest_bands(df, qs=(0.5, 0.8, 0.9, 0.95), train_frac=0.6, atr_n=14):
    """df needs open/high/low/close columns, one row per session.

    GARCH is fit on the first `train_frac` of the data only; the rest is scored
    out of sample with each day's forecast using only prior closes.
    Intraday range vol is scaled from close-to-close vol by a factor fit in-sample.
    """
    df = df.reset_index(drop=True)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    r = np.diff(np.log(c), prepend=np.nan)
    split = int(len(df) * train_frac)
    params = fit_garch11(r[1:split])
    sig, _ = garch_filter(r[1:], params)
    sig = np.concatenate([[np.nan], sig])  # sig[t] uses closes up to t-1

    # Scale so the median in-sample high excursion matches the model's median.
    up_exc = np.log(h / o)
    tr = slice(20, split)
    scale = np.nanmedian(up_exc[tr]) / np.nanmedian(max_quantile(sig[tr], 0.5))

    atr = wilder_atr(h, l, c, atr_n)
    atr_prev = np.concatenate([[np.nan], atr[:-1]])
    test = slice(split, len(df))
    # Empirical variant: in-sample quantiles of excursions in units of forecast
    # vol, separately for the high and the low (captures skew and fat tails).
    z_up = up_exc[tr] / sig[tr]
    z_dn = -np.log(l / o)[tr] / sig[tr]
    rows = []
    for q in qs:
        up, lo = hod_lod_bands(o, sig * scale, q)
        eu = o * np.exp(sig * np.nanquantile(z_up, q))
        el = o * np.exp(-sig * np.nanquantile(z_dn, q))
        for name, U, L in (("GARCH+reflection", up, lo), ("GARCH+empirical-skew", eu, el)):
            rows.append({
                "model": name, "nominal": q,
                "high_coverage": np.mean(h[test] <= U[test]),
                "low_coverage": np.mean(l[test] >= L[test]),
                "avg_width_pct": np.nanmean((U[test] - L[test]) / o[test]) * 100,
            })
    # Baselines: prior-day high/low and open +/- 1 ATR (no stated probability).
    ph, pl = np.roll(h, 1), np.roll(l, 1)
    rows.append({"model": "prior-day H/L", "nominal": np.nan,
                 "high_coverage": np.mean(h[test] <= ph[test]),
                 "low_coverage": np.mean(l[test] >= pl[test]),
                 "avg_width_pct": np.mean((ph[test] - pl[test]) / o[test]) * 100})
    rows.append({"model": "open +/- 1 ATR", "nominal": np.nan,
                 "high_coverage": np.mean(h[test] <= o[test] + atr_prev[test]),
                 "low_coverage": np.mean(l[test] >= o[test] - atr_prev[test]),
                 "avg_width_pct": np.mean(2 * atr_prev[test] / o[test]) * 100})
    out = pd.DataFrame(rows)
    out.attrs.update(garch=params, scale=scale, n_test=len(df) - split)
    return out
