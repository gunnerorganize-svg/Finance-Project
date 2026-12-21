"""Data loading and synthetic generators (for tests and offline demos)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def load_ohlc_csv(path):
    """CSV with date/open/high/low/close columns (case-insensitive)."""
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    date_col = next((c for c in df.columns if c in ("date", "datetime", "time", "begins_at")), None)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df = df.sort_values(date_col).set_index(date_col)
    return df[["open", "high", "low", "close"]].astype(float)


def simulate_garch_ohlc(n_days=1500, omega=2e-6, alpha=0.08, beta=0.9,
                        steps=390, overnight_frac=0.2, s0=100.0, seed=0):
    """Daily OHLC from a GARCH(1,1) daily variance driving an intraday random walk."""
    rng = np.random.default_rng(seed)
    h = omega / (1 - alpha - beta)
    price, rows = s0, []
    for _ in range(n_days):
        sd = np.sqrt(h)
        gap = rng.normal(0, sd * np.sqrt(overnight_frac))
        o = price * np.exp(gap)
        path = o * np.exp(np.cumsum(rng.normal(0, sd * np.sqrt((1 - overnight_frac) / steps), steps)))
        path = np.concatenate([[o], path])
        c = path[-1]
        rows.append((o, path.max(), path.min(), c))
        e = np.log(c / price)
        h = omega + alpha * e * e + beta * h
        price = c
    idx = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx)


def simulate_intraday_flow(n=390, kyle=0.02, seed=1):
    """Minute bars: signed volume with a late-session flow burst, price impact = kyle * flow."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0, 1, n)
    burst = 3 * np.exp(-0.5 * ((np.arange(n) - 300) / 20) ** 2)
    flow = base * (1 + burst)
    lam = kyle * (1 + 2 * np.exp(-0.5 * ((np.arange(n) - 310) / 25) ** 2))
    dp = lam * flow + rng.normal(0, 0.01, n)
    return pd.DataFrame({"signed_volume": flow, "dprice": dp, "true_lambda": lam})


def bad_prints(x: pd.Series, up=1.0, down=0.35, revert=0.10):
    """Days that more than double (or fall more than `down`) from the prior day while the next
    day is back within `revert` of the prior day: a one-bar print error. Real spikes either
    stay up the next day (2018-02-05, 2024-08-05) or are smaller (2020-03-12, +40%)."""
    prev, nxt = x.shift(1), x.shift(-1)
    chg = x / prev - 1
    return ((chg > up) | (chg < -down)) & ((nxt / prev - 1).abs() < revert)


def load_vix(path, fix=True):
    """VIX daily bars. With fix=True, bad one-day prints are replaced by the geometric mean of
    the neighbouring closes (open/high/low set to that value too) and listed in .attrs['fixed']."""
    v = pd.read_csv(path, parse_dates=["date"]).set_index("date")
    if not fix:
        return v
    bad = bad_prints(v["vix"])
    fixed = {}
    for d in v.index[bad]:
        i = v.index.get_loc(d)
        new = float(np.sqrt(v["vix"].iloc[i - 1] * v["vix"].iloc[i + 1]))
        fixed[d.date().isoformat()] = (float(v["vix"].iloc[i]), round(new, 2))
        v.iloc[i, :] = new
    v.attrs["fixed"] = fixed
    return v
