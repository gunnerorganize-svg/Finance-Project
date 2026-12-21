"""Volatility and vega analytics: realized vol, implied vol inversion,
historical IV / vega for a strike band, IV/RV, vega peaks and realized vega P&L."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

TRADING_DAYS = 252
# Matches Robinhood's quoted IV/vega within ~0.6 vol pt on the QQQ chain.
DEFAULT_R, DEFAULT_Q = 0.037, 0.0055


def _easter(y):
    a, b, c = y % 19, y // 100, y % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l_ = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l_) // 451
    mo, da = divmod(h + l_ - 7 * m + 114, 31)
    return pd.Timestamp(y, mo, da + 1)


def nyse_holidays(years):
    """NYSE full-day holidays (observed dates)."""
    out = []
    for y in years:
        def obs(d):
            d = pd.Timestamp(d)
            return d - pd.Timedelta(days=1) if d.weekday() == 5 else d + pd.Timedelta(days=1) if d.weekday() == 6 else d
        nth = lambda m, wd, n: pd.date_range(f"{y}-{m:02d}-01", periods=31, freq="D").to_series().loc[
            lambda s: (s.dt.month == m) & (s.dt.weekday == wd)].iloc[n]
        ny = pd.Timestamp(y, 1, 1)
        if ny.weekday() != 5:  # a Saturday New Year is not observed on Friday
            out.append(obs(ny))
        out += [nth(1, 0, 2), nth(2, 0, 2), _easter(y) - pd.Timedelta(days=2), nth(5, 0, -1),
                nth(9, 0, 0), nth(11, 3, 3), obs(f"{y}-07-04"), obs(f"{y}-12-25")]
        if y >= 2022:
            out.append(obs(f"{y}-06-19"))
    return np.array(sorted(out), dtype="datetime64[D]")


def trading_years(dates, expiry):
    """Trading days remaining after each close until the expiry close, / 252."""
    dates = pd.to_datetime(pd.Series(dates)).to_numpy().astype("datetime64[D]")
    exp = np.datetime64(pd.Timestamp(expiry).date()) + 1
    hol = nyse_holidays(range(2015, pd.Timestamp(expiry).year + 2))
    return np.busday_count(dates + 1, exp, holidays=hol) / TRADING_DAYS


# ----------------------------------------------------------------- realized vol
def realized_vol(close, window=20):
    """Annualised close-to-close vol over a rolling window."""
    r = np.log(pd.Series(close, dtype=float)).diff()
    return r.rolling(window).std() * np.sqrt(TRADING_DAYS)


def parkinson_vol(high, low, window=20):
    """Annualised high/low range estimator (uses intraday range, ~5x more efficient)."""
    hl = np.log(pd.Series(high, dtype=float) / pd.Series(low, dtype=float)) ** 2
    return np.sqrt(hl.rolling(window).mean() / (4 * np.log(2)) * TRADING_DAYS)


# ----------------------------------------------------------------- Black-Scholes
def bs_price(S, K, T, sigma, r=0.0, q=0.0, call=True):
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    if call:
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def bs_vega(S, K, T, sigma, r=0.0, q=0.0):
    """Dollar change in option price per 1 vol point (0.01), per share."""
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T) / 100.0


def implied_vol(price, S, K, T, r=0.0, q=0.0, call=True):
    """Invert Black-Scholes; NaN when the price is outside no-arbitrage bounds."""
    intrinsic = max(0.0, (S * np.exp(-q * T) - K * np.exp(-r * T)) if call
                    else (K * np.exp(-r * T) - S * np.exp(-q * T)))
    if not np.isfinite(price) or price <= intrinsic + 1e-6 or T <= 0:
        return np.nan
    f = lambda s: bs_price(S, K, T, s, r, q, call) - price
    try:
        return brentq(f, 1e-4, 5.0, xtol=1e-7)
    except ValueError:
        return np.nan


# ----------------------------------------------------------------- band logic
def one_sigma_band(spot, atm_iv, T, n_sigma=1.0):
    """Strike range holding ~68% of terminal probability (lognormal, +/-1 sd)."""
    w = n_sigma * atm_iv * np.sqrt(T)
    return spot * np.exp(-w), spot * np.exp(w)


def option_history_iv(opts, spot, expiry, r=DEFAULT_R, q=DEFAULT_Q):
    """opts: rows of date/strike/type/close. spot: Series of underlying close by date.
    Adds T, spot, iv and vega (per share per vol point) columns."""
    df = opts.copy()
    df["date"] = pd.to_datetime(df["date"])
    sp = spot.copy()
    sp.index = pd.to_datetime(sp.index)
    df["spot"] = df["date"].map(sp)
    df["T"] = trading_years(df["date"], expiry)
    df["iv"] = [implied_vol(p, s, k, t, r, q, ty == "call")
                for p, s, k, t, ty in zip(df["close"], df["spot"], df["strike"], df["T"], df["type"])]
    df["vega"] = bs_vega(df["spot"], df["strike"], df["T"], df["iv"], r, q)
    return df


def band_panel(hist, horizon=None, max_atm_gap=5.0):
    """Per day: the strikes inside that day's +/-1 sd (68%) band, using the
    nearest-the-money IV. `horizon` (years) fixes the band's time window so it
    is comparable through the contract's life; None uses the contract's own T.
    ATM fields are NaN on days the strike grid does not reach the spot."""
    out = []
    for d, g in hist.groupby("date"):
        g = g.dropna(subset=["iv"])
        if g.empty:
            continue
        spot = g["spot"].iloc[0]
        atm = g.iloc[(g["strike"] - spot).abs().argmin()]
        covered = abs(atm["strike"] - spot) <= max_atm_gap
        T_band = atm["T"] if horizon is None else horizon
        lo, hi = one_sigma_band(spot, atm["iv"], T_band)
        inb = g[(g["strike"] >= lo) & (g["strike"] <= hi)]
        w = inb["vega"] / inb["vega"].sum()
        out.append({"date": d, "spot": spot, "T": atm["T"], "covered": covered,
                    "atm_strike": atm["strike"],
                    "atm_iv": atm["iv"] if covered else np.nan,
                    "atm_vega": atm["vega"] if covered else np.nan,
                    "band_iv": float((w * inb["iv"]).sum()) if covered else np.nan,
                    "band_vega": float(inb["vega"].sum()) if covered else np.nan,
                    "band_lo": lo, "band_hi": hi, "n_strikes": len(inb),
                    "band_full": bool(covered and g["strike"].min() <= lo and g["strike"].max() >= hi)})
    return pd.DataFrame(out).set_index("date")


# ----------------------------------------------------------------- vega P&L
def realized_vega_pnl(hist, strikes=None, multiplier=100):
    """Daily P&L from IV changes on a 1-lot of each strike: vega_{t-1} * dIV_t
    (vega per vol point, dIV in vol points), next to the option's total P&L."""
    df = hist if strikes is None else hist[hist["strike"].isin(strikes)]
    df = df.sort_values(["strike", "date"]).copy()
    g = df.groupby("strike")
    df["d_iv_pts"] = g["iv"].diff() * 100
    df["vega_prev"] = g["vega"].shift(1)
    df["vega_pnl"] = df["vega_prev"] * df["d_iv_pts"] * multiplier
    df["total_pnl"] = g["close"].diff() * multiplier
    return df.groupby("date")[["vega_pnl", "total_pnl"]].sum(min_count=1)


def find_peaks(series, prominence_frac=0.15, min_gap=10):
    """Local maxima at least `prominence_frac` of the series range above both
    neighbouring troughs and `min_gap` observations apart."""
    from scipy.signal import find_peaks as _fp
    s = pd.Series(series).dropna()
    rng = s.max() - s.min()
    idx, _ = _fp(s.to_numpy(), prominence=prominence_frac * rng, distance=min_gap)
    return s.iloc[idx]


# ----------------------------------------------------------------- vol edge surface
def vol_edge_surface(hist, rv, z_grid, T_ref, r=DEFAULT_R, q=DEFAULT_Q, min_obs=20):
    """'Vol Edge Surface': one grid that shows where vol sits and what it is worth.

    Axes: date x z, where z = ln(K/S) / (ATM IV * sqrt(T_ref)) is the strike measured
    in standard-deviation moves over a fixed horizon T_ref (|z| <= 1 is the 68% band).

    Returns three date-by-z frames:
      iv      implied vol interpolated to each z
      edge    vega(T_ref) * (IV - RV) * 100: dollars per contract the option's price
              would change if its IV snapped to realized vol (sign = rich/cheap,
              size = how much that strike is exposed)
      pct     expanding-window percentile of iv at that z (only past data, no look-ahead)
    """
    rv = rv.copy()
    rv.index = pd.to_datetime(rv.index)
    rows_iv, rows_edge = {}, {}
    for d, g in hist.dropna(subset=["iv"]).groupby("date"):
        S = g["spot"].iloc[0]
        atm = g.iloc[(g["strike"] - S).abs().argmin()]
        if abs(atm["strike"] - S) > 5 or d not in rv.index or not np.isfinite(rv.loc[d]):
            continue
        g = g.sort_values("strike")
        z = np.log(g["strike"] / S) / (atm["iv"] * np.sqrt(T_ref))
        iv = np.interp(z_grid, z, g["iv"], left=np.nan, right=np.nan)
        K = S * np.exp(np.asarray(z_grid) * atm["iv"] * np.sqrt(T_ref))
        vega = bs_vega(S, K, T_ref, iv, r, q) * 100  # $ per vol pt per contract
        rows_iv[d] = iv
        rows_edge[d] = vega * (iv - rv.loc[d]) * 100
    iv = pd.DataFrame(rows_iv, index=z_grid).T.sort_index()
    edge = pd.DataFrame(rows_edge, index=z_grid).T.sort_index()
    pct = iv.expanding(min_periods=min_obs).apply(lambda s: (s[:-1] <= s[-1]).mean() if len(s) > 1 else np.nan, raw=True)
    return iv, edge, pct
