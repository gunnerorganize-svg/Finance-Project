"""Backtest: does buying volatility when it is 'cheap' make money?

    python scripts/backtest_cheap_vol.py

Data: SPY daily OHLC + VIX close (2018-2026, Robinhood) for the long test; QQQ Jan-2027
option closes (2026) for a real-traded-price check. Writes reports/cheap_vol_backtest.md,
reports/cheap_vol_trades.csv and reports/cheap_vol_backtest_<date>.pdf.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant.data import load_vix
from quant.vol_backtest import (block_bootstrap_mean, build_trades, managed_straddle,
                                outcome_buckets, signal_table)

s = pd.read_csv(ROOT / "data/spy_daily.csv", parse_dates=["date"]).set_index("date")
v = load_vix(ROOT / "data/vix_daily.csv")  # bad one-day prints fixed, see quant/data.py
df = s.join(v["vix"], how="inner")
iv = (df["vix"] / 100).to_numpy()
c, h, l = (df[k].to_numpy() for k in ("close", "high", "low"))

# signals, past data only ------------------------------------------------------------
base = build_trades(df["close"], df["vix"] / 100)          # hedged-to-expiry, IV = VIX
base_atm = build_trades(df["close"], df["vix"] / 100, iv_shift=-0.02)

STRUCTS = {  # name: (tenor, hold, take-profit)
    "Straddle 21d, TP +100%, hold to expiry": (21, 21, 1.0),
    "Straddle 21d, TP +50%, 10-day stop": (21, 10, 0.5),
    "Straddle 21d, no TP, 5-day stop": (21, 5, np.inf),
    "Straddle 42d, TP +50%, 10-day stop": (42, 10, 0.5),
}
rows = []
for i in range(len(df) - 43):
    d = df.index[i]
    if d not in base.index:
        continue
    rec = {"date": d}
    for name, (ten, hold, tp) in STRUCTS.items():
        for shift, tag in ((0.0, "vix"), (-0.02, "atm")):
            pnl, _ = managed_straddle(c, h, l, iv, i, ten, hold, tp, iv_shift=shift)
            rec[f"{name}|{tag}"] = pnl
    rows.append(rec)
man = pd.DataFrame(rows).set_index("date")
man["Delta-hedged 21d to expiry|vix"] = base["pnl_pct"]
man["Delta-hedged 21d to expiry|atm"] = base_atm["pnl_pct"]
sig = base[["ivrv", "iv_pct", "rv_accel", "iv", "rv20", "fwd_rv"]].reindex(man.index)
man = man.join(sig)
man.to_csv(ROOT / "reports/cheap_vol_trades.csv")

SIGNALS = {
    "Always long vol (baseline)": man["ivrv"] > 0,
    "Cheap: IV/RV20 < 1 (edge < 0)": man["ivrv"] < 1,
    "Deep cheap: IV/RV20 < 0.8": man["ivrv"] < 0.8,
    "Cheap & RV calming (RV5 < RV20)": (man["ivrv"] < 1) & (man["rv_accel"] < 1),
    "Cheap & RV accelerating (RV5 > RV20)": (man["ivrv"] < 1) & (man["rv_accel"] > 1),
    "Low IV: VIX pct < 20": man["iv_pct"] < 0.2,
    "Rich: IV/RV20 > 1.5": man["ivrv"] > 1.5,
}
cols = [k for k in man.columns if "|" in k]

def table(tag):
    out = []
    for col in [k for k in cols if k.endswith(tag)]:
        for sname, mask in SIGNALS.items():
            x = man.loc[mask.fillna(False), col].dropna()
            m, lo, hi = block_bootstrap_mean(x)
            # paired vs baseline: same structure, signal days minus all days
            out.append({"structure": col.split("|")[0], "signal": sname, "days": len(x),
                        "EV": m, "ci90": f"[{lo:+.1%}, {hi:+.1%}]", "P(profit)": (x > 0).mean(),
                        "P10": x.quantile(.1), "P50": x.median(), "P90": x.quantile(.9)})
    return pd.DataFrame(out)

t_vix, t_atm = table("|vix"), table("|atm")

# walk-forward: choose the IV/RV threshold on 2018-2022, test on 2023-2026 -----------------
col = "Straddle 21d, TP +50%, 10-day stop|atm"
train, test = man.loc[:"2022-12-31"], man.loc["2023-01-01":]
grid = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
tr = {g: train.loc[train["ivrv"] < g, col].mean() for g in grid}
best = max(tr, key=tr.get)
wf = {"threshold chosen on 2018-22": best, "train EV at it": tr[best],
      "test EV, signal": test.loc[test["ivrv"] < best, col].mean(),
      "test EV, baseline (all days)": test[col].mean(),
      "test days with signal": int((test["ivrv"] < best).sum())}
wf_ci = block_bootstrap_mean(test.loc[test["ivrv"] < best, col])

# QQQ real option prices, 2026: delta-hedged nearest-ATM option, 10-day hold ------------------
from quant.vol_analytics import option_history_iv, realized_vol
from scipy.stats import norm
qd = pd.read_csv(ROOT / "data/qqq_daily.csv", parse_dates=["date"]).set_index("date")
hist = option_history_iv(pd.read_csv(ROOT / "data/qqq_2027-01-15_option_daily.csv"), qd["close"], "2027-01-15")
hist["date"] = pd.to_datetime(hist["date"])
rvq = realized_vol(qd["close"], 20)
dates = sorted(hist["date"].unique())
qrows = []
for k, d in enumerate(dates[:-10]):
    g = hist[hist["date"] == d]
    S = g["spot"].iloc[0]
    o = g.iloc[(g["strike"] - S).abs().argmin()]
    if abs(o["strike"] - S) > 5:
        continue
    leg = hist[(hist["strike"] == o["strike"]) & (hist["date"] >= d)].sort_values("date").head(11)
    if len(leg) < 11:
        continue
    call = o["type"] == "call"
    d1 = (np.log(leg["spot"] / leg["strike"]) + (0.037 - 0.0055 + 0.5 * leg["iv"] ** 2) * leg["T"]) / (leg["iv"] * np.sqrt(leg["T"]))
    delta = np.asarray(norm.cdf(d1) if call else norm.cdf(d1) - 1)
    hedge = -np.sum(delta[:-1] * np.diff(leg["spot"].to_numpy()))
    cost = 0.01 * o["close"]
    pnl = leg["close"].iloc[-1] - o["close"] + hedge - cost
    qrows.append({"date": d, "ivrv": o["iv"] / rvq.loc[d], "pnl_pct": pnl / o["close"],
                  "pnl_volpts": pnl / o["vega"]})
q = pd.DataFrame(qrows).set_index("date")
q_tab = signal_table(q, {"Always long vol (baseline)": q["ivrv"] > 0,
                         "Cheap: IV/RV20 < 1": q["ivrv"] < 1,
                         "Rich: IV/RV20 >= 1": q["ivrv"] >= 1}, block=10)

# today ------------------------------------------------------------------------------------
today = {"SPY date": df.index[-1].date(), "VIX": df["vix"].iloc[-1],
         "SPY RV20": base["rv20"].iloc[-1] if len(base) else np.nan}
r = np.log(df["close"]).diff()
today["SPY RV20"] = r.tail(20).std() * np.sqrt(252)
today["SPY RV5"] = r.tail(5).std() * np.sqrt(252)
today["SPY IV/RV20"] = df["vix"].iloc[-1] / 100 / today["SPY RV20"]
qr = np.log(qd["close"]).diff()
today["QQQ ATM IV"] = 0.2029
today["QQQ RV20"] = qr.tail(20).std() * np.sqrt(252)
today["QQQ RV5"] = qr.tail(5).std() * np.sqrt(252)
today["QQQ IV/RV20"] = today["QQQ ATM IV"] / today["QQQ RV20"]

pd.to_pickle({"t_vix": t_vix, "t_atm": t_atm, "wf": wf, "wf_ci": wf_ci, "q_tab": q_tab, "q": q,
              "today": today, "man": man, "cols": cols}, ROOT / "reports/.cheap_vol_results.pkl")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
fmt = lambda t: t.assign(**{k: t[k].map("{:+.1%}".format) for k in ("EV", "P10", "P50", "P90")},
                         **{"P(profit)": t["P(profit)"].map("{:.0%}".format)})
print("== IV = VIX - 2 (approx ATM SPY IV)"); print(fmt(t_atm).to_string(index=False))
print("\n== IV = VIX (conservative)"); print(fmt(t_vix).to_string(index=False))
print("\nwalk-forward:", wf, "test CI90:", np.round(wf_ci, 3))
print("\nQQQ 2026 real options, delta-hedged ATM 10d:\n", q_tab.round(3).to_string(index=False))
print("\ntoday:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in today.items()})
