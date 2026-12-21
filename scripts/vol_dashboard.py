"""Full volatility + vega dashboard for one ticker and one option expiry.

    python scripts/vol_dashboard.py            # QQQ, Jan-15-2027 expiry

Inputs (pulled from Robinhood, see README):
  data/qqq_daily.csv                       underlying daily OHLC
  data/qqq_2027-01-15_option_daily.csv     daily closes for 35 strikes of one expiry
  data/qqq_chain_snapshot.json             live IV / vega / OI by strike (as-of snapshot)
Writes reports/5_full_vol.png and reports/vol_summary.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant.vol_analytics import (find_peaks, one_sigma_band, option_history_iv, band_panel,
                                 parkinson_vol, realized_vega_pnl, realized_vol, trading_years)

TICKER, EXPIRY = "QQQ", "2027-01-15"
OUT = ROOT / "reports"; OUT.mkdir(exist_ok=True)
plt.style.use("dark_background")
plt.rcParams["text.usetex"] = False
plt.rcParams["text.parse_math"] = False  # "$" is money here, not math
C = dict(rv="#60a5fa", rv2="#93c5fd", iv="#f472b6", band="#facc15", put="#f87171", call="#34d399",
         vega="#a78bfa", pnl="#2dd4bf", grey="#9ca3af")
BOX = dict(boxstyle="round", fc="#0b1a1a", ec="#2dd4bf", alpha=0.9)

# ------------------------------------------------------------------ data
daily = pd.read_csv(ROOT / "data/qqq_daily.csv", parse_dates=["date"]).set_index("date")
opts = pd.read_csv(ROOT / f"data/qqq_{EXPIRY}_option_daily.csv")
snap = json.load(open(ROOT / "data/qqq_chain_snapshot.json"))
chain = pd.DataFrame(snap["contracts"])
spot, asof = snap["spot"], pd.Timestamp(snap["as_of"])
T_now = float(trading_years([asof], EXPIRY)[0])

rv = pd.DataFrame({w: realized_vol(daily["close"], w) for w in (10, 20, 60)})
rv["park20"] = parkinson_vol(daily["high"], daily["low"], 20)
rv["fwd20"] = rv[20].shift(-20)  # what actually realised over the next 20 days

hist = option_history_iv(opts, daily["close"], EXPIRY)
bp = band_panel(hist, horizon=T_now)
bp = bp.join(rv[[20, "fwd20"]].rename(columns={20: "rv20"}))
bp["ivrv"] = bp["atm_iv"] / bp["rv20"]
bp["vrp_fwd"] = bp["atm_iv"] - bp["fwd20"]

atm_row = chain.iloc[(chain["strike"] - spot).abs().argmin()]
lo, hi = one_sigma_band(spot, atm_row["iv"], T_now)
chain["in_band"] = chain["strike"].between(lo, hi)
band_strikes = chain.loc[chain["in_band"], "strike"].tolist()
vpnl = realized_vega_pnl(hist, band_strikes)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(18, 22))
gs = fig.add_gridspec(4, 2, hspace=0.32, wspace=0.30, top=0.95, bottom=0.03)
fig.suptitle(f"{TICKER} full volatility & vega  |  spot {spot:.2f}  |  expiry {EXPIRY} "
             f"({round(T_now*252)} trading days)  |  as of {asof.date()}", fontsize=17, y=0.99)
yr = mdates.DateFormatter("%b %y")

# 1. Historical realized vol ---------------------------------------------------
ax = fig.add_subplot(gs[0, :])
for col, lab, c, lw in ((60, "RV 60d", C["grey"], 1.2), (20, "RV 20d (close-close)", C["rv"], 1.4),
                        ("park20", "Parkinson 20d (high-low)", C["rv2"], 0.8)):
    ax.plot(rv.index, rv[col] * 100, color=c, lw=lw, label=lab)
cur20 = rv[20].iloc[-1]
pct = (rv[20].dropna() <= cur20).mean()
ax.axhline(cur20 * 100, color=C["rv"], ls=":", lw=1)
ax.plot(bp.index, bp["atm_iv"] * 100, color=C["iv"], lw=1.6, label=f"ATM IV, {EXPIRY} contract")
ax.set_ylabel("annualised vol (%)"); ax.legend(loc="upper left", ncol=4)
ax.set_title(f"1. Historical realized vol, {daily.index[0].year}-{daily.index[-1].year}: "
             f"RV20 now {cur20:.1%} = {pct:.0%} percentile of all days since {daily.index[0].year}")

# 2. Current IV smile with 68% band ---------------------------------------------
ax = fig.add_subplot(gs[1, 0])
ax.axvspan(lo, hi, color=C["band"], alpha=0.12, label=f"68% band {lo:.0f}-{hi:.0f} (+/-1 sd to expiry)")
for typ, c in (("put", C["put"]), ("call", C["call"])):
    s = chain[chain["type"] == typ]
    ax.plot(s["strike"], s["iv"] * 100, "o-", color=c, ms=4, label=f"OTM {typ}s")
ax.axvline(spot, color="white", ls="--", lw=1, label=f"spot {spot:.2f}")
band_iv_now = np.average(chain.loc[chain.in_band, "iv"], weights=chain.loc[chain.in_band, "vega"])
ax.set_xlabel("strike"); ax.set_ylabel("implied vol (%)"); ax.legend(fontsize=9)
ax.set_title(f"2. IV smile now: ATM {atm_row['iv']:.1%}, 68%-band (vega-wtd) {band_iv_now:.1%}, "
             f"RV20 {cur20:.1%}")

# 3. Historical IV of the 68% band -----------------------------------------------
ax = fig.add_subplot(gs[1, 1])
for k in band_strikes:
    s = hist[hist["strike"] == k].set_index("date")["iv"]
    ax.plot(s.index, s * 100, color=C["grey"], lw=0.4, alpha=0.5)
ax.plot(bp.index, bp["band_iv"] * 100, color=C["band"], lw=2, label="68%-band IV (each day's own band, vega-wtd)")
ax.plot(bp.index, bp["atm_iv"] * 100, color=C["iv"], lw=1.2, label="ATM IV")
ax.plot(bp.index, bp["rv20"] * 100, color=C["rv"], lw=1.2, label="RV 20d")
ax.plot([], [], color=C["grey"], lw=0.6, label=f"today's band strikes {min(band_strikes):.0f}-{max(band_strikes):.0f}")
ax.xaxis.set_major_formatter(yr); ax.set_ylabel("vol (%)"); ax.legend(fontsize=8)
ax.set_title("3. Historical IV for the 68% band (contract tenor shrinks 221 -> 18 days)")

# 4. IV / RV ---------------------------------------------------------------------
ax = fig.add_subplot(gs[2, 0])
ax.plot(bp.index, bp["ivrv"], color=C["band"], lw=1.6, label="ATM IV / trailing RV20")
ax.axhline(1, color="white", lw=0.8)
ax.fill_between(bp.index, 1, bp["ivrv"], where=bp["ivrv"] >= 1, color=C["call"], alpha=0.2, label="IV rich vs RV")
ax.fill_between(bp.index, 1, bp["ivrv"], where=bp["ivrv"] < 1, color=C["put"], alpha=0.25, label="IV cheap vs RV")
ax2 = ax.twinx()
ax2.bar(bp.index, bp["vrp_fwd"] * 100, color=C["grey"], alpha=0.35, width=1.0)
ax2.set_ylabel("IV - next-20d realized (vol pts)", color=C["grey"])
ivrv_now = bp["ivrv"].iloc[-1]
ivrv_pct = (bp["ivrv"].dropna() <= ivrv_now).mean()
vrp_mean = bp["vrp_fwd"].mean() * 100
ax.xaxis.set_major_formatter(yr); ax.set_ylabel("IV / RV"); ax.legend(loc="upper left", fontsize=8)
ax.set_title(f"4. IV/RV now {ivrv_now:.2f} ({ivrv_pct:.0%} pct of 2026); "
             f"bars: IV minus what then realized, avg {vrp_mean:+.1f} pts")

# 5. Vega by strike now ----------------------------------------------------------
ax = fig.add_subplot(gs[2, 1])
cols = [C["band"] if b else C["grey"] for b in chain["in_band"]]
ax.bar(chain["strike"], chain["vega"] * 100, width=4, color=cols)
ax.axvline(spot, color="white", ls="--", lw=1)
band_vega_now = chain.loc[chain.in_band, "vega"].sum() * 100
for _, r in chain[chain.in_band].iloc[::3].iterrows():
    ax.text(r["strike"], r["vega"] * 100 + 1, f"{r['vega']*100:.0f}", ha="center", fontsize=8)
ax.set_xlabel("strike"); ax.set_ylabel("$ per 1 vol pt, per contract")
ax.set_title(f"5. Vega now: ATM ${atm_row['vega']*100:.0f}/pt/contract; "
             f"1-lot of each band strike = ${band_vega_now:,.0f}/pt")

# 6. Historical vega + peaks ------------------------------------------------------
ax = fig.add_subplot(gs[3, 0])
ax.plot(bp.index, bp["atm_vega"] * 100, color=C["vega"], lw=1.6, label="ATM vega ($/pt/contract)")
pk = find_peaks(bp["atm_vega"] * 100, prominence_frac=0.08, min_gap=25)
ax.scatter(pk.index, pk.values, color=C["band"], zorder=5, s=40, label="vega peaks")
for d_, v in pk.items():
    ax.annotate(f"{d_:%b %d}  ${v:.0f}\nspot {bp.loc[d_, 'spot']:.0f}", (d_, v), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8, color=C["band"])
for k in band_strikes[::3]:
    s = hist[hist["strike"] == k].set_index("date")["vega"] * 100
    ax.plot(s.index, s, lw=0.7, alpha=0.6, label=f"K={k:.0f} vega")
ax.set_ylim(top=ax.get_ylim()[1] * 1.12)
ax2 = ax.twinx()
ax2.plot(bp.index, bp["T"] * 252, color=C["grey"], ls=":", lw=1)
ax2.set_ylabel("trading days to expiry", color=C["grey"])
ax.xaxis.set_major_formatter(yr); ax.set_ylabel("$ per vol pt per contract"); ax.legend(fontsize=7, ncol=2)
ax.set_title("6. Historical vega: ATM vega ~ 0.4 x spot x sqrt(T), so it decays with time\nand its peaks mark spot highs, not IV spikes")

# 7. Realized vega P&L --------------------------------------------------------------
ax = fig.add_subplot(gs[3, 1])
ax.bar(vpnl.index, vpnl["vega_pnl"], color=np.where(vpnl["vega_pnl"] >= 0, C["call"], C["put"]), width=1.0, alpha=0.6)
ax2 = ax.twinx()
ax2.plot(vpnl.index, vpnl["vega_pnl"].cumsum(), color=C["pnl"], lw=2, label="cumulative vega P&L")
ax2.plot(vpnl.index, vpnl["total_pnl"].cumsum(), color=C["grey"], lw=1, ls="--", label="cumulative total P&L")
ax2.legend(loc="upper left", fontsize=8); ax2.set_ylabel("cumulative $")
big = vpnl["vega_pnl"].abs().nlargest(3)
for d_ in big.index:
    ax.annotate(f"{d_:%b %d}", (d_, vpnl.loc[d_, "vega_pnl"]), fontsize=8, ha="center",
                textcoords="offset points", xytext=(0, 6 if vpnl.loc[d_, "vega_pnl"] > 0 else -12))
ax.xaxis.set_major_formatter(yr); ax.set_ylabel("daily vega P&L ($)")
ax.set_title(f"7. Realized vega: long 1 of each band strike ({len(band_strikes)} contracts), "
             f"P&L = vega(t-1) x dIV(t)")

fig.text(0.01, 0.003,
         "IV/vega history is backed out of daily option closes (Black-Scholes, r=3.7%, q=0.55%, trading-day time; "
         "matches Robinhood's quoted IV within ~0.6 vol pt). Option and stock closes are ~15 min apart, "
         "so single-day IV moves are noisy. Days with spot outside the strike grid (late Mar 2026) are blank.",
         fontsize=9, color=C["grey"])
fig.savefig(OUT / "5_full_vol.png", dpi=105, bbox_inches="tight")

# ------------------------------------------------------------------ summary
peaks_txt = ", ".join(f"{d_:%Y-%m-%d} (${v:.0f})" for d_, v in pk.items())
summary = f"""# {TICKER} full vol summary (as of {asof.date()}, spot {spot:.2f})

## Volatility
- Realized vol: RV10 {rv[10].iloc[-1]:.1%}, RV20 {cur20:.1%} ({pct:.0%} percentile since {daily.index[0].year}), RV60 {rv[60].iloc[-1]:.1%}
- Implied, {EXPIRY} expiry ({round(T_now*252)} trading days): ATM {atm_row['iv']:.1%}, 68%-band vega-weighted {band_iv_now:.1%}
- 68% band (+/-1 sd to expiry): {lo:.2f} - {hi:.2f}; strikes {min(band_strikes):.0f}-{max(band_strikes):.0f}
- Skew: {chain.iloc[0]['strike']:.0f} put {chain.iloc[0]['iv']:.1%} vs {chain.iloc[-1]['strike']:.0f} call {chain.iloc[-1]['iv']:.1%}
- IV/RV20 now {ivrv_now:.2f} ({ivrv_pct:.0%} percentile of 2026); average IV minus next-20d realized: {vrp_mean:+.1f} vol pts

## Vega
- ATM vega ${atm_row['vega']*100:.0f} per vol pt per contract; 1-lot of each band strike ${band_vega_now:,.0f}/pt
- ATM vega peaks (2026): {peaks_txt}
- Realized vega P&L, 1-lot of each band strike since {vpnl.index[0]:%Y-%m-%d}: ${vpnl['vega_pnl'].sum():,.0f} from vol changes vs ${vpnl['total_pnl'].sum():,.0f} total
- Largest vega days: {', '.join(f"{d_:%Y-%m-%d} ${vpnl.loc[d_, 'vega_pnl']:,.0f}" for d_ in big.index)}
"""
(OUT / "vol_summary.md").write_text(summary)
print(summary)
