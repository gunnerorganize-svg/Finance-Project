"""Vol Edge Surface: one visual for where vol sits historically and how sensitive it is.

    python scripts/vol_edge_surface.py

Height = vega x (IV - RV20): dollars per contract each strike would gain (+) or lose (-)
         if its implied vol snapped to realized. Shape = sensitivity; sign = rich / cheap.
Color  = IV percentile at that strike vs its own past (no look-ahead): where it sits.
Strikes are measured in standard-deviation moves over the next 18 trading days,
so |z| <= 1 is the 68% band and the grid stays comparable as price moves.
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
from matplotlib import cm, colors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant.vol_analytics import option_history_iv, realized_vol, trading_years, vol_edge_surface

TICKER, EXPIRY = "QQQ", "2027-01-15"
plt.style.use("dark_background")
plt.rcParams["text.parse_math"] = False

daily = pd.read_csv(ROOT / "data/qqq_daily.csv", parse_dates=["date"]).set_index("date")
snap = json.load(open(ROOT / "data/qqq_chain_snapshot.json"))
asof, spot = pd.Timestamp(snap["as_of"]), snap["spot"]
T_ref = float(trading_years([asof], EXPIRY)[0])
hist = option_history_iv(pd.read_csv(ROOT / f"data/qqq_{EXPIRY}_option_daily.csv"), daily["close"], EXPIRY)
rv20 = realized_vol(daily["close"], 20)
z = np.round(np.arange(-1.75, 1.501, 0.125), 3)
iv, edge, pct = vol_edge_surface(hist, rv20, z, T_ref)
edge, pct, iv = edge.loc[pct.index], pct, iv.loc[pct.index]
start = pct.dropna(how="all").index[0]
edge, pct, iv = edge.loc[start:], pct.loc[start:], iv.loc[start:]

dates = edge.index
wk_e = edge.resample("W-FRI").mean()
wk_p = pct.resample("W-FRI").mean()
# last row = today's actual (daily) slice so the white line is exactly "today"
wk_e = pd.concat([wk_e[wk_e.index < edge.index[-1] - pd.Timedelta(days=4)], edge.iloc[[-1]]])
wk_p = pd.concat([wk_p[wk_p.index < pct.index[-1] - pd.Timedelta(days=4)], pct.iloc[[-1]]])
wdates = wk_e.index
Y, X = np.meshgrid(z, mdates.date2num(wdates))   # X = date (long axis), Y = z
Z = wk_e.to_numpy()
P = wk_p.to_numpy()
cmap = matplotlib.colormaps["RdYlBu_r"]
norm = colors.Normalize(0, 1)
face = cmap(norm(np.nan_to_num(P, nan=0.5)))
face[np.isnan(P) | np.isnan(Z)] = (0, 0, 0, 0)

fig = plt.figure(figsize=(20, 11))
ax = fig.add_axes([0.0, 0.04, 0.66, 0.88], projection="3d", computed_zorder=False)
ax.plot_surface(X, Y, np.nan_to_num(Z, nan=np.nan), facecolors=face, rstride=1, cstride=1,
                linewidth=0, antialiased=False, shade=False)
zmin = np.nanmin(Z) * 1.1
# floor: rich/cheap map (sign of edge) with the zero line
ax.contourf(X, Y, np.nan_to_num(Z), levels=[-1e9, 0, 1e9], zdir="z", offset=zmin,
            colors=["#7f1d1d", "#14532d"], alpha=0.35)
ax.contour(X, Y, np.nan_to_num(Z), levels=[0], zdir="z", offset=zmin, colors="white", linewidths=0.8)
# 68% band edges and today's slice
for zz in (-1.0, 1.0):
    j = list(z).index(zz)
    ax.plot(X[:, j], [zz] * len(wdates), Z[:, j], color="#facc15", lw=1.5)
ax.plot([X[-1, 0]] * len(z), z, Z[-1], color="white", lw=3.5, zorder=10)
lo_i = np.nanargmin(Z)
ax.scatter([X.flat[lo_i]], [Y.flat[lo_i]], [Z.flat[lo_i]], color="white", s=30)
ax.set_zlim(zmin, np.nanmax(Z) * 1.1)
ax.set_ylabel("strike in sd moves, 18 trading days\n(yellow lines: 68% band edges)", labelpad=14)
ax.set_zlabel("vega x (IV - RV20), $ per contract", labelpad=12)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax.view_init(elev=28, azim=-62)
ax.set_box_aspect((1.8, 1.0, 0.75))
m = cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(m, ax=ax, shrink=0.5, pad=0.02, location="left")
cb.set_label("IV percentile vs its own history at that strike")

# today's slice --------------------------------------------------------------------
ax2 = fig.add_axes([0.70, 0.50, 0.28, 0.36])
today_e, today_p, today_iv = edge.iloc[-1], pct.iloc[-1], iv.iloc[-1]
ax2.bar(z, today_e, width=0.11, color=cmap(norm(today_p.fillna(0.5))))
ax2.axvspan(-1, 1, color="#facc15", alpha=0.08)
ax2.axhline(0, color="white", lw=0.6)
rng = edge.min(), edge.max()
ax2.plot(z, rng[0], color="#9ca3af", ls=":", lw=1, label="2026 min / max at each z")
ax2.plot(z, rng[1], color="#9ca3af", ls=":", lw=1)
atm_iv = float(np.interp(0, z, today_iv))
for zz in (-1.5, -1, 0, 1):
    K = spot * np.exp(zz * atm_iv * np.sqrt(T_ref))
    j = list(z).index(zz)
    ax2.annotate(f"K~{K:.0f}\nIV {today_iv.iloc[j]:.0%}\n{today_p.iloc[j]:.0%} pct",
                 (zz, today_e.iloc[j]), textcoords="offset points", xytext=(0, -38),
                 ha="center", fontsize=8)
ax2.set_title(f"Today ({asof.date()}) = white line on the surface, daily data", fontsize=11)
ax2.set_xlabel("z (sd moves)"); ax2.set_ylabel("$ per contract"); ax2.legend(fontsize=8, loc="upper right")

# history strip: where today sits in the whole surface --------------------------------
ax3 = fig.add_axes([0.70, 0.10, 0.28, 0.30])
band = [c for c in z if -1 <= c <= 1]
band_edge = edge[band].mean(axis=1)
band_pct = pct[band].mean(axis=1)
ax3.fill_between(dates, 0, band_edge, where=band_edge >= 0, color="#14532d", alpha=0.6, label="rich: IV > RV")
ax3.fill_between(dates, 0, band_edge, where=band_edge < 0, color="#7f1d1d", alpha=0.7, label="cheap: IV < RV")
ax3b = ax3.twinx()
ax3b.plot(dates, band_pct * 100, color="#facc15", lw=1.2, label="avg IV percentile (68% band)")
ax3b.set_ylim(0, 100); ax3b.set_ylabel("IV percentile", color="#facc15")
ax3.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
ax3.set_ylabel("avg $ edge, 68% band")
ax3.set_title("68% band through time: $ edge (fill) and IV percentile (line)", fontsize=11)
h1, l1 = ax3.get_legend_handles_labels(); h2, l2 = ax3b.get_legend_handles_labels()
ax3.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, -0.1))

worst = edge.stack().idxmin()
fig.suptitle(f"{TICKER} Vol Edge Surface  |  height = how much each strike is worth if IV snapped to realized "
             f"(vega x IV-RV)  |  color = where IV sits vs its own history", fontsize=14, y=0.985)
fig.text(0.37, 0.93,
         f"Today: 68% band avg edge ${band_edge.iloc[-1]:,.0f}/contract, IV pct {band_pct.iloc[-1]:.0%}\n"
         f"Deepest point on the surface: {worst[0]:%b %d} at z={worst[1]:+.2f} (${edge.stack().min():,.0f})\n"
         f"Spot {spot:.2f}, RV20 {rv20.iloc[-1]:.1%}, ATM IV {atm_iv:.1%}, expiry {EXPIRY}",
         fontsize=10, family="monospace", color="#2dd4bf",
         bbox=dict(boxstyle="round", fc="#0b1a1a", ec="#2dd4bf"), va="top")
fig.text(0.005, 0.005, "Surface = weekly averages. IV backed out of daily option closes (Jan-15-2027 contract, so early-2026 IV is longer-dated than RV20). "
         "Percentiles use only past days and start after 20 observations. Blank areas: strikes not covered by the 590-760 grid.",
         fontsize=8, color="#9ca3af")
fig.savefig(ROOT / "reports/6_vol_edge_surface.png", dpi=110, bbox_inches="tight")
print("today band edge", band_edge.iloc[-1], "pct", band_pct.iloc[-1], "worst", worst, edge.stack().min())
