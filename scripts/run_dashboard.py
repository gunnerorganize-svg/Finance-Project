"""Render the quant dashboard from real QQQ data in data/ and write reports/.

    python scripts/run_dashboard.py

Every number on a chart comes from a fitted model or an out-of-sample test.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from quant import fokker_planck as fp
from quant.data import load_ohlc_csv
from quant.garch import fit_garch11, garch_filter, garch_forecast_cone
from quant.mfdfa import mfdfa
from quant.microstructure import fit_hawkes, hawkes_intensity, kyle_lambda, tick_rule_sign
from quant.optimal_transport import geodesic_density, wasserstein2
from quant.ranges import backtest_bands
from quant.vol_surface import dupire_local_vol, sabr_surface

OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)
plt.style.use("dark_background")
BOX = dict(boxstyle="round", fc="#0b1a1a", ec="#2dd4bf", alpha=0.9)
lines = []


def log(s=""):
    print(s)
    lines.append(s)


daily = load_ohlc_csv(ROOT / "data/qqq_daily.csv")
minute = pd.read_csv(ROOT / "data/qqq_minute.csv", parse_dates=["time"])
ret = np.diff(np.log(daily["close"].to_numpy()))

# ---------------------------------------------------------------- 1. surface
k = np.linspace(-0.4, 0.4, 81)
T = np.linspace(1 / 365, 30 / 365, 40)
sabr = dict(alpha=0.18, beta=0.7, rho=-0.68, nu=0.82)  # illustrative, see README
iv = sabr_surface(k, T, **sabr)
lv = dupire_local_vol(k, T, iv)
fig = plt.figure(figsize=(14, 6))
for i, (Z, title) in enumerate([(iv, "SABR implied vol"), (lv, "Dupire local vol (NaN = arbitrage)")]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    KK, TT = np.meshgrid(k, T * 365)
    ax.plot_surface(KK, TT, np.nan_to_num(Z, nan=np.nanmin(Z)), cmap="turbo", alpha=0.9)
    ax.set_xlabel("log-moneyness ln(K/F)"); ax.set_ylabel("days to expiry"); ax.set_title(title)
fig.text(0.02, 0.03, "SABR " + ", ".join(f"{k_}={v:.2f}" for k_, v in sabr.items())
         + "  |  illustrative params: fit a real chain with quant.vol_surface.fit_sabr",
         family="monospace", color="#2dd4bf", bbox=BOX)
fig.savefig(OUT / "1_vol_surface.png", dpi=110, bbox_inches="tight"); plt.close(fig)

# ---------------------------------------------------------------- 2. zones
bt = backtest_bands(daily)
params = bt.attrs["garch"]
log("## HOD/LOD band backtest (QQQ daily, out of sample)")
log(f"Train/test split 60/40, test days = {bt.attrs['n_test']}")
log(bt.round(3).to_markdown(index=False))
log()

sig, next_sig = garch_filter(ret, params)
split = int(len(daily) * 0.6)
o, h, l = (daily[c].to_numpy() for c in ("open", "high", "low"))
sig_full = np.concatenate([[np.nan], sig])
z_up = np.log(h / o)[20:split] / sig_full[20:split]
z_dn = -np.log(l / o)[20:split] / sig_full[20:split]
last_day = minute["time"].dt.date.max()
sess = minute[minute["time"].dt.date == last_day].reset_index(drop=True)
day_sig = sig_full[-1]  # forecast for the last daily bar, made with prior closes only
o_day = sess["open"].iloc[0]
fig, ax = plt.subplots(figsize=(13, 6))
ax.plot(sess.index, sess["close"], color="#93c5fd", lw=1)
for q, a in ((0.5, 0.15), (0.8, 0.25), (0.9, 0.35)):
    up = o_day * np.exp(day_sig * np.nanquantile(z_up, q))
    dn = o_day * np.exp(-day_sig * np.nanquantile(z_dn, q))
    ax.axhline(up, color="#ef4444", alpha=a + 0.3, lw=2)
    ax.axhline(dn, color="#22c55e", alpha=a + 0.3, lw=2)
    ax.text(392, up, f" HOD {int(q*100)}%: {up:.2f}", color="#ef4444", va="center")
    ax.text(392, dn, f" LOD {int(q*100)}%: {dn:.2f}", color="#22c55e", va="center")
ax.axhline(o_day, color="gray", ls="--", lw=1)
ax.set_xlim(0, 450); ax.set_title(f"QQQ {last_day} 1-min: GARCH + skew-calibrated HOD/LOD zones (forecast made pre-open)")
ax.set_xlabel("session minute")
cov = bt[(bt.model == "GARCH+empirical-skew") & (bt.nominal == 0.9)].iloc[0]
ax.text(0.01, 0.02, f"Out-of-sample: 90% HOD zone held {cov.high_coverage:.1%}, "
        f"90% LOD zone held {cov.low_coverage:.1%}\nGARCH a={params['alpha']:.3f} b={params['beta']:.3f} "
        f"next-day vol={next_sig:.2%}", family="monospace", color="#2dd4bf", bbox=BOX, va="bottom", transform=ax.transAxes)
fig.savefig(OUT / "2_hod_lod_zones.png", dpi=110, bbox_inches="tight"); plt.close(fig)
last_close = daily["close"].iloc[-1]
log(f"## Next session zones (sigma forecast {next_sig:.2%}, anchored to last close {last_close:.2f}; re-anchor to the actual open)")
for q in (0.5, 0.8, 0.9, 0.95):
    log(f"- {int(q*100)}%: HOD <= {last_close*np.exp(next_sig*np.nanquantile(z_up, q)):.2f}, "
        f"LOD >= {last_close*np.exp(-next_sig*np.nanquantile(z_dn, q)):.2f}")
log()

# ---------------------------------------------------------------- 3. four panels
fig = plt.figure(figsize=(16, 11))
# 3a Fokker-Planck with absorbing barrier at the 90% HOD level
ax = fig.add_subplot(2, 2, 1, projection="3d")
x = np.linspace(-5, 3, 801); t = np.linspace(0, 1, 201)
a90 = fp.max_quantile(1.0, 0.9)
p = fp.solve_fokker_planck(x, t, norm.pdf(x, 0, 0.05), 1.0, barrier=a90)
XX, TT = np.meshgrid(x[::8], t[::5])
ax.plot_surface(XX, TT, p[::5, ::8], cmap="inferno")
s_end = fp.survival(p, x)[-1]
ax.set_title(f"1. Fokker-Planck, absorbing barrier at {a90:.2f} sigma\n"
             f"P(HOD below barrier): PDE {s_end:.3f} vs closed form 0.900")
ax.set_xlabel("x / daily sigma"); ax.set_ylabel("session fraction")

# 3b Kyle's lambda (tick-rule signed volume) + Hawkes on large-move minutes, last session
ax = fig.add_subplot(2, 2, 2)
sign = tick_rule_sign(sess["close"])
dp = sess["close"].diff().to_numpy()
lam = kyle_lambda(dp, sign * sess["volume"].to_numpy() / 1e3, 30)
ax.plot(lam, color="#5eead4", label="Kyle's lambda ($ per 1k signed shares, 30-min OLS)")
r1 = np.abs(np.diff(np.log(minute["close"].to_numpy())))
thresh = np.quantile(r1, 0.9)
all_ev = np.where(r1 > thresh)[0].astype(float) + np.random.default_rng(0).uniform(0, 1, (r1 > thresh).sum())
hk = fit_hawkes(np.sort(all_ev), len(r1))
ev_s = np.where(np.abs(np.diff(np.log(sess["close"].to_numpy()))) > thresh)[0].astype(float)
inten = hawkes_intensity(ev_s, np.arange(390.0), hk["mu"], hk["alpha"], hk["beta"])
ax2 = ax.twinx(); ax2.fill_between(np.arange(390), inten, color="#be185d", alpha=0.4)
ax2.set_ylabel("Hawkes intensity (big-move minutes)")
hod_min = int(sess["high"].idxmax())
ax.axvline(hod_min, color="white", ls="--", lw=1, label=f"actual HOD (min {hod_min}), marked after the fact")
ax.legend(loc="upper left", fontsize=8); ax.set_xlabel("session minute")
ax.set_title(f"2. Kyle's lambda + Hawkes  (branching ratio {hk['branching_ratio']:.2f})")
log(f"## Microstructure ({len(minute)//390} sessions of 1-min QQQ)")
log(f"- Hawkes on top-decile |return| minutes: mu={hk['mu']:.3f}/min, branching={hk['branching_ratio']:.2f}, decay={hk['beta']:.3f}/min")
corr = pd.Series(lam).corr(pd.Series(np.abs(sess['close'].to_numpy() - sess['high'].max())))
log(f"- Kyle lambda vs distance-from-HOD correlation (last session): {corr:.2f}")

# 3c MF-DFA: real minute returns vs shuffled surrogate
ax = fig.add_subplot(2, 2, 3)
r_min = np.diff(np.log(minute["close"].to_numpy()))
mf = mfdfa(r_min, qs=np.linspace(-3, 3, 25))
sh = mfdfa(np.random.default_rng(1).permutation(r_min), qs=np.linspace(-3, 3, 25))
ax.plot(mf["alpha"], mf["f"], color="#a855f7", label=f"QQQ 1-min  H={mf['hurst']:.2f}, width={mf['width']:.2f}")
ax.plot(sh["alpha"], sh["f"], color="#67e8f9", label=f"shuffled  H={sh['hurst']:.2f}, width={sh['width']:.2f}")
ax.set_xlabel("Holder exponent alpha"); ax.set_ylabel("f(alpha)"); ax.legend()
ax.set_title("3. MF-DFA singularity spectrum (shuffle = no-memory baseline)")
log(f"- MF-DFA: H={mf['hurst']:.3f} (shuffled {sh['hurst']:.3f}); spectrum width {mf['width']:.3f} (shuffled {sh['width']:.3f})")

# 3d GARCH cone vs ATR envelope
ax = fig.add_subplot(2, 2, 4)
cone = garch_forecast_cone({**params, "next_vol": next_sig}, 60)  # start from today's vol
lr = params["long_run_vol"] * np.sqrt(cone["steps"]) * 2
ax.fill_between(cone["steps"], cone["lower"], cone["upper"], color="#4c1d95", alpha=0.7, label="GARCH(1,1) +/-2 sigma (term structure)")
ax.plot(cone["steps"], lr, color="#facc15", lw=1, ls="--", label="long-run vol +/-2 sigma")
ax.plot(cone["steps"], -lr, color="#facc15", lw=1, ls="--")
ax.set_xlabel("forward horizon (trading days)"); ax.set_ylabel("cumulative log return"); ax.legend(fontsize=8)
ax.set_title(f"4. GARCH cone from today's vol {next_sig:.2%}/day (persistence {params['persistence']:.3f})")
fig.tight_layout(); fig.savefig(OUT / "3_microstructure_panels.png", dpi=110, bbox_inches="tight"); plt.close(fig)
log()

# ---------------------------------------------------------------- 4. optimal transport
z = ret[1:] / sig[1:]  # returns standardised by their own pre-day forecast
regime = sig[1:]
lo_r, hi_r = z[regime <= np.median(regime)], z[regime > np.median(regime)]
w2 = wasserstein2(lo_r, hi_r)
grid = np.linspace(-5, 5, 400)
fig, ax = plt.subplots(figsize=(12, 6))
ax.fill_between(grid, geodesic_density(lo_r, hi_r, 0, grid), color="#2dd4bf", alpha=0.3, label="mu0: calm regime (GARCH vol <= median)")
for tt, c in ((0.25, "#a5f3fc"), (0.5, "#f0abfc"), (0.75, "#f472b6")):
    ax.plot(grid, geodesic_density(lo_r, hi_r, tt, grid), ls="--", color=c, label=f"W2 geodesic t={tt}")
ax.fill_between(grid, geodesic_density(lo_r, hi_r, 1, grid), color="#facc15", alpha=0.3, label="mu1: stressed regime")
ax.set_xlabel("daily return / GARCH forecast sigma"); ax.set_ylabel("density"); ax.legend()
ax.set_title(f"Optimal transport between vol regimes: W2 = {w2:.3f} sigma "
             f"(a W2 near 0 means GARCH already standardises both regimes)")
fig.savefig(OUT / "4_wasserstein.png", dpi=110, bbox_inches="tight"); plt.close(fig)
log(f"## Optimal transport\n- W2(calm, stressed standardized returns) = {w2:.3f} sigma; "
    f"std calm={lo_r.std():.3f}, stressed={hi_r.std():.3f}")

(OUT / "summary.md").write_text("# Quant dashboard summary (QQQ)\n\n" + "\n".join(lines) + "\n")
