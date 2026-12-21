"""Render the cheap-vol backtest PDF (run scripts/backtest_cheap_vol.py first)."""
import sys
from pathlib import Path
import textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quant.vol_backtest import block_bootstrap_mean, outcome_buckets

plt.rcParams.update({"text.parse_math": False, "font.size": 9})
R = pd.read_pickle(ROOT / "reports/.cheap_vol_results.pkl")
man, today = R["man"], R["today"]
MAIN = "Straddle 21d, TP +100%, hold to expiry"
STRUCTS = ["Delta-hedged 21d to expiry", "Straddle 21d, no TP, 5-day stop",
           "Straddle 21d, TP +50%, 10-day stop", "Straddle 42d, TP +50%, 10-day stop", MAIN]
SIG = {"Always (baseline)": man.ivrv > 0, "IV/RV<1": man.ivrv < 1, "IV/RV<0.8": man.ivrv < 0.8,
       "IV/RV<1 & RV calming": (man.ivrv < 1) & (man.rv_accel < 1),
       "IV/RV<0.8 & RV calming (today)": (man.ivrv < 0.8) & (man.rv_accel < 1),
       "VIX pct<20": man.iv_pct < 0.2, "IV/RV>1.5 (rich)": man.ivrv > 1.5}
COL = {"atm": "#2a78d6", "vix": "#9ca3af"}
pct = lambda x: f"{x:+.1%}"
date = "2026-12-18"
out = ROOT / f"reports/cheap_vol_backtest_{date}.pdf"

def ev_ci(col, mask):
    return block_bootstrap_mean(man.loc[mask.fillna(False), col].dropna())

with PdfPages(out) as pdf:
    # 1. summary -----------------------------------------------------------------------
    fig = plt.figure(figsize=(11, 8.5)); fig.suptitle("Buy vol when it is cheap? SPY/VIX backtest 2018-2026, QQQ option check 2026", fontsize=14)
    rows = []
    for sname, m in SIG.items():
        r = [sname]
        for tag in ("atm", "vix"):
            e, lo, hi = ev_ci(f"{MAIN}|{tag}", m)
            x = man.loc[m.fillna(False), f"{MAIN}|{tag}"].dropna()
            b = outcome_buckets(x, tp=1.0)
            ml = b.drop(f"+100% TP").idxmax()
            r += [f"{pct(e)} [{lo:+.0%},{hi:+.0%}]", f"{(x > 0).mean():.0%}", f"{b['+100% TP']:.0%}", f"{ml}: {b[ml]:.0%}"]
        r.append(int(m.fillna(False).sum()))
        rows.append(r)
    ax = fig.add_axes([0.02, 0.38, 0.96, 0.5]); ax.axis("off")
    hdr = ["Signal (entry-day info only)", "EV ATM-IV [90% CI]", "P(profit)", "P(TP)", "Most likely (ATM)",
           "EV VIX-priced [90% CI]", "P(profit)", "P(TP)", "Most likely (VIX)", "days"]
    tb = ax.table(cellText=rows, colLabels=hdr, loc="center", cellLoc="center",
                  colWidths=[0.2, 0.12, 0.06, 0.05, 0.13, 0.12, 0.06, 0.05, 0.13, 0.05])
    tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.6)
    for (i, j), cell in tb.get_celld().items():
        cell.set_text_props(wrap=True)
    ax.set_title(textwrap.fill(f"Structure: {MAIN} (unhedged, % of premium, after 0.5% cost each side). "
                 "EV = per trade, block-bootstrap CI. 'Most likely' excludes the TP bucket, shown separately.", 120), fontsize=9)
    txt = (f"VERDICT: 'Cheap' (IV < trailing RV20) is a real relative edge for buying vol: on the same structure it beats buying every day by "
           f"+16 pts of premium (paired 90% CI +6 to +27) under both pricing assumptions, and held out of sample (2023-26). "
           f"It is NOT a reliable absolute edge: EV is +9.9% if ATM IV sits 2 pts under VIX, about 0% if you pay VIX; 23 independent episodes, 52% positive. "
           f"It only works when you hold for realized movement (TP +100% / hold to expiry). Short holds that need IV to rise lose more after a cheap signal, "
           f"because cheap IV usually follows a spike that is already fading.\n\n"
           f"TODAY ({today['SPY date']}): SPY IV/RV20 {today['SPY IV/RV20']:.2f}, QQQ IV/RV20 {today['QQQ IV/RV20']:.2f}, both RV5 < RV20 (calming) -> signal ON, "
           f"in the 'deep cheap & calming' bucket (see row). VIX fell 23.8 -> 17.4 in 2 sessions (-27%): Greek trigger (h) ON. "
           f"Analysis only, not a recommendation; no order placed.")
    fig.text(0.03, 0.04, "\n".join(textwrap.fill(p, 170) for p in txt.split("\n")), fontsize=8.5, va="bottom")
    pdf.savefig(fig); plt.close(fig)

    # 2. EV by structure x signal ----------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11, 8.5), sharey=True)
    for ax, tag in zip(axes, ("atm", "vix")):
        names = list(SIG)[:4] + ["IV/RV>1.5 (rich)"]
        y = np.arange(len(STRUCTS)); w = 0.16
        for k, sname in enumerate(names):
            ev = [ev_ci(f"{st}|{tag}", SIG[sname]) for st in STRUCTS]
            ax.barh(y + (k - 2) * w, [e[0] * 100 for e in ev], w,
                    xerr=[[ (e[0]-e[1])*100 for e in ev], [(e[2]-e[0])*100 for e in ev]], label=sname, alpha=0.85, error_kw=dict(lw=0.6))
        ax.axvline(0, color="k", lw=0.8); ax.set_yticks(y); ax.set_yticklabels([textwrap.fill(s, 22) for s in STRUCTS])
        ax.set_xlabel("EV, % of premium per trade (90% CI)")
        ax.set_title("IV = VIX - 2 pts (approx ATM)" if tag == "atm" else "IV = VIX (conservative)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.suptitle("EV by structure and signal: the cheap signal only helps the hold-for-movement structure (bottom)", fontsize=12)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # 3. IV/RV deciles curve ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 8.5))
    man["dec"] = pd.qcut(man.ivrv, 10, labels=False)
    for st, ls in ((MAIN, "-"), ("Delta-hedged 21d to expiry", "--"), ("Straddle 21d, TP +50%, 10-day stop", ":")):
        for tag in ("atm", "vix"):
            g = man.groupby("dec").agg(x=("ivrv", "median"), y=(f"{st}|{tag}", "mean"))
            ax.plot(g.x, g.y * 100, ls, marker="o", color=COL[tag], label=f"{st} | {'ATM IV' if tag=='atm' else 'VIX'}")
    ax.axhline(0, color="k", lw=0.8); ax.axvline(1, color="r", lw=0.8, ls=":")
    ax.axvline(today["SPY IV/RV20"], color="#eb6834", lw=1.5); ax.text(today["SPY IV/RV20"], ax.get_ylim()[1]*0.9, " SPY today", color="#eb6834")
    ax.set_xlabel("IV / RV20 at entry (decile medians)"); ax.set_ylabel("EV, % of premium"); ax.legend(fontsize=7)
    ax.set_title("EV vs how cheap vol was at entry: monotone for the hold structure, flat for short holds")
    pdf.savefig(fig); plt.close(fig)

    # 4. episodes timeline ---------------------------------------------------------------------
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 8.5), gridspec_kw={"height_ratios": [2, 1]}, sharex=True)
    a1.plot(man.index, man.iv * 100, color="#9ca3af", lw=0.8, label="VIX")
    a1.plot(man.index, man.rv20 * 100, color="#2a78d6", lw=0.8, label="SPY RV20")
    a1.fill_between(man.index, 0, 90, where=man.ivrv < 1, color="#eb6834", alpha=0.25, label="signal ON (IV < RV20)")
    a1.set_ylim(0, 90); a1.legend(fontsize=8); a1.set_ylabel("vol %")
    for d, lab in (("2020-03-16", "COVID"), ("2022-06-13", "2022 bear"), ("2025-04-07", "Apr-25 tariffs"), ("2026-11-20", "Nov-26")):
        a1.axvline(pd.Timestamp(d), color="k", lw=0.5, ls=":"); a1.text(pd.Timestamp(d), 85, lab, fontsize=7)
    col = f"{MAIN}|atm"
    x = man.loc[man.ivrv < 1, col]
    a2.bar(x.index, x * 100, width=2, color=np.where(x > 0, "#16a34a", "#dc2626"))
    a2.axhline(0, color="k", lw=0.6); a2.set_ylabel("trade P&L % (signal days, ATM IV)")
    fig.suptitle("When the signal fired and what each signal-day trade made (23 independent episodes)", fontsize=12)
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    # 5. outcome buckets ---------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(11, 8.5))
    groups = {"Baseline (always)": SIG["Always (baseline)"], "IV/RV<1": SIG["IV/RV<1"],
              "IV/RV<1 & RV calming": SIG["IV/RV<1 & RV calming"]}
    bks = {k: outcome_buckets(man.loc[m.fillna(False), col], tp=1.0) for k, m in groups.items()}
    keys = list(dict.fromkeys(sum([list(b.index) for b in bks.values()], [])))
    keys = [k for k in keys if k != "+100% TP"] + ["+100% TP"]
    xs = np.arange(len(keys))
    for k, (name, b) in enumerate(bks.items()):
        e = man.loc[groups[name].fillna(False), col].mean()
        ax.bar(xs + (k - 1) * 0.27, b.reindex(keys).fillna(0) * 100, 0.27, label=f"{name}  EV {e:+.1%}")
    ax.set_xticks(xs); ax.set_xticklabels(keys, rotation=30, ha="right"); ax.set_ylabel("probability %")
    ax.set_title(f"Outcome distribution, {MAIN}, ATM-IV pricing: the signal moves mass out of the -100% to -50% buckets")
    ax.legend(); pdf.savefig(fig); plt.close(fig)

    # 6. walk-forward + QQQ real options --------------------------------------------------------
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 8.5))
    tr, te = man.loc[:"2022-12-31"], man.loc["2023-01-01":]
    th = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 99]
    for tag in ("atm", "vix"):
        c = f"{MAIN}|{tag}"
        a1.plot(range(len(th)), [tr.loc[tr.ivrv < t, c].mean() * 100 for t in th], "o-", color=COL[tag], label=f"train 2018-22, {tag.upper()}")
        a1.plot(range(len(th)), [te.loc[te.ivrv < t, c].mean() * 100 for t in th], "s--", color=COL[tag], label=f"test 2023-26, {tag.upper()}")
    a1.set_xticks(range(len(th))); a1.set_xticklabels([f"<{t}" if t < 99 else "all" for t in th])
    a1.axhline(0, color="k", lw=0.6); a1.set_xlabel("IV/RV20 threshold"); a1.set_ylabel("EV %"); a1.legend(fontsize=7)
    a1.set_title("Walk-forward: cheaper entry still beats 'all days' out of sample")
    q = R["q"]
    a2.scatter(q.ivrv, q.pnl_pct * 100, s=10, c=np.where(q.ivrv < 1, "#eb6834", "#2a78d6"))
    a2.axhline(0, color="k", lw=0.6); a2.axvline(1, color="r", ls=":", lw=0.8)
    qt = R["q_tab"]
    a2.set_title("QQQ 2026, real option closes: delta-hedged ATM, 10-day hold\n" +
                 "\n".join(f"{r.signal.split(' (')[0]}: {r['mean']:+.1%} (n={r.days})" for _, r in qt.iterrows()), fontsize=8)
    a2.set_xlabel("ATM IV / RV20 at entry"); a2.set_ylabel("P&L % of premium")
    fig.tight_layout(); pdf.savefig(fig); plt.close(fig)
print(out)
