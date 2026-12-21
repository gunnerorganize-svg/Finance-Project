# Finance-Project

- `Beta:VIX Algo`: thinkScript VIX-signal + beta-adjusted 1-day targets.
- `quant/`: Python quant toolkit. Each model from the "quant terminal" screenshots is
  implemented for real, unit-tested, and scored out of sample on QQQ.

Related: [Implied-Vol-and-Vega-Sensitivity](https://github.com/gunnerorganize-svg/Implied-Vol-and-Vega-Sensitivity)
is the standalone version of the vol visuals and the cheap-vol backtests below, packaged as
`ivvega` with its own tests and the call-vs-straddle study.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 10 model-correctness tests
python scripts/run_dashboard.py    # writes reports/1-4 *.png and reports/summary.md
python scripts/vol_dashboard.py     # writes reports/5_full_vol.png and reports/vol_summary.md
python scripts/vol_edge_surface.py  # writes reports/6_vol_edge_surface.png
```

## Modules

| Module | What it does | How it is verified |
|---|---|---|
| `vol_surface.py` | Hagan SABR, smile calibration, Dupire local vol (Gatheral total-variance form, arbitrage points -> NaN), BS greeks incl. vanna/charm | fit recovers known params; flat surface -> flat local vol; local skew steeper than implied |
| `garch.py` | GARCH(1,1) MLE, out-of-sample filter, forecast cone, Wilder ATR | recovers simulated persistence |
| `fokker_planck.py` | Crank-Nicolson FP solver with absorbing barrier = P(high of day < level) | matches reflection principle 2*Phi(a)-1 |
| `ranges.py` | HOD/LOD zones + calibration backtest vs prior-day H/L and open +/- ATR | coverage = nominal on simulated data |
| `microstructure.py` | Kyle's lambda (rolling OLS), tick-rule signing, Hawkes simulate + MLE | recovers branching ratio; lambda tracks true impact |
| `mfdfa.py` | MF-DFA, h(q), singularity spectrum f(alpha) | white noise -> H = 0.5, narrow spectrum |
| `vol_analytics.py` | Realized vol (close-close, Parkinson), BS IV inversion, trading-day time with NYSE holidays, +/-1 sd (68%) strike band, historical IV/vega per strike, vega peaks, realized vega P&L | IV round-trip; vega = 1-pt bump; band = 68.27%; matches Robinhood quotes within ~0.6 vol pt |
| `optimal_transport.py` | 1-D Wasserstein-2, McCann geodesic | W2(N(0,1), N(2,1)) = 2 |

## What the QQQ data says (2018-2026; last 900 days scored out of sample)

- **HOD/LOD zones work, but need skew.** With symmetric GARCH + reflection-principle zones, the
  90% high-of-day zone held 90.2% of the time, while the 90% low-of-day zone held only 83.4%
  (fat downside tail). Calibrating the two sides separately in-sample gives 92.9% / 91.7%.
- A single "92.4% HOD zone" from a vol surface is not a real thing: an implied-vol surface prices
  options; it does not locate the high of day.
- Kyle's lambda / Hawkes spikes are real measurements of liquidity and clustering, but marking
  the HOD on them is done after the fact. Use them as features and test them; don't treat them as signals yet.
- After GARCH standardisation, calm and stressed regimes are about 0.13 sigma apart in W2: GARCH
  already explains most of the regime difference.

The SABR parameters in `reports/1_vol_surface.png` are illustrative; feed a real option chain
into `fit_sabr` per expiry to get a market surface. Data in `data/` was pulled from Robinhood.

## Full vol visual (`reports/5_full_vol.png`)

Seven panels for one ticker and one expiry:
1. Historical realized vol since 2018 (RV10/20/60, Parkinson) with ATM IV overlaid.
2. Live IV smile with the 68% band (+/-1 sd to expiry) shaded.
3. Historical IV of the 68% band (each day's own band, vega-weighted) vs ATM IV and RV20.
4. IV/RV over time, plus IV minus the vol that then realized over the next 20 days.
5. Vega by strike now, band strikes highlighted.
6. Historical ATM and per-strike vega with peaks marked.
7. Realized vega: daily P&L from IV changes (vega(t-1) x dIV) on a 1-lot of each band strike, vs total P&L.

To refresh or switch ticker, pull from Robinhood: daily OHLC (`get_equity_historicals`),
the chain snapshot with IV/vega (`get_option_instruments` + `get_option_quotes`), and daily
option closes for the strikes (`get_option_historicals`), save them in the same formats under
`data/`, and set `TICKER`/`EXPIRY` at the top of `scripts/vol_dashboard.py`.

## Vol Edge Surface (`reports/6_vol_edge_surface.png`)

One surface that answers both "where is vol historically" and "how sensitive is it":

- **Axes:** date x strike, with strikes measured in standard-deviation moves over the next
  18 trading days (|z| <= 1 is the 68% band), so the grid stays comparable as price moves.
- **Height:** vega x (IV - RV20) in $ per contract, i.e. what each strike would gain or lose if
  its implied vol snapped to realized. The sign says rich or cheap; the size is the sensitivity.
- **Color:** IV percentile at that strike against its own past (no look-ahead).
- **Floor:** green where IV > RV, red where IV < RV. Side panels show today's slice and the
  68% band through time.
