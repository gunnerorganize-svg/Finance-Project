# Finance-Project

- `Beta:VIX Algo`: thinkScript VIX-signal + beta-adjusted 1-day targets.
- `quant/`: Python quant toolkit. Each model from the "quant terminal" screenshots is
  implemented for real, unit-tested, and scored out of sample on QQQ.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests          # 10 model-correctness tests
python scripts/run_dashboard.py    # writes reports/*.png and reports/summary.md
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
