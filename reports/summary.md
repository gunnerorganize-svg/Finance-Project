# Quant dashboard summary (QQQ)

## HOD/LOD band backtest (QQQ daily, out of sample)
Train/test split 60/40, test days = 900
| model                |   nominal |   high_coverage |   low_coverage |   avg_width_pct |
|:---------------------|----------:|----------------:|---------------:|----------------:|
| GARCH+reflection     |      0.5  |           0.509 |          0.506 |           1.153 |
| GARCH+empirical-skew |      0.5  |           0.52  |          0.493 |           1.15  |
| GARCH+reflection     |      0.8  |           0.796 |          0.757 |           2.19  |
| GARCH+empirical-skew |      0.8  |           0.822 |          0.806 |           2.431 |
| GARCH+reflection     |      0.9  |           0.902 |          0.834 |           2.811 |
| GARCH+empirical-skew |      0.9  |           0.929 |          0.917 |           3.387 |
| GARCH+reflection     |      0.95 |           0.949 |          0.887 |           3.349 |
| GARCH+empirical-skew |      0.95 |           0.963 |          0.96  |           4.178 |
| prior-day H/L        |    nan    |           0.446 |          0.576 |           1.417 |
| open +/- 1 ATR       |    nan    |           0.941 |          0.881 |           3.188 |

## Next session zones (sigma forecast 2.10%, anchored to last close 640.57; re-anchor to the actual open)
- 50%: HOD <= 646.81, LOD >= 634.86
- 80%: HOD <= 652.85, LOD >= 627.60
- 90%: HOD <= 656.48, LOD >= 621.32
- 95%: HOD <= 659.57, LOD >= 616.23

## Microstructure (10 sessions of 1-min QQQ)
- Hawkes on top-decile |return| minutes: mu=0.015/min, branching=0.86, decay=0.067/min
- Kyle lambda vs distance-from-HOD correlation (last session): 0.32
- MF-DFA: H=0.474 (shuffled 0.417); spectrum width 0.449 (shuffled 0.324)

## Optimal transport
- W2(calm, stressed standardized returns) = 0.126 sigma; std calm=1.034, stressed=0.960
