import numpy as np
import pytest
from scipy.stats import norm

from quant import fokker_planck as fp
from quant.data import simulate_garch_ohlc, simulate_intraday_flow
from quant.garch import fit_garch11, garch_forecast_cone
from quant.mfdfa import mfdfa
from quant.microstructure import fit_hawkes, kyle_lambda, simulate_hawkes
from quant.optimal_transport import wasserstein2
from quant.ranges import backtest_bands
from quant.vol_surface import dupire_local_vol, fit_sabr, sabr_surface, sabr_vol


def test_sabr_atm_continuity_and_fit_recovers_params():
    F, T = 1.0, 0.5
    p = dict(alpha=0.3, beta=0.7, rho=-0.5, nu=0.8)
    near = sabr_vol(np.array([F * (1 + 1e-6)]), F, T, **p)[0]
    atm = sabr_vol(np.array([F]), F, T, **p)[0]
    assert abs(near - atm) < 1e-5
    K = F * np.exp(np.linspace(-0.3, 0.3, 25))
    fit = fit_sabr(K, sabr_vol(K, F, T, **p), F, T, beta=0.7)
    assert fit["rmse"] < 1e-6
    assert fit["rho"] == pytest.approx(-0.5, abs=1e-3)
    assert fit["nu"] == pytest.approx(0.8, abs=1e-3)


def test_dupire_flat_surface_gives_flat_local_vol():
    k = np.linspace(-0.4, 0.4, 41)
    T = np.linspace(0.05, 1.0, 20)
    lv = dupire_local_vol(k, T, np.full((len(T), len(k)), 0.2))
    assert np.allclose(lv, 0.2, atol=1e-6)


def test_dupire_skew_local_vol_steeper_than_implied():
    k = np.linspace(-0.3, 0.3, 61)
    T = np.linspace(0.1, 1.0, 30)
    iv = sabr_surface(k, T, 0.3, 1.0, -0.6, 0.6)
    lv = dupire_local_vol(k, T, iv)
    i = 15
    slope_iv = np.polyfit(k[25:36], iv[i, 25:36], 1)[0]
    slope_lv = np.polyfit(k[25:36], lv[i, 25:36], 1)[0]
    assert slope_lv < slope_iv < 0  # local skew ~2x implied skew near ATM


def test_garch_recovers_simulated_params():
    df = simulate_garch_ohlc(n_days=4000, seed=3)
    r = np.diff(np.log(df["close"].to_numpy()))
    fit = fit_garch11(r)
    assert fit["persistence"] == pytest.approx(0.98, abs=0.02)
    cone = garch_forecast_cone(fit, 60)
    assert np.all(np.diff(cone["upper"]) > 0)


def test_fokker_planck_barrier_matches_reflection_principle():
    sigma, a = 1.0, 1.0
    x = np.linspace(-6, 3, 1801)
    t = np.linspace(0, 1, 801)
    p0 = norm.pdf(x, 0, 0.02)
    p = fp.solve_fokker_planck(x, t, p0, sigma, barrier=a)
    s = fp.survival(p, x)[-1]
    assert s == pytest.approx(2 * norm.cdf(a) - 1, abs=0.01)


def test_hawkes_mle_recovers_branching_ratio():
    ev = simulate_hawkes(1.0, 0.6, 2.0, 3000, seed=4)
    fit = fit_hawkes(ev, 3000)
    assert fit["alpha"] == pytest.approx(0.6, abs=0.06)
    assert fit["mu"] == pytest.approx(1.0, abs=0.15)


def test_kyle_lambda_tracks_true_impact():
    df = simulate_intraday_flow()
    lam = kyle_lambda(df["dprice"], df["signed_volume"], 30)
    ok = ~np.isnan(lam)
    assert np.corrcoef(lam[ok], df["true_lambda"][ok])[0, 1] > 0.8


def test_mfdfa_white_noise_hurst_half():
    x = np.random.default_rng(5).normal(size=2**14)
    res = mfdfa(x)
    assert res["hurst"] == pytest.approx(0.5, abs=0.05)
    assert res["width"] < 0.3  # monofractal


def test_wasserstein_gaussians():
    rng = np.random.default_rng(6)
    a, b = rng.normal(0, 1, 200_000), rng.normal(2, 1, 200_000)
    assert wasserstein2(a, b) == pytest.approx(2.0, abs=0.02)


def test_band_backtest_calibrated_on_model_data():
    df = simulate_garch_ohlc(n_days=3000, seed=7)
    res = backtest_bands(df)
    m = res[res.model == "GARCH+reflection"]
    assert np.all(np.abs(m.high_coverage - m.nominal) < 0.05)
    assert np.all(np.abs(m.low_coverage - m.nominal) < 0.05)


def test_implied_vol_roundtrip_and_vega():
    from quant.vol_analytics import bs_price, bs_vega, implied_vol, one_sigma_band
    S, K, T, sig = 680.0, 700.0, 18 / 252, 0.21
    for call in (True, False):
        p = bs_price(S, K, T, sig, 0.037, 0.0055, call)
        assert implied_vol(p, S, K, T, 0.037, 0.0055, call) == pytest.approx(sig, abs=1e-6)
    bump = bs_price(S, K, T, sig + 0.01) - bs_price(S, K, T, sig)
    assert bs_vega(S, K, T, sig) == pytest.approx(bump, rel=0.02)
    lo, hi = one_sigma_band(S, sig, T)
    z = np.log(hi / S) / (sig * np.sqrt(T))
    assert norm.cdf(z) - norm.cdf(-z) == pytest.approx(0.6827, abs=1e-3)


def test_vega_pnl_attribution():
    import pandas as pd
    from quant.vol_analytics import realized_vega_pnl
    h = pd.DataFrame({"date": [1, 2], "strike": [100.0, 100.0], "iv": [0.20, 0.22],
                      "vega": [0.5, 0.5], "close": [5.0, 6.0]})
    out = realized_vega_pnl(h)
    assert out["vega_pnl"].iloc[-1] == pytest.approx(0.5 * 2 * 100)
    assert out["total_pnl"].iloc[-1] == pytest.approx(100)


def test_vol_edge_surface_zero_when_iv_equals_rv():
    import pandas as pd
    from quant.vol_analytics import bs_price, vol_edge_surface
    dates = pd.bdate_range("2026-01-01", periods=30)
    rows = []
    for d in dates:
        for k in range(90, 111, 5):
            c = k >= 100
            rows.append(dict(date=d, strike=float(k), spot=100.0, T=0.1, iv=0.2,
                             vega=0.1, close=bs_price(100, k, 0.1, 0.2, call=c)))
    rv = pd.Series(0.2, index=dates)
    iv, edge, pct = vol_edge_surface(pd.DataFrame(rows), rv, np.array([-0.5, 0.0, 0.5]), 0.1)
    assert np.allclose(edge.to_numpy(), 0, atol=1e-9)
    assert np.allclose(iv.to_numpy(), 0.2)


def test_hedged_straddle_flat_path_loses_premium_less_intrinsic():
    from quant.vol_backtest import hedged_straddle_pnl, managed_straddle
    path = np.full(22, 100.0)
    pnl, prem, vega = hedged_straddle_pnl(path, 0.2, cost_frac=0, hedge_cost_bps=0)
    assert pnl == pytest.approx(-prem)          # no movement: lose the whole premium
    c = np.full(30, 100.0); iv = np.full(30, 0.2)
    r, j = managed_straddle(c, c, c, iv, 0, tenor=21, hold=21, tp=1.0, side_cost=0)
    assert r == pytest.approx(-1.0) and j == 21


def test_hedged_straddle_earns_when_realized_exceeds_implied():
    from quant.vol_backtest import hedged_straddle_pnl
    rng = np.random.default_rng(0)
    res = [hedged_straddle_pnl(100 * np.exp(np.cumsum(np.r_[0, rng.normal(0, 0.4 / np.sqrt(252), 21)])),
                               0.2, cost_frac=0, hedge_cost_bps=0)[0] for _ in range(400)]
    assert np.mean(res) > 0
