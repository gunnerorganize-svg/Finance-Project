"""Multifractal detrended fluctuation analysis (Kantelhardt et al. 2002)."""
from __future__ import annotations

import numpy as np


def mfdfa(x, scales=None, qs=None, order=1):
    x = np.asarray(x, float)
    N = len(x)
    if scales is None:
        scales = np.unique(np.logspace(np.log10(16), np.log10(N // 4), 20).astype(int))
    if qs is None:
        qs = np.linspace(-4, 4, 33)
    qs = np.asarray(qs, float)
    y = np.cumsum(x - x.mean())
    Fq = np.empty((len(qs), len(scales)))
    for j, s in enumerate(scales):
        n = N // s
        segs = np.concatenate([y[: n * s].reshape(n, s), y[N - n * s:].reshape(n, s)])
        t = np.arange(s)
        V = np.vander(t, order + 1)
        coef, *_ = np.linalg.lstsq(V, segs.T, rcond=None)
        var = np.mean((segs.T - V @ coef) ** 2, axis=0)
        var = var[var > 0]
        for i, q in enumerate(qs):
            if abs(q) < 1e-9:
                Fq[i, j] = np.exp(0.5 * np.mean(np.log(var)))
            else:
                Fq[i, j] = np.mean(var ** (q / 2)) ** (1 / q)
    ls = np.log(scales)
    h = np.array([np.polyfit(ls, np.log(Fq[i]), 1)[0] for i in range(len(qs))])
    tau = qs * h - 1
    alpha = np.gradient(tau, qs)
    f = qs * alpha - tau
    return {"q": qs, "h": h, "tau": tau, "alpha": alpha, "f": f,
            "scales": np.asarray(scales), "Fq": Fq,
            "hurst": float(np.interp(2.0, qs, h)),
            "width": float(alpha.max() - alpha.min())}
