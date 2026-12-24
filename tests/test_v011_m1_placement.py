"""Tests for mismatch-specific trust-weighted LD-free placement (M1) and smooth K=0 ranking."""
from __future__ import annotations

import math

import numpy as np
from scipy import sparse

import apsidal
from apsidal import _spectral


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    return rho ** np.abs(idx[:, None] - idx[None, :])


def _make_banded_csr(p: int, bw: int = 10, rho: float = 0.75) -> sparse.csr_matrix:
    diags = [np.ones(p, dtype=np.float64)]
    offs = [0]
    for k in range(1, bw + 1):
        v = np.full(p - k, rho ** k, dtype=np.float64)
        diags.extend([v, v])
        offs.extend([k, -k])
    return sparse.diags(diags, offs, shape=(p, p), format="csr")


def test_v011_m1_k0_smooth_ranking_nonzero_subcalling():
    """Severe LD mismatch that suppresses IBSS (K=0) emits smooth non-zero PIPs < 0.5 and 0 CS."""
    rng = np.random.default_rng(1101)
    p = 120
    Rt = _ar1(p, 0.90)
    X = rng.standard_normal((16, p))
    X -= X.mean(axis=0, keepdims=True)
    X /= np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    Rr = (X.T @ X) / 16.0
    np.fill_diagonal(Rr, 1.0)
    Lt = np.linalg.cholesky(Rt)
    z = 11.0 * Rt[:, 60] + Lt @ rng.standard_normal(p)
    res = apsidal.finemap(z, Rr, n_threads=1)
    assert res.alpha.shape == (0, p)
    assert len(res.credible_sets) == 0
    assert float(np.max(res.pip)) > 0.05
    assert float(np.max(res.pip)) < 0.5
    assert int(np.argmax(res.pip)) == int(np.argmax(np.abs(z)))
    assert np.all(np.isfinite(res.pip)) and np.all(res.pip >= 0.0)


def test_v011_m1_mismatched_placement_sharper_and_contracts():
    """Under mismatched LD, M1 sharpens causal PIP while preserving exact lbf==logsumexp, alpha==softmax, and dense==FactoredLD parity."""
    rng = np.random.default_rng(1108)
    p = 40
    Rt = _ar1(p, 0.85)
    Lt = np.linalg.cholesky(Rt)
    Xr = rng.standard_normal((250, p)) @ np.linalg.cholesky(_ar1(p, 0.80)).T
    Xr -= Xr.mean(axis=0, keepdims=True)
    Xr /= np.sqrt(np.mean(Xr * Xr, axis=0, keepdims=True))
    Rr = (Xr.T @ Xr) / 250.0
    np.fill_diagonal(Rr, 1.0)
    z = 11.0 * Rt[:, 10] - 10.0 * Rt[:, 30] + Lt @ rng.standard_normal(p)
    lp = np.full(p, -math.log(p), dtype=np.float64)

    be = "cpp" if apsidal._native.native_available() else "numpy"
    rd = apsidal.finemap(z, Rr, backend=be, n_threads=1)
    rf = apsidal.finemap(z, apsidal.FactoredLD(Xr), backend=be, n_threads=1)
    rp = apsidal.finemap(z, Rr, backend="numpy", n_threads=1)
    r4 = apsidal.finemap(z, Rr, backend=be, n_threads=4)

    assert rd.s_mismatch > 0.0 and rd.alpha.shape[0] == 2
    for l in range(rd.alpha.shape[0]):
        lse = _spectral.logsumexp_1d(rd.lbf_variable[l] + lp)
        assert abs(float(rd.lbf[l]) - lse) < 1e-12
        al_chk = _spectral.softmax_1d(rd.lbf_variable[l] + lp)
        assert float(np.max(np.abs(rd.alpha[l] - al_chk))) < 1e-12
    assert float(np.max(np.abs(rd.pip - rf.pip))) < 1e-8
    assert abs(rd.elbo - rf.elbo) < 1e-9
    assert float(np.max(np.abs(rd.pip - rp.pip))) < 1e-8
    assert float(np.max(np.abs(rd.pip - r4.pip))) == 0.0
    rcov = apsidal.finemap(z, Rr, coverage=0.50, backend=be, n_threads=1)
    assert float(np.max(np.abs(rd.pip - rcov.pip))) == 0.0
    perm = rng.permutation(p)
    sgn = rng.choice([-1.0, 1.0], size=p)
    rom = apsidal.finemap(z[perm] * sgn, Rr[np.ix_(perm, perm)] * np.outer(sgn, sgn), backend=be, n_threads=1)
    assert float(np.max(np.abs(rd.pip - rom.pip[np.argsort(perm)]))) < 1e-8
    # M1 sharpens causal placement relative to spectral-only baseline (v0.10.0: pip[30]=0.9938, lbf[0]=34.63)
    assert float(rd.pip[10]) > 0.9995 and float(rd.pip[30]) > 0.996
    assert float(rd.lbf[0]) > 37.0


def test_v011_m1_exact_matched_zero_perturbation_and_subthreshold_null_guard():
    """On matched LD (s_mis=0, a_res=0), sig_mis==0 identically; sub-threshold components never cross log_prior_odds."""
    from apsidal import _finemap

    s2_bg, sig_mis, mv = _finemap._mismatch_variance_decomp(
        sigma2=1.45, s_mis=0.0, tau2=0.12, a_res=0.0, mean_g=0.18, mean_l2=15.0,
    )
    assert sig_mis == 0.0
    assert abs(s2_bg - 1.45) < 1e-14
    assert abs(mv - (1.45 + 0.12 * 15.0)) < 1e-14

    p = 200
    lp = np.full(p, -math.log(p), dtype=np.float64)
    lo = 4.5
    a_bl = np.ones(p, dtype=np.float64)
    c_bl = np.zeros(p, dtype=np.float64)
    c_bl[0] = 10.0
    _, _, _, lv, lm, v, _ = _finemap._ser_step_target_lbf(
        a_bl, c_bl, lp, lbf_w=2.0, log_prior_odds=lo, use_native_ser=False, n_threads=1,
    )
    assert v > 0.0
    assert lm <= 2.0 + 1e-9 and lm < lo
    assert abs(lm - _spectral.logsumexp_1d(lv + lp)) < 1e-12


def test_v011_m1_sparse_lanczos_k0_and_mismatched_parity():
    """Sparse Lanczos K=0 ranking matches dense to 1e-8 and emits non-zero sub-calling PIP."""
    p = 3000
    Rt = _make_banded_csr(p, bw=10, rho=0.80)
    Rr = _make_banded_csr(p, bw=10, rho=0.45)
    rng = np.random.default_rng(1106)
    z_k0 = 4.0 * Rt[:, 1500].toarray().ravel() + rng.standard_normal(p)
    _spectral.clear_ld_cache()
    r_sp = apsidal.finemap(z_k0, Rr, n_threads=1)
    _spectral.clear_ld_cache()
    r_dn = apsidal.finemap(z_k0, Rr.toarray(), n_threads=1)
    assert r_sp.alpha.shape[0] == 0 and r_dn.alpha.shape[0] == 0
    assert len(r_sp.credible_sets) == 0
    assert 0.0 < float(np.max(r_sp.pip)) < 0.5
    assert int(np.argmax(r_sp.pip)) == int(np.argmax(np.abs(z_k0)))
    assert float(np.max(np.abs(r_sp.pip - r_dn.pip))) < 1e-8
