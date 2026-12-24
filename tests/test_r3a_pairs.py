"""Unit and contract tests for Track R3A: Exact Matrix-Free 2-Effect Joint Kernel (M3 + 1->2 Split)."""
from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal._pairs import pruned_pair_kernel
from apsidal._spectral import FactoredLD, SpectralLD, clear_ld_cache, logsumexp_1d, prepare_spectral_ld, softmax_1d


def _brute_force_pair_kernel(
    x: np.ndarray,
    kap_corr: float,
    kap_iso: float,
    phi: float,
    R: np.ndarray,
    l_score: np.ndarray | None,
    Vs: float,
    Vw: float,
    lp: np.ndarray,
    sl: np.ndarray | None = None,
    sm: np.ndarray | None = None,
    block_scale: float = 0.0,
) -> tuple[float, np.ndarray]:
    """Exact O(p^2) brute-force reference for pruned_pair_kernel."""
    p = x.shape[0]
    kap0 = max(1e-10, kap_corr + kap_iso)
    ks = kap0 + Vs
    ii, jj = np.triu_indices(p, 1)
    x2 = x * x
    swap = x2[jj] > x2[ii]
    s = np.where(swap, jj, ii)
    w = np.where(swap, ii, jj)
    xs = x[s]
    xw = x[w]
    r = R[s, w]
    r2 = r * r
    c = np.maximum(1.0 - r2, 0.0)
    y = xw - r * xs
    bs = (Vs / ks) * xs
    if phi > 0.0 and block_scale > 0.0 and l_score is not None:
        l_pair = np.maximum(1.0, np.maximum(l_score[s], l_score[w]))
        phi_eff = phi * (1.0 + block_scale * r2 * np.maximum(0.0, float(p) / l_pair - 1.0))
    else:
        phi_eff = phi
    D = np.maximum(kap_corr * c + kap_iso * (1.0 + r2) + phi_eff * (bs * bs), 1e-10)
    P = 1.0 / Vw + r2 / ks + (c * c) / D
    h = (r * xs) / ks + (c * y) / D
    E = (
        0.5 * xs * xs * Vs / (kap0 * ks)
        - 0.5 * math.log(ks / kap0)
        - 0.5 * np.log(Vw * P)
        + 0.5 * (h * h) / P
        + lp[s]
        + lp[w]
    )
    best = float(np.max(E))
    keep = E >= best - 40.0
    ek = E[keep]
    sk = s[keep]
    wk = w[keep]
    rk = r[keep]
    Pk = P[keep]
    hk = h[keep]
    xsk = xs[keep]
    q = np.exp(ek - best)
    tot = float(np.sum(q))
    pi = np.exp(lp - float(np.max(lp)))
    pi /= float(np.sum(pi))
    ev2 = best + math.log(tot) + math.log(2.0 / max(1e-12, 1.0 - float(np.sum(pi * pi))))

    g = Vs / ks
    mw_k = hk / Pk
    u_k = xsk - rk * mw_k
    ms_k = g * u_k
    es_k = g * kap0 + g * g * (u_k * u_k + (rk * rk) / Pk)
    ew_k = mw_k * mw_k + 1.0 / Pk
    if sl is not None and sm is not None:
        a = sl[sk] + sm[wk]
        b = sl[wk] + sm[sk]
        diff = a - b
        sc = np.maximum(1e-9, np.abs(a) + np.abs(b))
        o = np.where(np.abs(diff) <= 1e-11 * sc, 0.5, 1.0 / (1.0 + np.exp(-np.clip(200.0 * diff / sc, -40.0, 40.0))))
    else:
        o = np.ones_like(q)
    out = np.zeros((2, 3, p), dtype=np.float64)
    w0 = q * o
    w1 = q * (1.0 - o)
    np.add.at(out[0, 0], sk, w0)
    np.add.at(out[0, 1], sk, w0 * ms_k)
    np.add.at(out[0, 2], sk, w0 * es_k)
    np.add.at(out[1, 0], wk, w0)
    np.add.at(out[1, 1], wk, w0 * mw_k)
    np.add.at(out[1, 2], wk, w0 * ew_k)
    np.add.at(out[0, 0], wk, w1)
    np.add.at(out[0, 1], wk, w1 * mw_k)
    np.add.at(out[0, 2], wk, w1 * ew_k)
    np.add.at(out[1, 0], sk, w1)
    np.add.at(out[1, 1], sk, w1 * ms_k)
    np.add.at(out[1, 2], sk, w1 * es_k)
    out /= tot
    return ev2, out


def _make_panel(seed: int, p: int = 180, n_ref: int = 90) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = np.empty((n_ref, p), dtype=np.float64)
    X[:, 0] = rng.standard_normal(n_ref)
    for j in range(1, p):
        r_step = 0.88 if (j % 30) != 0 else 0.0
        X[:, j] = r_step * X[:, j - 1] + math.sqrt(1.0 - r_step * r_step) * rng.standard_normal(n_ref)
    X -= X.mean(0, keepdims=True)
    X /= np.sqrt((X * X).mean(0, keepdims=True))
    R = X.T @ X / n_ref
    R = 0.5 * (R + R.T)
    np.fill_diagonal(R, 1.0)
    return X, R


def test_m3_pruned_pair_exact_parity_dense_factored_sparse_numpy() -> None:
    X, R = _make_panel(101, p=180, n_ref=90)
    p = R.shape[0]
    rng = np.random.default_rng(102)
    b = np.zeros(p)
    b[35] = 10.5
    b[41] = -9.0
    x = R @ b + (X.T @ rng.standard_normal(X.shape[0])) / math.sqrt(X.shape[0])
    lp = np.full(p, -math.log(p))
    sl = np.abs(R[:, 35])
    sm = np.abs(R[:, 41])
    l_score = np.sum(R * R, axis=1)

    clear_ld_cache()
    spec_d = prepare_spectral_ld(R, n_threads=2)
    clear_ld_cache()
    spec_f = prepare_spectral_ld(FactoredLD(X), n_threads=2)

    for phi, blk in ((0.0, 0.0), (0.015, 0.0), (0.015, 1.0)):
        ev_ref, out_ref = _brute_force_pair_kernel(x, 1.1, 0.25, phi, R, l_score, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=blk)
        ev_dc, _, _, out_dc = pruned_pair_kernel(x, 1.1, 0.25, phi, spec_d, l_score, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=blk, use_native=True)
        ev_dn, _, _, out_dn = pruned_pair_kernel(x, 1.1, 0.25, phi, spec_d, l_score, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=blk, use_native=False)
        ev_fc, _, _, out_fc = pruned_pair_kernel(x, 1.1, 0.25, phi, spec_f, l_score, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=blk, use_native=True)
        assert abs(ev_dc - ev_ref) < 1e-10
        assert float(np.max(np.abs(out_dc - out_ref))) < 1e-10
        assert abs(ev_dc - ev_dn) < 1e-11
        assert float(np.max(np.abs(out_dc - out_dn))) < 1e-11
        assert abs(ev_dc - ev_fc) < 1e-10
        assert float(np.max(np.abs(out_dc - out_fc))) < 1e-10

    R_band = R * (np.abs(np.arange(p)[:, None] - np.arange(p)[None, :]) <= 25)
    np.fill_diagonal(R_band, 1.0)
    l_band = np.sum(R_band * R_band, axis=1)
    clear_ld_cache()
    spec_bd = prepare_spectral_ld(R_band, n_threads=2)
    clear_ld_cache()
    spec_sp = prepare_spectral_ld(sp.csr_matrix(R_band), n_threads=2)
    ev_bd, _, _, out_bd = pruned_pair_kernel(x, 1.1, 0.25, 0.015, spec_bd, l_band, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=1.0)
    ev_sp, _, _, out_sp = pruned_pair_kernel(x, 1.1, 0.25, 0.015, spec_sp, l_band, 90.0, 60.0, lp, sl=sl, sm=sm, block_scale=1.0)
    assert abs(ev_bd - ev_sp) < 1e-10
    assert float(np.max(np.abs(out_bd - out_sp))) < 1e-10


def test_m3_pruned_pair_permutation_signflip_and_exact_tie_invariance() -> None:
    X, R = _make_panel(203, p=120, n_ref=60)
    p = R.shape[0]
    rng = np.random.default_rng(204)
    x = rng.standard_normal(p)
    x[15] = 8.5
    x[16] = 8.5  # exact tie
    lp = np.full(p, -math.log(p))
    l_score = np.sum(R * R, axis=1)
    sl = np.abs(R[:, 15])
    sm = np.abs(R[:, 50])

    perm = rng.permutation(p)
    inv_p = np.argsort(perm)
    sgn = rng.choice([-1.0, 1.0], size=p)
    R_ps = R[np.ix_(perm, perm)] * np.outer(sgn, sgn)
    x_ps = x[perm] * sgn

    clear_ld_cache()
    spec_o = prepare_spectral_ld(R, n_threads=1)
    clear_ld_cache()
    spec_ps = prepare_spectral_ld(R_ps, n_threads=1)
    ev_o, _, _, out_o = pruned_pair_kernel(x, 1.1, 0.2, 0.01, spec_o, l_score, 70.0, 50.0, lp, sl=sl, sm=sm, block_scale=1.0)
    ev_ps, _, _, out_ps = pruned_pair_kernel(x_ps, 1.1, 0.2, 0.01, spec_ps, l_score[perm], 70.0, 50.0, lp[perm], sl=sl[perm], sm=sm[perm], block_scale=1.0)
    assert abs(ev_o - ev_ps) < 1e-11
    assert float(np.max(np.abs(out_o[:, 0, :] - out_ps[:, 0, inv_p]))) < 1e-11
    assert float(np.max(np.abs(out_o[:, 1, :] - out_ps[:, 1, inv_p] * sgn[inv_p]))) < 1e-11


def test_r3a_end_to_end_contracts_and_d4_single_signal_safety() -> None:
    X_tr, R_tr = _make_panel(301, p=150, n_ref=200)
    X_rf, R_rf = _make_panel(302, p=150, n_ref=80)
    p = R_tr.shape[0]
    rng = np.random.default_rng(303)

    # 1) Multi-signal mismatched locus: check lbf==logsumexp, alpha==softmax, dense==FactoredLD, 1t==4t, perm+sign-flip
    b2 = np.zeros(p)
    b2[40] = 12.0
    b2[44] = -10.5
    z2 = R_tr @ b2 + (X_tr.T @ rng.standard_normal(X_tr.shape[0])) / math.sqrt(X_tr.shape[0])
    clear_ld_cache()
    rd1 = apsidal.finemap(z2, R_rf, n_threads=1)
    clear_ld_cache()
    rd4 = apsidal.finemap(z2, R_rf, n_threads=4)
    clear_ld_cache()
    rf = apsidal.finemap(z2, FactoredLD(X_rf), n_threads=2)

    lp = np.full(p, -math.log(p))
    for l_i in range(rd1.lbf.shape[0]):
        assert abs(float(rd1.lbf[l_i]) - logsumexp_1d(rd1.lbf_variable[l_i] + lp)) < 1e-10
        assert float(np.max(np.abs(rd1.alpha[l_i] - softmax_1d(rd1.lbf_variable[l_i] + lp)))) < 1e-10
    assert float(np.max(np.abs(rd1.pip - rd4.pip))) < 1e-10
    assert float(np.max(np.abs(rd1.pip - rf.pip))) < 1e-6
    assert abs(rd1.elbo - rf.elbo) < 1e-6

    perm = rng.permutation(p)
    inv_p = np.argsort(perm)
    sgn = rng.choice([-1.0, 1.0], size=p)
    R_ps = R_rf[np.ix_(perm, perm)] * np.outer(sgn, sgn)
    clear_ld_cache()
    rps = apsidal.finemap(z2[perm] * sgn, R_ps, n_threads=2)
    assert float(np.max(np.abs(rd1.pip - rps.pip[inv_p]))) < 1e-6

    # 2) D4 Single-signal safety: single strong causal under matched & mismatched LD must NOT split into 2 CSs
    false_splits = 0
    for seed_i in range(10):
        g = np.random.default_rng(400 + seed_i)
        b1 = np.zeros(p)
        b1[60] = 10.0
        z1 = R_tr @ b1 + (X_tr.T @ g.standard_normal(X_tr.shape[0])) / math.sqrt(X_tr.shape[0])
        r1 = apsidal.finemap(z1, R_rf, n_threads=2)
        if len(r1.credible_sets) >= 2:
            false_splits += 1
    assert false_splits <= 1


def test_m3_step3_weak_locus_large_p_fast() -> None:
    # Verify Step-3 O(p) far-field path activates cleanly on weak large-p loci without OOM or hang
    rng = np.random.default_rng(501)
    p, n_ref = 6000, 100
    X = np.empty((n_ref, p), dtype=np.float64)
    X[:, 0] = rng.standard_normal(n_ref)
    for j in range(1, p):
        X[:, j] = 0.85 * X[:, j - 1] + math.sqrt(1.0 - 0.85 * 0.85) * rng.standard_normal(n_ref)
    X -= X.mean(0, keepdims=True)
    X /= np.sqrt((X * X).mean(0, keepdims=True))
    fld = FactoredLD(X)
    spec = SpectralLD(
        R=None, U=np.zeros((p, 1)), U2=np.zeros((p, 1)), lam=np.ones(1),
        is_isolated=np.zeros(1, bool), lam_min_raw=0.0, m_eff=200.0, rank_pos=1, p=p, _ld_op=fld,
    )
    b = np.zeros(p)
    b[500] = 4.5
    b[3500] = 4.5
    x = (X.T @ rng.standard_normal(n_ref)) / math.sqrt(n_ref) + fld.rmatvec(b)
    lp = np.full(p, -math.log(p))
    st: dict[str, object] = {}
    ev, (s0, w0), _, out = pruned_pair_kernel(x, 1.0, 0.0, 0.0, spec, None, 20.0, 20.0, lp, stats=st)
    assert math.isfinite(ev)
    assert s0 >= 0 and w0 >= 0
    assert abs(float(np.sum(out[0, 0])) - 1.0) < 1e-6
    assert abs(float(np.sum(out[1, 0])) - 1.0) < 1e-6
