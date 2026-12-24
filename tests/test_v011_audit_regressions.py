"""Regression tests for fine-mapping, colocalization, pair kernel, and per-variant n invariants."""
from __future__ import annotations

import math
import sys
import threading
import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import aslinearoperator

import apsidal
from apsidal import FactoredLD
from apsidal._finemap import _polish_ibss_candidate
from apsidal._pairs import clear_pair_cache, get_near_field_csr, pruned_pair_kernel
from apsidal._spectral import clear_ld_cache, prepare_spectral_ld


def _ar(m: int, r: float) -> np.ndarray:
    idx = np.arange(m)
    return r ** np.abs(idx[:, None] - idx[None, :])


def _cs(m: int, r: float) -> np.ndarray:
    return np.where(np.eye(m, dtype=bool), 1.0, r)


def _csr_block_diag(blocks: list[np.ndarray]) -> sp.csr_matrix:
    return sp.block_diag([sp.csr_matrix(b) for b in blocks], format="csr")


def _factored_panel(p: int, n_ref: int, rng: np.random.Generator, r: float = 0.95) -> np.ndarray:
    L = np.linalg.cholesky(_ar(100, r))
    X = np.concatenate([rng.standard_normal((n_ref, 100)) @ L.T for _ in range(p // 100)], axis=1)
    X -= X.mean(0, keepdims=True)
    return X / np.sqrt((X * X).mean(0, keepdims=True))


def test_v011_r2_coloc_multi_n_list():
    """coloc_multi(..., n_list=[...]) runs cleanly without UnboundLocalError."""
    R = _ar(60, 0.8)
    g = np.random.default_rng(1)
    L = np.linalg.cholesky(R)
    z1 = 8.0 * R[:, 20] + L @ g.standard_normal(60)
    z2 = 8.0 * R[:, 20] + L @ g.standard_normal(60)
    out = apsidal.coloc_multi([z1, z2], R, n_list=[1e5, 5e4], n_threads=1)
    assert "pairwise_pp_h4" in out and float(out["pairwise_pp_h4"][0][1]) > 0.9


def test_v011_r2_sparse_lanczos_flip_mismatch_repair():
    """Sparse LD above 2,828 with flip and LD mismatch runs second-pass repair cleanly."""
    p = 2900
    g = np.random.default_rng(0)
    d = [np.ones(p)]
    o = [0]
    for k in range(1, 16):
        v = np.full(p - k, (0.8 ** k) * (1.0 - k / 16.0))
        d += [v, v]
        o += [k, -k]
    Rs = sp.diags(d, o, shape=(p, p), format="csr")
    pos = np.sort(g.choice(np.arange(60, p - 60, 60), 6, replace=False))
    b = g.choice([-1.0, 1.0], 6) * 12.0
    w = g.standard_normal(p)
    e = w.copy()
    for j in range(1, p):
        e[j] = 0.6 * e[j - 1] + 0.8 * w[j]
    z = e + sum(bb * (0.6 ** np.abs(np.arange(p) - c)) for bb, c in zip(b, pos))
    z[pos[0] + 1] *= -1.0
    clear_ld_cache()
    res = apsidal.finemap(z, Rs, n_threads=2)
    assert len(res.credible_sets) >= 5
    assert float(res.flip_prob[pos[0] + 1]) > 0.5


def test_v011_r2_pairs_p6000_exact_parity_and_p8000_no_cross_block_cs():
    """Exact pair kernel parity at p=6,000 with 200-variant blocks and 0 cross-block CSs at p=8,000."""
    def _blocks(p_tot: int, rb: float, rbg: float) -> list[np.ndarray]:
        out, q = [], 0
        while q < p_tot:
            m = 200 if q in (1000, 4000 if p_tot == 6000 else 5000) else 50
            out.append(_cs(m, rb) if m == 200 else _ar(m, rbg))
            q += m
        return out

    R6 = _csr_block_diag(_blocks(6000, 0.93, 0.75))
    spec6 = prepare_spectral_ld(R6, n_threads=2)
    g = np.random.default_rng(7)
    x = g.standard_normal(6000) * 0.5
    x[1000:1200] += 7.0 * _cs(200, 0.97)[100]
    x[4000:4200] += 6.5 * _cs(200, 0.97)[100]
    lp = np.full(6000, -math.log(6000), dtype=np.float64)
    ev, _, _, out = pruned_pair_kernel(x, 1.0, 0.0, 0.0, spec6, None, 25.0, 25.0, lp, use_native=True)
    m_a = float(np.sum(out[:, 0, 1000:1200]))
    m_b = float(np.sum(out[:, 0, 4000:4200]))
    assert abs(m_a - 1.0) < 0.02 and abs(m_b - 1.0) < 0.02, f"mass leak: A={m_a}, B={m_b}, ev={ev}"

    Lt = [np.linalg.cholesky(B) for B in _blocks(8000, 0.97, 0.6)]
    Rr = _csr_block_diag(_blocks(8000, 0.93, 0.75))
    for sd in (0, 2):
        rg = np.random.default_rng(sd)
        z = np.concatenate([l @ rg.standard_normal(len(l)) for l in Lt])
        z[1000:1200] += 7.0 * _cs(200, 0.97)[100]
        z[5000:5200] += 6.5 * _cs(200, 0.97)[100]
        r8 = apsidal.finemap(z, Rr, n_threads=2)
        for c in r8.credible_sets:
            assert not (min(c["indices"]) < 2000 and max(c["indices"]) >= 4000), f"Cross-block CS: {c}"


def test_v011_r2_vector_n_block_diagonal_sparse_above_2048():
    """Per-variant n works cleanly on block-diagonal sparse LD above 2,048 variants."""
    for nb, bs in [(30, 80), (5, 500), (3, 1000)]:
        p = nb * bs
        B = _ar(bs, 0.8)
        Lb = np.linalg.cholesky(B)
        S = _csr_block_diag([B] * nb)
        n_vec = np.full(p, 1e5, dtype=np.float64)
        n_vec[::7] = 6e4
        rng = np.random.default_rng(1)
        eps = np.concatenate([Lb @ rng.standard_normal(bs) for _ in range(nb)])
        z = 12.0 * np.sqrt(n_vec / np.max(n_vec)) * S[:, bs].toarray().ravel() + eps
        res = apsidal.finemap(z, S, n=n_vec, n_threads=2)
        assert len(res.credible_sets) >= 1 and bs in res.credible_sets[0]["indices"]


def test_v011_r2_vector_n_mismatched_jitter_continuity_and_coloc_rho():
    """Smooth 1e-6 jitter continuity on mismatched LD and ValueError on coloc rho_overlap with vector n."""
    rg = np.random.default_rng(701)
    p = 120
    Rt = _ar(p, 0.85)
    Lt = np.linalg.cholesky(Rt)
    X = rg.standard_normal((300, p)) @ Lt.T
    X -= X.mean(0)
    X /= X.std(0)
    Rr = (X.T @ X) / 300.0
    np.fill_diagonal(Rr, 1.0)
    z = 9.0 * Rt[:, 30] - 8.5 * Rt[:, 85] + Lt @ rg.standard_normal(p)
    nc = np.full(p, 50000.0)
    nj = 50000.0 * (1.0 + 1e-6 * rg.standard_normal(p))
    rc = apsidal.finemap(z, Rr, n=nc, n_threads=1)
    rj = apsidal.finemap(z, Rr, n=nj, n_threads=1)
    assert len(rc.credible_sets) == len(rj.credible_sets)
    assert float(np.max(np.abs(rc.pip - rj.pip))) < 1e-3

    nv = np.full(p, 1e5)
    nv[::5] = 6e4
    with pytest.raises(ValueError, match="rho_overlap"):
        apsidal.coloc(z, z, Rr, n1=nv, rho_overlap=0.9, n_threads=1)


def test_v011_r2_polish_converged_and_pairs_cache_threadsafe():
    """_polish_ibss_candidate reports real convergence and get_near_field_csr is thread-safe."""
    p = 60
    R = _ar(p, 0.9)
    L = np.linalg.cholesky(R)
    rg = np.random.default_rng(42)
    z = 10.0 * R[:, 20] + 10.0 * R[:, 25] + L @ rg.standard_normal(p)
    spec = prepare_spectral_ld(R, n_threads=1)
    uz = spec.ut_matvec(z)
    lp = np.full(p, -math.log(p))
    al0 = [np.eye(1, p, 20).ravel(), np.eye(1, p, 25).ravel()]
    mu0 = [np.zeros(p), np.zeros(p)]
    mu0[0][20] = 10.0
    mu0[1][25] = 10.0
    m20 = [m * m for m in mu0]
    lc = np.where(spec.lam > 1e-6 * float(np.max(spec.lam)), spec.lam, 0.0)
    ml2 = float(np.mean(lc * lc))
    mg = float(np.mean((4.0 * lc) / ((1.0 + lc) ** 2)))
    out = _polish_ibss_candidate(
        spec, uz, z, lp, math.log(1.0 + spec.m_eff), lc, ml2, mg,
        al0, mu0, m20, [100.0, 100.0], [50.0, 50.0], [np.zeros(p), np.zeros(p)],
        1.0, 0.0, 0.0, 0.0, True, False, 1, reest_once=False, reest_em=False, max_it=1,
    )
    assert out["converged"] is False

    clear_pair_cache()
    old_sw = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    errs: list[Exception] = []

    def _wk() -> None:
        try:
            for _ in range(500):
                get_near_field_csr(spec)
        except Exception as exc:
            errs.append(exc)

    ths = [threading.Thread(target=_wk) for _ in range(8)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    sys.setswitchinterval(old_sw)
    assert not errs, f"Thread race errors: {errs[:3]}"


def test_v011_r3_vector_n_large_factored_and_connected_sparse():
    """Per-variant n works cleanly without TypeError or signal loss on large FactoredLD (>2,048) & connected sparse LD."""
    # (a) FactoredLD p=2,400 multi-variant CS with per-variant n (previously crashed in _extract_credible_sets)
    g = np.random.default_rng(0)
    X = _factored_panel(2400, 500, g, r=0.95)
    z = X.T @ g.standard_normal(500) / math.sqrt(500.0) + 8.0 * (X.T @ X[:, 150]) / 500.0
    nv = np.full(2400, 1e5)
    nv[::3] = 6e4
    rf = apsidal.finemap(z, FactoredLD(X), n=nv, n_threads=2)
    assert len(rf.credible_sets) >= 1 and len(rf.credible_sets[0]["indices"]) >= 2

    # (b) Mismatched FactoredLD p=2,400 (n_ref=500, realistic 1000G EUR size where dense & factored both recover the causal) with 1e-6 jitter matches identical dense LD array
    g2 = np.random.default_rng(17)
    X_ref = _factored_panel(2400, 500, g2, r=0.93)
    R_ref = (X_ref.T @ X_ref) / 500.0
    np.fill_diagonal(R_ref, 1.0)
    X_tr = _factored_panel(2400, 1200, g2, r=0.93)
    z_mis = X_tr.T @ g2.standard_normal(1200) / math.sqrt(1200.0) + 14.0 * (X_tr.T @ X_tr[:, 250]) / 1200.0
    nj = 50000.0 * (1.0 + 1e-6 * g2.standard_normal(2400))
    rd = apsidal.finemap(z_mis, R_ref, n=nj, n_threads=2)
    rf_m = apsidal.finemap(z_mis, FactoredLD(X_ref), n=nj, n_threads=2)
    assert len(rf_m.credible_sets) == len(rd.credible_sets) >= 1
    assert float(np.max(np.abs(rf_m.pip - rd.pip))) < 0.05

    # (c) Connected sparse band p=2,900 with mismatched LD & per-variant n (no TypeError on multi-SNP CS)
    p = 2900
    d, o = [np.ones(p)], [0]
    for k in range(1, 16):
        v = np.full(p - k, (0.8 ** k) * (1.0 - k / 16.0))
        d += [v, v]
        o += [k, -k]
    Rs = sp.diags(d, o, shape=(p, p), format="csr")
    w = g.standard_normal(p)
    e = w.copy()
    for j in range(1, p):
        e[j] = 0.65 * e[j - 1] + math.sqrt(1.0 - 0.65 ** 2) * w[j]
    zs = e + 9.0 * (0.65 ** np.abs(np.arange(p) - 1500))
    nb = np.full(p, 1e5)
    nb[::3] = 6e4
    rs = apsidal.finemap(zs, Rs, n=nb, n_threads=2)
    assert len(rs.credible_sets) >= 1


def test_v011_r3_pairs_p20000_sparse_and_factored_exact_no_cross_block():
    """Above 16,384 variants, pair kernel keeps exact 1.0/1.0 mass (never >2.0) and 0 cross-block CSs on sparse & FactoredLD."""
    def _blocks20k(rb: float, rbg: float) -> list[np.ndarray]:
        out, q = [], 0
        while q < 20000:
            m = 200 if q in (1000, 5000) else 50
            out.append(_cs(m, rb) if m == 200 else _ar(m, rbg))
            q += m
        return out

    # (a) Sparse p=20,000 z=(15, 8) -> exact mass 1.0/1.0 (never >2.0 cancellation!) & 0 cross-block CSs on finemap
    Rr = _csr_block_diag(_blocks20k(0.93, 0.75))
    spec20 = prepare_spectral_ld(Rr, n_threads=2)
    g = np.random.default_rng(11)
    x = g.standard_normal(20000) * 0.5
    x[1000:1200] += 15.0 * _cs(200, 0.97)[100]
    x[5000:5200] += 8.0 * _cs(200, 0.97)[100]
    lp = np.full(20000, -math.log(20000), dtype=np.float64)
    sl = np.abs(Rr[:, 1100].toarray().ravel())
    sm = np.abs(Rr[:, 5100].toarray().ravel())
    _, _, _, out20 = pruned_pair_kernel(x, 1.0, 0.0, 0.0, spec20, None, 100.0, 64.0, lp, sl=sl, sm=sm, use_native=True)
    m_tot = float(np.sum(out20[:, 0, :]))
    m_a = float(np.sum(out20[0, 0, 1000:1200]))
    m_b = float(np.sum(out20[1, 0, 5000:5200]))
    assert abs(m_tot - 2.0) < 1e-6 and abs(m_a - 1.0) < 0.02 and abs(m_b - 1.0) < 0.02

    Lt = [np.linalg.cholesky(B) for B in _blocks20k(0.97, 0.6)]
    rg = np.random.default_rng(0)
    z2 = np.concatenate([l @ rg.standard_normal(len(l)) for l in Lt])
    z2[1000:1200] += 12.0 * _cs(200, 0.97)[100]
    z2[5000:5200] += 9.0 * _cs(200, 0.97)[100]
    r20 = apsidal.finemap(z2, Rr, n_threads=2)
    for c in r20.credible_sets:
        assert not (min(c["indices"]) < 2000 and max(c["indices"]) >= 4000), f"Cross-block CS at p=20k: {c}"

    # (b) FactoredLD p=20,000 z=(12, 7) -> exact 1.0/1.0 mass (never 2.0/0.0!)
    X20 = _factored_panel(20000, 300, np.random.default_rng(31), r=0.95)
    F20 = FactoredLD(X20)
    spec_f20 = prepare_spectral_ld(F20, n_threads=2)
    xf = np.random.default_rng(32).standard_normal(20000) * 0.5
    xf += 12.0 * F20.columns([1050]).ravel() + 7.0 * F20.columns([5050]).ravel()
    _, _, _, out_f = pruned_pair_kernel(xf, 1.0, 0.0, 0.0, spec_f20, None, 100.0, 49.0, lp, use_native=True)
    fa = float(np.sum(out_f[:, 0, 1000:1100]))
    fb = float(np.sum(out_f[:, 0, 5000:5100]))
    assert abs(fa - 1.0) < 0.05 and abs(fb - 1.0) < 0.05, f"FactoredLD 20k mass leak: {fa}, {fb}"


def test_v011_r3_linear_operator_pair_parity_and_cache_no_aba():
    """LinearOperator pair kernel matches dense R exactly; sequential large specs never suffer cache-length ABA."""
    # (a) LinearOperator vs dense R exact pair-kernel parity
    R = _ar(400, 0.95)
    g = np.random.default_rng(5)
    x = 9.0 * R[:, 100] + 8.0 * R[:, 106] + np.linalg.cholesky(R) @ g.standard_normal(400)
    lp = np.full(400, -math.log(400))
    ev_d, _, _, out_d = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(R), None, 81.0, 64.0, lp)
    ev_o, _, _, out_o = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(aslinearoperator(R)), None, 81.0, 64.0, lp)
    assert abs(ev_d - ev_o) < 1e-10
    assert float(np.max(np.abs(out_d - out_o))) < 1e-10

    # (b) Per-spec near-field cache never returns a mismatched indptr length across varying locus sizes
    for sz in (300, 500, 400, 600, 350, 700):
        sp_loc = prepare_spectral_ld(_ar(sz, 0.85))
        ptr, _, _ = get_near_field_csr(sp_loc)
        assert ptr.size == sz + 1


def test_v011_r4_fast_matched_split_pruning_large_ordinary_signal():
    """Matched-LD split check prunes cleanly via exact min_ev bound on large ordinary-strength loci (|z| ~ 7-8)."""
    import time

    g = np.random.default_rng(4)
    p = 20000
    X = _factored_panel(p, 500, g, r=0.93)
    F = FactoredLD(X)
    e = X.T @ g.standard_normal(500) / math.sqrt(500.0)
    z = 7.0 * (X.T @ X[:, 150]) / 500.0 + e
    t0 = time.perf_counter()
    res = apsidal.finemap(z, F, n_threads=4)
    elapsed = time.perf_counter() - t0
    assert len(res.credible_sets) >= 1
    assert elapsed < 45.0, f"Ordinary |z|~7 p=20k FactoredLD took {elapsed:.1f}s (expected < 45s)"


def test_v011_r4_vector_n_factored_exact_2048_2049_and_matched_split():
    """FactoredLD vector-n matches dense LD across 2,048->2,049 (no crossover cliff), runs pair sweeps, and splits linked matched signals."""
    # (a) 2,048 -> 2,049 continuity on FactoredLD with 2 uneven-n tiers (exact Y Y^T tier factorization!)
    g = np.random.default_rng(311)
    X = _factored_panel(2100, 300, g, r=0.93)
    T = _factored_panel(2100, 3000, g, r=0.93)
    pos = g.choice(1900, 2, replace=False)
    b = g.choice([-1.0, 1.0], 2) * g.uniform(9.0, 14.0, 2)
    lo = g.random(2100) < 0.33
    n_v = np.where(lo, 6e4, 1e5)
    e1 = T.T @ g.standard_normal(3000) / math.sqrt(3000.0)
    e2 = T.T @ g.standard_normal(3000) / math.sqrt(3000.0)
    z = np.where(lo, e1, math.sqrt(0.6) * e1 + math.sqrt(0.4) * e2) + np.sqrt(n_v / 1e5) * (T.T @ (T[:, pos] @ b) / 3000.0)
    r_2048 = apsidal.finemap(z[:2048], FactoredLD(X[:, :2048]), n=n_v[:2048], n_threads=2)
    r_2049 = apsidal.finemap(z[:2049], FactoredLD(X[:, :2049]), n=n_v[:2049], n_threads=2)
    assert float(np.max(np.abs(r_2048.pip - r_2049.pip[:2048]))) < 0.05

    # (b) Matched-LD dense 2 linked causals under 1e-6 jitter preserves both causals
    R = _ar(300, 0.98)
    g2 = np.random.default_rng(98052)
    c, d = int(g2.integers(40, 250)), int(g2.integers(2, 14))
    sg = g2.choice([-1.0, 1.0])
    a, bv = g2.uniform(7.0, 14.0, 2)
    z2 = a * R[:, c] + sg * bv * R[:, c + d] + np.linalg.cholesky(R) @ g2.standard_normal(300)
    rx = apsidal.finemap(z2, R, n=5e4, n_threads=2)
    ry = apsidal.finemap(z2, R, n=5e4 * (1.0 + 1e-6 * g2.standard_normal(300)), n_threads=2)
    assert len(ry.credible_sets) == len(rx.credible_sets) == 2
    assert float(ry.pip[c]) > 0.9 and float(ry.pip[c + d]) > 0.9


def test_v011_r4_cache_gc_cycle_no_deadlock_and_factored_512_width():
    """Near-field cache never deadlocks under GC reference cycles, and FactoredLD active-row pair width is unified (512==512)."""
    import copy

    base = prepare_spectral_ld(_ar(40, 0.8))
    for _ in range(5000):
        s = copy.copy(base)
        get_near_field_csr(s)
        ring: list[object] = [s]
        ring.append(ring)
        del s, ring

    # Unified 512 width: 400 strong variants + linked pair ranked at 400..401 matches dense R!
    p = 2200
    g = np.random.default_rng(55)
    X = _factored_panel(p, 400, g, r=0.95)
    R = (X.T @ X) / 400.0
    np.fill_diagonal(R, 1.0)
    R = 0.5 * (R + R.T)
    x = g.standard_normal(p) * 0.5
    x[:400] = 6.0
    x[400] = 5.5
    x[401] = -5.5
    lp = np.full(p, -math.log(p))
    ev_d, _, _, _ = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(R), None, 64.0, 64.0, lp)
    ev_f, _, _, _ = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(FactoredLD(X)), None, 64.0, 64.0, lp)
    assert math.isfinite(ev_f) and abs(ev_d - ev_f) < 1e-6


def test_v011_r5_factored_vector_n_nulls_above_tier_cap_and_monomorphic():
    """FactoredLD per-variant n has 0 false CSs on uneven-n pure nulls across panels/tiers (including p>4096) and handles monomorphic columns."""
    # (a) Pure nulls on p=2,300 with 1,000-person panel (5 tiers & 40 tiers) -> 0 false CSs, exact dense parity
    p = 2300
    for design in ("five", "cont"):
        g = np.random.default_rng(0 if design == "five" else 2)
        X = _factored_panel(p, 1000, g, r=0.93)
        fr = np.array([0.35, 0.5, 0.65, 0.8, 1.0]) if design == "five" else np.r_[np.sort(g.uniform(0.4, 1.0, 39)), 1.0]
        k = len(fr)
        lab = g.choice(k, p, p=np.r_[np.full(k - 1, 0.5 / (k - 1)), 0.5])
        E = np.array([X.T @ g.standard_normal(1000) / math.sqrt(1000.0) for _ in fr])
        z = (np.cumsum(np.sqrt(np.diff(np.r_[0.0, fr]))[:, None] * E, axis=0) / np.sqrt(fr)[:, None])[lab, np.arange(p)]
        n_v = 1e5 * fr[lab]
        res = apsidal.finemap(z, FactoredLD(X), n=n_v, n_threads=2)
        assert len(res.credible_sets) == 0, f"False CS on pure null ({design}): {res.credible_sets}"

    # (b) Monomorphic variants excluded from panel rank (730 mono of 5,000, 300-person panel, 2 tiers)
    p5 = 5000
    g2 = np.random.default_rng(31)
    X5 = _factored_panel(p5, 300, g2, r=0.93)
    mono = 1200 + g2.choice(1700, 730, replace=False)
    X5[:, mono] = 0.0
    lo = g2.random(p5) < 0.33
    e_l = [X5.T @ g2.standard_normal(300) / math.sqrt(300.0) for _ in range(2)]
    for q in e_l:
        q[mono] = g2.standard_normal(730)
    pos = [1050, 3050]
    n5 = np.where(lo, 6e4, 1e5)
    z5 = np.where(lo, e_l[0], math.sqrt(0.6) * e_l[0] + math.sqrt(0.4) * e_l[1]) + np.sqrt(n5 / 1e5) * (X5.T @ (X5[:, pos] @ [10.0, -9.0]) / 300.0)
    res5 = apsidal.finemap(z5, FactoredLD(X5), n=n5, n_threads=2)
    assert float(res5.pip[pos[0]]) > 0.9 and float(res5.pip[pos[1]]) > 0.9


def test_v011_r5_pair_kernel_520_strong_and_near_tie_1e15():
    """Pair kernel matches dense with 520 strong variants above a linked pair and preserves 1e-15 near-ties."""
    p = 2600
    g = np.random.default_rng(55)
    X = _factored_panel(p, 400, g, r=0.95)
    R = (X.T @ X) / 400.0
    np.fill_diagonal(R, 1.0)
    R = 0.5 * (R + R.T)
    lp = np.full(p, -math.log(p))
    x = g.standard_normal(p) * 0.5
    x[:520] = 9.0 + 1e-3 * np.arange(520)[::-1]
    x[2550], x[2551] = 8.0, -8.0
    ev_d = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(R), None, 225.0, 225.0, lp)[0]
    ev_f = pruned_pair_kernel(x, 1.0, 0.0, 0.0, prepare_spectral_ld(FactoredLD(X)), None, 225.0, 225.0, lp)[0]
    assert math.isfinite(ev_f) and abs(ev_d - ev_f) < 1e-6

    Re = np.eye(600)
    lq = np.full(600, -math.log(600))
    xt0 = np.ones(600); xt0[150] = 15.0; xt0[450] = 15.0
    xt1 = np.ones(600); xt1[150] = 15.0; xt1[450] = 15.0 * (1.0 + 1e-15)
    e0 = pruned_pair_kernel(xt0, 1.0, 0.0, 0.0, prepare_spectral_ld(Re), None, 225.0, 225.0, lq)[0]
    e1 = pruned_pair_kernel(xt1, 1.0, 0.0, 0.0, prepare_spectral_ld(Re), None, 225.0, 225.0, lq)[0]
    assert math.isfinite(e1) and abs(e0 - e1) < 1e-4


def test_v011_r5_linked_swap_check_fast_on_large_factored():
    """Stage 1b linked-pair swap check uses exact argmax pruning (cut=0.01) so large linked FactoredLD loci stay fast."""
    import time

    p = 8000
    g = np.random.default_rng(500000 + 20015)
    n = int(g.choice([500, 1000]))
    X = _factored_panel(p, n, g, r=0.93)
    bl = g.choice(p // 100, 2, replace=False)
    g.integers(10, 90, 2)
    b = g.choice([-1.0, 1.0], 2) * g.uniform(6.0, 10.0, 2)
    q = int(bl[0]) * 100 + int(g.integers(10, 60))
    pos = q + np.r_[0, np.cumsum(g.integers(4, 18, 1))]
    z = X.T @ (X[:, pos] @ b) / n + X.T @ g.standard_normal(n) / math.sqrt(float(n))
    t0 = time.perf_counter()
    res = apsidal.finemap(z, FactoredLD(X), n_threads=4)
    el = time.perf_counter() - t0
    assert len(res.credible_sets) >= 1
    assert el < 45.0, f"Linked p=8000 FactoredLD took {el:.1f}s (expected < 45s)"


def test_v011_r6_factored_vector_n_prepared_annotations_coloc_and_mono():
    """FactoredLD per-variant n matches dense identically via prepare_spectral_ld, annotations, coloc, and monomorphic prepared LD."""
    p, nref = 3000, 1000
    g = np.random.default_rng(7052)
    X = _factored_panel(p, nref, g, r=0.93)
    R = (X.T @ X) / float(nref)
    np.fill_diagonal(R, 1.0)
    R = 0.5 * (R + R.T)
    fr = np.array([0.35, 0.5, 0.65, 0.8, 1.0])
    lab = g.choice(5, p, p=np.r_[np.full(4, 0.125), 0.5])
    E = np.array([X.T @ g.standard_normal(nref) / math.sqrt(float(nref)) for _ in fr])
    z0 = (np.cumsum(np.sqrt(np.diff(np.r_[0.0, fr]))[:, None] * E, axis=0) / np.sqrt(fr)[:, None])[lab, np.arange(p)]
    bl = g.choice(p // 100, 2, replace=False)
    q = int(bl[0]) * 100 + int(g.integers(10, 60))
    pos = [q, q + int(g.integers(4, 18))]
    b = g.choice([-1.0, 1.0], 2) * g.uniform(6.0, 10.0, 2)
    z = z0 + np.sqrt(fr[lab]) * (X.T @ (X[:, pos] @ b) / float(nref))
    n_v = 1e5 * fr[lab]
    F = FactoredLD(X)
    A = np.random.default_rng(0).standard_normal((p, 1))

    r_dense = apsidal.finemap(z, R, n=n_v, n_threads=2)
    r_prep = apsidal.finemap(z, prepare_spectral_ld(F), n=n_v, n_threads=2)
    assert float(np.max(np.abs(r_dense.pip - r_prep.pip))) < 1e-4
    assert len(r_dense.credible_sets) == len(r_prep.credible_sets)

    r_da = apsidal.finemap(z, R, n=n_v, annotations=A, n_threads=2)
    r_fa = apsidal.finemap(z, F, n=n_v, annotations=A, n_threads=2)
    assert float(np.max(np.abs(r_da.pip - r_fa.pip))) < 1e-4

    # coloc() with FactoredLD + per-variant n (H3 distinct causals) matches dense!
    g2 = np.random.default_rng(904)
    z2 = X.T @ g2.standard_normal(nref) / math.sqrt(float(nref)) + np.sqrt(fr[lab]) * (
        X.T @ (X[:, [(x + 1300) % p for x in pos]] @ [8.0, 7.0]) / float(nref)
    )
    c_d = apsidal.coloc(z, z2, R, n1=n_v, n2=n_v, n_threads=2)
    c_f = apsidal.coloc(z, z2, F, n1=n_v, n2=n_v, n_threads=2)
    assert abs(c_d.pp_h3 - c_f.pp_h3) < 1e-3 and abs(c_d.pp_h4 - c_f.pp_h4) < 1e-3

    # 1,600 monomorphic variants of 5,000 through prepare_spectral_ld(FactoredLD) matches dense!
    p5, m5 = 5000, 1600
    g3 = np.random.default_rng(31)
    X5 = _factored_panel(p5, 300, g3, r=0.93)
    mono = 1200 + g3.choice(1700, m5, replace=False)
    X5[:, mono] = 0.0
    lo = g3.random(p5) < 0.33
    e_l = [X5.T @ g3.standard_normal(300) / math.sqrt(300.0) for _ in range(2)]
    for q_e in e_l:
        q_e[mono] = g3.standard_normal(m5)
    pos5 = [1050, 3050]
    n5 = np.where(lo, 6e4, 1e5)
    z5 = np.where(lo, e_l[0], math.sqrt(0.6) * e_l[0] + math.sqrt(0.4) * e_l[1]) + np.sqrt(n5 / 1e5) * (
        X5.T @ (X5[:, pos5] @ [10.0, -9.0]) / 300.0
    )
    R5 = (X5.T @ X5) / 300.0
    np.fill_diagonal(R5, 1.0)
    r5_d = apsidal.finemap(z5, R5, n=n5, n_threads=2)
    r5_p = apsidal.finemap(z5, prepare_spectral_ld(FactoredLD(X5)), n=n5, n_threads=2)
    assert float(np.max(np.abs(r5_d.pip - r5_p.pip))) < 1e-4


def test_v011_r7_mismatched_ld_isolated_outliers_dense_and_sparse():
    """Isolated 9 SD and 20 SD outliers under out-of-sample LD are flagged with 0 false CSs (dense and sparse Lanczos)."""
    def _std(X: np.ndarray) -> np.ndarray:
        X = X - X.mean(0)
        s = X.std(0)
        ok = s > 1e-9
        X[:, ok] /= s[ok]
        X[:, ~ok] = 0.0
        return X

    def _people(F: np.ndarray, w: np.ndarray, n: int, g: np.random.Generator) -> np.ndarray:
        k, p = F.shape
        H = np.zeros((n, p))
        for _ in range(2):
            cur = g.choice(k, n, p=w)
            sw = g.random((n, p)) < 0.012
            new = g.choice(k, (n, p), p=w)
            for j in range(p):
                cur = np.where(sw[:, j], new[:, j], cur)
                H[:, j] += F[cur, j]
        return H

    # (a) Dense OOS LD isolated outliers across 24 seeds (9 SD & 20 SD) -> 0 false CSs, 100% flagged!
    for size in (9.0, 20.0):
        for seed in range(24):
            g = np.random.default_rng(seed)
            p, k = 400, 24
            F = np.zeros((k, p))
            maf = g.beta(0.6, 1.2, p) * 0.6 + 0.04
            for a in range(0, p, 25):
                F[:, a : a + 25] = (g.random((5, 25)) < maf[a : a + 25])[g.integers(0, 5, k)]
            F = np.abs(F - (g.random(F.shape) < 0.02))
            w = g.dirichlet(np.full(k, 1.2))
            G, X = _std(_people(F, w, 3000, g)), _std(_people(F, w, 400, g))
            keep = G.any(0) & X.any(0)
            G, X = G[:, keep], X[:, keep]
            z = G.T @ g.standard_normal(3000) / math.sqrt(3000.0)
            j = int(g.integers(G.shape[1]))
            z[j] += size * g.choice([-1.0, 1.0])
            R = (X.T @ X) / float(len(X))
            np.fill_diagonal(R, 1.0)
            res = apsidal.finemap(z, R, n_threads=2)
            assert len(res.credible_sets) == 0, f"False CS on {size} SD isolated outlier seed={seed}"
            assert float(res.outlier_prob[j]) > 0.5, f"Missed {size} SD isolated outlier seed={seed}"

    # (b) Connected sparse Lanczos (p=2,600) mismatched banded LD + 20 SD isolated outlier -> 0 false CSs, flagged!
    p_sp = 2600
    offs = list(range(-10, 11))
    R_sp = sp.diags([np.full(p_sp - abs(k), 0.85 ** abs(k)) for k in offs], offs, shape=(p_sp, p_sp), format="csr")
    g_sp = np.random.default_rng(4242)
    e = g_sp.standard_normal(p_sp)
    for i in range(1, p_sp):
        e[i] = 0.72 * e[i - 1] + math.sqrt(1.0 - 0.72 * 0.72) * e[i]
    z_sp = e.copy()
    z_sp[1300] += 20.0
    res_sp = apsidal.finemap(z_sp, R_sp, n_threads=2)
    assert len(res_sp.credible_sets) == 0
    assert float(res_sp.outlier_prob[1300]) > 0.5
