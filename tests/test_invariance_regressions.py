"""Regression tests for APSIDAL exact invariance and thin-tail colocalization:
  - A: O(m)-invariant RMS norm guard in _estimate_rho_overlap (pure SNP swap, joint allele recoding,
       and orthogonal basis rotations across coloc, coloc_batch, and coloc_multi).
  - B: Full-dimension tie-group trimming in _subspace_eigh when Q0.shape[1] == n_dim.
  - E: Matrix-free O(pr) positive implicit-tail (lam_tail > 0) projection in _estimate_rho_overlap
       and _signal_energy (matching dense LD across explicit max_rank cutoffs and all-implicit spectra).
"""
from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp

import apsidal
from apsidal._coloc import _estimate_rho_overlap
from apsidal._spectral import FactoredLD, SpectralLD, prepare_spectral_ld
from apsidal._types import FineMapResult


def _equicorr(p: int, r: float) -> np.ndarray:
    R = np.full((p, p), r, dtype=np.float64)
    np.fill_diagonal(R, 1.0)
    return R


def _block_diag_equicorr(block_specs: list[tuple[int, float]]) -> np.ndarray:
    blocks = [_equicorr(sz, r) for sz, r in block_specs]
    p = sum(b.shape[0] for b in blocks)
    R = np.zeros((p, p), dtype=np.float64)
    off = 0
    for b in blocks:
        n = b.shape[0]
        R[off : off + n, off : off + n] = b
        off += n
    return R


def _null_fit(
    p: int,
    sigma2: float = 1.0,
    s_mismatch: float = 0.0,
    tau2_inf: float = 0.0,
    a_res: float = 0.0,
) -> FineMapResult:
    z0 = np.zeros(p, dtype=np.float64)
    return FineMapResult(
        pip=z0.copy(),
        alpha=np.zeros((0, p), dtype=np.float64),
        mu=np.zeros((0, p), dtype=np.float64),
        mu2=np.zeros((0, p), dtype=np.float64),
        lbf=np.zeros(0, dtype=np.float64),
        lbf_variable=np.zeros((0, p), dtype=np.float64),
        credible_sets=[],
        prior_weights=np.full(p, 1.0 / p, dtype=np.float64),
        beta_mean=z0.copy(),
        sigma2=sigma2,
        s_mismatch=s_mismatch,
        tau2_inf=tau2_inf,
        outlier_prob=z0.copy(),
        flip_prob=z0.copy(),
        elbo=0.0,
        converged=True,
        n_iter=1,
        diagnostics={"a_res": a_res},
    )


def _pp_vec(res) -> np.ndarray:
    return np.array([res.pp_h0, res.pp_h1, res.pp_h2, res.pp_h3, res.pp_h4], dtype=np.float64)


def test_coloc_norm_guard_invariant_under_pure_snp_swap():
    """Pure R-invariant SNP swap (0 <-> 1) must preserve rho_overlap and PP (fixed fit and default coloc)."""
    R = np.eye(60, dtype=np.float64)
    R[0, 1] = R[1, 0] = 0.5
    x = np.full(60, 0.25, dtype=np.float64)
    x[:2] = (np.sqrt(3.0) + np.array([1.0, -1.0])) / 8.0
    y = np.r_[x[:2], np.full(29, 0.125), np.full(29, 0.375)]
    perm = np.r_[1, 0, np.arange(2, 60)]
    assert np.array_equal(R[np.ix_(perm, perm)], R)

    # Fixed zero-signal fit
    spec = prepare_spectral_ld(R)
    f0 = apsidal.finemap(np.zeros(60, dtype=np.float64), spec)
    rho_f0_a = _estimate_rho_overlap(x, y, spec, f0, f0)
    rho_f0_b = _estimate_rho_overlap(x[perm], y[perm], spec, f0, f0)
    assert rho_f0_a > 0.85
    assert abs(rho_f0_a - rho_f0_b) < 1e-12

    # End-to-end default coloc (0.0000 vs 0.8951 on unpatched main)
    res_a = apsidal.coloc(x, y, R)
    res_b = apsidal.coloc(x[perm], y[perm], R[np.ix_(perm, perm)])
    assert res_a.rho_overlap > 0.85
    assert abs(res_a.rho_overlap - res_b.rho_overlap) < 1e-12
    assert abs(res_a.pp_h4 - res_b.pp_h4) < 1e-12
    assert np.max(np.abs(_pp_vec(res_a) - _pp_vec(res_b))) < 1e-12

    # Distinct-eigenvalue pure SNP-swap counterexample (30 distinct 2x2 blocks, min gap > 0.02):
    # stock main jumps 0.0000 vs 0.9491 on swapping variants 0 <-> 1 while R is unchanged.
    r_vals = np.linspace(0.15, 0.75, 30)
    R_dist = _block_diag_equicorr([(2, float(rv)) for rv in r_vals])
    spec_d = prepare_spectral_ld(R_dist)
    assert float(np.min(np.diff(spec_d.lam))) > 0.02
    a1 = np.full(60, 0.25, dtype=np.float64)
    a2 = np.linspace(0.125, 0.375, 60, dtype=np.float64)
    z1_d = spec_d.U @ (np.sqrt(spec_d.lam) * a1)
    z2_d = spec_d.U @ (np.sqrt(spec_d.lam) * a2)
    assert np.array_equal(R_dist[np.ix_(perm, perm)], R_dist)
    cd_a = apsidal.coloc(z1_d, z2_d, R_dist)
    cd_b = apsidal.coloc(z1_d[perm], z2_d[perm], R_dist)
    assert cd_a.rho_overlap > 0.90
    assert abs(cd_a.rho_overlap - cd_b.rho_overlap) < 1e-12


def test_coloc_norm_guard_invariant_under_fixed_eigenbasis_rotation():
    """Rotating the stored eigenbasis U_block -> U_block @ Q on a degenerate eigenspace
    while holding z1, z2, and fits strictly fixed must leave _estimate_rho_overlap invariant."""
    p = 60
    R = _equicorr(p, 0.4)  # 59-dimensional degenerate eigenspace at lam = 0.6
    spec = prepare_spectral_ld(R)
    f0 = _null_fit(p, sigma2=1.0, s_mismatch=0.0, tau2_inf=0.0)
    # Non-saturating unequal whitened coordinates: constant on trait 1 (0.0 on stock), alternating on trait 2
    u1_w = np.full(p, 0.25, dtype=np.float64)
    u2_w = 0.25 * (0.6 + 0.8 * np.where(np.arange(p) % 2 == 0, 1.0, -1.0))
    z1 = spec.U @ (np.sqrt(spec.lam) * u1_w)
    z2 = spec.U @ (np.sqrt(spec.lam) * u2_w)

    rho_ref = _estimate_rho_overlap(z1, z2, spec, f0, f0)
    assert 0.40 < rho_ref < 0.85

    rng = np.random.default_rng(20260801)
    deg_idx = np.flatnonzero(np.abs(spec.lam - 0.6) < 1e-9)
    assert deg_idx.size == 59
    for _ in range(12):
        G = rng.normal(size=(59, 59))
        Q, R_qr = np.linalg.qr(G)
        Q = Q * np.sign(np.where(np.diag(R_qr) == 0.0, 1.0, np.diag(R_qr)))
        U_rot = spec.U.copy()
        U_rot[:, deg_idx] = spec.U[:, deg_idx] @ Q
        spec_rot = SpectralLD(
            R=spec.R,
            U=U_rot,
            U2=U_rot * U_rot,
            lam=spec.lam,
            is_isolated=spec.is_isolated,
            lam_min_raw=spec.lam_min_raw,
            m_eff=spec.m_eff,
            rank_pos=spec.rank_pos,
            p=spec.p,
        )
        rho_r = _estimate_rho_overlap(z1, z2, spec_rot, f0, f0)
        assert abs(rho_r - rho_ref) < 1e-12


def test_coloc_norm_guard_invariant_under_allele_recoding_and_orthogonal_rotation():
    """On I_60, constant z=ones(60), joint alternating sign flips, and O(60) rotations must match
    across coloc, coloc_batch, and coloc_multi."""
    p = 60
    R = np.eye(p, dtype=np.float64)
    z_const = np.ones(p, dtype=np.float64)
    signs = np.where(np.arange(p) % 2 == 0, 1.0, -1.0)
    z_flip = z_const * signs

    rng = np.random.default_rng(20261222)
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    z_rot = Q @ z_const

    # Single coloc
    r_c = apsidal.coloc(z_const, z_const, R)
    r_f = apsidal.coloc(z_flip, z_flip, R)
    r_q = apsidal.coloc(z_rot, z_rot, R)
    assert r_c.rho_overlap > 0.90
    assert abs(r_c.rho_overlap - r_f.rho_overlap) < 1e-12
    assert abs(r_c.rho_overlap - r_q.rho_overlap) < 1e-12
    assert np.max(np.abs(_pp_vec(r_c) - _pp_vec(r_f))) < 1e-12

    # coloc_batch
    batch = apsidal.coloc_batch([
        {"z1": z_const, "z2": z_const, "R": R},
        {"z1": z_flip, "z2": z_flip, "R": R},
        {"z1": z_rot, "z2": z_rot, "R": R},
    ])["results"]
    assert abs(batch[0].rho_overlap - batch[1].rho_overlap) < 1e-12
    assert abs(batch[0].rho_overlap - batch[2].rho_overlap) < 1e-12

    # coloc_multi
    m_c = apsidal.coloc_multi(np.vstack([z_const, z_const]), R)
    m_f = apsidal.coloc_multi(np.vstack([z_flip, z_flip]), R)
    m_q = apsidal.coloc_multi(np.vstack([z_rot, z_rot]), R)
    assert abs(float(m_c["rho_matrix"][0][1]) - float(m_f["rho_matrix"][0][1])) < 1e-12
    assert abs(float(m_c["rho_matrix"][0][1]) - float(m_q["rho_matrix"][0][1])) < 1e-12
    assert abs(float(m_c["rho_matrix"][0][1]) - r_c.rho_overlap) < 1e-12

    # Zero residual still returns exact 0.0 cleanly
    r_zero = apsidal.coloc(np.zeros(p), np.zeros(p), R)
    assert r_zero.rho_overlap == 0.0


def test_sparse_full_dim_subspace_eigh_trims_boundary_ties():
    """When Q0.shape[1] == n_dim in _subspace_eigh (e.g., p=70, max_rank=6, oversample=64),
    boundary tie groups must be trimmed so sparse finemap is strictly permutation- and sign-invariant."""
    # Case 1: 10 identical 7-SNP blocks (all 10 top eigenvalues tied at 1 + 6*0.766154... = 5.596924)
    R_dense = _block_diag_equicorr([(7, 0.766154)] * 10)
    p = R_dense.shape[0]
    R_csr = sp.csr_matrix(R_dense)
    rng = np.random.default_rng(7070)
    z = rng.normal(size=p)
    z[0] += 6.0

    spec1 = prepare_spectral_ld(R_csr, max_rank=6)
    # All 10 tied top eigenvalues straddle k=6 -> all 10 must be trimmed to preserve the invariant subspace
    assert spec1.lam.size == 0
    assert spec1.n_null_implicit == p
    assert spec1.lam_tail == pytest.approx(1.0, abs=1e-12)

    perm = rng.permutation(p)
    signs = rng.choice([-1.0, 1.0], size=p)
    R_perm = (R_dense[np.ix_(perm, perm)] * np.outer(signs, signs))
    z_perm = z[perm] * signs

    f1 = apsidal.finemap(z, prepare_spectral_ld(R_csr, max_rank=6))
    f2 = apsidal.finemap(z_perm, prepare_spectral_ld(sp.csr_matrix(R_perm), max_rank=6))
    assert np.max(np.abs(f1.pip[perm] - f2.pip)) < 1e-12
    assert abs(f1.sigma2 - f2.sigma2) < 1e-12
    assert abs(f1.s_mismatch - f2.s_mismatch) < 1e-12

    # Case 2: 2 strictly larger blocks + 10 tied smaller blocks at max_rank=6 -> retains exact 2 top modes
    R_mix = _block_diag_equicorr([(9, 0.85)] * 2 + [(5, 0.70)] * 10)
    spec_mix = prepare_spectral_ld(sp.csr_matrix(R_mix), max_rank=6)
    assert spec_mix.lam.size == 2
    assert np.allclose(spec_mix.lam, 1.0 + 8.0 * 0.85, atol=1e-6)


def test_coloc_positive_implicit_tail_matches_dense_and_all_implicit():
    """Positive implicit tail (lam_tail > 0) in _estimate_rho_overlap matches dense LD across
    max_rank cutoffs {1, 58, 59, 60} and all-implicit spectra (lam.size == 0), while zero-tail
    FactoredLD skips the tail term and matches dense LD under the RMS guard."""
    p = 60
    R = _equicorr(p, 0.4)  # 1 mode at 24.6, 59 degenerate modes at 0.6
    R_csr = sp.csr_matrix(R)
    rng = np.random.default_rng(4242)
    L_chol = np.linalg.cholesky(R)
    e1 = L_chol @ rng.normal(size=p)
    e2 = L_chol @ (0.7 * (np.linalg.solve(L_chol, e1)) + np.sqrt(1.0 - 0.7**2) * rng.normal(size=p))
    # Add a moderate signal on trait 1 to also exercise _signal_energy with implicit tail
    z1 = e1 + R[:, 5] * 4.5
    z2 = e2 + R[:, 12] * 4.0

    spec_dense = prepare_spectral_ld(R)
    fit1_d = _null_fit(p, sigma2=1.1, s_mismatch=0.05, tau2_inf=0.01, a_res=0.04)
    fit2_d = _null_fit(p, sigma2=1.05, s_mismatch=0.03, tau2_inf=0.02, a_res=0.02)
    rho_dense_fixed = _estimate_rho_overlap(z1, z2, spec_dense, fit1_d, fit2_d)
    assert rho_dense_fixed > 0.50

    for mr in (1, 58, 59, 60):
        spec_thin = prepare_spectral_ld(R_csr, max_rank=mr)
        rho_thin_fixed = _estimate_rho_overlap(z1, z2, spec_thin, fit1_d, fit2_d)
        assert abs(rho_thin_fixed - rho_dense_fixed) < 1e-11, (
            f"Fixed-fit thin tail mismatch at max_rank={mr}: {rho_thin_fixed} vs {rho_dense_fixed}"
        )

    # Matched-fit null parity (exact machine-precision agreement on _estimate_rho_overlap)
    spec_thin1 = prepare_spectral_ld(R_csr, max_rank=1)
    f1_n = apsidal.finemap(e1, spec_dense)
    f2_n = apsidal.finemap(e2, spec_dense)
    rho_n_d = _estimate_rho_overlap(e1, e2, spec_dense, f1_n, f2_n)
    rho_n_t = _estimate_rho_overlap(e1, e2, spec_thin1, f1_n, f2_n)
    assert rho_n_t > 0.50
    assert abs(rho_n_t - rho_n_d) < 1e-12

    # End-to-end coloc parity on shared-sample null (stock returns 0.0 vs ~0.65;
    # upstream dense vs rank-1 thin finemap differs by ~3e-7 on a_res/s_mismatch)
    c_null_d = apsidal.coloc(e1, e2, spec_dense)
    c_null_t = apsidal.coloc(e1, e2, spec_thin1)
    assert c_null_t.rho_overlap > 0.50
    assert abs(c_null_t.rho_overlap - c_null_d.rho_overlap) < 1e-5
    assert np.max(np.abs(_pp_vec(c_null_t) - _pp_vec(c_null_d))) < 1e-5

    # End-to-end coloc on signal pair also recovers positive sample overlap (0.0 on unpatched main)
    c_sig_t = apsidal.coloc(z1, z2, prepare_spectral_ld(R_csr, max_rank=1))
    assert c_sig_t.rho_overlap > 0.45

    # All-implicit spectrum (lam.size == 0, n_null_implicit = p, lam_tail = 1.0) vs dense I_60
    R_id = np.eye(p, dtype=np.float64)
    z1_i = rng.normal(size=p)
    z2_i = 0.65 * z1_i + np.sqrt(1.0 - 0.65**2) * rng.normal(size=p)
    spec_id_dense = prepare_spectral_ld(R_id)
    spec_id_all_imp = SpectralLD(
        R=None,
        U=np.zeros((p, 0), dtype=np.float64),
        U2=np.zeros((p, 0), dtype=np.float64),
        lam=np.zeros(0, dtype=np.float64),
        is_isolated=np.zeros(0, dtype=bool),
        lam_min_raw=1.0,
        m_eff=float(p),
        rank_pos=p,
        p=p,
        n_null_implicit=p,
        lam_tail=1.0,
        u2_row_sum=np.zeros(p, dtype=np.float64),
        r2_diag=np.ones(p, dtype=np.float64),
        _ld_op=sp.eye(p, format="csr"),
    )
    rho_id_d = _estimate_rho_overlap(z1_i, z2_i, spec_id_dense, fit1_d, fit2_d)
    rho_id_i = _estimate_rho_overlap(z1_i, z2_i, spec_id_all_imp, fit1_d, fit2_d)
    assert rho_id_i > 0.45
    assert abs(rho_id_i - rho_id_d) < 1e-12

    # Zero-tail FactoredLD control (n_ref < p -> rank-deficient, lam_tail == 0.0)
    X = rng.normal(size=(25, p))
    X -= np.mean(X, axis=0, keepdims=True)
    X /= np.sqrt(np.mean(X * X, axis=0, keepdims=True))
    fld = FactoredLD(X)
    spec_f = prepare_spectral_ld(fld)
    assert spec_f.is_thin and spec_f.lam_tail == 0.0
    c_f = apsidal.coloc(z1_i, z2_i, spec_f)
    assert np.isfinite(c_f.rho_overlap) and np.all(np.isfinite(_pp_vec(c_f)))
    # Dense R_f = (X^T X)/n_ref must also match zero-tail FactoredLD exactly
    c_f_dense = apsidal.coloc(z1_i, z2_i, (X.T @ X) / float(X.shape[0]))
    assert abs(c_f.rho_overlap - c_f_dense.rho_overlap) < 1e-11
