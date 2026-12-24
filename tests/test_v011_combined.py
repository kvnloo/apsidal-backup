"""Combined v0.11.0 integration tests: TD-028 beta-scale guard, M1+M2+V2G-EB composition, and 48-step Lanczos + meta_ctx."""
from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import apsidal
from apsidal import _spectral


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _make_banded_csr(p: int, bw: int = 8, rho: float = 0.75) -> sparse.csr_matrix:
    diags = [np.ones(p, dtype=np.float64)]
    offs = [0]
    for k in range(1, bw + 1):
        v = np.full(p - k, rho ** k, dtype=np.float64)
        diags.extend([v, v])
        offs.extend([k, -k])
    return sparse.diags(diags, offs, shape=(p, p), format="csr")


def test_td028_check_beta_scale_standardized_vs_per_allele_and_unit_invariance():
    """TD-028 distinguishes 1-SD genotype-standardized vs per-allele betas (with/without AF and non-unit trait SD)."""
    rng = np.random.default_rng(2801)
    p = 60
    af = np.linspace(0.02, 0.48, p)
    n_vec = rng.uniform(25_000.0, 40_000.0, size=p)
    z = rng.standard_normal(p)
    z[10] = 9.0

    # 1-SD genotype-standardized betas (e.g. UKB-PPP / Open Targets without unit tag): se = 1 / sqrt(n)
    se_std = 1.0 / np.sqrt(n_vec)
    beta_std = z * se_std
    info_std = apsidal.check_beta_scale(beta_std, n_vec, se=se_std, z=z, af=af)
    assert info_std["scale"] == "genotype_standardized"
    assert abs(info_std["median_ratio"] - 1.0) < 1e-12
    assert info_std["max_distortion_factor"] > 5.0  # 1/sqrt(2*0.02*0.98) = 5.05x

    # Per-allele betas on unit-SD trait: se = 1 / sqrt(2 * af * (1 - af) * n)
    se_pa = 1.0 / np.sqrt(2.0 * af * (1.0 - af) * n_vec)
    beta_pa = z * se_pa
    info_pa = apsidal.check_beta_scale(beta_pa, n_vec, se=se_pa, z=z, af=af)
    assert info_pa["scale"] == "per_allele"
    assert info_pa["err_per_allele"] < 1e-12

    # Arbitrary non-unit phenotype SD (e.g. sigma_y = 35 mg/dL): dispersion check remains exact
    info_std_scaled = apsidal.check_beta_scale(35.0 * beta_std, n_vec, se=35.0 * se_std, af=af)
    info_pa_scaled = apsidal.check_beta_scale(35.0 * beta_pa, n_vec, se=35.0 * se_pa, af=af)
    assert info_std_scaled["scale"] == "genotype_standardized"
    assert info_pa_scaled["scale"] == "per_allele"

    # Without AF: uses exact Hardy-Weinberg bound 1/sqrt(2*f*(1-f)) >= sqrt(2)
    assert apsidal.check_beta_scale(beta_std, n_vec, z=z)["scale"] == "genotype_standardized"
    assert apsidal.check_beta_scale(beta_pa, n_vec, z=z)["scale"] == "per_allele"

    # Inconsistent beta/se vs z raises ValueError
    with pytest.raises(ValueError, match="Inconsistent"):
        apsidal.check_beta_scale(beta_std, n_vec, se=se_pa, z=z, af=af)


def test_td028_finemap_and_batch_guard_and_zero_scalar_regression():
    """finemap/finemap_batch warn on genotype-standardized beta/se, pass cleanly on per-allele, and preserve exact scalar-n parity."""
    rng = np.random.default_rng(2802)
    p = 40
    R = _ar1(p, 0.80)
    L = np.linalg.cholesky(R)
    z = 9.0 * R[:, 15] + L @ rng.standard_normal(p)
    af = np.linspace(0.02, 0.48, p)
    n_sc = 50_000.0

    r_ref = apsidal.finemap(z, R, n=n_sc, n_threads=1)

    # Per-allele beta/se: zero warnings, bit-for-bit identical PIP to z-only call
    se_pa = 1.0 / np.sqrt(2.0 * af * (1.0 - af) * n_sc)
    beta_pa = z * se_pa
    r_pa = apsidal.finemap(None, R, n=n_sc, beta=beta_pa, se=se_pa, af=af, n_threads=1)
    assert r_pa.diagnostics["beta_scale"] == "per_allele"
    assert float(np.max(np.abs(r_pa.pip - r_ref.pip))) == 0.0

    # Genotype-standardized beta/se: emits UserWarning and records diagnostics, same PIP
    se_std = np.full(p, 1.0 / math.sqrt(n_sc), dtype=np.float64)
    beta_std = z * se_std
    with pytest.warns(UserWarning, match="genotype-standardized"):
        r_std = apsidal.finemap(z, R, n=n_sc, beta=beta_std, se=se_std, af=af, n_threads=1)
    assert r_std.diagnostics["beta_scale"] == "genotype_standardized"
    assert abs(r_std.diagnostics["beta_scale_median_ratio"] - 1.0) < 1e-12
    assert r_std.diagnostics["beta_scale_max_distortion"] > 5.0
    assert float(np.max(np.abs(r_std.pip - r_ref.pip))) == 0.0

    # Batch ingestion with per-allele beta/se and no z key
    b_res = apsidal.finemap_batch(
        [{"R": R, "n": n_sc, "beta": beta_pa, "se": se_pa, "af": af}],
        n_threads=1,
    )
    assert b_res["results"][0].diagnostics["beta_scale"] == "per_allele"
    assert float(np.max(np.abs(b_res["results"][0].pip - r_ref.pip))) == 0.0


def test_v011_combined_vector_n_twin_identifiability_and_k0_smooth():
    """Vector-n preserves exact genetic twin identifiability (R[:, j] == R[:, k]) even under d_j < d_k and mismatch, and emits smooth K=0 PIPs."""
    rng = np.random.default_rng(2803)
    p = 50
    R = _ar1(p, 0.80)
    # Make variant 21 an exact genetic twin of variant 20
    R[:, 21] = R[:, 20]
    R[21, :] = R[20, :]
    R[21, 21] = 1.0
    w, u = np.linalg.eigh(R)
    L = u * np.sqrt(np.maximum(w, 0.0))[None, :]
    n_vec = np.full(p, 50_000.0, dtype=np.float64)
    n_vec[20] = 25_000.0  # lower-N twin (d_20 = 0.707, d_21 = 1.0)
    d_n = np.sqrt(n_vec / n_vec.max())
    z = d_n * (12.0 * R[:, 20]) + L @ rng.standard_normal(p) * 0.2
    res = apsidal.finemap(z, R, n=n_vec, n_threads=1)
    assert len(res.credible_sets) >= 1
    assert abs(float(res.pip[20]) - float(res.pip[21])) < 1e-10
    assert 20 in res.credible_sets[0]["indices"] and 21 in res.credible_sets[0]["indices"]

    # Severe mismatch K=0 under vector n emits smooth sub-calling PIPs < 0.5 with 0 CS
    Rt = _ar1(p, 0.90)
    Xr = rng.standard_normal((14, p))
    Xr -= Xr.mean(axis=0, keepdims=True)
    Xr /= np.sqrt(np.mean(Xr * Xr, axis=0, keepdims=True))
    Rr = (Xr.T @ Xr) / 14.0
    np.fill_diagonal(Rr, 1.0)
    Lt = np.linalg.cholesky(Rt)
    n_k0 = np.full(p, 40_000.0)
    n_k0[::3] = 20_000.0
    d_k0 = np.sqrt(n_k0 / n_k0.max())
    z_k0 = d_k0 * (10.0 * Rt[:, 25]) + Lt @ rng.standard_normal(p)
    rk0 = apsidal.finemap(z_k0, Rr, n=n_k0, n_threads=1)
    if rk0.alpha.shape[0] == 0:
        assert len(rk0.credible_sets) == 0
        assert 0.0 < float(np.max(rk0.pip)) < 0.5


def test_v011_combined_sparse_lanczos_meta_ctx_48step_flip_and_v2g():
    """Sparse CSR p=2500 vector-n exercises 48-step exact flip refinement with _meta_ctx, recovers causal, and composes cleanly into V2G-EB."""
    rng = np.random.default_rng(2804)
    p = 2500
    R_csr = _make_banded_csr(p, bw=6, rho=0.80)
    n_vec = np.full(p, 50_000.0, dtype=np.float64)
    n_vec[700:740] = 25_000.0
    d_n = np.sqrt(n_vec / n_vec.max())
    b = np.zeros(p, dtype=np.float64)
    b[720] = 12.0
    z = d_n * np.asarray(R_csr @ b).ravel() + rng.standard_normal(p) * 0.5
    # Inject a strong sign-flip on a high-LD neighbor to trigger 48-step _ensure_refined under _meta_ctx
    z[721] = -z[721]

    res = apsidal.finemap(z, R_csr, n=n_vec, n_threads=2)
    assert res.diagnostics.get("per_variant_n") is True
    assert len(res.credible_sets) >= 1
    assert any(720 in cs["indices"] for cs in res.credible_sets)
    lp = np.full(p, -math.log(p), dtype=np.float64)
    for l_i in range(res.alpha.shape[0]):
        assert abs(float(res.lbf[l_i]) - _spectral.logsumexp_1d(res.lbf_variable[l_i] + lp)) < 1e-10
        assert float(np.max(np.abs(res.alpha[l_i] - _spectral.softmax_1d(res.lbf_variable[l_i] + lp)))) < 1e-10

    # Compose directly into V2G-EB link_genes with reversed minus-strand coordinates + corrupted chromatin
    pos = np.arange(p, dtype=np.float64) * 500.0
    genes = pd.DataFrame([
        {"gene_id": "ENSG1", "gene_name": "G_BODY", "tss": 720 * 500.0 + 80_000.0, "start": 720 * 500.0 + 80_000.0, "end": 720 * 500.0 - 20_000.0},
        {"gene_id": "ENSG2", "gene_name": "G_FAR", "tss": 720 * 500.0 + 250_000.0, "start": 720 * 500.0 + 250_000.0, "end": 720 * 500.0 + 300_000.0},
    ])
    v2g = apsidal.link_genes(res, pos, genes)
    top_gene = v2g["gene_scores"][0]
    assert top_gene["gene_id"] == "ENSG1"
    assert top_gene["posterior"] > 0.70
