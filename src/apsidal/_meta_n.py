"""Raw-scale matrix-free per-variant sample-size (vector-n) meta-analysis solver.

Operates strictly in raw unit-variance z-score space without pre-scaling z by sqrt(N / n_j):
    z = D R b + eta,   D = diag(sqrt(n_j / max(n))),   Cov(eta) = Sigma_0 = R * M,
where M_jk = min(d_j, d_k) / max(d_j, d_k) is the exact nested-cohort overlap correlation
matrix (PSD by Schur product theorem), and non-nested cohort overlap uncertainty is bounded
exactly in corruption State 4 via the Frechet-Hoeffding inequality L_j = max(0, 2 - 1 / f_j).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.linalg import eigh

from ._spectral import (
    FactoredLD,
    SpectralLD,
    _canonicalize_signs,
    _factored_meta_matmat,
    _is_sparse_ld,
    _meta_overlap_scale,
    _sparse_meta_cov,
    apply_isolated_ld_variance,
    matern32_pool_log_lam,
    prepare_spectral_ld,
    sigmoid,
    softmax_1d,
    spectral_variance,
    spectral_variance_scalar,
)
from ._types import FineMapResult

_FACTORED_DENSE_CROSSOVER = 2048


def _tiled_precision_diag(spec_M: SpectralLD, w: np.ndarray, w_tail: float = 0.0) -> np.ndarray:
    """Compute diag(U diag(w) U^T + w_tail (I - U U^T)) without requiring materialized U2 (saves p*m*8 bytes)."""
    if spec_M.U2.size > 0 or spec_M.is_block_diag:
        return spec_M.precision_diag(w, w_tail)
    p = spec_M.p
    U = spec_M.U
    out = np.empty(p, dtype=np.float64)
    tile = 4096
    for s in range(0, p, tile):
        e = min(p, s + tile)
        Uc = U[s:e]
        out[s:e] = (Uc * Uc) @ w
    if spec_M.is_thin and spec_M.u2_row_sum is not None:
        out += (1.0 - spec_M.u2_row_sum) * w_tail
    return out


class _MetaDesign:
    """Signal projection W_0(g_add) = Q^T D R + diag(g_add) Q^T D in exact dense, block-diagonal, or factored form."""

    def __init__(
        self,
        p: int,
        m: int,
        *,
        W0: np.ndarray | None = None,
        W_fac: np.ndarray | None = None,
        U_R: np.ndarray | None = None,
        block_W0: tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], ...] | None = None,
        iso_snp: np.ndarray | None = None,
        iso_mode: np.ndarray | None = None,
        iso_d: np.ndarray | None = None,
        spec_M: SpectralLD | None = None,
        d_n: np.ndarray | None = None,
    ) -> None:
        self.p = int(p)
        self.m = int(m)
        self.W0 = W0
        self.W0_sq = (W0 * W0) if W0 is not None else None
        self.W_fac = W_fac
        self.U_R = U_R
        self.block_W0 = block_W0
        self.iso_snp = iso_snp
        self.iso_mode = iso_mode
        self.iso_d = iso_d
        self.spec_M = spec_M
        self.d_n = d_n
        self.QD = (spec_M.U.T * d_n[None, :]) if (W0 is not None and spec_M is not None and d_n is not None) else None
        if block_W0 is not None and spec_M is not None and spec_M._blocks is not None and d_n is not None:
            self.block_QD: tuple[np.ndarray, ...] | None = tuple(
                U_b.T * d_n[snp_idx][None, :] for (snp_idx, _, _, _), (_, _, U_b, _) in zip(block_W0, spec_M._blocks)
            )
        else:
            self.block_QD = None

    @property
    def is_factored(self) -> bool:
        return self.W0 is None and self.block_W0 is None

    def a_diag(self, inv_d: np.ndarray, g_add: np.ndarray | None = None, g_tail: float = 0.0, inv_d_tail: float = 0.0) -> np.ndarray:
        if self.W0 is not None:
            if g_add is not None and self.QD is not None:
                We = self.W0 + g_add[:, None] * self.QD
                return inv_d @ (We * We)
            assert self.W0_sq is not None
            return inv_d @ self.W0_sq
        if self.block_W0 is not None:
            out = np.zeros(self.p, dtype=np.float64)
            for bi, (snp_idx, mode_idx, W0_b, W0_sq_b) in enumerate(self.block_W0):
                if g_add is not None and self.block_QD is not None:
                    We_b = W0_b + g_add[mode_idx, None] * self.block_QD[bi]
                    out[snp_idx] = inv_d[mode_idx] @ (We_b * We_b)
                else:
                    out[snp_idx] = inv_d[mode_idx] @ W0_sq_b
            if self.iso_snp is not None and self.iso_mode is not None and self.iso_d is not None and self.iso_snp.size > 0:
                out[self.iso_snp] = inv_d[self.iso_mode] * (self.iso_d * self.iso_d)
            return out
        assert self.W_fac is not None and self.U_R is not None
        G = self.W_fac.T @ (inv_d[:, None] * self.W_fac)
        out = np.empty(self.p, dtype=np.float64)
        tile = 4096
        has_g = g_add is not None and self.spec_M is not None and self.d_n is not None
        if has_g:
            assert g_add is not None and self.spec_M is not None and self.d_n is not None
            Q = self.spec_M.U
            M_cross = (inv_d * g_add)[:, None] * self.W_fac  # (m, r)
            ig2 = inv_d * g_add * g_add
            for s in range(0, self.p, tile):
                e = min(self.p, s + tile)
                Uc = self.U_R[s:e]
                Qc = Q[s:e]
                dc = self.d_n[s:e]
                t1 = np.sum((Uc @ G) * Uc, axis=1)
                t2 = 2.0 * dc * np.sum((Qc @ M_cross) * Uc, axis=1)
                t3 = (dc * dc) * ((Qc * Qc) @ ig2)
                out[s:e] = np.maximum(0.0, t1 + t2 + t3)
            if self.spec_M.is_thin and self.spec_M.u2_row_sum is not None and g_tail > 0.0 and inv_d_tail > 0.0:
                out += (self.d_n * self.d_n) * (1.0 - self.spec_M.u2_row_sum) * (g_tail * g_tail * inv_d_tail)
        else:
            for s in range(0, self.p, tile):
                e = min(self.p, s + tile)
                Uc = self.U_R[s:e]
                out[s:e] = np.maximum(0.0, np.sum((Uc @ G) * Uc, axis=1))
        return out

    def c_matvec(self, inv_d: np.ndarray, ur: np.ndarray, g_add: np.ndarray | None = None,
                 r_vec: np.ndarray | None = None, g_tail: float = 0.0, inv_d_tail: float = 0.0) -> np.ndarray:
        w = inv_d * ur
        if self.W0 is not None:
            out = w @ self.W0
            if g_add is not None and self.QD is not None:
                out = out + (w * g_add) @ self.QD
            return out
        if self.block_W0 is not None:
            out = np.zeros(self.p, dtype=np.float64)
            for bi, (snp_idx, mode_idx, W0_b, _) in enumerate(self.block_W0):
                vb = w[mode_idx] @ W0_b
                if g_add is not None and self.block_QD is not None:
                    vb = vb + (w[mode_idx] * g_add[mode_idx]) @ self.block_QD[bi]
                out[snp_idx] = vb
            if self.iso_snp is not None and self.iso_mode is not None and self.iso_d is not None and self.iso_snp.size > 0:
                out[self.iso_snp] = w[self.iso_mode] * self.iso_d
            return out
        assert self.W_fac is not None and self.U_R is not None
        out = self.U_R @ (w @ self.W_fac)
        if g_add is not None and self.spec_M is not None and self.d_n is not None:
            out = out + self.d_n * self.spec_M.u_matvec(w * g_add)
            if self.spec_M.is_thin and r_vec is not None and g_tail > 0.0 and inv_d_tail > 0.0:
                r_proj = self.spec_M.u_matvec(self.spec_M.ut_matvec(r_vec))
                out = out + (g_tail * inv_d_tail) * self.d_n * (r_vec - r_proj)
        return out

    def w_sparse_matvec(self, alpha: np.ndarray, vals: np.ndarray, g_add: np.ndarray | None = None) -> np.ndarray:
        nz = np.flatnonzero(alpha > 1e-12)
        if nz.size == 0:
            return np.zeros(self.m, dtype=np.float64)
        if self.W0 is not None:
            if nz.size == 1:
                j = int(nz[0])
                bv = float(alpha[j] * vals[j])
                out = self.W0[:, j] * bv
                if g_add is not None and self.QD is not None:
                    out = out + g_add * (self.QD[:, j] * bv)
            elif nz.size < (self.p >> 2):
                bv = alpha[nz] * vals[nz]
                out = self.W0[:, nz] @ bv
                if g_add is not None and self.QD is not None:
                    out = out + g_add * (self.QD[:, nz] @ bv)
            else:
                bv = alpha * vals
                out = self.W0 @ bv
                if g_add is not None and self.QD is not None:
                    out = out + g_add * (self.QD @ bv)
            return out
        if self.block_W0 is not None:
            out = np.zeros(self.m, dtype=np.float64)
            b_vec = alpha * vals
            for bi, (snp_idx, mode_idx, W0_b, _) in enumerate(self.block_W0):
                bv = b_vec[snp_idx]
                if np.any(bv != 0.0):
                    ob = W0_b @ bv
                    if g_add is not None and self.block_QD is not None:
                        ob = ob + g_add[mode_idx] * (self.block_QD[bi] @ bv)
                    out[mode_idx] = ob
            if self.iso_snp is not None and self.iso_mode is not None and self.iso_d is not None and self.iso_snp.size > 0:
                out[self.iso_mode] = self.iso_d * b_vec[self.iso_snp]
            return out
        assert self.W_fac is not None and self.U_R is not None
        if nz.size == 1:
            j = int(nz[0])
            bv = float(alpha[j] * vals[j])
            out = (self.W_fac @ self.U_R[j]) * bv
            if g_add is not None and self.spec_M is not None and self.d_n is not None:
                out = out + g_add * (self.spec_M.U[j] * (float(self.d_n[j]) * bv))
        elif nz.size < (self.p >> 2):
            bv = alpha[nz] * vals[nz]
            out = self.W_fac @ (bv @ self.U_R[nz])
            if g_add is not None and self.spec_M is not None and self.d_n is not None:
                out = out + g_add * ((self.d_n[nz] * bv) @ self.spec_M.U[nz])
        else:
            bv = alpha * vals
            out = self.W_fac @ (bv @ self.U_R)
            if g_add is not None and self.spec_M is not None and self.d_n is not None:
                out = out + g_add * self.spec_M.ut_matvec(self.d_n * bv)
        return out

    def hp_diag(self, inv_d: np.ndarray, spec_M: SpectralLD) -> np.ndarray:
        """Exact diagonal (H^T P)_{jj} = sum_k W0[k, j] * inv_d[k] * Q[j, k]."""
        if self.W0 is not None:
            return np.sum(self.W0 * (inv_d[:, None] * spec_M.U.T), axis=0)
        if self.block_W0 is not None:
            out = np.zeros(self.p, dtype=np.float64)
            assert spec_M._blocks is not None
            for (snp_idx, mode_idx, W0_b, _), (_, _, U_b, _) in zip(self.block_W0, spec_M._blocks):
                out[snp_idx] = np.sum(W0_b * (inv_d[mode_idx, None] * U_b.T), axis=0)
            if self.iso_snp is not None and self.iso_mode is not None and self.iso_d is not None and self.iso_snp.size > 0:
                out[self.iso_snp] = inv_d[self.iso_mode] * self.iso_d
            return out
        assert self.W_fac is not None and self.U_R is not None
        Q = spec_M.U
        M_wf = inv_d[:, None] * self.W_fac
        out = np.empty(self.p, dtype=np.float64)
        tile = 4096
        for s in range(0, self.p, tile):
            e = min(self.p, s + tile)
            out[s:e] = np.sum((Q[s:e] @ M_wf) * self.U_R[s:e], axis=1)
        return out

    def expected_energy(
        self,
        uz: np.ndarray,
        alphas: list[np.ndarray],
        mus: list[np.ndarray],
        mu2s: list[np.ndarray],
        wbs: list[np.ndarray] | None = None,
        q_active: list[float] | None = None,
        g_add: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        wb_sum = np.zeros(self.m, dtype=np.float64)
        var_sum = np.zeros(self.m, dtype=np.float64)
        for idx_c, (alpha, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
            ql = 1.0 if q_active is None else float(q_active[idx_c])
            if ql <= 0.0:
                continue
            nz = np.flatnonzero(alpha > 1e-12)
            if nz.size == 0:
                continue
            if wbs is not None:
                wb_l = wbs[idx_c]
            else:
                wb_l = ql * self.w_sparse_matvec(alpha, mu, g_add=g_add)
            if self.W0 is not None:
                if g_add is not None and self.QD is not None:
                    We_nz = self.W0[:, nz] + g_add[:, None] * self.QD[:, nz]
                    eb2_l = (We_nz * We_nz) @ (ql * alpha[nz] * mu2[nz])
                else:
                    assert self.W0_sq is not None
                    if nz.size == 1:
                        j = int(nz[0])
                        eb2_l = self.W0_sq[:, j] * (ql * float(alpha[j] * mu2[j]))
                    elif nz.size < (self.p >> 2):
                        eb2_l = self.W0_sq[:, nz] @ (ql * alpha[nz] * mu2[nz])
                    else:
                        eb2_l = self.W0_sq @ (ql * alpha * mu2)
            elif self.block_W0 is not None:
                eb2_l = np.zeros(self.m, dtype=np.float64)
                w2_vec = ql * alpha * mu2
                for bi, (snp_idx, mode_idx, W0_b, W0_sq_b) in enumerate(self.block_W0):
                    wv = w2_vec[snp_idx]
                    if np.any(wv > 0.0):
                        if g_add is not None and self.block_QD is not None:
                            We_b = W0_b + g_add[mode_idx, None] * self.block_QD[bi]
                            eb2_l[mode_idx] = (We_b * We_b) @ wv
                        else:
                            eb2_l[mode_idx] = W0_sq_b @ wv
                if self.iso_snp is not None and self.iso_mode is not None and self.iso_d is not None and self.iso_snp.size > 0:
                    eb2_l[self.iso_mode] = (self.iso_d * self.iso_d) * w2_vec[self.iso_snp]
            else:
                assert self.W_fac is not None and self.U_R is not None
                w_nz = ql * alpha[nz] * mu2[nz]
                Unz = self.U_R[nz]
                C_r = Unz.T @ (w_nz[:, None] * Unz)
                eb2_l = np.maximum(0.0, np.sum((self.W_fac @ C_r) * self.W_fac, axis=1))
                if g_add is not None and self.spec_M is not None and self.d_n is not None:
                    Qnz = self.spec_M.U[nz]
                    dnz = self.d_n[nz]
                    dw = w_nz * dnz
                    t_cr = 2.0 * g_add * np.sum((self.W_fac @ (Unz.T * dw[None, :])) * Qnz.T, axis=1)
                    t_q2 = (g_add * g_add) * ((Qnz.T * Qnz.T) @ (w_nz * dnz * dnz))
                    eb2_l = np.maximum(0.0, eb2_l + t_cr + t_q2)
            wb_sum += wb_l
            var_sum += np.maximum(0.0, eb2_l - wb_l * wb_l)
        ur = uz - wb_sum
        q = ur * ur + var_sum
        return q, ur

    def thin_tail_energy_and_r(
        self,
        z_vec: np.ndarray,
        uz: np.ndarray,
        alphas: list[np.ndarray],
        mus: list[np.ndarray],
        mu2s: list[np.ndarray],
        g_tail: float,
        q_active: list[float] | None = None,
    ) -> tuple[float, np.ndarray]:
        """Exact out-of-span residual r_vec and expected tail energy q_tail when spec_M.is_thin."""
        if self.spec_M is None or (not self.spec_M.is_thin) or self.d_n is None or g_tail <= 0.0:
            return (self.spec_M.tail_energy_from_z(z_vec, uz) if self.spec_M is not None else 0.0), z_vec
        b_sum = np.zeros(self.p, dtype=np.float64)
        var_tail = 0.0
        d_n = self.d_n
        d2 = d_n * d_n
        om_u2 = (1.0 - self.spec_M.u2_row_sum) if self.spec_M.u2_row_sum is not None else np.zeros(self.p, dtype=np.float64)
        for idx_c, (al, mu, mu2) in enumerate(zip(alphas, mus, mu2s)):
            ql = 1.0 if q_active is None else float(q_active[idx_c])
            if ql <= 0.0:
                continue
            nz = np.flatnonzero(al > 1e-12)
            if nz.size == 0:
                continue
            bl_nz = ql * al[nz] * mu[nz]
            b_sum[nz] += bl_nz
            db_nz = d_n[nz] * bl_nz
            e2_perp = float(np.dot(ql * al[nz] * mu2[nz] * d2[nz], om_u2[nz]))
            q_db = db_nz @ self.spec_M.U[nz]
            m2_perp = max(0.0, float(np.dot(db_nz, db_nz)) - float(np.dot(q_db, q_db)))
            var_tail += max(0.0, e2_perp - m2_perp)
        r_vec = z_vec - (g_tail * d_n) * b_sum
        q_rv = self.spec_M.ut_matvec(r_vec)
        r_perp_sq = max(0.0, float(np.dot(r_vec, r_vec)) - float(np.dot(q_rv, q_rv)))
        q_tail = max(0.0, r_perp_sq + (g_tail * g_tail) * var_tail)
        return q_tail, r_vec


def _score_corruption_meta(
    spec_M: SpectralLD,
    design: _MetaDesign,
    d_n: np.ndarray,
    z_test: np.ndarray,
    ur_ref: np.ndarray,
    p_diag: np.ndarray,
    a_c: np.ndarray,
    inv_d: np.ndarray,
    z_ref: np.ndarray | None = None,
    inv_d_tail: float = 0.0,
    s_eff: float | None = None,
    p_eff: np.ndarray | None = None,
    spec_mis: tuple[float, float, float, np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 5-state corruption posterior in raw z-space with W0 causal protection, R2 mismatch coherence, and Frechet-Hoeffding bound."""
    from ._finemap import _llr_ld_atten, _llr_sigma_unif

    p = z_test.shape[0]
    lam = spec_M.lam
    base = z_test if z_ref is None else z_ref
    pr_ref = spec_M.precision_matvec(base, ur_ref, inv_d, inv_d_tail)
    r_diff_ref = pr_ref / p_diag
    pred = base - r_diff_ref
    diff_test = z_test - pred
    pe = p_diag if p_eff is None else p_eff
    inv_pe = 1.0 / pe

    s_eff_v = 2e-3 if s_eff is None else float(s_eff)
    sr_ex = max(0.0, s_eff_v - 2e-3)
    w_coord = sr_ex / (sr_ex + 2e-3)
    if spec_mis is not None:
        ar_v, f_pure, pur, g_diag, r2_off = spec_mis
    else:
        ar_v, f_pure, pur = 0.0, 0.0, 0.0
        g_diag = np.zeros(p, dtype=np.float64)
        r2_off = np.zeros(p, dtype=np.float64)
    f_eff = f_pure * w_coord
    ar_eff = ar_v * pur * w_coord
    s_cau = max(f_eff, sr_ex * pur)

    d_cur = 1.0 / np.maximum(inv_d, 1e-12)
    dt_cur = (1.0 / inv_d_tail) if (spec_M.is_thin and inv_d_tail > 0.0) else 0.0
    v_sig = np.maximum(_tiled_precision_diag(spec_M, d_cur, dt_cur), 1.0)
    p2_diag = np.maximum(_tiled_precision_diag(spec_M, inv_d * inv_d, inv_d_tail * inv_d_tail), p_diag * p_diag)
    w2_plus1 = p2_diag / (p_diag * p_diag)
    w2_only = np.maximum(0.0, w2_plus1 - 1.0)

    # State 1: symmetric allele flip z_test_j -> -z_test_j (with spectral LD-mismatch variance)
    v_fl = inv_pe + 0.5 * ar_eff * g_diag * w2_plus1
    s_sum = z_test + pred
    llr_flip = 0.5 * (-np.log(pe * v_fl) + pe * (diff_test * diff_test) - (s_sum * s_sum) / v_fl)

    # State 2: localized outlier spike eta_j ~ N(0, V_out)
    v_out = max(36.0, float(np.percentile(z_test * z_test, 99.0)))
    if v_out > 36.0 * (1.0 + 1e-4):
        llr_out = _llr_sigma_unif(diff_test, pe, inv_pe + 36.0, inv_pe + v_out)
    else:
        pv = pe * v_out
        pr_test = diff_test * pe
        llr_out = 0.5 * (-np.log1p(pv) + (pr_test * pr_test) * v_out / (1.0 + pv))

    # State 3: true causal effect beta_j ~ N(0, V_c) under exact nested-cohort design H = D R
    c_c = design.c_matvec(inv_d, ur_ref)
    if z_ref is not None:
        c_c = c_c + design.hp_diag(inv_d, spec_M) * (z_test - z_ref)
    v_c = max(16.0, float(np.max((c_c * c_c) / np.maximum(a_c * a_c, 1e-12))))
    av = a_c * v_c
    llr_cau = 0.5 * (-np.log1p(av) + (c_c * c_c) * v_c / (1.0 + av))

    # State 4: local LD-mismatch + R2 causal shadow coherence + Frechet-Hoeffding non-nested overlap bound
    v0 = np.maximum(w2_plus1, inv_pe)
    d_min = float(np.min(d_cur)) if d_cur.size > 0 else (dt_cur if dt_cur > 0.0 else 1.0)
    if dt_cur > 0.0:
        d_min = min(d_min, dt_cur)
    s_est = d_min / max(1.0, float(np.median(v_sig)))

    pi_f = 0.002
    pi_o = 0.002
    pi_c = min(0.02, 2.0 / p)
    pi_m = min(0.5, max(pi_o, s_est))

    f_j = np.maximum(d_n * d_n, 1e-12)
    pi_m_vec = np.minimum(0.5, np.maximum(pi_m, 1.0 - f_j))
    pi_0_vec = np.maximum(1e-6, 1.0 - pi_f - pi_o - pi_c - pi_m_vec)

    v1 = v0.copy()
    if s_cau > 1e-12:
        sgn_z = np.where(z_test >= 0.0, 1.0, -1.0)
        sd_bg = np.sqrt(v_sig)
        sh_s = np.maximum(0.0, sgn_z * pred - sd_bg)
        if spec_M.is_thin or spec_M.R is not None or spec_M._ld_op is not None:
            rz_off = spec_M.rmatvec(base) - base
        else:
            rz_off = spec_M.u_matvec(lam * ur_ref) - base
        z_marg = np.where(r2_off > 1e-6, rz_off / np.maximum(r2_off, 1e-6), 0.0)
        sh_s = np.maximum(sh_s, np.maximum(0.0, sgn_z * z_marg - sd_bg))
        sh_s2 = sh_s * sh_s
        coh = sh_s2 / (sh_s2 + np.maximum(v0, v_sig))
        v1 = v1 + 2.0 * s_cau * w2_plus1 * coh * np.minimum(sh_s2, z_test * z_test)

    if f_eff > 1e-12:
        lp0_b = np.log(np.maximum(pi_0_vec, 1e-12)) - math.log(2.0)
        lpf_b = math.log(max(pi_f, 1e-12))
        lpo_b = math.log(max(pi_o, 1e-12))
        cand_m = np.flatnonzero(
            (diff_test * diff_test > v0)
            & ((lpo_b + llr_out > lp0_b) | (lpf_b + llr_flip > lp0_b))
        )
        if cand_m.size > 0:
            base_sq = base * base
            if (not spec_M.is_thin) and (not spec_M.is_block_diag) and cand_m.size > 32 and p <= 2048:
                P_mat = (spec_M.U * inv_d) @ spec_M.U.T
                p_sub = P_mat[cand_m]
                sand = ((p_sub * p_sub) @ base_sq) / (p_diag[cand_m] * p_diag[cand_m]) - base_sq[cand_m]
            else:
                sand = np.empty(cand_m.size, dtype=np.float64)
                ej = np.zeros(p, dtype=np.float64)
                for idx_c, j in enumerate(cand_m):
                    ej[j] = 1.0
                    p_col = spec_M.precision_matvec(ej, spec_M.u_row(int(j)), inv_d, inv_d_tail)
                    ej[j] = 0.0
                    w_j = -p_col / p_diag[j]
                    w_j[j] = 0.0
                    sand[idx_c] = float(np.dot(w_j * w_j, base_sq))
            v1[cand_m] = v1[cand_m] + f_eff * np.maximum(0.0, sand - w2_only[cand_m])

    llr_mis_p = _llr_sigma_unif(diff_test, pe, v0, v1)
    if f_eff > 1e-12:
        llr_at = _llr_ld_atten(z_test, pred, pe, v0)
        llr_mis = np.logaddexp(
            math.log(max(1.0 - f_eff, 1e-12)) + llr_mis_p,
            math.log(min(f_eff, 1.0)) + llr_at,
        )
    else:
        llr_mis = llr_mis_p

    # Exact Frechet-Hoeffding lower bound on overlap correlation for partial-N variant j (f_j = n_j / max(n)):
    # vanishes identically when f_j == 1 (1 - L_j^2 == 0).
    L_j = np.maximum(0.0, 2.0 - 1.0 / f_j)
    has_partial = f_j < (1.0 - 1e-9)
    if np.any(has_partial):
        v_fh = np.maximum(inv_pe, 1.0 - L_j * L_j)
        llr_fh = 0.5 * (-np.log(pe * v_fh) + pe * (diff_test * diff_test) - (diff_test * diff_test) / v_fh)
        llr_mis = np.where(has_partial, np.maximum(llr_mis, llr_fh), llr_mis)

    logits = np.stack(
        [
            np.log(np.maximum(pi_0_vec, 1e-12)),
            np.full(p, math.log(max(pi_f, 1e-12))) + llr_flip,
            np.full(p, math.log(max(pi_o, 1e-12))) + llr_out,
            np.full(p, math.log(max(pi_c, 1e-12))) + llr_cau,
            np.log(np.maximum(pi_m_vec, 1e-12)) + llr_mis,
        ],
        axis=1,
    )
    mx = np.max(logits, axis=1, keepdims=True)
    ex = np.exp(logits - mx)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    cor_odds = np.maximum(logits[:, 1], logits[:, 2]) - np.maximum(
        np.maximum(logits[:, 0], logits[:, 3]), logits[:, 4]
    )
    return probs[:, 1], probs[:, 2], pred, cor_odds


def _clean_z_bayesian_meta(
    spec_M: SpectralLD,
    design: _MetaDesign,
    d_n: np.ndarray,
    z: np.ndarray,
    uz_raw: np.ndarray,
    use_native: bool = True,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """Raw-scale Bayesian flip and outlier repair under Sigma_0 = R * M with exact W0 causal protection."""
    from ._finemap import (
        _estimate_noise_4,
        _estimate_noise_params,
        _estimate_robust_s_loo,
        _estimate_w2_mismatch_phi,
        _gauss_mle_ll,
    )

    p = z.shape[0]
    lam = spec_M.lam
    q_raw = uz_raw * uz_raw
    qn_raw = spec_M.tail_energy_from_z(z, uz_raw)

    lam_pos = np.maximum(lam, 0.0)
    g_lam = (4.0 * lam_pos) / ((1.0 + lam_pos) * (1.0 + lam_pos))
    lt_pos = max(0.0, float(spec_M.lam_tail)) if spec_M.is_thin else 0.0
    g_tail = ((4.0 * lt_pos) / ((1.0 + lt_pos) * (1.0 + lt_pos))) if spec_M.is_thin else 0.0
    mean_g = (float(np.sum(g_lam)) + float(spec_M.n_null_implicit) * g_tail) / float(max(1, p))
    g_diag = np.maximum(_tiled_precision_diag(spec_M, g_lam, g_tail), 0.0)
    r2_d = (
        spec_M.r2_diag
        if spec_M.r2_diag is not None
        else _tiled_precision_diag(spec_M, lam * lam, (float(spec_M.lam_tail) ** 2) if spec_M.is_thin else 0.0)
    )
    r2_off = np.maximum(r2_d - 1.0, 0.0)

    def _spectral_mis_m(q_cur: np.ndarray, qn_cur: float) -> tuple[float, float, float, np.ndarray, np.ndarray]:
        s2_4, s_4, _, ar_4 = _estimate_noise_4(
            lam, q_cur, allow_tau=False, robust_sigma=True, is_isolated=spec_M.is_isolated,
            lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_cur, lam_tail=spec_M.lam_tail,
        )
        ar_e = max(0.0, float(ar_4))
        f_mis = (ar_e * mean_g) / max(float(s2_4) + ar_e * mean_g, 1e-12)
        pur = (ar_e / max(ar_e + max(0.0, float(s2_4) * float(s_4)), 1e-12)) if ar_e > 0.0 else 0.0
        return ar_e, float(f_mis * pur), float(pur), g_diag, r2_off

    def _estep(
        z_in: np.ndarray, ur_in: np.ndarray, s2: float, sr: float,
        smis_c: tuple[float, float, float, np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        zeros = np.zeros(p, dtype=np.float64)
        if p <= 2:
            return z_in.copy(), zeros, zeros
        s_eff = max(sr, 2e-3)
        d = spectral_variance(lam, s2, s_eff, 0.0)
        inv_d = 1.0 / d
        inv_dt = (1.0 / spectral_variance_scalar(spec_M.lam_tail, s2, s_eff, 0.0)) if spec_M.is_thin else 0.0
        dt_c = (1.0 / inv_dt) if (spec_M.is_thin and inv_dt > 0.0) else 0.0
        p_diag = np.maximum(_tiled_precision_diag(spec_M, inv_d, inv_dt), 1e-12)
        a_c = np.maximum(design.a_diag(inv_d), 1e-12)
        z_eff = z_in.copy()
        ur_cur = ur_in.copy()
        repaired = np.zeros(p, dtype=bool)
        p2_diag = np.maximum(_tiled_precision_diag(spec_M, inv_d * inv_d, inv_dt * inv_dt), p_diag * p_diag)
        w2_norm = np.maximum(0.0, p2_diag / (p_diag * p_diag) - 1.0)
        v_sig = np.maximum(_tiled_precision_diag(spec_M, d, dt_c), 1.0)
        sr_ex = max(0.0, s_eff - 2e-3)
        w_coord = sr_ex / (sr_ex + 2e-3)
        if smis_c[2] * w_coord > 1e-12:
            pr_init = spec_M.precision_matvec(z_in, ur_in, inv_d, inv_dt)
            phi_e = _estimate_w2_mismatch_phi(pr_init / p_diag, p_diag, v_sig, w2_norm) * (smis_c[2] * w_coord)
            p_eff = 1.0 / (1.0 / p_diag + phi_e * v_sig * w2_norm)
        else:
            p_eff = p_diag
        tagged = (p_eff * max(1.0, s2)) > 1.4
        max_repairs = max(1, p // 5)
        for _ in range(max_repairs):
            fp, op, pred, cor_odds = _score_corruption_meta(
                spec_M, design, d_n, z_eff, ur_cur, p_diag, a_c, inv_d, inv_d_tail=inv_dt,
                s_eff=s_eff, p_eff=p_eff, spec_mis=smis_c,
            )
            score = np.where((~repaired) & tagged & ((fp + op) >= 0.5), cor_odds, -np.inf)
            best = float(np.max(score))
            if not np.isfinite(best) or best <= 0.0:
                break
            ties = np.where(score >= best - 1e-7 * max(1.0, abs(best)))[0]
            raw_deltas = np.empty(len(ties), dtype=np.float64)
            for ti, j in enumerate(ties):
                target_j = (-z_eff[j]) if fp[j] >= op[j] else (pred[j] / max(1.0, float(w2_norm[j])))
                raw_deltas[ti] = target_j - z_eff[j]
            tie_sub = spec_M.submatrix(ties, ties) if len(ties) > 1 else None
            for ti, j in enumerate(ties):
                if tie_sub is not None:
                    dj = raw_deltas[ti]
                    opp = math.fsum(
                        abs(float(tie_sub[ti, tk]))
                        for tk in range(len(ties))
                        if tk != ti and tie_sub[ti, tk] * dj * raw_deltas[tk] < 0.0
                    )
                    damp = 1.0 / (1.0 + opp)
                else:
                    damp = 1.0
                delta = damp * raw_deltas[ti]
                z_eff[j] += delta
                ur_cur = ur_cur + delta * spec_M.u_row(int(j))
                repaired[j] = True
        fp_out, op_out, _, _ = _score_corruption_meta(
            spec_M, design, d_n, z_in, ur_cur, p_diag, a_c, inv_d, z_ref=z_eff, inv_d_tail=inv_dt,
            s_eff=s_eff, p_eff=p_eff, spec_mis=smis_c,
        )
        return z_eff, np.clip(fp_out, 0.0, 1.0), np.clip(op_out, 0.0, 1.0)

    s2_0, _, _ = _estimate_noise_params(
        lam, q_raw, allow_tau=False, robust_sigma=True, is_isolated=spec_M.is_isolated,
        lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
        n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_raw, lam_tail=spec_M.lam_tail,
    )
    sr_0 = _estimate_robust_s_loo(spec_M, uz_raw, s2_0, z=z)
    smis_0 = _spectral_mis_m(q_raw, qn_raw)
    z_c1, fp1, op1 = _estep(z, uz_raw, s2_0, sr_0, smis_0)
    uz_c1 = spec_M.ut_matvec(z_c1)

    cands = [(z_c1, fp1, op1, uz_c1, sr_0, s2_0)]
    if float(np.max(np.abs(z_c1 - z))) > 1e-8:
        qn_c1 = spec_M.tail_energy_from_z(z_c1, uz_c1)
        q_c1 = uz_c1 * uz_c1
        s2_1, _, _ = _estimate_noise_params(
            lam, q_c1, allow_tau=False, robust_sigma=True, is_isolated=spec_M.is_isolated,
            lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
            n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_c1, lam_tail=spec_M.lam_tail,
        )
        sr_1 = _estimate_robust_s_loo(spec_M, uz_c1, s2_1, z=z_c1)
        smis_1 = _spectral_mis_m(q_c1, qn_c1)
        z_c2, _, _ = _estep(z_c1, uz_c1, s2_1, sr_1, smis_1)
        uz_c2 = spec_M.ut_matvec(z_c2)
        s_eff2 = max(sr_1, 2e-3)
        d2 = spectral_variance(lam, s2_1, s_eff2, 0.0)
        inv_d2 = 1.0 / d2
        inv_dt2 = (1.0 / spectral_variance_scalar(spec_M.lam_tail, s2_1, s_eff2, 0.0)) if spec_M.is_thin else 0.0
        dt2 = (1.0 / inv_dt2) if (spec_M.is_thin and inv_dt2 > 0.0) else 0.0
        pd2 = np.maximum(_tiled_precision_diag(spec_M, inv_d2, inv_dt2), 1e-12)
        ac2 = np.maximum(design.a_diag(inv_d2), 1e-12)
        p2d2 = np.maximum(_tiled_precision_diag(spec_M, inv_d2 * inv_d2, inv_dt2 * inv_dt2), pd2 * pd2)
        w2n2 = np.maximum(0.0, p2d2 / (pd2 * pd2) - 1.0)
        vs2 = np.maximum(_tiled_precision_diag(spec_M, d2, dt2), 1.0)
        sr_ex2 = max(0.0, s_eff2 - 2e-3)
        wc2 = sr_ex2 / (sr_ex2 + 2e-3)
        if smis_1[2] * wc2 > 1e-12:
            pr2 = spec_M.precision_matvec(z_c2, uz_c2, inv_d2, inv_dt2)
            phi2 = _estimate_w2_mismatch_phi(pr2 / pd2, pd2, vs2, w2n2) * (smis_1[2] * wc2)
            pe2 = 1.0 / (1.0 / pd2 + phi2 * vs2 * w2n2)
        else:
            pe2 = pd2
        fp2, op2, _, _ = _score_corruption_meta(
            spec_M, design, d_n, z, uz_c2, pd2, ac2, inv_d2, z_ref=z_c2, inv_d_tail=inv_dt2,
            s_eff=s_eff2, p_eff=pe2, spec_mis=smis_1,
        )
        cands.append((z_c2, np.clip(fp2, 0.0, 1.0), np.clip(op2, 0.0, 1.0), uz_c2, sr_1, s2_1))

    best_bf = -np.inf
    best_tuple = (z_c1, fp1, op1, sr_0, s2_0)
    v_out = max(36.0, float(np.percentile(z * z, 99.0)))

    for z_c, fp, op, uz_c, sr, s2 in cands:
        is_f = fp > 0.5
        is_o = (op > 0.5) & (~is_f)
        kf = int(np.sum(is_f))
        ko = int(np.sum(is_o))
        if kf + ko == 0:
            bf = 0.0
        else:
            q_c = uz_c * uz_c
            qn_c = spec_M.tail_energy_from_z(z_c, uz_c)
            ll0, _, _, _ = _gauss_mle_ll(
                lam, q_raw, spec_M.is_isolated, spec_M.lam_min_raw, use_native, n_threads,
                spec_M.n_null_implicit, qn_raw, spec_M.lam_tail,
            )
            ll1, s2_m1, s_m1, t2_m1 = _gauss_mle_ll(
                lam, q_c, spec_M.is_isolated, spec_M.lam_min_raw, use_native, n_threads,
                spec_M.n_null_implicit, qn_c, spec_M.lam_tail,
            )
            jac = 0.0
            if ko > 0:
                s_em1 = max(s_m1, 2e-3)
                d1 = spectral_variance(lam, s2_m1, s_em1, t2_m1)
                inv_dt1 = (1.0 / spectral_variance_scalar(spec_M.lam_tail, s2_m1, s_em1, t2_m1)) if spec_M.is_thin else 0.0
                pd = np.maximum(_tiled_precision_diag(spec_M, 1.0 / d1, inv_dt1), 1e-12)
                diff_o = z[is_o] - z_c[is_o]
                jac = float(
                    np.sum(
                        0.5 * np.log1p(pd[is_o] * v_out)
                        + 0.5 * (diff_o * diff_o) / (v_out + 1.0 / pd[is_o])
                    )
                )
            pen = (kf + ko) * (math.log(max(2, p)) + math.log(500.0)) + jac
            bf = float(ll1 - ll0 - pen)
        if bf > best_bf:
            best_bf = bf
            best_tuple = (z_c, fp, op, sr, s2)

    z_cand, fp, op, sr_f, s2_f = best_tuple
    if best_bf == 0.0 and int(np.sum((fp > 0.5) | (op > 0.5))) == 0:
        return z.copy(), fp, op, sr_f, s2_f, 0.0
    w_rep = sigmoid(best_bf)
    return (1.0 - w_rep) * z + w_rep * z_cand, fp * w_rep, op * w_rep, sr_f, s2_f, best_bf


def _build_meta_spectral_and_design(
    R_raw: Any,
    d_n: np.ndarray,
    device: str | None,
    n_threads: int,
) -> tuple[SpectralLD, _MetaDesign, Any, float]:
    """Construct (spec_M, design_W0, R_orig_for_cs, m_eff_R) matrix-free for any LD representation."""
    # Unwrap pre-computed SpectralLD if passed from coloc/annotations
    if isinstance(R_raw, SpectralLD):
        if R_raw.R is not None:
            R_orig: Any = R_raw.R
        elif R_raw._ld_op is not None:
            R_orig = R_raw._ld_op
        else:
            R_orig = R_raw
    else:
        R_orig = R_raw

    p = int(d_n.shape[0])

    # Path 1: Dense R (or small FactoredLD / sparse R <= crossover) -> exact dense Sigma_0 = R * M
    R_dense: np.ndarray | None = None
    if isinstance(R_orig, np.ndarray):
        R_dense = 0.5 * (R_orig + R_orig.T)
        np.fill_diagonal(R_dense, 1.0)
    elif isinstance(R_orig, FactoredLD) and p <= _FACTORED_DENSE_CROSSOVER:
        R_dense = (R_orig.X.T @ R_orig.X) / float(R_orig.n_ref)
        R_dense = 0.5 * (R_dense + R_dense.T)
        np.fill_diagonal(R_dense, 1.0)
    elif _is_sparse_ld(R_orig) and p <= _FACTORED_DENSE_CROSSOVER:
        R_dense = R_orig.toarray().astype(np.float64, copy=False)
        R_dense = 0.5 * (R_dense + R_dense.T)
        np.fill_diagonal(R_dense, 1.0)

    if R_dense is not None:
        M = np.minimum(d_n[:, None], d_n[None, :]) / np.maximum(d_n[:, None], d_n[None, :])
        Sigma0 = R_dense * M
        np.fill_diagonal(Sigma0, 1.0)
        spec_M = prepare_spectral_ld(Sigma0, device=device, n_threads=n_threads)
        m_eff_R = float(R_raw.m_eff) if isinstance(R_raw, SpectralLD) else float(prepare_spectral_ld(R_dense, device=device, n_threads=n_threads).m_eff)
        Q, lam = spec_M.U, spec_M.lam
        tol_M = max(1e-6 * max(1e-12, float(np.max(lam))), max(0.0, -spec_M.lam_min_raw))
        lam_clean = np.where((lam > tol_M) | spec_M.is_isolated, lam, 0.0)
        W0 = (Q.T * d_n[None, :]) @ R_dense
        W0 = np.where((lam_clean > 0.0)[:, None], W0, 0.0)
        return spec_M, _MetaDesign(p, lam.shape[0], W0=W0, spec_M=spec_M, d_n=d_n), R_dense, m_eff_R

    # Path 1b: Sparse CSR above crossover with independent connected blocks (is_block_diag) -> exact block-diagonal Sigma_0 = R * M!
    if _is_sparse_ld(R_orig):
        R_csr = R_orig.tocsr().astype(np.float64, copy=False)
        R_meta_csr = _sparse_meta_cov(R_csr, d_n)
        spec_M = prepare_spectral_ld(R_meta_csr, device=device, n_threads=n_threads)
        if spec_M.is_block_diag and spec_M._blocks is not None:
            spec_R_cs = R_raw if isinstance(R_raw, SpectralLD) else prepare_spectral_ld(R_csr, device=device, n_threads=n_threads)
            m_eff_R = float(spec_R_cs.m_eff)
            lam_M = spec_M.lam
            tol_M = max(1e-6 * max(1e-12, float(np.max(lam_M)) if lam_M.size > 0 else 1.0), max(0.0, -spec_M.lam_min_raw))
            blk_list: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
            for snp_idx, mode_idx, U_b, _ in spec_M._blocks:
                R_b = R_csr[snp_idx][:, snp_idx].toarray().astype(np.float64, copy=False)
                R_b = 0.5 * (R_b + R_b.T)
                np.fill_diagonal(R_b, 1.0)
                W0_b = (U_b.T * d_n[snp_idx][None, :]) @ R_b
                lam_b = lam_M[mode_idx]
                iso_b = spec_M.is_isolated[mode_idx]
                keep_b = (lam_b > tol_M) | iso_b
                W0_b = np.where(keep_b[:, None], W0_b, 0.0)
                blk_list.append((snp_idx, mode_idx, W0_b, W0_b * W0_b))
            iso_s = spec_M._iso_snp_idx
            iso_m = spec_M._iso_mode_idx
            iso_d = d_n[iso_s].copy() if (iso_s is not None and iso_s.size > 0) else None
            return (
                spec_M,
                _MetaDesign(p, lam_M.shape[0], block_W0=tuple(blk_list), iso_snp=iso_s, iso_mode=iso_m, iso_d=iso_d, spec_M=spec_M, d_n=d_n),
                spec_R_cs,
                m_eff_R,
            )

    # Path 2: Large FactoredLD / SpectralLD (p > 2,048):
    # - Monomorphic columns (zero_mask) are strictly isolated unit modes (Sigma_0 = I on them) and NEVER consume panel rank!
    # - Compute distinct sample-size tiers of d_n (1e-4 merge tol):
    #   (a) If p <= 4,096 and (k_tiers * r_cpl >= min(p, 3072)): expand to exact dense Sigma_0 = R * M (up to ~1.8 GB / tens of seconds at p=4,096; 2e-13 exact!).
    #   (b) Else if k_tiers * r_cpl <= 3,072: exact matrix-free tier factorization Sigma_0 = Y Y^T (2e-13 exact to dense!).
    #   (c) Else (p > 4,096 and k_tiers * r_cpl > 3,072): exact-M signal-subspace projection S_HH = Q_H^T (R * M) Q_H via
    #       _factored_meta_matmat (uses exact M_jk without merging tiers upward, preserving 0 false calls on pure nulls!).
    tile = 4096
    iso_idx = np.zeros(0, dtype=np.intp)
    if isinstance(R_orig, FactoredLD):
        inv_nr = 1.0 / float(R_orig.n_ref)
        G_X = (R_orig.X @ R_orig.X.T) * inv_nr
        G_X = 0.5 * (G_X + G_X.T)
        ev_X, V_X = eigh(G_X)
        tol_X = 1e-12 * max(1.0, float(ev_X[-1])) if ev_X.size > 0 else 1e-12
        pos_X = ev_X > tol_X
        lam_cpl = ev_X[pos_X]
        V_pos = V_X[:, pos_X]
        iso_idx = np.flatnonzero(R_orig.zero_mask)
        n_iso = int(iso_idx.size)
        r_cpl = int(lam_cpl.size)
        r = r_cpl + n_iso
        lam_R = np.concatenate([lam_cpl, np.ones(n_iso, dtype=np.float64)]) if n_iso > 0 else lam_cpl
        lam_R_sum = float(np.sum(lam_R))
        m_eff_R = float(np.clip((float(np.sum(np.sqrt(lam_R))) ** 2 / lam_R_sum) if lam_R_sum > 0.0 else float(p), 1.0, float(p)))
        R_cs_out: Any = R_orig
        # Count distinct sample-size tiers (1e-4 merge tolerance)
        d_sorted = np.sort(d_n)
        tiers_v: list[float] = [float(d_sorted[0])]
        for dv_val in d_sorted:
            fv = float(dv_val)
            if fv - tiers_v[-1] > 1e-4 * max(1e-12, tiers_v[-1]):
                tiers_v.append(fv)
        if tiers_v[-1] < float(d_sorted[-1]):
            tiers_v[-1] = float(d_sorted[-1])
        k_tiers = len(tiers_v)
        # (a) Exact dense solve for moderate p <= 4,096 whenever exact tier Gram exceeds min(p, 3072)
        if p <= 4096 and (k_tiers * max(1, r_cpl) >= min(p, 3072)):
            R_dense = (R_orig.X.T @ R_orig.X) * inv_nr
            R_dense = 0.5 * (R_dense + R_dense.T)
            np.fill_diagonal(R_dense, 1.0)
            M = np.minimum(d_n[:, None], d_n[None, :]) / np.maximum(d_n[:, None], d_n[None, :])
            R_meta = 0.5 * ((R_dense * M) + (R_dense * M).T)
            np.fill_diagonal(R_meta, 1.0)
            spec_M_d = prepare_spectral_ld(R_meta, device=device, n_threads=n_threads)
            Q_d, lam_d = spec_M_d.U, spec_M_d.lam
            tol_Md = max(1e-6 * max(1e-12, float(np.max(lam_d))), max(0.0, -spec_M_d.lam_min_raw))
            lam_cd = np.where((lam_d > tol_Md) | spec_M_d.is_isolated, lam_d, 0.0)
            W0_d = (Q_d.T * d_n[None, :]) @ R_dense
            W0_d = np.where((lam_cd > 0.0)[:, None], W0_d, 0.0)
            return spec_M_d, _MetaDesign(p, lam_d.shape[0], W0=W0_d, spec_M=spec_M_d, d_n=d_n), R_dense, m_eff_R

        # Build U_cpl (p, r_cpl) for coupled modes only; monomorphic columns handled cleanly as isolated unit modes!
        U_cpl = np.zeros((p, r_cpl), dtype=np.float64)
        if r_cpl > 0:
            scale_X = V_pos * (1.0 / np.sqrt(float(R_orig.n_ref) * lam_cpl))[None, :]
            for s in range(0, p, tile):
                e = min(p, s + tile)
                U_cpl[s:e] = R_orig.X[:, s:e].T @ scale_X
        U_R = np.zeros((p, r), dtype=np.float64)
        if r_cpl > 0:
            U_R[:, :r_cpl] = U_cpl
        if n_iso > 0:
            U_R[iso_idx, r_cpl + np.arange(n_iso)] = 1.0
    else:
        spec_R = R_raw if isinstance(R_raw, SpectralLD) else prepare_spectral_ld(R_orig, device=device, n_threads=n_threads)
        m_eff_R = float(spec_R.m_eff)
        U_R, lam_R = spec_R.U, spec_R.lam
        r = int(U_R.shape[1])
        r_cpl = r
        n_iso = 0
        U_cpl = U_R
        lam_cpl = lam_R
        R_cs_out = spec_R
        d_sorted = np.sort(d_n)
        tiers_v = [float(d_sorted[0])]
        for dv_val in d_sorted:
            fv = float(dv_val)
            if fv - tiers_v[-1] > 1e-4 * max(1e-12, tiers_v[-1]):
                tiers_v.append(fv)
        if tiers_v[-1] < float(d_sorted[-1]):
            tiers_v[-1] = float(d_sorted[-1])
        k_tiers = len(tiers_v)

    if k_tiers * max(1, r_cpl) <= 3072:
        # (b) Exact matrix-free tier factorization of coupled Sigma_0 = R_cpl * M = Y Y^T (ZERO correlation overestimation!)
        w_t = np.empty(k_tiers, dtype=np.float64)
        g_t = np.empty((k_tiers, p), dtype=np.float64)
        v_prev = 0.0
        for ti, vt in enumerate(tiers_v):
            w_t[ti] = max(0.0, vt * vt - v_prev * v_prev)
            thr = vt * (1.0 - 1e-4) if ti > 0 else -1.0
            g_t[ti] = np.where(d_n >= thr, 1.0 / np.maximum(d_n, 1e-12), 0.0)
            v_prev = vt
        diag_sq = np.einsum("t,tp->p", w_t, g_t * g_t)
        g_t *= (1.0 / np.sqrt(np.maximum(diag_sq, 1e-12)))[None, :]
        sw_t = np.sqrt(np.maximum(w_t, 0.0))

        sqrt_lam_cpl = np.sqrt(np.maximum(lam_cpl, 0.0))
        m_gram = k_tiers * r_cpl
        G_Y = np.zeros((m_gram, m_gram), dtype=np.float64)
        for s in range(0, p, tile):
            e = min(p, s + tile)
            Fc = U_cpl[s:e] * sqrt_lam_cpl[None, :]
            for ta in range(k_tiers):
                if sw_t[ta] <= 0.0:
                    continue
                ga = sw_t[ta] * g_t[ta, s:e]
                Fa = ga[:, None] * Fc
                a0, a1 = ta * r_cpl, (ta + 1) * r_cpl
                G_Y[a0:a1, a0:a1] += Fa.T @ Fa
                for tb in range(ta + 1, k_tiers):
                    if sw_t[tb] <= 0.0:
                        continue
                    gb = sw_t[tb] * g_t[tb, s:e]
                    Fb = gb[:, None] * Fc
                    b0, b1 = tb * r_cpl, (tb + 1) * r_cpl
                    blk = Fa.T @ Fb
                    G_Y[a0:a1, b0:b1] += blk
                    G_Y[b0:b1, a0:a1] += blk.T
        G_Y = 0.5 * (G_Y + G_Y.T)
        ev_all, V_all = eigh(G_Y) if m_gram > 0 else (np.zeros(0), np.zeros((0, 0)))
        lam_min_raw = float(ev_all[0]) if ev_all.size > 0 else 0.0
        tol_Y = 1e-12 * max(1.0, float(ev_all[-1])) if ev_all.size > 0 else 1e-12
        keep_Y = ev_all > tol_Y
        ev_cpl = np.maximum(ev_all[keep_Y], 0.0)
        V_keep = V_all[:, keep_Y]
        m_cpl = int(ev_cpl.size)
        V_scaled = V_keep * (1.0 / np.sqrt(ev_cpl))[None, :]
        m_sub = m_cpl + n_iso
        Q_sub = np.zeros((p, m_sub), dtype=np.float64)
        for s in range(0, p, tile):
            e = min(p, s + tile)
            Fc = U_cpl[s:e] * sqrt_lam_cpl[None, :]
            acc = np.zeros((e - s, m_cpl), dtype=np.float64)
            for ta in range(k_tiers):
                if sw_t[ta] <= 0.0:
                    continue
                ga = sw_t[ta] * g_t[ta, s:e]
                acc += (ga[:, None] * Fc) @ V_scaled[ta * r_cpl : (ta + 1) * r_cpl]
            Q_sub[s:e, :m_cpl] = acc
        if n_iso > 0:
            Q_sub[iso_idx, m_cpl + np.arange(n_iso)] = 1.0
        _canonicalize_signs(Q_sub, inplace=True)
        ev_H = np.concatenate([ev_cpl, np.ones(n_iso, dtype=np.float64)]) if n_iso > 0 else ev_cpl
    else:
        # (c) Large p > 4,096 with k_tiers * r_cpl > 3,072: exact-M signal-subspace projection S_HH = Q_H^T (R * M) Q_H!
        # Uses exact _factored_meta_matmat with exact M_jk (never snaps tiers upward -> 0 false null spikes!).
        f_n = d_n * d_n
        G_B = np.zeros((r_cpl, r_cpl), dtype=np.float64)
        for s in range(0, p, tile):
            e = min(p, s + tile)
            Uc = U_cpl[s:e]
            G_B += Uc.T @ (f_n[s:e, None] * Uc)
        G_B = 0.5 * (G_B + G_B.T)
        ev_B, V_B = eigh(G_B) if r_cpl > 0 else (np.zeros(0), np.zeros((0, 0)))
        tol_B = 1e-12 * max(1.0, float(ev_B[-1])) if ev_B.size > 0 else 1e-12
        keep_B = ev_B > tol_B
        ev_B = ev_B[keep_B]
        V_B = V_B[:, keep_B]
        m_cpl = int(ev_B.size)
        B_proj = V_B * (1.0 / np.sqrt(ev_B))[None, :]
        Q_H = np.empty((p, m_cpl), dtype=np.float64)
        for s in range(0, p, tile):
            e = min(p, s + tile)
            Q_H[s:e] = (d_n[s:e, None] * U_cpl[s:e]) @ B_proj
        S_HH = np.zeros((m_cpl, m_cpl), dtype=np.float64)
        col_chunk = 16
        if isinstance(R_orig, FactoredLD):
            inv_nr = 1.0 / float(R_orig.n_ref)
            for c0 in range(0, m_cpl, col_chunk):
                c1 = min(m_cpl, c0 + col_chunk)
                SQ_c = _factored_meta_matmat(R_orig.X, d_n, Q_H[:, c0:c1], iso_mask=R_orig.zero_mask, scale=inv_nr)
                S_HH[:, c0:c1] = Q_H.T @ SQ_c
        else:
            Xs_thin = (np.sqrt(np.maximum(lam_cpl, 0.0))[:, None] * U_cpl.T)
            for c0 in range(0, m_cpl, col_chunk):
                c1 = min(m_cpl, c0 + col_chunk)
                SQ_c = _factored_meta_matmat(Xs_thin, d_n, Q_H[:, c0:c1])
                S_HH[:, c0:c1] = Q_H.T @ SQ_c
        S_HH = 0.5 * (S_HH + S_HH.T)
        ev_cpl, V_H = eigh(S_HH) if m_cpl > 0 else (np.zeros(0), np.zeros((0, 0)))
        lam_min_raw = float(ev_cpl[0]) if ev_cpl.size > 0 else 0.0
        ev_cpl = np.maximum(ev_cpl, 0.0)
        m_sub = m_cpl + n_iso
        Q_sub = np.zeros((p, m_sub), dtype=np.float64)
        for s in range(0, p, tile):
            e = min(p, s + tile)
            Q_sub[s:e, :m_cpl] = Q_H[s:e] @ V_H
        if n_iso > 0:
            Q_sub[iso_idx, m_cpl + np.arange(n_iso)] = 1.0
        _canonicalize_signs(Q_sub, inplace=True)
        ev_H = np.concatenate([ev_cpl, np.ones(n_iso, dtype=np.float64)]) if n_iso > 0 else ev_cpl

    T_sub = np.zeros((m_sub, r), dtype=np.float64)
    for s in range(0, p, tile):
        e = min(p, s + tile)
        T_sub += Q_sub[s:e].T @ (d_n[s:e, None] * U_R[s:e])
    tol_M = max(1e-6 * max(1e-12, float(np.max(ev_H))) if ev_H.size else 0.0, max(0.0, -lam_min_raw))
    lam_clean = np.where(ev_H > tol_M, ev_H, 0.0)
    W_fac = np.where((lam_clean > 0.0)[:, None], T_sub * lam_R[None, :], 0.0)

    n_null_impl = max(0, p - m_sub)
    lam_tail = max(0.0, (float(p) - float(np.sum(ev_H))) / float(n_null_impl)) if n_null_impl > 0 else 0.0
    u2_row_sum = np.empty(p, dtype=np.float64)
    max_u2 = np.zeros(m_sub, dtype=np.float64)
    for s in range(0, p, tile):
        e = min(p, s + tile)
        Qc2 = Q_sub[s:e] * Q_sub[s:e]
        u2_row_sum[s:e] = np.sum(Qc2, axis=1)
        if m_sub > 0:
            max_u2 = np.maximum(max_u2, np.max(Qc2, axis=0))
    np.clip(u2_row_sum, 0.0, 1.0, out=u2_row_sum)
    is_iso_M = ((max_u2 >= 1.0 - 1e-6) & (np.abs(ev_H - 1.0) <= 1e-3)) if m_sub > 0 else np.zeros(0, dtype=bool)

    spec_M = SpectralLD(
        R=None,
        U=Q_sub,
        U2=np.empty((0, 0), dtype=np.float64),
        lam=ev_H,
        is_isolated=is_iso_M,
        lam_min_raw=lam_min_raw,
        m_eff=m_eff_R,
        rank_pos=int(np.sum(ev_H > tol_M)),
        p=p,
        n_null_implicit=n_null_impl,
        lam_tail=lam_tail,
        u2_row_sum=u2_row_sum,
        _ld_op=R_orig,
    )
    return spec_M, _MetaDesign(p, m_sub, W_fac=W_fac, U_R=U_R, spec_M=spec_M, d_n=d_n), R_cs_out, m_eff_R


def _run_ibss_fit_meta(
    spec_M: SpectralLD,
    design: _MetaDesign,
    uz: np.ndarray,
    lp_full: np.ndarray,
    lp_init: np.ndarray,
    sigma2_init: float,
    s_init: float,
    tau2_init: float,
    log_prior_odds: float,
    lbf_enter: float,
    max_components: int,
    max_phase1: int | None = None,
    max_phase2: int = 60,
    lock_noise_phase1: bool = False,
    lock_noise_phase2: bool = False,
    use_native: bool = True,
    n_threads: int = 1,
    z_vec: np.ndarray | None = None,
    a_res_init: float = 0.0,
    use_native_ser: bool | None = None,
) -> dict[str, Any]:
    """Two-phase dynamic IBSS in raw z-space under Sigma_0 = R * M and exact signal design W0 = Q^T D R."""
    from ._finemap import _compute_exact_elbo, _estimate_noise_4, _ser_neg_kl_exact, _ser_step

    lam = spec_M.lam
    ser_nat = use_native if use_native_ser is None else bool(use_native_ser)
    sigma2 = float(sigma2_init)
    s_mis = float(s_init)
    tau2 = float(tau2_init)
    a_res = float(a_res_init)

    from ._finemap import _effective_mean_spectrum

    p_loc = int(design.p)
    lam_max_loc = max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec_M.lam_tail))
    tol_lam_loc = max(1e-6 * lam_max_loc, max(0.0, -spec_M.lam_min_raw))
    lam_clean = np.where((lam > tol_lam_loc) | spec_M.is_isolated, lam, 0.0)
    ml2_loc = (float(np.sum(lam_clean * lam_clean)) + float(spec_M.n_null_implicit) * (spec_M.lam_tail * spec_M.lam_tail)) / float(max(1, p_loc))
    mg_loc = (float(np.sum((4.0 * lam_clean) / ((1.0 + lam_clean) * (1.0 + lam_clean)))) + float(spec_M.n_null_implicit) * ((4.0 * spec_M.lam_tail) / ((1.0 + spec_M.lam_tail) * (1.0 + spec_M.lam_tail)))) / float(max(1, p_loc))
    q_tail_const = spec_M.tail_energy_from_z(z_vec, uz) if (spec_M.is_thin and z_vec is not None) else 0.0

    def spectral_ops(s2_v: float, sm_v: float, t2_v: float, ar_v: float = 0.0):
        lh_v, lht_v, c0_v = _effective_mean_spectrum(spec_M, lam_clean, s2_v, sm_v, t2_v, ar_v, ml2_loc, mg_loc)
        ga_v = (lh_v - lam_clean) if c0_v != 0.0 else None
        gt_v = (lht_v - spec_M.lam_tail) if (spec_M.is_thin and c0_v != 0.0) else 0.0
        dv = spectral_variance(lam_clean, s2_v, sm_v, t2_v, a_res=ar_v)
        dv = apply_isolated_ld_variance(spec_M, dv, lam_clean, uz, s2_v, sm_v, z_vec=z_vec, a_res=ar_v)
        inv_d = 1.0 / dv
        dt = spectral_variance_scalar(spec_M.lam_tail, s2_v, sm_v, t2_v, a_res=ar_v) if spec_M.is_thin else 1.0
        inv_dt = (1.0 / dt) if spec_M.is_thin else 0.0
        av = design.a_diag(inv_d, g_add=ga_v, g_tail=gt_v, inv_d_tail=inv_dt)
        return dv, inv_d, av, dt, inv_dt, ga_v, gt_v

    alphas: list[np.ndarray] = []
    mus: list[np.ndarray] = []
    mu2s: list[np.ndarray] = []
    wbs: list[np.ndarray] = []
    lbf_vars: list[np.ndarray] = []
    lbfs: list[float] = []
    vs: list[float] = []
    neg_kls: list[float] = []

    ur = uz.copy()
    d_vec, inv_d, a_vec, d_tail, inv_dt, sc_vec, gt_vec = spectral_ops(sigma2, s_mis, tau2, a_res)
    use_tail_r = bool(spec_M.is_thin and z_vec is not None and gt_vec > 0.0 and design.d_n is not None)
    r_vec: np.ndarray | None = z_vec.copy() if (spec_M.is_thin and z_vec is not None) else None
    q_tail_cur = q_tail_const
    n_iter = 0
    converged = False

    def _r_sync() -> None:
        nonlocal r_vec, q_tail_cur, use_tail_r
        use_tail_r = bool(spec_M.is_thin and z_vec is not None and gt_vec > 0.0 and design.d_n is not None)
        if spec_M.is_thin and z_vec is not None:
            q_tail_cur, r_vec = design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_vec)

    p1_cap = max_components if max_phase1 is None else min(max_components, max_phase1)
    for _ in range(p1_cap):
        c_new = design.c_matvec(inv_d, ur, g_add=sc_vec, r_vec=r_vec, g_tail=gt_vec, inv_d_tail=inv_dt)
        al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_init, use_native=ser_nat, n_threads=n_threads)
        if vl <= 0.0 or lm <= lbf_enter:
            break
        wb_new = design.w_sparse_matvec(al, mu, g_add=sc_vec)
        alphas.append(al)
        mus.append(mu)
        mu2s.append(mu2)
        wbs.append(wb_new)
        lbf_vars.append(lv)
        lbfs.append(lm)
        vs.append(vl)
        neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
        ur = ur - wb_new
        if use_tail_r and r_vec is not None and design.d_n is not None:
            r_vec = r_vec - (gt_vec * design.d_n) * (al * mu)

        if len(alphas) <= 6 or (len(alphas) % 2 == 0):
            for l_idx in range(len(alphas)):
                ur_l = ur + wbs[l_idx]
                r_l = (r_vec + (gt_vec * design.d_n) * (alphas[l_idx] * mus[l_idx])) if (use_tail_r and r_vec is not None and design.d_n is not None) else r_vec
                c_l = design.c_matvec(inv_d, ur_l, g_add=sc_vec, r_vec=r_l, g_tail=gt_vec, inv_d_tail=inv_dt)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_init, use_native=ser_nat, n_threads=n_threads)
                wb_n = design.w_sparse_matvec(al_n, mu_n, g_add=sc_vec)
                alphas[l_idx], mus[l_idx], mu2s[l_idx], wbs[l_idx] = al_n, mu_n, mu2_n, wb_n
                lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
                neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
                ur = ur_l - wb_n
                if use_tail_r and r_l is not None and design.d_n is not None:
                    r_vec = r_l - (gt_vec * design.d_n) * (al_n * mu_n)
        n_iter += 1
        if not lock_noise_phase1:
            q_spec, ur = design.expected_energy(uz, alphas, mus, mu2s, wbs=wbs, g_add=sc_vec)
            _r_sync()
            sigma2, s_mis, tau2, a_res = _estimate_noise_4(
                lam, q_spec, allow_tau=False, robust_sigma=True, is_isolated=spec_M.is_isolated,
                lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec_M.n_null_implicit, q_null_implicit=q_tail_cur, lam_tail=spec_M.lam_tail,
            )
            d_vec, inv_d, a_vec, d_tail, inv_dt, sc_vec, gt_vec = spectral_ops(sigma2, s_mis, tau2, a_res)
            wbs = [design.w_sparse_matvec(al, mu, g_add=sc_vec) for al, mu in zip(alphas, mus)]
            ur = uz - sum(wbs) if wbs else uz.copy()
            _r_sync()

    for _ in range(max_phase2):
        n_iter += 1
        max_diff = 0.0
        for l_idx in range(len(alphas)):
            ur_l = ur + wbs[l_idx]
            r_l = (r_vec + (gt_vec * design.d_n) * (alphas[l_idx] * mus[l_idx])) if (use_tail_r and r_vec is not None and design.d_n is not None) else r_vec
            c_l = design.c_matvec(inv_d, ur_l, g_add=sc_vec, r_vec=r_l, g_tail=gt_vec, inv_d_tail=inv_dt)
            al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp_full, use_native=ser_nat, n_threads=n_threads)
            diff = float(np.max(np.abs(al_n - alphas[l_idx])))
            if diff > max_diff:
                max_diff = diff
            wb_n = design.w_sparse_matvec(al_n, mu_n, g_add=sc_vec)
            alphas[l_idx], mus[l_idx], mu2s[l_idx], wbs[l_idx] = al_n, mu_n, mu2_n, wb_n
            lbf_vars[l_idx], lbfs[l_idx], vs[l_idx] = lv_n, lm_n, vl_n
            neg_kls[l_idx] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp_full, a_used=a_vec)
            ur = ur_l - wb_n
            if use_tail_r and r_l is not None and design.d_n is not None:
                r_vec = r_l - (gt_vec * design.d_n) * (al_n * mu_n)

        keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
        if len(keep) < len(alphas):
            alphas = [alphas[i] for i in keep]
            mus = [mus[i] for i in keep]
            mu2s = [mu2s[i] for i in keep]
            wbs = [wbs[i] for i in keep]
            lbf_vars = [lbf_vars[i] for i in keep]
            lbfs = [lbfs[i] for i in keep]
            vs = [vs[i] for i in keep]
            neg_kls = [neg_kls[i] for i in keep]
            max_diff = max(max_diff, 1e-2)
            _r_sync()

        if not lock_noise_phase2:
            q_spec, ur = design.expected_energy(uz, alphas, mus, mu2s, wbs=wbs, g_add=sc_vec)
            _r_sync()
            s2_n, sm_n, t2_n, ar_n = _estimate_noise_4(
                lam, q_spec, allow_tau=True, robust_sigma=False, is_isolated=spec_M.is_isolated,
                lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec_M.n_null_implicit, q_null_implicit=q_tail_cur, lam_tail=spec_M.lam_tail,
            )
            noise_diff = (
                abs(s2_n - sigma2) / max(1.0, sigma2)
                + abs(sm_n - s_mis)
                + abs(t2_n - tau2) / max(1.0, tau2)
                + abs(ar_n - a_res) / max(1.0, a_res)
            )
            sigma2, s_mis, tau2, a_res = s2_n, sm_n, t2_n, ar_n
            d_vec, inv_d, a_vec, d_tail, inv_dt, sc_vec, gt_vec = spectral_ops(sigma2, s_mis, tau2, a_res)
            wbs = [design.w_sparse_matvec(al, mu, g_add=sc_vec) for al, mu in zip(alphas, mus)]
            ur = uz - sum(wbs) if wbs else uz.copy()
            _r_sync()
        else:
            noise_diff = 0.0

        if max_diff < (1e-4 if lock_noise_phase2 else 1e-5) and noise_diff < 1e-5:
            if len(alphas) < max_components:
                c_new = design.c_matvec(inv_d, ur, g_add=sc_vec, r_vec=r_vec, g_tail=gt_vec, inv_d_tail=inv_dt)
                al, mu, mu2, lv, lm, vl = _ser_step(a_vec, c_new, lp_full, use_native=ser_nat, n_threads=n_threads)
                if vl > 0.0 and lm > log_prior_odds:
                    wb_new = design.w_sparse_matvec(al, mu, g_add=sc_vec)
                    alphas.append(al)
                    mus.append(mu)
                    mu2s.append(mu2)
                    wbs.append(wb_new)
                    lbf_vars.append(lv)
                    lbfs.append(lm)
                    vs.append(vl)
                    neg_kls.append(_ser_neg_kl_exact(al, mu, mu2, vl, lp_full, a_used=a_vec))
                    ur = ur - wb_new
                    if use_tail_r and r_vec is not None and design.d_n is not None:
                        r_vec = r_vec - (gt_vec * design.d_n) * (al * mu)
                    continue
            converged = True
            break

    q_act_final = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    wbs_gated = [ql * wb for ql, wb in zip(q_act_final, wbs)]
    q_final, _ = design.expected_energy(uz, alphas, mus, mu2s, wbs=wbs_gated, q_active=q_act_final, g_add=sc_vec)
    qt_final = (
        design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_vec, q_active=q_act_final)[0]
        if (spec_M.is_thin and z_vec is not None) else q_tail_const
    )
    elbo = _compute_exact_elbo(
        lam, q_final, d_vec, neg_kls, vs, log_prior_odds,
        n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qt_final,
        d_tail=d_tail, lbfs=lbfs,
    )
    return {
        "alphas": alphas,
        "mus": mus,
        "mu2s": mu2s,
        "lbf_vars": lbf_vars,
        "lbfs": lbfs,
        "vs": vs,
        "sigma2": sigma2,
        "s_mis": s_mis,
        "tau2": tau2,
        "a_res": a_res,
        "elbo": elbo,
        "converged": converged,
        "n_iter": n_iter,
    }


def _polish_ibss_meta(
    spec_M: SpectralLD,
    design: _MetaDesign,
    uz: np.ndarray,
    z_vec: np.ndarray,
    lp: np.ndarray,
    log_prior_odds: float,
    lam_clean: np.ndarray,
    ml2_loc: float,
    mg_loc: float,
    al0: list[np.ndarray],
    mu0: list[np.ndarray],
    m20: list[np.ndarray],
    v0: list[float],
    lb0: list[float],
    lv0: list[np.ndarray],
    sigma2: float,
    s_mis: float,
    tau2: float,
    a_res: float,
    use_native: bool,
    ser_nat: bool,
    n_threads: int,
    reest_em: bool = False,
    max_it: int = 25,
) -> dict[str, Any]:
    """Polish a candidate vector-n IBSS state and return its exact vector-n variational ELBO."""
    from ._finemap import (
        _compute_exact_elbo,
        _effective_mean_spectrum,
        _estimate_noise_4,
        _ser_neg_kl_exact,
        _ser_step,
    )

    lam = spec_M.lam
    alphas = [a.copy() for a in al0]
    mus = [m.copy() for m in mu0]
    mu2s = [m2.copy() for m2 in m20]
    vs = list(v0)
    lbfs = list(lb0)
    lbf_vars = [lv.copy() for lv in lv0]

    def _ops(s2_v: float, sm_v: float, t2_v: float, ar_v: float):
        lh_v, lht_v, c0_v = _effective_mean_spectrum(spec_M, lam_clean, s2_v, sm_v, t2_v, ar_v, ml2_loc, mg_loc)
        ga_v = (lh_v - lam_clean) if c0_v != 0.0 else None
        gt_v = (lht_v - spec_M.lam_tail) if (spec_M.is_thin and c0_v != 0.0) else 0.0
        dv = spectral_variance(lam_clean, s2_v, sm_v, t2_v, a_res=ar_v)
        dv = apply_isolated_ld_variance(spec_M, dv, lam_clean, uz, s2_v, sm_v, z_vec=z_vec, a_res=ar_v)
        inv_d = 1.0 / dv
        dt = spectral_variance_scalar(spec_M.lam_tail, s2_v, sm_v, t2_v, a_res=ar_v) if spec_M.is_thin else 1.0
        inv_dt = (1.0 / dt) if spec_M.is_thin else 0.0
        av = design.a_diag(inv_d, g_add=ga_v, g_tail=gt_v, inv_d_tail=inv_dt)
        return dv, inv_d, av, dt, inv_dt, ga_v, gt_v

    d_vec, inv_d, a_vec, d_tail, inv_dt, ga_v, gt_v = _ops(sigma2, s_mis, tau2, a_res)
    wbs = [design.w_sparse_matvec(al, mu, g_add=ga_v) for al, mu in zip(alphas, mus)]
    ur = uz - sum(wbs) if wbs else uz.copy()
    q_tail_cur, r_vec = design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_v)
    neg_kls = [_ser_neg_kl_exact(al, mu, m2, vl, lp, a_used=a_vec) for al, mu, m2, vl in zip(alphas, mus, mu2s, vs)]
    iters = 0
    for _ in range(max_it):
        iters += 1
        md = 0.0
        for li in range(len(alphas)):
            ur_l = ur + wbs[li]
            r_l = (r_vec + (gt_v * design.d_n) * (alphas[li] * mus[li])) if (spec_M.is_thin and gt_v > 0.0 and design.d_n is not None) else None
            c_l = design.c_matvec(inv_d, ur_l, g_add=ga_v, r_vec=r_l, g_tail=gt_v, inv_d_tail=inv_dt)
            al_n, mu_n, m2_n, lv_n, lm_n, vl_n = _ser_step(a_vec, c_l, lp, use_native=ser_nat, n_threads=n_threads)
            md = max(md, float(np.max(np.abs(al_n - alphas[li]))))
            wb_n = design.w_sparse_matvec(al_n, mu_n, g_add=ga_v)
            alphas[li], mus[li], mu2s[li], wbs[li] = al_n, mu_n, m2_n, wb_n
            lbf_vars[li], lbfs[li], vs[li] = lv_n, lm_n, vl_n
            neg_kls[li] = _ser_neg_kl_exact(al_n, mu_n, m2_n, vl_n, lp, a_used=a_vec)
            ur = ur_l - wb_n
            if spec_M.is_thin and gt_v > 0.0 and r_l is not None and design.d_n is not None:
                r_vec = r_l - (gt_v * design.d_n) * (al_n * mu_n)
        nd = 0.0
        if reest_em:
            q_s, ur = design.expected_energy(uz, alphas, mus, mu2s, wbs=wbs, g_add=ga_v)
            q_tail_cur, r_vec = design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_v)
            s2_n, sm_n, t2_n, ar_n = _estimate_noise_4(
                lam, q_s, allow_tau=True, robust_sigma=False, is_isolated=spec_M.is_isolated,
                lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=n_threads,
                n_null_implicit=spec_M.n_null_implicit, q_null_implicit=q_tail_cur, lam_tail=spec_M.lam_tail,
            )
            nd = abs(s2_n - sigma2) / max(1.0, sigma2) + abs(sm_n - s_mis) + abs(t2_n - tau2) / max(1.0, tau2) + abs(ar_n - a_res) / max(1.0, a_res)
            sigma2, s_mis, tau2, a_res = s2_n, sm_n, t2_n, ar_n
            d_vec, inv_d, a_vec, d_tail, inv_dt, ga_v, gt_v = _ops(sigma2, s_mis, tau2, a_res)
            wbs = [design.w_sparse_matvec(al, mu, g_add=ga_v) for al, mu in zip(alphas, mus)]
            ur = uz - sum(wbs) if wbs else uz.copy()
            q_tail_cur, r_vec = design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_v)
        if md < 1e-4 and nd < 1e-4:
            break
    keep = [i for i, vl in enumerate(vs) if vl > 0.0 and lbfs[i] > 1e-6]
    if len(keep) < len(alphas):
        alphas = [alphas[i] for i in keep]
        mus = [mus[i] for i in keep]
        mu2s = [mu2s[i] for i in keep]
        wbs = [wbs[i] for i in keep]
        lbf_vars = [lbf_vars[i] for i in keep]
        lbfs = [lbfs[i] for i in keep]
        vs = [vs[i] for i in keep]
        neg_kls = [neg_kls[i] for i in keep]
    qa = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    wbs_g = [ql * wb for ql, wb in zip(qa, wbs)]
    q_f, _ = design.expected_energy(uz, alphas, mus, mu2s, wbs=wbs_g, q_active=qa, g_add=ga_v)
    qt_f = design.thin_tail_energy_and_r(z_vec, uz, alphas, mus, mu2s, gt_v, q_active=qa)[0]
    elbo = _compute_exact_elbo(
        lam, q_f, d_vec, neg_kls, vs, log_prior_odds,
        n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qt_f, d_tail=d_tail, lbfs=lbfs,
    )
    return {
        "alphas": alphas, "mus": mus, "mu2s": mu2s, "lbf_vars": lbf_vars, "lbfs": lbfs, "vs": vs,
        "sigma2": sigma2, "s_mis": s_mis, "tau2": tau2, "a_res": a_res, "elbo": elbo,
        "converged": True, "n_iter": iters,
    }


def _solve_single_locus_vector_n(
    z: np.ndarray,
    R_raw: Any,
    n_vec: np.ndarray,
    lp: np.ndarray,
    prior_weights: np.ndarray,
    coverage: float,
    device: str | None,
    use_native: bool,
    use_native_ser: bool,
    nt: int,
    _return_clean_init: bool = False,
) -> Any:
    """Solve single-locus fine-mapping with varying per-variant sample size vector n in raw z-space."""
    from ._finemap import (
        _clean_pair_log_prior,
        _compute_exact_elbo,
        _effective_mean_spectrum,
        _estimate_noise_4,
        _extract_credible_sets,
        _k0_smooth_ranking_pip,
        _ld_score_diag,
        _m1_joint_pair_sweeps,
        _mismatch_variance_decomp,
        _ser_neg_kl_exact,
        _ser_step,
        _ser_step_target_lbf,
    )

    p = z.shape[0]
    d_n = _meta_overlap_scale(n_vec)
    spec_M, design, R_cs, m_eff_R = _build_meta_spectral_and_design(R_raw, d_n, device=device, n_threads=nt)
    lam = spec_M.lam
    log_prior_odds = math.log(1.0 + max(1.0, m_eff_R))
    lbf_enter = 0.5

    uz_raw = spec_M.ut_matvec(z)
    z_eff, flip_prob, outlier_prob, s_rob, s2_rob, log_bf_rep = _clean_z_bayesian_meta(
        spec_M, design, d_n, z, uz_raw, use_native=use_native, n_threads=nt
    )
    uz = spec_M.ut_matvec(z_eff)
    qn_eff = spec_M.tail_energy_from_z(z_eff, uz)

    s2_init, s_init, t2_init, ar_init = _estimate_noise_4(
        lam, uz * uz, allow_tau=False, robust_sigma=True, is_isolated=spec_M.is_isolated,
        lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=nt,
        n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_eff, lam_tail=spec_M.lam_tail,
    )
    max_components = max(1, min(p, int(math.ceil(m_eff_R * 2.0))))

    best = _run_ibss_fit_meta(
        spec_M, design, uz, lp, lp, s2_init, s_init, t2_init,
        log_prior_odds, lbf_enter, max_components,
        use_native=use_native, n_threads=nt,
        z_vec=z_eff, a_res_init=ar_init, use_native_ser=use_native_ser,
    )
    total_iter = best["n_iter"]
    n_refines = 0

    tol_loc = max(1e-6 * max(1e-12, float(np.max(lam)) if lam.size > 0 else float(spec_M.lam_tail)), max(0.0, -spec_M.lam_min_raw))
    lc_m = np.where((lam > tol_loc) | spec_M.is_isolated, lam, 0.0)
    ml2_m = (float(np.sum(lc_m * lc_m)) + float(spec_M.n_null_implicit) * (spec_M.lam_tail * spec_M.lam_tail)) / float(max(1, p))
    mg_m = (float(np.sum((4.0 * lc_m) / ((1.0 + lc_m) * (1.0 + lc_m)))) + float(spec_M.n_null_implicit) * ((4.0 * spec_M.lam_tail) / ((1.0 + spec_M.lam_tail) * (1.0 + spec_M.lam_tail)))) / float(max(1, p))

    def _cols_R_cs(idx: list[int]) -> np.ndarray:
        if isinstance(R_cs, np.ndarray):
            return R_cs[:, idx]
        return R_cs.columns(idx)

    # Canonical 2-round drop-CS-and-refit + warm-start polish (using genetic LD R_cs for CS purity & masking)
    for _rround in range(2):
        qa_cur = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        css_cur = _extract_credible_sets(R_cs, best["alphas"], best["lbfs"], best["vs"], qa_cur, 0.95, log_prior_odds)
        if not css_cur:
            break
        improved = False
        best_round = best
        tried_masks: set[bytes] = set()
        for cs in css_cur:
            idx_cs = cs["indices"]
            if len(idx_cs) >= p:
                continue
            max_r_cs = np.max(np.abs(_cols_R_cs(idx_cs)), axis=1)
            for thr in (0.90, 0.70):
                mask_drop = max_r_cs >= thr
                if int(np.sum(~mask_drop)) < 1:
                    mask_drop = np.zeros(p, dtype=bool)
                    mask_drop[idx_cs] = True
                mkey = mask_drop.tobytes()
                if mkey in tried_masks:
                    continue
                tried_masks.add(mkey)
                lp_mask = lp.copy()
                lp_mask[mask_drop] = -np.inf
                if not np.any(np.isfinite(lp_mask)):
                    continue
                cand = _run_ibss_fit_meta(
                    spec_M, design, uz, lp, lp_mask,
                    best["sigma2"], best["s_mis"], best["tau2"],
                    log_prior_odds, lbf_enter, max_components,
                    max_phase1=max(2, len(best["alphas"]) + 2),
                    max_phase2=30,
                    lock_noise_phase1=True,
                    lock_noise_phase2=True,
                    use_native=use_native, n_threads=nt,
                    z_vec=z_eff, a_res_init=best["a_res"], use_native_ser=use_native_ser,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_round["elbo"] + 1e-3:
                    best_round = cand
                    improved = True
        if not improved:
            break
        best = best_round
        n_refines += 1
        q_b, _ = design.expected_energy(uz, best["alphas"], best["mus"], best["mu2s"])
        s2_p, sm_p, t2_p, ar_p = _estimate_noise_4(
            lam, q_b, allow_tau=True, robust_sigma=False, is_isolated=spec_M.is_isolated,
            lam_min_raw=spec_M.lam_min_raw, use_native=use_native, n_threads=nt,
            n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_eff, lam_tail=spec_M.lam_tail,
        )
        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"] = s2_p, sm_p, t2_p, ar_p
        lh_p, lht_p, c0_p = _effective_mean_spectrum(spec_M, lc_m, s2_p, sm_p, t2_p, ar_p, ml2_m, mg_m)
        ga_p = (lh_p - lc_m) if c0_p != 0.0 else None
        gt_p = (lht_p - spec_M.lam_tail) if (spec_M.is_thin and c0_p != 0.0) else 0.0
        dv_p = spectral_variance(lc_m, s2_p, sm_p, t2_p, a_res=ar_p)
        dv_p = apply_isolated_ld_variance(spec_M, dv_p, lc_m, uz, s2_p, sm_p, z_vec=z_eff, a_res=ar_p)
        dt_p = spectral_variance_scalar(spec_M.lam_tail, s2_p, sm_p, t2_p, a_res=ar_p) if spec_M.is_thin else 1.0
        inv_dt_p = (1.0 / dt_p) if spec_M.is_thin else 0.0
        inv_dp = 1.0 / dv_p
        av_p = design.a_diag(inv_dp, g_add=ga_p, g_tail=gt_p, inv_d_tail=inv_dt_p)
        wbs_p = [design.w_sparse_matvec(al, mu, g_add=ga_p) for al, mu in zip(best["alphas"], best["mus"])]
        ur_p = uz - (np.sum(wbs_p, axis=0) if wbs_p else np.zeros_like(uz))
        nk_p = [0.0] * len(best["alphas"])
        for _ in range(15):
            md_p = 0.0
            for li in range(len(best["alphas"])):
                ur_l = ur_p + wbs_p[li]
                r_p_cur = design.thin_tail_energy_and_r(z_eff, uz, [a for ii, a in enumerate(best['alphas']) if ii != li], [m for ii, m in enumerate(best['mus']) if ii != li], [m2 for ii, m2 in enumerate(best['mu2s']) if ii != li], gt_p)[1] if gt_p > 0.0 else None
                c_l = design.c_matvec(inv_dp, ur_l, g_add=ga_p, r_vec=r_p_cur, g_tail=gt_p, inv_d_tail=inv_dt_p)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_p, c_l, lp, use_native=use_native_ser, n_threads=nt)
                md_p = max(md_p, float(np.max(np.abs(al_n - best["alphas"][li]))))
                wb_n = design.w_sparse_matvec(al_n, mu_n, g_add=ga_p)
                best["alphas"][li], best["mus"][li], best["mu2s"][li], wbs_p[li] = al_n, mu_n, mu2_n, wb_n
                best["lbf_vars"][li], best["lbfs"][li], best["vs"][li] = lv_n, lm_n, vl_n
                nk_p[li] = _ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_p)
                ur_p = ur_l - wb_n
            total_iter += 1
            if md_p < 1e-4:
                break
        qa_p = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
        qp_f, _ = design.expected_energy(
            uz, best["alphas"], best["mus"], best["mu2s"],
            wbs=[ql * wb for ql, wb in zip(qa_p, wbs_p)], q_active=qa_p, g_add=ga_p,
        )
        best["elbo"] = _compute_exact_elbo(
            lam, qp_f, dv_p, nk_p, best["vs"], log_prior_odds,
            n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_eff,
            d_tail=dt_p, lbfs=best["lbfs"],
        )

    # Stage 1: Exact ELBO-verified matched-LD 1 -> 2 split escape (parity with equal-n!)
    if best["alphas"] and isinstance(R_cs, (np.ndarray, SpectralLD, FactoredLD)):
        from ._pairs import pruned_pair_kernel

        def _rmatvec_orig(v: np.ndarray) -> np.ndarray:
            if isinstance(R_cs, np.ndarray):
                return R_cs @ v
            if isinstance(R_cs, FactoredLD):
                return R_cs.rmatvec(v)
            if isinstance(R_cs, SpectralLD):
                if R_cs.R is not None:
                    return R_cs.R @ v
                if R_cs._ld_op is not None:
                    return R_cs._ld_op.rmatvec(v) if hasattr(R_cs._ld_op, "rmatvec") else (R_cs._ld_op @ v)
                return R_cs.u_matvec(R_cs.lam * R_cs.ut_matvec(v))
            return R_cs @ v

        spec_s1 = R_cs if isinstance(R_cs, SpectralLD) else prepare_spectral_ld(R_cs, device=device, n_threads=nt)
        lp_pair_s1 = _clean_pair_log_prior(lp, outlier_prob)
        l_score_s1 = _ld_score_diag(spec_s1, np.where(spec_s1.lam > 0.0, spec_s1.lam, 0.0))

        def _mk_sharp_m(idx_c: int, bv: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
            a_c = np.zeros(p, dtype=np.float64)
            a_c[idx_c] = 1.0
            m_c = np.zeros(p, dtype=np.float64)
            m_c[idx_c] = bv
            m2_c = np.zeros(p, dtype=np.float64)
            m2_c[idx_c] = bv * bv + 1.0
            return a_c, m_c, m2_c, max(1.0, bv * bv), 10.0, np.zeros(p, dtype=np.float64)

        for _sr_m in range(2):
            s2_bg_s1, sig_mis_s1, mvar_s1 = _mismatch_variance_decomp(
                best["sigma2"], best["s_mis"], best["tau2"], best["a_res"], mg_m, ml2_m,
            )
            tr_s1 = mvar_s1 / (mvar_s1 + sig_mis_s1) if sig_mis_s1 > 0.0 else 1.0
            if tr_s1 < 0.99:
                break
            qa_s1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(best["vs"], best["lbfs"])]
            b_all_s1 = [ql * al * mu for ql, al, mu in zip(qa_s1, best["alphas"], best["mus"])]
            f_all_s1 = [d_n * _rmatvec_orig(bl) for bl in b_all_s1]
            b_sum_s1 = np.zeros(p, dtype=np.float64)
            f_sum_s1 = np.zeros(p, dtype=np.float64)
            for b_i, f_i in zip(b_all_s1, f_all_s1):
                b_sum_s1 += b_i
                f_sum_s1 += f_i
            T_tot_s1 = max(1e-12, float(np.dot(d_n * b_sum_s1, f_sum_s1)))
            phi_s1 = (sig_mis_s1 / T_tot_s1) if (sig_mis_s1 > 1e-12 and T_tot_s1 > 1e-12) else 0.0
            best_s1 = best
            improved_s1 = False
            for li in range(len(best["alphas"])):
                if best["lbfs"][li] <= log_prior_odds or best["vs"][li] <= 0.0:
                    continue
                b_o = b_sum_s1 - b_all_s1[li]
                f_o = f_sum_s1 - f_all_s1[li]
                x_l = z_eff - f_o
                T_o = max(0.0, float(np.dot(d_n * b_o, f_o)))
                kap_c = max(1.0, s2_bg_s1)
                kap_i = phi_s1 * T_o
                inv_k = np.full(p, 1.0 / max(1.0, kap_c + kap_i), dtype=np.float64)
                _, _, _, _, ev1_p, V1_p = _ser_step(inv_k, x_l * inv_k, lp_pair_s1, use_native=use_native_ser, n_threads=nt)
                if V1_p <= 0.0:
                    continue
                best_pr: tuple[float, int, int, float, float] | None = None
                min_ev_bar = float(ev1_p + log_prior_odds)
                for vm in (0.25, 1.0):
                    ev2_p, (s0, w0), (ms0, mw0), _ = pruned_pair_kernel(
                        x_l, kap_c, kap_i, phi_s1, spec_s1, l_score_s1, V1_p, max(1.0, vm * V1_p),
                        lp_pair_s1, block_scale=0.0, use_native=use_native, min_ev=min_ev_bar,
                    )
                    if best_pr is None or ev2_p > best_pr[0]:
                        best_pr = (ev2_p, s0, w0, ms0, mw0)
                if best_pr is None:
                    continue
                ev2_p, s0, w0, ms0, mw0 = best_pr
                if ev2_p - ev1_p <= log_prior_odds or s0 < 0 or w0 < 0:
                    continue
                if abs(float(spec_s1.submatrix([s0], [w0])[0, 0])) < 0.15:
                    continue
                c1 = _mk_sharp_m(s0, ms0 / max(float(d_n[s0]), 1e-6))
                c2 = _mk_sharp_m(w0, mw0 / max(float(d_n[w0]), 1e-6))
                ko = [j for j in range(len(best["alphas"])) if j != li]
                al0 = [best["alphas"][j] for j in ko] + [c1[0], c2[0]]
                mu0 = [best["mus"][j] for j in ko] + [c1[1], c2[1]]
                m20 = [best["mu2s"][j] for j in ko] + [c1[2], c2[2]]
                v0 = [best["vs"][j] for j in ko] + [c1[3], c2[3]]
                lb0 = [best["lbfs"][j] for j in ko] + [c1[4], c2[4]]
                lv0 = [best["lbf_vars"][j] for j in ko] + [c1[5], c2[5]]
                cand = _polish_ibss_meta(
                    spec_M, design, uz, z_eff, lp, log_prior_odds, lc_m, ml2_m, mg_m,
                    al0, mu0, m20, v0, lb0, lv0,
                    best["sigma2"], best["s_mis"], best["tau2"], best["a_res"],
                    use_native, use_native_ser, nt, reest_em=False, max_it=25,
                )
                total_iter += cand["n_iter"]
                if cand["elbo"] > best_s1["elbo"] + 1e-3:
                    best_s1 = cand
                    improved_s1 = True
                elif best["tau2"] > 1e-4:
                    cand_u = _polish_ibss_meta(
                        spec_M, design, uz, z_eff, lp, log_prior_odds, lc_m, ml2_m, mg_m,
                        al0, mu0, m20, v0, lb0, lv0,
                        best["sigma2"], best["s_mis"], best["tau2"], best["a_res"],
                        use_native, use_native_ser, nt, reest_em=True, max_it=25,
                    )
                    total_iter += cand_u["n_iter"]
                    if cand_u["elbo"] > best_s1["elbo"] + 1e-3 and cand_u["tau2"] < best["tau2"]:
                        best_s1 = cand_u
                        improved_s1 = True
            if improved_s1:
                best = best_s1
            else:
                break

    alphas = list(best["alphas"])
    mus = list(best["mus"])
    mu2s = list(best["mu2s"])
    lbf_vars = list(best["lbf_vars"])
    lbfs = list(best["lbfs"])
    vs = list(best["vs"])
    sigma2 = best["sigma2"]
    s_mis = best["s_mis"]
    tau2 = best["tau2"]
    a_res_final = best["a_res"]
    elbo_final = float(best["elbo"])

    # Exact 1-pass symmetric marginalized LD-mismatch SER for multi-component loci under LD mismatch
    if len(alphas) >= 2 and s_mis > 0.0:
        lh_m, lht_m, c0_m = _effective_mean_spectrum(spec_M, lc_m, sigma2, s_mis, tau2, a_res_final, ml2_m, mg_m)
        if c0_m > 0.0:
            sc_m = lh_m - lc_m
            gt_m = (lht_m - spec_M.lam_tail) if spec_M.is_thin else 0.0
            dv_m = spectral_variance(lc_m, sigma2, s_mis, tau2, a_res=a_res_final)
            dv_m = apply_isolated_ld_variance(spec_M, dv_m, lc_m, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
            dt_m = spectral_variance_scalar(spec_M.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec_M.is_thin else 1.0
            inv_dt_m = (1.0 / dt_m) if spec_M.is_thin else 0.0
            wbs_m = [design.w_sparse_matvec(al, mu, g_add=sc_m) for al, mu in zip(alphas, mus)]
            qa_m = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            wb2_m = [design.w_sparse_matvec(al, mu) ** 2 for al, mu in zip(alphas, mus)]
            cpl_m = (lc_m > 0.0) & (~spec_M.is_isolated)
            if int(np.sum(cpl_m)) >= 2:
                wb2_pooled, _ = matern32_pool_log_lam(
                    lc_m[cpl_m], [u2[cpl_m] for u2 in wb2_m], use_native=use_native,
                )
                for idx_u, u2p in enumerate(wb2_pooled):
                    u2_new = wb2_m[idx_u].copy()
                    u2_new[cpl_m] = u2p
                    wb2_m[idx_u] = u2_new
            wb_sum_m = np.zeros_like(uz)
            wb2_gsum_m = np.zeros_like(uz)
            for ql_m, wb_l, wb2_l in zip(qa_m, wbs_m, wb2_m):
                wb_sum_m += wb_l
                if ql_m > 0.0:
                    wb2_gsum_m += ql_m * wb2_l
            ur_m = uz - wb_sum_m
            av_base: np.ndarray | None = None
            n_al, n_mu, n_mu2, n_lv, n_lb, n_v, n_nk = [], [], [], [], [], [], []
            post_c0_changed = False
            for l_idx in range(len(alphas)):
                wb2_o = np.maximum(0.0, wb2_gsum_m - qa_m[l_idx] * wb2_m[l_idx])
                dd_l = c0_m * wb2_o
                if dd_l.size == 0 or float(np.max(dd_l / dv_m)) <= 1e-12:
                    if vs[l_idx] > 0.0:
                        if av_base is None:
                            av_base = design.a_diag(1.0 / dv_m, g_add=sc_m, g_tail=gt_m, inv_d_tail=inv_dt_m)
                        n_al.append(alphas[l_idx])
                        n_mu.append(mus[l_idx])
                        n_mu2.append(mu2s[l_idx])
                        n_lv.append(lbf_vars[l_idx])
                        n_lb.append(lbfs[l_idx])
                        n_v.append(vs[l_idx])
                        n_nk.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=av_base))
                    else:
                        post_c0_changed = True
                    continue
                post_c0_changed = True
                ur_l = ur_m + wbs_m[l_idx]
                inv_dl = 1.0 / (dv_m + dd_l)
                av_l = design.a_diag(inv_dl, g_add=sc_m, g_tail=gt_m, inv_d_tail=inv_dt_m)
                r_m_l = design.thin_tail_energy_and_r(z_eff, uz, [a for ii, a in enumerate(alphas) if ii != l_idx], [m for ii, m in enumerate(mus) if ii != l_idx], [m2 for ii, m2 in enumerate(mu2s) if ii != l_idx], gt_m)[1] if gt_m > 0.0 else None
                c_l = design.c_matvec(inv_dl, ur_l, g_add=sc_m, r_vec=r_m_l, g_tail=gt_m, inv_d_tail=inv_dt_m)
                al_n, mu_n, mu2_n, lv_n, lm_n, vl_n = _ser_step(av_l, c_l, lp, use_native=use_native_ser, n_threads=nt)
                if vl_n > 0.0:
                    n_al.append(al_n)
                    n_mu.append(mu_n)
                    n_mu2.append(mu2_n)
                    n_lv.append(lv_n)
                    n_lb.append(lm_n)
                    n_v.append(vl_n)
                    n_nk.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=av_l))
            alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al, n_mu, n_mu2, n_lv, n_lb, n_v
            if post_c0_changed:
                qa_post = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                q_post, _ = design.expected_energy(uz, alphas, mus, mu2s, q_active=qa_post, g_add=sc_m)
                elbo_final = _compute_exact_elbo(
                    lam, q_post, dv_m, n_nk, vs, log_prior_odds,
                    n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_eff,
                    d_tail=dt_m, lbfs=lbfs,
                )

    # Generalized M1 mismatch-specific trust-weighted placement under z = D R b + eta (smoothly reduces to _finemap.py M1 as d_n -> 1)
    if alphas:

        s2_bg_m1, sig_mis_m1, matched_var_m1 = _mismatch_variance_decomp(
            sigma2, s_mis, tau2, a_res_final, mg_m, ml2_m,
        )
        if sig_mis_m1 > 1e-12:
            def _rmatvec_cs(v: np.ndarray) -> np.ndarray:
                if isinstance(R_cs, np.ndarray):
                    return R_cs @ v
                if isinstance(R_cs, FactoredLD):
                    return R_cs.rmatvec(v)
                return R_cs.rmatvec(v)

            d2_n = d_n * d_n
            qa_m1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
            b_all_m1 = [ql * al_l * mu_l for ql, al_l, mu_l in zip(qa_m1, alphas, mus)]
            f_all_m1 = [d_n * _rmatvec_cs(bl) for bl in b_all_m1]
            b_sum_m1 = np.zeros(p, dtype=np.float64)
            f_sum_m1 = np.zeros(p, dtype=np.float64)
            comp_var_m1: list[float] = []
            for ql, al_l, mu2_l, bl, fl in zip(qa_m1, alphas, mu2s, b_all_m1, f_all_m1):
                b_sum_m1 += bl
                f_sum_m1 += fl
                comp_var_m1.append(max(0.0, ql * float(np.sum(al_l * mu2_l * d2_n)) - float(np.dot(d_n * bl, fl))))
            sum_cv_m1 = float(sum(comp_var_m1))
            T_tot_m1 = max(0.0, float(np.dot(d_n * b_sum_m1, f_sum_m1)) + sum_cv_m1)
            if T_tot_m1 > 1e-12:
                phi_mis_m1 = sig_mis_m1 / T_tot_m1
                trust_m1 = matched_var_m1 / (matched_var_m1 + sig_mis_m1)
                lh_m1, lht_m1, c0_m1 = _effective_mean_spectrum(spec_M, lc_m, sigma2, s_mis, tau2, a_res_final, ml2_m, mg_m)
                sc_m1 = (lh_m1 - lc_m) if c0_m1 != 0.0 else None
                gt_m1 = (lht_m1 - spec_M.lam_tail) if (spec_M.is_thin and c0_m1 != 0.0) else 0.0
                dv_m1 = spectral_variance(lc_m, sigma2, s_mis, tau2, a_res=a_res_final)
                dv_m1 = apply_isolated_ld_variance(spec_M, dv_m1, lc_m, uz, sigma2, s_mis, z_vec=z_eff, a_res=a_res_final)
                dt_m1 = spectral_variance_scalar(spec_M.lam_tail, sigma2, s_mis, tau2, a_res=a_res_final) if spec_M.is_thin else 1.0
                inv_dt_m1 = (1.0 / dt_m1) if spec_M.is_thin else 0.0
                inv_dv_m1 = 1.0 / dv_m1
                av_w_m1 = design.a_diag(inv_dv_m1, g_add=sc_m1, g_tail=gt_m1, inv_d_tail=inv_dt_m1)
                wbs_m1 = [design.w_sparse_matvec(al_l, mu_l, g_add=sc_m1) for al_l, mu_l in zip(alphas, mus)]
                ur_w_sum = uz - sum(wbs_m1)
                n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1, n_nk_1 = [], [], [], [], [], [], []
                for l_idx in range(len(alphas)):
                    b_o = b_sum_m1 - b_all_m1[l_idx]
                    f_o = f_sum_m1 - f_all_m1[l_idx]
                    T_o = max(0.0, float(np.dot(d_n * b_o, f_o)) + (sum_cv_m1 - comp_var_m1[l_idx]))
                    r_l = z_eff - f_o
                    kap_l = s2_bg_m1 + trust_m1 * max(0.0, tau2) * ml2_m + phi_mis_m1 * T_o
                    inv_k = 1.0 / max(kap_l, 1e-12)
                    aF_l = d2_n * inv_k
                    cF_l = (d_n * r_l) * inv_k
                    ur_l = ur_w_sum + wbs_m1[l_idx]
                    r_m1_l = design.thin_tail_energy_and_r(z_eff, uz, [a for ii, a in enumerate(alphas) if ii != l_idx], [m for ii, m in enumerate(mus) if ii != l_idx], [m2 for ii, m2 in enumerate(mu2s) if ii != l_idx], gt_m1)[1] if gt_m1 > 0.0 else None
                    cW_l = design.c_matvec(inv_dv_m1, ur_l, g_add=sc_m1, r_vec=r_m1_l, g_tail=gt_m1, inv_d_tail=inv_dt_m1)
                    a_bl = trust_m1 * av_w_m1 + (1.0 - trust_m1) * aF_l
                    c_bl = trust_m1 * cW_l + (1.0 - trust_m1) * cF_l
                    al_n, mu_n, mu2_n, lv_n, lm_n, vl_n, a_u = _ser_step_target_lbf(
                        a_bl, c_bl, lp, lbfs[l_idx], log_prior_odds, use_native_ser, nt,
                    )
                    if vl_n > 0.0:
                        n_al_1.append(al_n)
                        n_mu_1.append(mu_n)
                        n_mu2_1.append(mu2_n)
                        n_lv_1.append(lv_n)
                        n_lb_1.append(lm_n)
                        n_v_1.append(vl_n)
                        n_nk_1.append(_ser_neg_kl_exact(al_n, mu_n, mu2_n, vl_n, lp, a_used=a_u))
                    elif vs[l_idx] > 0.0:
                        n_al_1.append(alphas[l_idx])
                        n_mu_1.append(mus[l_idx])
                        n_mu2_1.append(mu2s[l_idx])
                        n_lv_1.append(lbf_vars[l_idx])
                        n_lb_1.append(lbfs[l_idx])
                        n_v_1.append(vs[l_idx])
                        n_nk_1.append(_ser_neg_kl_exact(alphas[l_idx], mus[l_idx], mu2s[l_idx], vs[l_idx], lp, a_used=av_w_m1))
                alphas, mus, mu2s, lbf_vars, lbfs, vs = n_al_1, n_mu_1, n_mu2_1, n_lv_1, n_lb_1, n_v_1
                w_eq = float(np.mean(d_n)) ** 4
                if len(alphas) >= 2 and w_eq > 0.5 and isinstance(R_cs, (np.ndarray, SpectralLD, FactoredLD)):
                    spec_pr = R_cs if isinstance(R_cs, SpectralLD) else prepare_spectral_ld(R_cs, device=device, n_threads=nt)
                    lp_pr = _clean_pair_log_prior(lp, outlier_prob)
                    ls_pr = _ld_score_diag(spec_pr, lc_m)
                    al_p = [a.copy() for a in alphas]
                    mu_p = [m.copy() for m in mus]
                    m2_p = [m2.copy() for m2 in mu2s]
                    lv_p = [lv.copy() for lv in lbf_vars]
                    lb_p = list(lbfs)
                    v_p = list(vs)
                    if _m1_joint_pair_sweeps(
                        spec_pr, z_eff, lp, lp_pr, log_prior_odds,
                        al_p, mu_p, m2_p, lv_p, lb_p, v_p,
                        s2_bg_m1, tau2, ml2_m, phi_mis_m1, trust_m1,
                        float(np.mean(av_w_m1)), ls_pr, use_native,
                    ):
                        # Smoothly blend with weight (w_eq - 0.5) / 0.5 -> 1.0 as d_n -> 1 (zero cliff!)
                        wb = (w_eq - 0.5) / 0.5
                        for li in range(len(alphas)):
                            alphas[li] = (1.0 - wb) * alphas[li] + wb * al_p[li]
                            mus[li] = (1.0 - wb) * mus[li] + wb * mu_p[li]
                            mu2s[li] = (1.0 - wb) * mu2s[li] + wb * m2_p[li]
                            lbf_vars[li] = (1.0 - wb) * lbf_vars[li] + wb * lv_p[li]
                            lbfs[li] = (1.0 - wb) * lbfs[li] + wb * lb_p[li]
                            vs[li] = (1.0 - wb) * vs[li] + wb * v_p[li]
                            n_nk_1[li] = _ser_neg_kl_exact(alphas[li], mus[li], mu2s[li], vs[li], lp, a_used=None)
                if alphas:
                    qa_1 = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
                    q_1, _ = design.expected_energy(uz, alphas, mus, mu2s, q_active=qa_1, g_add=sc_m1)
                    elbo_final = _compute_exact_elbo(
                        lam, q_1, dv_m1, n_nk_1, vs, log_prior_odds,
                        n_null_implicit=spec_M.n_null_implicit, q_null_implicit=qn_eff,
                        d_tail=dt_m1, lbfs=lbfs,
                    )

    if alphas:
        keep_pos = [i for i, vl in enumerate(vs) if vl > 0.0]
        if len(keep_pos) < len(alphas):
            alphas = [alphas[i] for i in keep_pos]
            mus = [mus[i] for i in keep_pos]
            mu2s = [mu2s[i] for i in keep_pos]
            lbf_vars = [lbf_vars[i] for i in keep_pos]
            lbfs = [lbfs[i] for i in keep_pos]
            vs = [vs[i] for i in keep_pos]

    if alphas:
        order = sorted(range(len(alphas)), key=lambda i: (-lbfs[i], -vs[i]))
        alphas = [alphas[i] for i in order]
        mus = [mus[i] for i in order]
        mu2s = [mu2s[i] for i in order]
        lbf_vars = [lbf_vars[i] for i in order]
        lbfs = [lbfs[i] for i in order]
        vs = [vs[i] for i in order]

    q_active = [sigmoid(lm - log_prior_odds) if vl > 0.0 else 0.0 for vl, lm in zip(vs, lbfs)]
    if alphas:
        alpha_arr = np.stack(alphas, axis=0)
        mu_arr = np.stack(mus, axis=0)
        mu2_arr = np.stack(mu2s, axis=0)
        lbf_var_arr = np.stack(lbf_vars, axis=0)
        lbf_arr = np.array(lbfs, dtype=np.float64)
        qa_arr = np.array(q_active, dtype=np.float64)[:, None]
        pip = np.clip(1.0 - np.prod(1.0 - np.clip(qa_arr * alpha_arr, 0.0, 1.0), axis=0), 0.0, 1.0)
        beta_mean = np.sum(qa_arr * alpha_arr * mu_arr, axis=0)
    else:
        alpha_arr = np.zeros((0, p), dtype=np.float64)
        mu_arr = np.zeros((0, p), dtype=np.float64)
        mu2_arr = np.zeros((0, p), dtype=np.float64)
        lbf_var_arr = np.zeros((0, p), dtype=np.float64)
        lbf_arr = np.zeros(0, dtype=np.float64)
        pip = _k0_smooth_ranking_pip(
            z_eff, lp, log_prior_odds, sigma2, s_mis, tau2, a_res_final,
            mg_m, ml2_m, use_native_ser, nt, d_n=d_n,
        )
        beta_mean = np.zeros(p, dtype=np.float64)

    css = _extract_credible_sets(R_cs, alphas, lbfs, vs, q_active, coverage, log_prior_odds)
    diag = {
        "m_eff": float(m_eff_R),
        "rank_pos": int(spec_M.rank_pos),
        "lam_min_raw": float(spec_M.lam_min_raw),
        "n_components": int(len(alphas)),
        "n_cs": int(len(css)),
        "a_res": float(a_res_final),
        "s_rob_loo": float(s_rob),
        "sigma2_rob_init": float(s2_rob),
        "log_bf_repair": float(log_bf_rep),
        "n_refines": int(n_refines),
        "n_flagged_flip": int(np.sum(flip_prob > 0.5)),
        "n_flagged_outlier": int(np.sum(outlier_prob > 0.5)),
        "max_prior_var": float(max(vs)) if vs else 0.0,
        "log_prior_odds": float(log_prior_odds),
        "n": float(np.median(n_vec)),
        "n_min": float(np.min(n_vec)),
        "n_max": float(np.max(n_vec)),
        "per_variant_n": True,
    }
    res_out = FineMapResult(
        pip=pip,
        alpha=alpha_arr,
        mu=mu_arr,
        mu2=mu2_arr,
        lbf=lbf_arr,
        lbf_variable=lbf_var_arr,
        credible_sets=css,
        prior_weights=prior_weights,
        beta_mean=beta_mean,
        sigma2=float(sigma2),
        s_mismatch=float(s_mis),
        tau2_inf=float(tau2),
        outlier_prob=np.clip(outlier_prob, 0.0, 1.0),
        flip_prob=np.clip(flip_prob, 0.0, 1.0),
        elbo=float(np.clip(elbo_final, -1e300, 1e300)) if math.isfinite(elbo_final) else (-1e300 if elbo_final < 0 else 0.0),
        converged=bool(best["converged"]),
        n_iter=int(total_iter),
        diagnostics=diag,
    )
    return (res_out, ("meta", z_eff)) if _return_clean_init else res_out
