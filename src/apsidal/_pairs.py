"""Exact Cauchy-Schwarz pruned matrix-free 2-effect conditional-Gaussian pair kernel (M3)."""
from __future__ import annotations

import math
import threading
import weakref
from typing import Any

import numpy as np
import scipy.sparse as sp

from . import _native
from ._spectral import FactoredLD, SpectralLD, _is_sparse_ld

_NEAR_CSR_LOCK = threading.Lock()
_NEAR_CSR_CACHE: dict[int, tuple[weakref.ref[SpectralLD], float, np.ndarray, np.ndarray, np.ndarray]] = {}


def _store_near_csr(spec: SpectralLD, rho: float, ptr: np.ndarray, jj: np.ndarray, vv: np.ndarray) -> None:
    # No lock-taking weakref callback (prevents single-thread GC deadlock on reference cycles).
    # Dead weakrefs are pruned lazily under _NEAR_CSR_LOCK, and every lookup checks ref() is spec.
    sid = id(spec)
    ref_obj = weakref.ref(spec)
    with _NEAR_CSR_LOCK:
        dead = [k for k, v in _NEAR_CSR_CACHE.items() if v[0]() is None]
        for k in dead:
            _NEAR_CSR_CACHE.pop(k, None)
        _NEAR_CSR_CACHE[sid] = (ref_obj, rho, ptr, jj, vv)
        while len(_NEAR_CSR_CACHE) > 16:
            _NEAR_CSR_CACHE.pop(next(iter(_NEAR_CSR_CACHE)))


def clear_pair_cache() -> None:
    """Clear near-field CSR cache safely under a single lock."""
    with _NEAR_CSR_LOCK:
        _NEAR_CSR_CACHE.clear()


def _build_tiled_csr_from_factors(
    Xf64: np.ndarray, p: int, rho: float, max_edges: int = 200_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Stream upper-triangle {|R_ij| > rho, j > i} from factored matrix R = Xf64^T Xf64 in <=16 MB tiles."""
    ii_list: list[np.ndarray] = []
    jj_list: list[np.ndarray] = []
    vv_list: list[np.ndarray] = []
    n_edges = 0
    tile_r, tile_c = 1024, 2048
    for a in range(0, p, tile_r):
        b = min(p, a + tile_r)
        Xa = np.ascontiguousarray(Xf64[:, a:b], dtype=np.float64)
        for c0 in range(a, p, tile_c):
            c1 = min(p, c0 + tile_c)
            Xc = np.ascontiguousarray(Xf64[:, c0:c1], dtype=np.float64)
            G = Xa.T @ Xc
            ri, rj = np.nonzero(np.abs(G) > rho)
            if ri.size == 0:
                continue
            gi = ri + a
            gj = rj + c0
            m = gj > gi
            if not np.any(m):
                continue
            cnt = int(np.sum(m))
            if n_edges + cnt > max_edges:
                return np.zeros(p + 1, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), True
            n_edges += cnt
            ii_list.append(gi[m].astype(np.int32, copy=False))
            jj_list.append(gj[m].astype(np.int32, copy=False))
            vv_list.append(np.clip(G[ri[m], rj[m]], -1.0, 1.0).astype(np.float64, copy=False))
    if not ii_list:
        return np.zeros(p + 1, dtype=np.int64), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64), False
    ii_all = np.concatenate(ii_list)
    jj_all = np.concatenate(jj_list)
    vv_all = np.concatenate(vv_list)
    counts = np.bincount(ii_all, minlength=p).astype(np.int64)
    ptr = np.zeros(p + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    ord_i = np.argsort(ii_all, kind="mergesort")
    return (
        np.ascontiguousarray(ptr, dtype=np.int64),
        np.ascontiguousarray(jj_all[ord_i], dtype=np.int32),
        np.ascontiguousarray(vv_all[ord_i], dtype=np.float64),
        False,
    )


def get_near_field_csr(spec: SpectralLD, rho: float = 0.25) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract upper-triangle near-field LD graph {|R_ij| > rho, j > i}, cached directly on spec (zero id-reuse ABA)."""
    p = int(spec.p)
    sid = id(spec)
    with _NEAR_CSR_LOCK:
        cached = _NEAR_CSR_CACHE.get(sid)
        if cached is not None and cached[0]() is spec and abs(cached[1] - rho) <= 1e-12 and cached[2].size == p + 1:
            return cached[2], cached[3], cached[4]

    ii_list: list[np.ndarray] = []
    jj_list: list[np.ndarray] = []
    vv_list: list[np.ndarray] = []

    if spec.R is not None:
        R = spec.R
        tile = 1024
        for a in range(0, p, tile):
            b = min(p, a + tile)
            G = R[a:b, a:]
            ri, rj = np.nonzero(np.abs(G) > rho)
            if ri.size == 0:
                continue
            gi = ri + a
            gj = rj + a
            m = gj > gi
            if np.any(m):
                ii_list.append(gi[m].astype(np.int32, copy=False))
                jj_list.append(gj[m].astype(np.int32, copy=False))
                vv_list.append(np.clip(G[ri[m], rj[m]], -1.0, 1.0).astype(np.float64, copy=False))
    elif _is_sparse_ld(spec._ld_op):
        coo = sp.triu(spec._ld_op, k=1).tocoo()
        if coo.nnz > 0:
            vals = np.clip(np.asarray(coo.data, dtype=np.float64), -1.0, 1.0)
            m = np.abs(vals) > rho
            if np.any(m):
                ii_list = [coo.row[m].astype(np.int32, copy=False)]
                jj_list = [coo.col[m].astype(np.int32, copy=False)]
                vv_list = [vals[m]]
    elif isinstance(spec._ld_op, FactoredLD):
        op = spec._ld_op
        Xf64 = op.X * (1.0 / math.sqrt(float(op.n_ref)))
        ptr, jj, vv, _ = _build_tiled_csr_from_factors(Xf64, p, rho)
        _store_near_csr(spec, rho, ptr, jj, vv)
        return ptr, jj, vv
    elif spec.U.size > 0 and spec.lam.size > 0 and (not spec.is_block_diag) and (not spec.is_lanczos):
        # LinearOperator / spectral-only LD: exact reconstruction from (U, lam) so |r| > rho pairs are never dropped!
        pos = spec.lam > 0.0
        if np.any(pos):
            Xf64 = (np.sqrt(spec.lam[pos])[:, None] * spec.U[:, pos].T)
            ptr, jj, vv, _ = _build_tiled_csr_from_factors(Xf64, p, rho)
            _store_near_csr(spec, rho, ptr, jj, vv)
            return ptr, jj, vv

    if ii_list:
        ii_all = np.concatenate(ii_list)
        jj_all = np.concatenate(jj_list)
        vv_all = np.concatenate(vv_list)
        counts = np.bincount(ii_all, minlength=p).astype(np.int64)
        ptr = np.zeros(p + 1, dtype=np.int64)
        np.cumsum(counts, out=ptr[1:])
        ord_i = np.argsort(ii_all, kind="mergesort")
        jj = np.ascontiguousarray(jj_all[ord_i], dtype=np.int32)
        vv = np.ascontiguousarray(vv_all[ord_i], dtype=np.float64)
        ptr = np.ascontiguousarray(ptr, dtype=np.int64)
    else:
        ptr = np.zeros(p + 1, dtype=np.int64)
        jj = np.empty(0, dtype=np.int32)
        vv = np.empty(0, dtype=np.float64)

    _store_near_csr(spec, rho, ptr, jj, vv)
    return ptr, jj, vv


def _eval_pairs_numpy(
    x: np.ndarray,
    s_arr: np.ndarray,
    w_arr: np.ndarray,
    r_arr: np.ndarray,
    kap_corr: float,
    kap_iso: float,
    phi: float,
    block_scale: float,
    l_score: np.ndarray | None,
    Vs: float,
    Vw: float,
    lp: np.ndarray,
    sl: np.ndarray | None,
    sm: np.ndarray | None,
    best_in: float,
    cut: float,
    mode: int,
    out_6p: np.ndarray,
    top_sw: np.ndarray,
    top_m: np.ndarray,
    top_E: float,
) -> tuple[float, float, float, int]:
    """Pure-NumPy vectorized exact twin of C++20 apsidal_pair_csr_f64 / apsidal_pair_rows_f64."""
    if s_arr.size == 0:
        return best_in, 0.0, top_E, 0
    p = x.shape[0]
    kap0 = max(1e-10, kap_corr + kap_iso)
    ks = kap0 + Vs
    x2 = x * x
    xi = x[s_arr]
    xj = x[w_arr]
    xi2 = x2[s_arr]
    xj2 = x2[w_arr]
    mx2 = np.maximum(1.0, np.maximum(xi2, xj2))
    tie = np.abs(xi2 - xj2) <= 1e-12 * mx2

    # Build ordered evaluation arrays (ties evaluated in both directions with 0.5 weight)
    nt_mask = ~tie
    s_nt = np.where(xi2[nt_mask] > xj2[nt_mask], s_arr[nt_mask], w_arr[nt_mask])
    w_nt = np.where(xi2[nt_mask] > xj2[nt_mask], w_arr[nt_mask], s_arr[nt_mask])
    r_nt = r_arr[nt_mask]
    wt_nt = np.ones(s_nt.size, dtype=np.float64)
    tf_nt = np.zeros(s_nt.size, dtype=bool)

    if np.any(tie):
        s_t = np.concatenate([s_arr[tie], w_arr[tie]])
        w_t = np.concatenate([w_arr[tie], s_arr[tie]])
        r_t = np.concatenate([r_arr[tie], r_arr[tie]])
        wt_t = np.full(s_t.size, 0.5, dtype=np.float64)
        tf_t = np.ones(s_t.size, dtype=bool)
        s_ev = np.concatenate([s_nt, s_t])
        w_ev = np.concatenate([w_nt, w_t])
        r_ev = np.concatenate([r_nt, r_t])
        wt_ev = np.concatenate([wt_nt, wt_t])
        tf_ev = np.concatenate([tf_nt, tf_t])
    else:
        s_ev, w_ev, r_ev, wt_ev, tf_ev = s_nt, w_nt, r_nt, wt_nt, tf_nt

    xs = x[s_ev]
    xw = x[w_ev]
    r2 = r_ev * r_ev
    c = np.maximum(1.0 - r2, 0.0)
    y = xw - r_ev * xs
    bs = (Vs / ks) * xs
    if phi > 0.0 and block_scale > 0.0 and l_score is not None:
        l_pair = np.maximum(1.0, np.maximum(l_score[s_ev], l_score[w_ev]))
        phi_eff = phi * (1.0 + block_scale * r2 * np.maximum(0.0, float(p) / l_pair - 1.0))
    else:
        phi_eff = phi
    D = np.maximum(kap_corr * c + kap_iso * (1.0 + r2) + phi_eff * (bs * bs), 1e-10)
    P = (1.0 / Vw) + (r2 / ks) + (c * c) / D
    h = (r_ev * xs) / ks + (c * y) / D
    E = (
        0.5 * (xs * xs) * Vs / (kap0 * ks)
        - 0.5 * math.log(ks / kap0)
        - 0.5 * np.log(Vw * P)
        + 0.5 * (h * h) / P
        + lp[s_ev]
        + lp[w_ev]
    )

    mx_idx = int(np.argmax(E))
    mx_val = float(E[mx_idx])
    best = max(best_in, mx_val) if mode == 0 else best_in
    if mx_val > top_E:
        top_E = mx_val
        top_sw[0] = int(s_ev[mx_idx])
        top_sw[1] = int(w_ev[mx_idx])
        mw0 = float(h[mx_idx] / P[mx_idx])
        top_m[1] = mw0
        top_m[0] = float((Vs / ks) * (xs[mx_idx] - r_ev[mx_idx] * mw0))

    tot = 0.0
    if mode == 1:
        keep = E >= (best_in - cut)
        if np.any(keep):
            ek = E[keep]
            sk = s_ev[keep]
            wk = w_ev[keep]
            rk = r_ev[keep]
            Pk = P[keep]
            hk = h[keep]
            xsk = xs[keep]
            q = wt_ev[keep] * np.exp(ek - best_in)
            tot = float(np.sum(q))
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
                o = np.where(
                    np.abs(diff) <= 1e-11 * sc,
                    0.5,
                    1.0 / (1.0 + np.exp(-np.clip(200.0 * diff / sc, -40.0, 40.0))),
                )
            else:
                o = np.where(tf_ev[keep], 0.5, 1.0)
            o_view = out_6p.reshape(2, 3, p)
            w0_q = q * o
            w1_q = q * (1.0 - o)
            np.add.at(o_view[0, 0], sk, w0_q)
            np.add.at(o_view[0, 1], sk, w0_q * ms_k)
            np.add.at(o_view[0, 2], sk, w0_q * es_k)
            np.add.at(o_view[1, 0], wk, w0_q)
            np.add.at(o_view[1, 1], wk, w0_q * mw_k)
            np.add.at(o_view[1, 2], wk, w0_q * ew_k)
            np.add.at(o_view[0, 0], wk, w1_q)
            np.add.at(o_view[0, 1], wk, w1_q * mw_k)
            np.add.at(o_view[0, 2], wk, w1_q * ew_k)
            np.add.at(o_view[1, 0], sk, w1_q)
            np.add.at(o_view[1, 1], sk, w1_q * ms_k)
            np.add.at(o_view[1, 2], sk, w1_q * es_k)
    return best, tot, top_E, int(s_arr.size)



def pruned_pair_kernel(
    x: np.ndarray,
    kap_corr: float,
    kap_iso: float,
    phi: float,
    spec: SpectralLD,
    l_score: np.ndarray | None,
    Vs: float,
    Vw: float,
    lp: np.ndarray,
    sl: np.ndarray | None = None,
    sm: np.ndarray | None = None,
    block_scale: float = 0.0,
    rho: float = 0.25,
    cut: float = 40.0,
    seed: int = 64,
    use_native: bool = True,
    stats: dict[str, Any] | None = None,
    min_ev: float = -np.inf,
) -> tuple[float, tuple[int, int], tuple[float, float], np.ndarray]:
    """Exact Cauchy-Schwarz pruned 2-effect conditional-Gaussian pair kernel (M3).

    Matrix-free across dense R, FactoredLD, SparseLD, and LinearOperator with exact r = R_ij
    evaluation (<= 1e-11 parity against dense O(p^2), zero r=0 approximations or slot mixing).
    Returns: (ev2, (s_top, w_top), (ms_top, mw_top), out_2x3xp).
    """
    p = int(x.shape[0])
    if p < 2:
        return -np.inf, (0, 0), (0.0, 0.0), np.zeros((2, 3, p), dtype=np.float64)

    xc = np.ascontiguousarray(x, dtype=np.float64)
    lpc = np.ascontiguousarray(lp, dtype=np.float64)
    lsc = np.ascontiguousarray(l_score, dtype=np.float64) if l_score is not None else None
    slc = np.ascontiguousarray(sl, dtype=np.float64) if sl is not None else None
    smc = np.ascontiguousarray(sm, dtype=np.float64) if sm is not None else None

    ax = np.abs(xc)
    order = np.argsort(-ax, kind="mergesort").astype(np.int32)
    rank_arr = np.empty(p, dtype=np.int32)
    rank_arr[order] = np.arange(p, dtype=np.int32)

    out_6p = np.zeros(6 * p, dtype=np.float64)
    top_sw = np.array([-1, -1], dtype=np.int32)
    top_m = np.array([0.0, 0.0], dtype=np.float64)
    top_E = -np.inf

    has_nat = bool(use_native and (_native._load_library() is not None))

    def _run_csr_arrays(
        ptr_a: np.ndarray, idx_a: np.ndarray, val_a: np.ndarray, best_in: float, mode: int,
    ) -> tuple[float, float, int]:
        nonlocal top_E
        if idx_a.size == 0:
            return best_in, 0.0, 0
        if ptr_a.size != p + 1:
            raise ValueError(f"Near-field CSR indptr length {ptr_a.size} does not match p + 1 ({p + 1})")
        if has_nat:
            res = _native.pair_csr(
                xc, kap_corr, kap_iso, phi, block_scale, lsc, ptr_a, idx_a, val_a,
                Vs, Vw, lpc, slc, smc, best_in, cut, mode, out_6p, top_sw, top_m, top_E,
            )
            if res is not None:
                b_o, t_o, te_o, np_o = res
                top_E = te_o
                return b_o, t_o, np_o
        counts = np.diff(ptr_a)
        ii = np.repeat(np.arange(p, dtype=np.int32), counts)
        m = (idx_a > ii) & np.isfinite(lpc[ii]) & np.isfinite(lpc[idx_a])
        b_o, t_o, te_o, np_o = _eval_pairs_numpy(
            xc, ii[m], idx_a[m], val_a[m], kap_corr, kap_iso, phi, block_scale, lsc,
            Vs, Vw, lpc, slc, smc, best_in, cut, mode, out_6p, top_sw, top_m, top_E,
        )
        top_E = te_o
        return b_o, t_o, np_o

    def _run_rows(
        S_idx: np.ndarray, npre_S: np.ndarray, C_idx: np.ndarray, RR: np.ndarray,
        best_in: float, mode: int, rho_lim: float,
    ) -> tuple[float, float, int]:
        nonlocal top_E
        if S_idx.size == 0 or C_idx.size == 0:
            return best_in, 0.0, 0
        if has_nat:
            res = _native.pair_rows(
                xc, kap_corr, kap_iso, phi, block_scale, lsc,
                S_idx, npre_S, C_idx, RR, rank_arr, rho_lim, Vs, Vw,
                lpc, slc, smc, best_in, cut, mode, out_6p, top_sw, top_m, top_E,
            )
            if res is not None:
                b_o, t_o, te_o, np_o = res
                top_E = te_o
                return b_o, t_o, np_o
        s_list, w_list, r_list = [], [], []
        x2 = xc * xc
        for qi in range(S_idx.size):
            s = int(S_idx[qi])
            if not math.isfinite(float(lpc[s])):
                continue
            lim = min(int(npre_S[qi]), int(C_idx.size))
            if lim <= 0:
                continue
            cs = C_idx[:lim]
            row = RR[qi, :lim]
            rs = int(rank_arr[s])
            m_ok = (cs != s) & np.isfinite(lpc[cs]) & (np.abs(row) <= rho_lim)
            if not np.any(m_ok):
                continue
            cs = cs[m_ok]
            row = row[m_ok]
            # Every unordered pair {s, w} is uniquely owned by its smaller rank (rank[w] > rank[s]),
            # matching the npre > rank_arr + 1 row filter identically even on 1e-15 near-ties!
            keep = rank_arr[cs] > rs
            if np.any(keep):
                s_list.append(np.full(int(np.sum(keep)), s, dtype=np.int32))
                w_list.append(cs[keep].astype(np.int32, copy=False))
                r_list.append(row[keep])
        if not s_list:
            return best_in, 0.0, 0
        b_o, t_o, te_o, np_o = _eval_pairs_numpy(
            xc, np.concatenate(s_list), np.concatenate(w_list), np.concatenate(r_list),
            kap_corr, kap_iso, phi, block_scale, lsc, Vs, Vw, lpc, slc, smc,
            best_in, cut, mode, out_6p, top_sw, top_m, top_E,
        )
        top_E = te_o
        return b_o, t_o, np_o

    def _extend_tie(k_lim: int) -> int:
        k_lim = min(k_lim, p)
        if k_lim <= 0 or k_lim >= p:
            return k_lim
        ref_v = float(ax[order[k_lim - 1]])
        while k_lim < p and abs(float(ax[order[k_lim]]) - ref_v) <= 1e-12 * max(1.0, ref_v):
            k_lim += 1
        return k_lim

    # Determine whether to use direct CSR (dense, sparse, small FactoredLD/LinearOperator <= 2,048)
    # or Active-Row BLAS GEMM (large FactoredLD / LinearOperator > 2,048: zero O(p^2) full-panel scan!).
    use_active_row_gemm = bool(
        (spec.R is None)
        and (not _is_sparse_ld(spec._ld_op))
        and (p > 2048)
    )

    kap0 = max(1e-10, kap_corr + kap_iso)
    ks = kap0 + Vs
    As = 0.5 * (xc * xc) * Vs / (kap0 * ks) - 0.5 * math.log(ks / kap0) + 0.5 * (xc * xc) / ks
    fin_lp = lpc[np.isfinite(lpc)]
    pm = float(np.max(fin_lp)) if fin_lp.size > 0 else 0.0
    bs_s = (Vs / ks) * xc
    D_min = np.maximum(kap_corr * (1.0 - rho * rho) + kap_iso + phi * (bs_s * bs_s), 1e-10)
    sa = ax[order]

    pi = np.exp(lpc - float(np.max(fin_lp))) if fin_lp.size > 0 else np.zeros(p)
    pi_sum = float(np.sum(pi))
    if pi_sum > 0.0:
        pi /= pi_sum
    norm_pair = math.log(2.0 / max(1e-12, 1.0 - float(np.sum(pi * pi))))
    log_n_pairs = math.log(max(1.0, 0.5 * float(p) * float(p - 1)))

    def _prune_thresh(thresh: float) -> tuple[np.ndarray, np.ndarray]:
        room = thresh - As - lpc - pm
        hs = np.where(room <= 0.0, 0.0, np.sqrt(2.0 * D_min * np.maximum(room, 0.0)) - rho * ax)
        hs = np.maximum(hs, 0.0)
        hs[~np.isfinite(lpc)] = np.inf
        # Conservative downward FP safety margin so near-ties within 1e-15 are never dropped by searchsorted!
        hs_safe = np.where(np.isfinite(hs), np.maximum(0.0, hs * (1.0 - 1e-9) - 1e-12), np.inf)
        npre = np.searchsorted(-sa, -hs_safe, side="right").astype(np.int32)
        npre = np.where(hs_safe <= 0.0, p, npre).astype(np.int32)
        # Since every unordered pair {s, w} is oriented with rank[s] < rank[w] < npre[s],
        # any row s with npre[s] <= rank[s] + 1 has strictly zero valid weaker partners!
        act_rows = np.flatnonzero(
            (npre > rank_arr + 1) & (hs_safe <= ax * (1.0 + 1e-12)) & np.isfinite(lpc)
        ).astype(np.int32)
        return npre, act_rows

    def _eval_with_thresh(
        best_val: float, thresh: float, ptr_a: np.ndarray | None, idx_a: np.ndarray | None, val_a: np.ndarray | None,
        nf_top_a: np.ndarray | None,
    ) -> tuple[float, int, int, int]:
        nonlocal top_E
        out_6p.fill(0.0)
        tot_loc = 0.0
        n_near_loc = 0
        n_far_loc = 0
        npre, act = _prune_thresh(thresh)
        if not use_active_row_gemm:
            assert ptr_a is not None and idx_a is not None and val_a is not None
            _, t_near, nn_l = _run_csr_arrays(ptr_a, idx_a, val_a, best_val, 1)
            tot_loc += t_near
            n_near_loc += nn_l
            if act.size > 0:
                act_s = act[np.argsort(-npre[act], kind="mergesort")]
                batch = 64
                for a in range(0, act_s.size, batch):
                    S = act_s[a : a + batch]
                    mx = int(np.max(npre[S]))
                    if mx <= 0:
                        continue
                    C = order[:mx]
                    RR = np.ascontiguousarray(spec.submatrix(S, C), dtype=np.float64)
                    _, t_f, nf = _run_rows(S, npre[S], C, RR, best_val, 1, rho)
                    tot_loc += t_f
                    n_far_loc += nf
        else:
            assert nf_top_a is not None
            covered_npre = npre.copy()
            if act.size > 0:
                act_s = act[np.argsort(-npre[act], kind="mergesort")]
                batch = 64
                for a in range(0, act_s.size, batch):
                    S = act_s[a : a + batch]
                    mx = int(np.max(npre[S]))
                    if mx <= 0:
                        continue
                    C = order[:mx]
                    RR = np.ascontiguousarray(spec.submatrix(S, C), dtype=np.float64)
                    _, t_f, nf = _run_rows(S, npre[S], C, RR, best_val, 1, 1.01)
                    tot_loc += t_f
                    n_far_loc += nf
            nf_rows = nf_top_a[covered_npre[nf_top_a] < p]
            if nf_rows.size > 0:
                mn_c = int(np.min(covered_npre[nf_rows]))
                C_rem = order[mn_c:]
                if C_rem.size > 0:
                    s_nf_l, w_nf_l, r_nf_l = [], [], []
                    batch = 64
                    for a in range(0, nf_rows.size, batch):
                        S = nf_rows[a : a + batch]
                        RR = np.ascontiguousarray(spec.submatrix(S, C_rem), dtype=np.float64)
                        for qi in range(S.size):
                            s = int(S[qi])
                            if not math.isfinite(float(lpc[s])):
                                continue
                            start_r = max(int(covered_npre[s]), int(rank_arr[s]) + 1) - mn_c
                            if start_r >= C_rem.size:
                                continue
                            row = RR[qi, start_r:]
                            m_hi = np.abs(row) > rho
                            if np.any(m_hi):
                                cs = C_rem[start_r:][m_hi]
                                rv = np.clip(row[m_hi], -1.0, 1.0)
                                ok = np.isfinite(lpc[cs])
                                if np.any(ok):
                                    s_nf_l.append(np.full(int(np.sum(ok)), s, dtype=np.int32))
                                    w_nf_l.append(cs[ok].astype(np.int32, copy=False))
                                    r_nf_l.append(rv[ok])
                    if s_nf_l:
                        _, t_nf, te_nf, nnf = _eval_pairs_numpy(
                            xc, np.concatenate(s_nf_l), np.concatenate(w_nf_l), np.concatenate(r_nf_l),
                            kap_corr, kap_iso, phi, block_scale, lsc, Vs, Vw, lpc, slc, smc,
                            best_val, cut, 1, out_6p, top_sw, top_m, top_E,
                        )
                        top_E = te_nf
                        tot_loc += t_nf
                        n_near_loc += nnf
        return tot_loc, n_near_loc, n_far_loc, int(act.size)

    ptr: np.ndarray | None = None
    idx: np.ndarray | None = None
    val: np.ndarray | None = None
    nf_top: np.ndarray | None = None

    if not use_active_row_gemm:
        ptr, idx, val = get_near_field_csr(spec, rho=rho)
        best, _, _ = _run_csr_arrays(ptr, idx, val, -np.inf, 0)
        n_seed = _extend_tie(min(seed, p))
        top_idx = order[:n_seed]
        R_top = np.ascontiguousarray(spec.submatrix(top_idx, top_idx), dtype=np.float64)
        npre_top = np.full(n_seed, n_seed, dtype=np.int32)
        best, _, _ = _run_rows(top_idx, npre_top, top_idx, R_top, best, 0, rho)
    else:
        # Unified active width (>= 512, dynamically expanding up to 2,048 when > 512 variants sit within 20 nats of peak)!
        n_seed = _extend_tie(min(max(seed, 512), p))
        if n_seed < p and fin_lp.size > 0:
            marg = As + lpc
            peak_m = float(marg[order[0]])
            if math.isfinite(peak_m) and float(marg[order[n_seed - 1]]) >= peak_m - 20.0:
                hi_cap = min(p, 2048)
                in_band = int(np.sum(marg[order[:hi_cap]] >= peak_m - 20.0))
                if in_band > n_seed:
                    n_seed = _extend_tie(min(hi_cap, in_band))
        top_idx = order[:n_seed]
        nf_top = top_idx
        R_top = np.ascontiguousarray(spec.submatrix(top_idx, top_idx), dtype=np.float64)
        npre_top = np.full(n_seed, n_seed, dtype=np.int32)
        best, _, _ = _run_rows(top_idx, npre_top, top_idx, R_top, -np.inf, 0, 1.01)
        if n_seed < p:
            all_tail = order[n_seed:]
            R_nt = np.ascontiguousarray(spec.submatrix(nf_top, all_tail), dtype=np.float64)
            ri_t, rj_t = np.nonzero(np.abs(R_nt) > rho)
            if ri_t.size > 0:
                ss_t = nf_top[ri_t].astype(np.int32, copy=False)
                ww_t = all_tail[rj_t].astype(np.int32, copy=False)
                rv_t = np.clip(R_nt[ri_t, rj_t], -1.0, 1.0)
                best, _, te_t, _ = _eval_pairs_numpy(
                    xc, ss_t, ww_t, rv_t, kap_corr, kap_iso, phi, block_scale, lsc,
                    Vs, Vw, lpc, slc, smc, best, cut, 0, out_6p, top_sw, top_m, top_E,
                )
                top_E = te_t

    # Exact mathematical upper-bound early-exit when caller supplies acceptance bar `min_ev`:
    # Any omitted pair with E < T_bar = min_ev - log(N_pairs) - norm_pair - 6.0 contributes at most
    # N_pairs * exp(T_bar) = exp(min_ev - norm_pair - 6.0) in total across ALL N_pairs pairs!
    # Therefore if best + log(S_{>=T_bar} + exp(min_ev - 6.0 - best - norm_pair)) + norm_pair <= min_ev,
    # it is mathematically proven that ev2 < min_ev -> exit immediately with zero loss on any accepted split!
    n_near = 0
    n_far = 0
    n_act_rows = 0
    tot = 0.0
    t_bar = (float(min_ev) - log_n_pairs - norm_pair - 6.0) if math.isfinite(float(min_ev)) else -np.inf
    if t_bar > best - cut + 1.0:
        tot_b, n_near, n_far, n_act_rows = _eval_with_thresh(best, t_bar, ptr, idx, val, nf_top)
        tail_rem = math.exp(min(500.0, float(min_ev) - 6.0 - best - norm_pair))
        ev_upper = best + math.log(max(1e-300, tot_b + tail_rem)) + norm_pair
        if ev_upper <= float(min_ev):
            if stats is not None:
                stats.update(near=int(n_near), far=int(n_far), rows=int(n_act_rows), all=int(p * (p - 1) // 2), step3=False)
            return -np.inf, (int(order[0]), int(order[1])), (0.0, 0.0), np.zeros((2, 3, p), dtype=np.float64)
        # Could cross min_ev -> run exact full cut=40 window so every accepted split is bit-identical!
        tot, n_near, n_far, n_act_rows = _eval_with_thresh(best, best - cut, ptr, idx, val, nf_top)
    else:
        tot, n_near, n_far, n_act_rows = _eval_with_thresh(best, best - cut, ptr, idx, val, nf_top)

    if stats is not None:
        stats.update(
            near=int(n_near),
            far=int(n_far),
            rows=int(n_act_rows),
            all=int(p * (p - 1) // 2),
            step3=False,
        )

    if tot <= 0.0 or not math.isfinite(tot):
        return -np.inf, (int(order[0]), int(order[1])), (0.0, 0.0), np.zeros((2, 3, p), dtype=np.float64)

    out_2x3xp = (out_6p / tot).reshape(2, 3, p)
    ev2 = float(best) + math.log(tot) + norm_pair
    return ev2, (int(top_sw[0]), int(top_sw[1])), (float(top_m[0]), float(top_m[1])), out_2x3xp
