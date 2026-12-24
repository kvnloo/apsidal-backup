"""Optional portable C++20 ctypes accelerator with exact NumPy fallback."""
from __future__ import annotations

import ctypes
import glob
import os
import threading
from pathlib import Path

import numpy as np

_LIB: ctypes.CDLL | None = None
_TRIED = False
_LOAD_LOCK = threading.Lock()
_F64_P = ctypes.POINTER(ctypes.c_double)
_I32_P = ctypes.POINTER(ctypes.c_int32)
_I64_P = ctypes.POINTER(ctypes.c_int64)


def _find_library() -> str | None:
    here = Path(__file__).resolve().parent
    patterns = [
        str(here / "_core*.so"),
        str(here / "_core*.dylib"),
        str(here / "_core*.pyd"),
        str(here / "libapsidal_core.so"),
        str(here / "libapsidal_core.dylib"),
        str(here / "libapsidal_core.pyd"),
    ]
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def _load_library() -> ctypes.CDLL | None:
    global _LIB, _TRIED
    if _TRIED:
        return _LIB
    with _LOAD_LOCK:
        if _TRIED:
            return _LIB
        if os.environ.get("APSIDAL_DISABLE_NATIVE", "") == "1":
            _TRIED = True
            return None
        path = _find_library()
        if path is None:
            _TRIED = True
            return None
        _LIB = _load_library_unlocked(path)
        _TRIED = True
        return _LIB


def _load_library_unlocked(path: str) -> ctypes.CDLL | None:
    try:
        lib = ctypes.CDLL(path)
        lib.apsidal_ser_grid_f64.argtypes = [
            _F64_P, _F64_P, _F64_P, ctypes.c_int32,
            _F64_P, ctypes.c_int32, ctypes.c_double,
            _F64_P, ctypes.c_int32,
        ]
        lib.apsidal_ser_grid_f64.restype = None
        lib.apsidal_coloc_h3_rows_f64.argtypes = [
            _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P,
            _I64_P, _I64_P, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, _F64_P, ctypes.c_int32,
        ]
        lib.apsidal_coloc_h3_rows_f64.restype = None
        lib.apsidal_has_openmp.argtypes = []
        lib.apsidal_has_openmp.restype = ctypes.c_int32

        if hasattr(lib, "apsidal_ser_step_f64"):
            lib.apsidal_ser_step_f64.argtypes = [
                _F64_P, _F64_P, _F64_P, ctypes.c_int32,
                _F64_P, _F64_P,
                _F64_P, _F64_P, _F64_P, _F64_P,
                _F64_P, _F64_P, ctypes.c_int32,
            ]
            lib.apsidal_ser_step_f64.restype = None
        if hasattr(lib, "apsidal_csr_cheb_step_f64"):
            lib.apsidal_csr_cheb_step_f64.argtypes = [
                _F64_P, _I32_P, _I32_P, ctypes.c_int32, ctypes.c_int32,
                _F64_P, _F64_P,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                _F64_P, ctypes.c_int32,
            ]
            lib.apsidal_csr_cheb_step_f64.restype = None
        if hasattr(lib, "apsidal_fit_spectral_is_f64"):
            lib.apsidal_fit_spectral_is_f64.argtypes = [
                _F64_P, _F64_P, _F64_P, _F64_P,
                ctypes.c_int32, ctypes.c_int32,
                ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                _F64_P,
            ]
            lib.apsidal_fit_spectral_is_f64.restype = ctypes.c_int32
        if hasattr(lib, "apsidal_fit_spectral_is_basis_f64"):
            lib.apsidal_fit_spectral_is_basis_f64.argtypes = [
                _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, _F64_P, ctypes.c_int32,
                ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, _F64_P,
            ]
            lib.apsidal_fit_spectral_is_basis_f64.restype = ctypes.c_int32
        if hasattr(lib, "apsidal_matern32_pool_f64"):
            lib.apsidal_matern32_pool_f64.argtypes = [
                _F64_P, _F64_P, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, _F64_P, _F64_P,
            ]
            lib.apsidal_matern32_pool_f64.restype = ctypes.c_int32
        if hasattr(lib, "apsidal_validate_dense_ld_f64"):
            lib.apsidal_validate_dense_ld_f64.argtypes = [_F64_P, ctypes.c_int32]
            lib.apsidal_validate_dense_ld_f64.restype = ctypes.c_int32
        if hasattr(lib, "apsidal_csr_local_lanczos_f64"):
            lib.apsidal_csr_local_lanczos_f64.argtypes = [
                _F64_P, _I32_P, _I32_P, ctypes.c_int32, ctypes.c_int32,
                ctypes.c_double, ctypes.c_double,
                _F64_P, _F64_P, _I32_P, ctypes.c_int32,
            ]
            lib.apsidal_csr_local_lanczos_f64.restype = None
        if hasattr(lib, "apsidal_csr_local_lanczos_subset_f64"):
            lib.apsidal_csr_local_lanczos_subset_f64.argtypes = [
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
                ctypes.c_int32,
                ctypes.c_double,
                ctypes.c_double,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int32,
            ]
            lib.apsidal_csr_local_lanczos_subset_f64.restype = None
        if hasattr(lib, "apsidal_pair_csr_f64"):
            lib.apsidal_pair_csr_f64.argtypes = [
                _F64_P, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, _F64_P,
                ctypes.POINTER(ctypes.c_int64), _I32_P, _F64_P,
                ctypes.c_double, ctypes.c_double, _F64_P, _F64_P, _F64_P,
                ctypes.c_double, ctypes.c_double, ctypes.c_int32,
                _F64_P, _F64_P, _F64_P, _I32_P, _F64_P, _F64_P,
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.apsidal_pair_csr_f64.restype = None
        if hasattr(lib, "apsidal_pair_rows_f64"):
            lib.apsidal_pair_rows_f64.argtypes = [
                _F64_P, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, _F64_P,
                _I32_P, ctypes.c_int32, _I32_P, _I32_P, ctypes.c_int32,
                _F64_P, _I32_P, ctypes.c_double, ctypes.c_double, ctypes.c_double,
                _F64_P, _F64_P, _F64_P, ctypes.c_double, ctypes.c_double, ctypes.c_int32,
                _F64_P, _F64_P, _F64_P, _I32_P, _F64_P, _F64_P,
                ctypes.POINTER(ctypes.c_int64),
            ]
            lib.apsidal_pair_rows_f64.restype = None
        if hasattr(lib, "apsidal_csr_lanczos_f64"):
            lib.apsidal_csr_lanczos_f64.argtypes = [
                _F64_P, _I32_P, _I32_P, ctypes.c_int32,
                _F64_P, ctypes.c_int32,
                _F64_P, _F64_P, _F64_P, _F64_P, ctypes.c_int32,
            ]
            lib.apsidal_csr_lanczos_f64.restype = ctypes.c_int32
        return lib
    except OSError:
        return None


def native_available() -> bool:
    return _load_library() is not None


def native_has_openmp() -> bool:
    lib = _load_library()
    return bool(lib is not None and lib.apsidal_has_openmp())


def _as_f64(arr: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(arr, dtype=np.float64)


def ser_grid(
    a: np.ndarray,
    z2: np.ndarray,
    lp: np.ndarray,
    v_grid: np.ndarray,
    lp_norm: float,
    n_threads: int = 1,
) -> np.ndarray | None:
    lib = _load_library()
    if lib is None:
        return None
    ac, zc, lpc, vc = _as_f64(a), _as_f64(z2), _as_f64(lp), _as_f64(v_grid)
    out = np.empty(vc.shape[0], dtype=np.float64)
    lib.apsidal_ser_grid_f64(
        ac.ctypes.data_as(_F64_P), zc.ctypes.data_as(_F64_P), lpc.ctypes.data_as(_F64_P),
        ctypes.c_int32(ac.shape[0]), vc.ctypes.data_as(_F64_P), ctypes.c_int32(vc.shape[0]),
        ctypes.c_double(lp_norm), out.ctypes.data_as(_F64_P), ctypes.c_int32(max(1, int(n_threads))),
    )
    return out


def ser_step(
    a: np.ndarray,
    c: np.ndarray,
    log_pi: np.ndarray,
    u25: np.ndarray,
    u13: np.ndarray,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_ser_step_f64"):
        return None
    ac = a if (a.dtype == np.float64 and a.flags.c_contiguous) else _as_f64(a)
    cc = c if (c.dtype == np.float64 and c.flags.c_contiguous) else _as_f64(c)
    lpc = log_pi if (log_pi.dtype == np.float64 and log_pi.flags.c_contiguous) else _as_f64(log_pi)
    p = ac.shape[0]
    alpha = np.empty(p, dtype=np.float64)
    mu = np.empty(p, dtype=np.float64)
    mu2 = np.empty(p, dtype=np.float64)
    lbf_var = np.empty(p, dtype=np.float64)
    lbf_m = ctypes.c_double(0.0)
    v_opt = ctypes.c_double(0.0)
    lib.apsidal_ser_step_f64(
        ac.ctypes.data_as(_F64_P),
        cc.ctypes.data_as(_F64_P),
        lpc.ctypes.data_as(_F64_P),
        ctypes.c_int32(p),
        u25.ctypes.data_as(_F64_P),
        u13.ctypes.data_as(_F64_P),
        alpha.ctypes.data_as(_F64_P),
        mu.ctypes.data_as(_F64_P),
        mu2.ctypes.data_as(_F64_P),
        lbf_var.ctypes.data_as(_F64_P),
        ctypes.byref(lbf_m),
        ctypes.byref(v_opt),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return alpha, mu, mu2, lbf_var, float(lbf_m.value), float(v_opt.value)


def csr_cheb_step(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    T1: np.ndarray,
    T0: np.ndarray | None,
    alpha: float,
    beta: float,
    gamma: float,
    out: np.ndarray,
    n_threads: int = 1,
) -> bool:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_csr_cheb_step_f64"):
        return False
    n_rows, n_cols = T1.shape
    t1c = T1 if (T1.dtype == np.float64 and T1.flags.c_contiguous) else _as_f64(T1)
    t0c = (T0 if (T0.dtype == np.float64 and T0.flags.c_contiguous) else _as_f64(T0)) if T0 is not None else t1c
    lib.apsidal_csr_cheb_step_f64(
        data.ctypes.data_as(_F64_P),
        indices.ctypes.data_as(_I32_P),
        indptr.ctypes.data_as(_I32_P),
        ctypes.c_int32(n_rows),
        ctypes.c_int32(n_cols),
        t1c.ctypes.data_as(_F64_P),
        t0c.ctypes.data_as(_F64_P),
        ctypes.c_double(alpha),
        ctypes.c_double(beta),
        ctypes.c_double(gamma),
        out.ctypes.data_as(_F64_P),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return True


def matern32_pool(
    x_sorted: np.ndarray,
    f_in: np.ndarray,
    inv_h: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_matern32_pool_f64"):
        return None
    xc = x_sorted if (x_sorted.dtype == np.float64 and x_sorted.flags.c_contiguous) else _as_f64(x_sorted)
    fc = f_in if (f_in.dtype == np.float64 and f_in.flags.c_contiguous) else _as_f64(f_in)
    m, nc = int(fc.shape[0]), int(fc.shape[1])
    f_out = np.empty_like(fc)
    nu_out = np.empty(m, dtype=np.float64)
    rc = int(lib.apsidal_matern32_pool_f64(
        xc.ctypes.data_as(_F64_P),
        fc.ctypes.data_as(_F64_P),
        ctypes.c_int32(m),
        ctypes.c_int32(nc),
        ctypes.c_double(inv_h),
        f_out.ctypes.data_as(_F64_P),
        nu_out.ctypes.data_as(_F64_P),
    ))
    if rc != 0:
        return None
    return f_out, nu_out


def fit_spectral_is(
    lp: np.ndarray,
    qp: np.ndarray,
    wnp: np.ndarray,
    c3: np.ndarray,
    has_null: bool,
    w0_n: float,
    q0_n: float,
    w_tot: float,
    K: float,
    allow_tau: bool,
    robust: bool,
    allow_res: bool,
    c3_is_vec: bool,
    lp2: np.ndarray | None = None,
    res_b: np.ndarray | None = None,
) -> np.ndarray | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_fit_spectral_is_f64"):
        return None
    lpc = lp if (lp.dtype == np.float64 and lp.flags.c_contiguous) else _as_f64(lp)
    qpc = qp if (qp.dtype == np.float64 and qp.flags.c_contiguous) else _as_f64(qp)
    wnc = wnp if (wnp.dtype == np.float64 and wnp.flags.c_contiguous) else _as_f64(wnp)
    c3c = c3 if (c3.dtype == np.float64 and c3.flags.c_contiguous) else _as_f64(c3)
    out = np.empty(4 if allow_tau else 3, dtype=np.float64)
    if lp2 is not None and res_b is not None:
        if not hasattr(lib, "apsidal_fit_spectral_is_basis_f64"):
            return None
        l2c = lp2 if (lp2.dtype == np.float64 and lp2.flags.c_contiguous) else _as_f64(lp2)
        rbc = res_b if (res_b.dtype == np.float64 and res_b.flags.c_contiguous) else _as_f64(res_b)
        rc = int(lib.apsidal_fit_spectral_is_basis_f64(
            lpc.ctypes.data_as(_F64_P),
            qpc.ctypes.data_as(_F64_P),
            wnc.ctypes.data_as(_F64_P),
            c3c.ctypes.data_as(_F64_P),
            l2c.ctypes.data_as(_F64_P),
            rbc.ctypes.data_as(_F64_P),
            ctypes.c_int32(lpc.shape[0]),
            ctypes.c_int32(1 if has_null else 0),
            ctypes.c_double(w0_n),
            ctypes.c_double(q0_n),
            ctypes.c_double(w_tot),
            ctypes.c_double(K),
            ctypes.c_int32(1 if allow_tau else 0),
            ctypes.c_int32(1 if robust else 0),
            ctypes.c_int32(1 if allow_res else 0),
            ctypes.c_int32(1 if c3_is_vec else 0),
            out.ctypes.data_as(_F64_P),
        ))
    else:
        rc = int(lib.apsidal_fit_spectral_is_f64(
            lpc.ctypes.data_as(_F64_P),
            qpc.ctypes.data_as(_F64_P),
            wnc.ctypes.data_as(_F64_P),
            c3c.ctypes.data_as(_F64_P),
            ctypes.c_int32(lpc.shape[0]),
            ctypes.c_int32(1 if has_null else 0),
            ctypes.c_double(w0_n),
            ctypes.c_double(q0_n),
            ctypes.c_double(w_tot),
            ctypes.c_double(K),
            ctypes.c_int32(1 if allow_tau else 0),
            ctypes.c_int32(1 if robust else 0),
            ctypes.c_int32(1 if allow_res else 0),
            ctypes.c_int32(1 if c3_is_vec else 0),
            out.ctypes.data_as(_F64_P),
        ))
    if rc != 0:
        return None
    return out


def validate_dense_ld(R: np.ndarray) -> int | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_validate_dense_ld_f64"):
        return None
    if R.dtype != np.float64 or not R.flags.c_contiguous:
        return None
    return int(lib.apsidal_validate_dense_ld_f64(R.ctypes.data_as(_F64_P), ctypes.c_int32(R.shape[0])))


def coloc_h3_rows(
    m11: np.ndarray,
    m22: np.ndarray,
    s1: np.ndarray,
    s2: np.ndarray,
    lp1: np.ndarray,
    lp2: np.ndarray,
    A12: np.ndarray,
    idx1: np.ndarray,
    idx2: np.ndarray,
    sqrt_v12: float,
    n_threads: int = 1,
) -> np.ndarray | None:
    lib = _load_library()
    if lib is None:
        return None
    a1, a2, x1, x2 = _as_f64(m11), _as_f64(m22), _as_f64(s1), _as_f64(s2)
    p1, p2, mat = _as_f64(lp1), _as_f64(lp2), _as_f64(A12)
    i1 = np.ascontiguousarray(idx1, dtype=np.int64)
    i2 = np.ascontiguousarray(idx2, dtype=np.int64)
    out = np.empty(a1.shape[0], dtype=np.float64)
    lib.apsidal_coloc_h3_rows_f64(
        a1.ctypes.data_as(_F64_P), a2.ctypes.data_as(_F64_P),
        x1.ctypes.data_as(_F64_P), x2.ctypes.data_as(_F64_P),
        p1.ctypes.data_as(_F64_P), p2.ctypes.data_as(_F64_P),
        mat.ctypes.data_as(_F64_P),
        i1.ctypes.data_as(_I64_P), i2.ctypes.data_as(_I64_P),
        ctypes.c_int32(a1.shape[0]), ctypes.c_int32(a2.shape[0]),
        ctypes.c_double(sqrt_v12), out.ctypes.data_as(_F64_P), ctypes.c_int32(max(1, int(n_threads))),
    )
    return out

def csr_local_lanczos(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n: int,
    max_m: int,
    s_probe: float = 2e-3,
    tol_res: float = 1e-2,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_csr_local_lanczos_f64"):
        return None
    dc = data if (data.dtype == np.float64 and data.flags.c_contiguous) else _as_f64(data)
    ic = np.ascontiguousarray(indices, dtype=np.int32)
    pc = np.ascontiguousarray(indptr, dtype=np.int32)
    out_th = np.empty((n, max_m), dtype=np.float64)
    out_w = np.empty((n, max_m), dtype=np.float64)
    out_k = np.empty(n, dtype=np.int32)
    lib.apsidal_csr_local_lanczos_f64(
        dc.ctypes.data_as(_F64_P),
        ic.ctypes.data_as(_I32_P),
        pc.ctypes.data_as(_I32_P),
        ctypes.c_int32(int(n)),
        ctypes.c_int32(int(max_m)),
        ctypes.c_double(float(s_probe)),
        ctypes.c_double(float(tol_res)),
        out_th.ctypes.data_as(_F64_P),
        out_w.ctypes.data_as(_F64_P),
        out_k.ctypes.data_as(_I32_P),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return out_th, out_w, out_k


def csr_local_lanczos_subset(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    n: int,
    subset_idx: np.ndarray,
    max_m: int,
    s_probe: float = 0.05,
    tol_res: float = 0.0,
    n_threads: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_csr_local_lanczos_subset_f64"):
        return None
    d = np.ascontiguousarray(data, dtype=np.float64)
    idx = np.ascontiguousarray(indices, dtype=np.int32)
    ptr = np.ascontiguousarray(indptr, dtype=np.int32)
    sub = np.ascontiguousarray(subset_idx, dtype=np.int32)
    k_sub = int(sub.size)
    out_th = np.zeros((k_sub, max_m), dtype=np.float64)
    out_w = np.zeros((k_sub, max_m), dtype=np.float64)
    out_k = np.zeros(k_sub, dtype=np.int32)
    if k_sub == 0:
        return out_th, out_w, out_k
    lib.apsidal_csr_local_lanczos_subset_f64(
        d.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ptr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(int(n)),
        sub.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(k_sub),
        ctypes.c_int32(int(max_m)),
        ctypes.c_double(float(s_probe)),
        ctypes.c_double(float(tol_res)),
        out_th.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int32(max(1, int(n_threads))),
    )
    return out_th, out_w, out_k


def csr_lanczos(
    data: np.ndarray,
    indices: np.ndarray,
    indptr: np.ndarray,
    v0: np.ndarray,
    max_M: int,
    n_threads: int = 1,
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_csr_lanczos_f64"):
        return None
    dc = data if (data.dtype == np.float64 and data.flags.c_contiguous) else _as_f64(data)
    ic = np.ascontiguousarray(indices, dtype=np.int32)
    pc = np.ascontiguousarray(indptr, dtype=np.int32)
    vc = v0 if (v0.dtype == np.float64 and v0.flags.c_contiguous) else _as_f64(v0)
    n = int(vc.shape[0])
    out_V = np.empty((max_M, n), dtype=np.float64)
    out_a = np.empty(max_M, dtype=np.float64)
    out_b = np.empty(max_M, dtype=np.float64)
    out_nrm = ctypes.c_double(0.0)
    k_eff = int(lib.apsidal_csr_lanczos_f64(
        dc.ctypes.data_as(_F64_P),
        ic.ctypes.data_as(_I32_P),
        pc.ctypes.data_as(_I32_P),
        ctypes.c_int32(n),
        vc.ctypes.data_as(_F64_P),
        ctypes.c_int32(int(max_M)),
        out_V.ctypes.data_as(_F64_P),
        out_a.ctypes.data_as(_F64_P),
        out_b.ctypes.data_as(_F64_P),
        ctypes.byref(out_nrm),
        ctypes.c_int32(max(1, int(n_threads))),
    ))
    if k_eff <= 0:
        return 0.0, np.zeros((0, n), dtype=np.float64), np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    return float(out_nrm.value), out_V[:k_eff], out_a[:k_eff], out_b[: max(0, k_eff - 1)]




def pair_csr(
    x: np.ndarray,
    kap_corr: float,
    kap_iso: float,
    phi: float,
    block_scale: float,
    l_score: np.ndarray | None,
    ptr: np.ndarray,
    idx: np.ndarray,
    val: np.ndarray,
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
) -> tuple[float, float, float, int] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_pair_csr_f64"):
        return None
    xc = _as_f64(x)
    lpc = _as_f64(lp)
    ptrc = np.ascontiguousarray(ptr, dtype=np.int64)
    idxc = np.ascontiguousarray(idx, dtype=np.int32)
    valc = _as_f64(val)
    lsc = _as_f64(l_score) if l_score is not None else None
    slc = _as_f64(sl) if sl is not None else None
    smc = _as_f64(sm) if sm is not None else None
    out_best = ctypes.c_double(float(best_in))
    out_tot = ctypes.c_double(0.0)
    out_top_E = ctypes.c_double(float(top_E))
    out_np = ctypes.c_int64(0)
    _NULL_F64 = ctypes.POINTER(ctypes.c_double)()
    lib.apsidal_pair_csr_f64(
        xc.ctypes.data_as(_F64_P),
        ctypes.c_int32(int(xc.shape[0])),
        ctypes.c_double(float(kap_corr)),
        ctypes.c_double(float(kap_iso)),
        ctypes.c_double(float(phi)),
        ctypes.c_double(float(block_scale)),
        lsc.ctypes.data_as(_F64_P) if lsc is not None else _NULL_F64,
        ptrc.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        idxc.ctypes.data_as(_I32_P),
        valc.ctypes.data_as(_F64_P),
        ctypes.c_double(float(Vs)),
        ctypes.c_double(float(Vw)),
        lpc.ctypes.data_as(_F64_P),
        slc.ctypes.data_as(_F64_P) if slc is not None else _NULL_F64,
        smc.ctypes.data_as(_F64_P) if smc is not None else _NULL_F64,
        ctypes.c_double(float(best_in)),
        ctypes.c_double(float(cut)),
        ctypes.c_int32(int(mode)),
        out_6p.ctypes.data_as(_F64_P),
        ctypes.byref(out_best),
        ctypes.byref(out_tot),
        top_sw.ctypes.data_as(_I32_P),
        top_m.ctypes.data_as(_F64_P),
        ctypes.byref(out_top_E),
        ctypes.byref(out_np),
    )
    return float(out_best.value), float(out_tot.value), float(out_top_E.value), int(out_np.value)


def pair_rows(
    x: np.ndarray,
    kap_corr: float,
    kap_iso: float,
    phi: float,
    block_scale: float,
    l_score: np.ndarray | None,
    S_idx: np.ndarray,
    npre_S: np.ndarray,
    C_idx: np.ndarray,
    RR: np.ndarray,
    rank_arr: np.ndarray,
    rho: float,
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
) -> tuple[float, float, float, int] | None:
    lib = _load_library()
    if lib is None or not hasattr(lib, "apsidal_pair_rows_f64"):
        return None
    xc = _as_f64(x)
    lpc = _as_f64(lp)
    Sc = np.ascontiguousarray(S_idx, dtype=np.int32)
    nprec = np.ascontiguousarray(npre_S, dtype=np.int32)
    Cc = np.ascontiguousarray(C_idx, dtype=np.int32)
    RRc = _as_f64(RR)
    rkc = np.ascontiguousarray(rank_arr, dtype=np.int32)
    lsc = _as_f64(l_score) if l_score is not None else None
    slc = _as_f64(sl) if sl is not None else None
    smc = _as_f64(sm) if sm is not None else None
    out_best = ctypes.c_double(float(best_in))
    out_tot = ctypes.c_double(0.0)
    out_top_E = ctypes.c_double(float(top_E))
    out_np = ctypes.c_int64(0)
    _NULL_F64 = ctypes.POINTER(ctypes.c_double)()
    lib.apsidal_pair_rows_f64(
        xc.ctypes.data_as(_F64_P),
        ctypes.c_int32(int(xc.shape[0])),
        ctypes.c_double(float(kap_corr)),
        ctypes.c_double(float(kap_iso)),
        ctypes.c_double(float(phi)),
        ctypes.c_double(float(block_scale)),
        lsc.ctypes.data_as(_F64_P) if lsc is not None else _NULL_F64,
        Sc.ctypes.data_as(_I32_P),
        ctypes.c_int32(int(Sc.shape[0])),
        nprec.ctypes.data_as(_I32_P),
        Cc.ctypes.data_as(_I32_P),
        ctypes.c_int32(int(Cc.shape[0])),
        RRc.ctypes.data_as(_F64_P),
        rkc.ctypes.data_as(_I32_P),
        ctypes.c_double(float(rho)),
        ctypes.c_double(float(Vs)),
        ctypes.c_double(float(Vw)),
        lpc.ctypes.data_as(_F64_P),
        slc.ctypes.data_as(_F64_P) if slc is not None else _NULL_F64,
        smc.ctypes.data_as(_F64_P) if smc is not None else _NULL_F64,
        ctypes.c_double(float(best_in)),
        ctypes.c_double(float(cut)),
        ctypes.c_int32(int(mode)),
        out_6p.ctypes.data_as(_F64_P),
        ctypes.byref(out_best),
        ctypes.byref(out_tot),
        top_sw.ctypes.data_as(_I32_P),
        top_m.ctypes.data_as(_F64_P),
        ctypes.byref(out_top_E),
        ctypes.byref(out_np),
    )
    return float(out_best.value), float(out_tot.value), float(out_top_E.value), int(out_np.value)
