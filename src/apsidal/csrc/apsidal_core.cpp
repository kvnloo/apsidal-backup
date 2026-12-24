// Portable C++20 numeric kernels for APSIDAL (Apache-2.0).
// Disjoint-slice parallelism guarantees bit-identical output across thread counts (1t == Nt).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

inline double sigmoid_f64(double x) {
    if (x >= 0.0) {
        const double ex = std::exp(-x);
        return 1.0 / (1.0 + ex);
    }
    const double ex = std::exp(x);
    return ex / (1.0 + ex);
}

inline double ser_grid_eval_one(
    const double* __restrict__ a,
    const double* __restrict__ z2,
    const double* __restrict__ lp,
    int32_t m,
    double v,
    double lp_norm,
    double* __restrict__ buf
) {
    double mx = -std::numeric_limits<double>::infinity();
    for (int32_t j = 0; j < m; ++j) {
        const double av = v * a[j];
        const double lbf = 0.5 * (-std::log1p(av) + z2[j] * (av / (1.0 + av)));
        const double val = lp[j] + lbf;
        buf[j] = val;
        if (val > mx) {
            mx = val;
        }
    }
    if (!std::isfinite(mx)) {
        return mx;
    }
    double acc = 0.0;
    for (int32_t j = 0; j < m; ++j) {
        acc += std::exp(buf[j] - mx);
    }
    return (mx + std::log(acc)) - lp_norm;
}

bool solve_spd_small(
    const double H[4][4],
    const double g[4],
    const int32_t free_idx[4],
    int32_t k,
    double out_s[4]
) {
    if (k == 1) {
        const int i0 = free_idx[0];
        const double h00 = H[i0][i0] + 1e-13;
        if (h00 <= 0.0) return false;
        out_s[0] = -g[i0] / h00;
        return true;
    }
    if (k == 2) {
        const int i0 = free_idx[0], i1 = free_idx[1];
        const double a = H[i0][i0] + 1e-13;
        const double b = H[i0][i1];
        const double d = H[i1][i1] + 1e-13;
        const double det = a * d - b * b;
        if (a <= 0.0 || det <= 1e-24 * std::max(1.0, a * d)) return false;
        const double inv_det = 1.0 / det;
        const double g0 = -g[i0], g1 = -g[i1];
        out_s[0] = (d * g0 - b * g1) * inv_det;
        out_s[1] = (-b * g0 + a * g1) * inv_det;
        return true;
    }
    if (k == 3) {
        const int i0 = free_idx[0], i1 = free_idx[1], i2 = free_idx[2];
        const double a00 = H[i0][i0] + 1e-13;
        const double a01 = H[i0][i1];
        const double a02 = H[i0][i2];
        const double a11 = H[i1][i1] + 1e-13;
        const double a12 = H[i1][i2];
        const double a22 = H[i2][i2] + 1e-13;
        if (a00 <= 0.0) return false;
        const double l00 = std::sqrt(a00);
        const double l10 = a01 / l00;
        const double d1 = a11 - l10 * l10;
        if (d1 <= 1e-24 * std::max(1.0, a11)) return false;
        const double l11 = std::sqrt(d1);
        const double l20 = a02 / l00;
        const double l21 = (a12 - l20 * l10) / l11;
        const double d2 = a22 - l20 * l20 - l21 * l21;
        if (d2 <= 1e-24 * std::max(1.0, a22)) return false;
        const double l22 = std::sqrt(d2);
        const double y0 = -g[i0] / l00;
        const double y1 = (-g[i1] - l10 * y0) / l11;
        const double y2 = (-g[i2] - l20 * y0 - l21 * y1) / l22;
        const double x2 = y2 / l22;
        const double x1 = (y1 - l21 * x2) / l11;
        const double x0 = (y0 - l10 * x1 - l20 * x2) / l00;
        out_s[0] = x0; out_s[1] = x1; out_s[2] = x2;
        return true;
    }
    const double a00 = H[0][0] + 1e-13;
    const double a01 = H[0][1], a02 = H[0][2], a03 = H[0][3];
    const double a11 = H[1][1] + 1e-13, a12 = H[1][2], a13 = H[1][3];
    const double a22 = H[2][2] + 1e-13, a23 = H[2][3];
    const double a33 = H[3][3] + 1e-13;
    if (a00 <= 0.0) return false;
    const double l00 = std::sqrt(a00);
    const double l10 = a01 / l00;
    const double d1 = a11 - l10 * l10;
    if (d1 <= 1e-24 * std::max(1.0, a11)) return false;
    const double l11 = std::sqrt(d1);
    const double l20 = a02 / l00;
    const double l21 = (a12 - l20 * l10) / l11;
    const double d2 = a22 - l20 * l20 - l21 * l21;
    if (d2 <= 1e-24 * std::max(1.0, a22)) return false;
    const double l22 = std::sqrt(d2);
    const double l30 = a03 / l00;
    const double l31 = (a13 - l30 * l10) / l11;
    const double l32 = (a23 - l30 * l20 - l31 * l21) / l22;
    const double d3 = a33 - l30 * l30 - l31 * l31 - l32 * l32;
    if (d3 <= 1e-24 * std::max(1.0, a33)) return false;
    const double l33 = std::sqrt(d3);
    const double y0 = -g[0] / l00;
    const double y1 = (-g[1] - l10 * y0) / l11;
    const double y2 = (-g[2] - l20 * y0 - l21 * y1) / l22;
    const double y3 = (-g[3] - l30 * y0 - l31 * y1 - l32 * y2) / l33;
    const double x3 = y3 / l33;
    const double x2 = (y2 - l32 * x3) / l22;
    const double x1 = (y1 - l21 * x2 - l31 * x3) / l11;
    const double x0 = (y0 - l10 * x1 - l20 * x2 - l30 * x3) / l00;
    out_s[0] = x0; out_s[1] = x1; out_s[2] = x2; out_s[3] = x3;
    return true;
}

struct SpectralISCtx {
    const double* lp;
    const double* qp;
    const double* wnp;
    const double* c3;
    const double* lp2_p;
    const double* res_p;
    int32_t m;
    bool has_null;
    double w0_n;
    double q0_n;
    double K;
    bool robust;
    bool c3_is_vec;

    inline double c3_at(int32_t k) const {
        return c3_is_vec ? c3[k] : c3[0];
    }
    inline double lk2_at(int32_t k) const {
        return lp2_p ? lp2_p[k] : (lp[k] * lp[k]);
    }
    inline double res_at(int32_t k) const {
        return res_p ? res_p[k] : ((4.0 * lp[k]) / ((1.0 + lp[k]) * (1.0 + lp[k])));
    }

    inline void cap(double a0, double& c_out, double& dc_out) const {
        const double x = K * a0;
        const double x2 = x * x;
        const double inv1 = 1.0 / (1.0 + x2);
        c_out = x2 * inv1;
        dc_out = (2.0 * K * x) * (inv1 * inv1);
    }

    double ob3(double v0, double v1, double v2, bool use_tau) const {
        double f0 = 0.0;
        if (!robust) {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                double d = v0 + v1 * lk + (use_tau ? v2 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                f0 += wnp[k] * (std::log(d) + qp[k] / d);
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                double d = v0 + v1 * lk + (use_tau ? v2 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double c3k = c3_at(k);
                f0 += wnp[k] * (std::log(d) + 4.0 * std::log1p(qp[k] / (c3k * d)));
            }
        }
        if (has_null) {
            const double d0 = (v0 > 1e-12) ? v0 : 1e-12;
            f0 += w0_n * (std::log(d0) + q0_n / d0);
        }
        return f0;
    }

    void ev3(double v0, double v1, double v2, bool use_tau, bool use_fi,
             double& f0_out, double g_out[4], double H_out[4][4]) const {
        double f0 = 0.0;
        double g0 = 0.0, g1 = 0.0, g2 = 0.0;
        double h00 = 0.0, h01 = 0.0, h02 = 0.0, h11 = 0.0, h12 = 0.0, h22 = 0.0;
        if (!robust) {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double lk2 = lk2_at(k);
                const double qk = qp[k];
                const double wk = wnp[k];
                double d = v0 + v1 * lk + (use_tau ? v2 * lk2 : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double inv = 1.0 / d;
                const double inv2 = inv * inv;
                f0 += wk * (std::log(d) + qk * inv);
                const double gw = wk * (inv - qk * inv2);
                const double hw = use_fi ? (wk * inv2) : (wk * (2.0 * qk * inv - 1.0) * inv2);
                g0 += gw;
                g1 += gw * lk;
                h00 += hw;
                h01 += hw * lk;
                h11 += hw * lk * lk;
                if (use_tau) {
                    g2 += gw * lk2;
                    h02 += hw * lk2;
                    h12 += hw * lk2 * lk;
                    h22 += hw * lk2 * lk2;
                }
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double lk2 = lk2_at(k);
                const double qk = qp[k];
                const double wk = wnp[k];
                const double c3k = c3_at(k);
                double d = v0 + v1 * lk + (use_tau ? v2 * lk2 : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double inv = 1.0 / d;
                const double inv2 = inv * inv;
                const double qd = qk * inv;
                const double inv_den = 1.0 / (c3k + qd);
                f0 += wk * (std::log(d) + 4.0 * std::log1p(qd / c3k));
                const double gw = wk * inv * (1.0 - 4.0 * qd * inv_den);
                double hw = wk * inv2 * (4.0 * qd * (2.0 * c3k + qd) * (inv_den * inv_den) - 1.0);
                if (use_fi && hw < 1e-14) hw = 1e-14;
                g0 += gw;
                g1 += gw * lk;
                h00 += hw;
                h01 += hw * lk;
                h11 += hw * lk * lk;
                if (use_tau) {
                    g2 += gw * lk2;
                    h02 += hw * lk2;
                    h12 += hw * lk2 * lk;
                    h22 += hw * lk2 * lk2;
                }
            }
        }
        if (has_null) {
            const double d0 = (v0 > 1e-12) ? v0 : 1e-12;
            const double inv0 = 1.0 / d0;
            const double inv02 = inv0 * inv0;
            f0 += w0_n * (std::log(d0) + q0_n * inv0);
            g0 += w0_n * (inv0 - q0_n * inv02);
            h00 += use_fi ? (w0_n * inv02) : (w0_n * (2.0 * q0_n * inv0 - 1.0) * inv02);
        }
        f0_out = f0;
        g_out[0] = g0; g_out[1] = g1; g_out[2] = g2; g_out[3] = 0.0;
        H_out[0][0] = h00; H_out[0][1] = h01; H_out[0][2] = h02; H_out[0][3] = 0.0;
        H_out[1][0] = h01; H_out[1][1] = h11; H_out[1][2] = h12; H_out[1][3] = 0.0;
        H_out[2][0] = h02; H_out[2][1] = h12; H_out[2][2] = h22; H_out[2][3] = 0.0;
        H_out[3][0] = 0.0; H_out[3][1] = 0.0; H_out[3][2] = 0.0; H_out[3][3] = 0.0;
    }

    bool run_newton_3(double a0_in, double a1_in, double t2_in, bool use_tau,
                      double out_x[3], double& out_f) const {
        double a0 = std::max(a0_in, 0.0);
        double a1 = std::max(a1_in, 1.0);
        double t2 = use_tau ? std::max(t2_in, 0.0) : 0.0;
        double f0 = ob3(a0, a1, t2, use_tau);
        double g[4] = {0.0, 0.0, 0.0, 0.0};
        double H[4][4];
        int32_t free_idx[4];
        int32_t nf = 0;

        for (int iter = 0; iter < 25; ++iter) {
            ev3(a0, a1, t2, use_tau, false, f0, g, H);
            nf = 0;
            if (a0 > 1e-13 || g[0] < 0.0) free_idx[nf++] = 0;
            if (a1 > 1.0 + 1e-13 || g[1] < 0.0) free_idx[nf++] = 1;
            if (use_tau && (t2 > 1e-13 || g[2] < 0.0)) free_idx[nf++] = 2;
            double max_g = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                const double ag = std::abs(g[free_idx[i]]);
                if (ag > max_g) max_g = ag;
            }
            if (nf == 0 || max_g < 1e-12) break;

            double sf[4];
            bool ok = solve_spd_small(H, g, free_idx, nf, sf);
            if (ok) {
                double dir = 0.0;
                for (int32_t i = 0; i < nf; ++i) dir += g[free_idx[i]] * sf[i];
                if (dir >= 0.0) ok = false;
            }
            if (!ok) {
                double f_tmp, g_tmp[4], H_fi[4][4];
                ev3(a0, a1, t2, use_tau, true, f_tmp, g_tmp, H_fi);
                if (!solve_spd_small(H_fi, g, free_idx, nf, sf)) break;
            }
            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                if (free_idx[i] == 0) s0 = sf[i];
                else if (free_idx[i] == 1) s1 = sf[i];
                else s2 = sf[i];
            }
            double alpha = 1.0;
            bool accepted = false;
            while (alpha > 1e-8) {
                const double n0 = std::max(a0 + alpha * s0, 0.0);
                const double n1 = std::max(a1 + alpha * s1, 1.0);
                const double n2 = use_tau ? std::max(t2 + alpha * s2, 0.0) : 0.0;
                const double fn = ob3(n0, n1, n2, use_tau);
                const double step_m = std::max({std::abs(n0 - a0), std::abs(n1 - a1), std::abs(n2 - t2)});
                if (fn <= f0 - 1e-15 || (fn <= f0 + 1e-14 * std::max(1.0, std::abs(f0)) && step_m < 1e-7)) {
                    a0 = n0; a1 = n1; t2 = n2; f0 = fn;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        double max_g = 0.0;
        for (int32_t i = 0; i < nf; ++i) {
            const double ag = std::abs(g[free_idx[i]]);
            if (ag > max_g) max_g = ag;
        }
        out_x[0] = a0; out_x[1] = a1; out_x[2] = t2;
        out_f = f0;
        // Return false if L-BFGS-B fallback is needed in Python
        return !(nf > 0 && max_g >= 1e-10);
    }

    bool solve_3_mode(bool use_tau, bool has_warm, const double warm3[3],
                      double out_x[3], double& out_f) const {
        if (has_warm) {
            return run_newton_3(warm3[0], warm3[1], use_tau ? warm3[2] : 0.0, use_tau, out_x, out_f);
        }
        const double t0_init = has_null ? std::max(q0_n, 1e-6) : 1e-3;
        double t0 = t0_init, t1 = 1.0, t2 = use_tau ? 1e-4 : 0.0;
        for (int it = 0; it < 5; ++it) {
            double num0 = 0.0, den0 = 0.0, num1 = 0.0, den1 = 0.0, num2 = 0.0, den2 = 0.0;
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double lk2 = lk2_at(k);
                const double qk = qp[k];
                const double wk = wnp[k];
                double d = t0 + t1 * lk + (use_tau ? t2 * lk2 : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double inv = 1.0 / d;
                const double inv2 = inv * inv;
                const double wnum = robust ? (wk * qk * (4.0 / (c3_at(k) + qk * inv)) * inv2) : (wk * qk * inv2);
                const double wden = wk * inv;
                num0 += wnum; den0 += wden;
                num1 += wnum * lk; den1 += wden * lk;
                if (use_tau) {
                    num2 += wnum * lk2; den2 += wden * lk2;
                }
            }
            if (has_null) {
                const double d0 = std::max(t0, 1e-12);
                const double inv0 = 1.0 / d0;
                num0 += w0_n * q0_n * inv0 * inv0;
                den0 += w0_n * inv0;
            }
            t0 *= std::sqrt(std::max(num0, 0.0) / std::max(den0, 1e-18));
            t1 *= std::sqrt(std::max(num1, 0.0) / std::max(den1, 1e-18));
            if (t1 < 1.0) t1 = 1.0;
            if (use_tau) {
                t2 *= std::sqrt(std::max(num2, 0.0) / std::max(den2, 1e-18));
            }
        }
        if (!run_newton_3(t0, t1, t2, use_tau, out_x, out_f)) return false;
        if (use_tau) {
            double num_m = 0.0, den_m = 0.0;
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                num_m += wnp[k] * (qp[k] - lk);
                den_m += wnp[k] * lk2_at(k);
            }
            const double mom_t2 = std::max(0.0, num_m) / std::max(1e-12, den_m);
            const double t2_b = std::max(0.05, std::min(10.0, mom_t2));
            double xb[3], fb;
            if (!run_newton_3(t0_init, 1.0, t2_b, true, xb, fb)) return false;
            if (fb < out_f) {
                out_x[0] = xb[0]; out_x[1] = xb[1]; out_x[2] = xb[2];
                out_f = fb;
            }
        }
        return true;
    }

    double ob4(double v0, double v1, double v2, double v3, bool use_tau) const {
        double c, dc;
        cap(v0, c, dc);
        const double v1c = v1 * c;
        double f0 = 0.0;
        if (!robust) {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double rb = res_at(k);
                double d = v0 + v2 * (lk + v1c * rb) + (use_tau ? v3 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                f0 += wnp[k] * (std::log(d) + qp[k] / d);
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double rb = res_at(k);
                double d = v0 + v2 * (lk + v1c * rb) + (use_tau ? v3 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double c3k = c3_at(k);
                f0 += wnp[k] * (std::log(d) + 4.0 * std::log1p(qp[k] / (c3k * d)));
            }
        }
        if (has_null) {
            const double d0 = (v0 > 1e-12) ? v0 : 1e-12;
            f0 += w0_n * (std::log(d0) + q0_n / d0);
        }
        return f0;
    }

    void ev4(double v0, double v1, double v2, double v3, bool use_tau, bool use_fi,
             double& f0_out, double g_out[4], double H_out[4][4]) const {
        double c, dc;
        cap(v0, c, dc);
        const double v1c = v1 * c;
        const double v2v1dc = v2 * v1 * dc;
        const double v2c = v2 * c;
        double f0 = 0.0;
        double g0 = 0.0, g1 = 0.0, g2 = 0.0, g3 = 0.0;
        double h00 = 0.0, h01 = 0.0, h02 = 0.0, h03 = 0.0;
        double h11 = 0.0, h12 = 0.0, h13 = 0.0;
        double h22 = 0.0, h23 = 0.0, h33 = 0.0;
        for (int32_t k = 0; k < m; ++k) {
            const double lk = lp[k];
            const double lk2 = lk2_at(k);
            const double rb = res_at(k);
            const double lg = lk + v1c * rb;
            const double qk = qp[k];
            const double wk = wnp[k];
            double d = v0 + v2 * lg + (use_tau ? v3 * lk2 : 0.0);
            if (d < 1e-12) d = 1e-12;
            const double inv = 1.0 / d;
            const double inv2 = inv * inv;
            double gw, hw;
            if (!robust) {
                f0 += wk * (std::log(d) + qk * inv);
                gw = wk * (inv - qk * inv2);
                hw = use_fi ? (wk * inv2) : (wk * (2.0 * qk * inv - 1.0) * inv2);
            } else {
                const double c3k = c3_at(k);
                const double qd = qk * inv;
                const double inv_den = 1.0 / (c3k + qd);
                f0 += wk * (std::log(d) + 4.0 * std::log1p(qd / c3k));
                gw = wk * inv * (1.0 - 4.0 * qd * inv_den);
                hw = wk * inv2 * (4.0 * qd * (2.0 * c3k + qd) * (inv_den * inv_den) - 1.0);
                if (use_fi && hw < 1e-14) hw = 1e-14;
            }
            const double j0 = 1.0 + v2v1dc * rb;
            const double j1 = v2c * rb;
            const double j2 = lg;
            g0 += gw * j0;
            g1 += gw * j1;
            g2 += gw * j2;
            const double hw0 = hw * j0;
            const double hw1 = hw * j1;
            const double hw2 = hw * j2;
            h00 += hw0 * j0;
            h01 += hw0 * j1;
            h02 += hw0 * j2;
            h11 += hw1 * j1;
            h12 += hw1 * j2;
            h22 += hw2 * j2;
            if (use_tau) {
                g3 += gw * lk2;
                h03 += hw0 * lk2;
                h13 += hw1 * lk2;
                h23 += hw2 * lk2;
                h33 += hw * lk2 * lk2;
            }
        }
        if (has_null) {
            const double d0 = (v0 > 1e-12) ? v0 : 1e-12;
            const double inv0 = 1.0 / d0;
            const double inv02 = inv0 * inv0;
            f0 += w0_n * (std::log(d0) + q0_n * inv0);
            g0 += w0_n * (inv0 - q0_n * inv02);
            h00 += use_fi ? (w0_n * inv02) : (w0_n * (2.0 * q0_n * inv0 - 1.0) * inv02);
        }
        f0_out = f0;
        g_out[0] = g0; g_out[1] = g1; g_out[2] = g2; g_out[3] = g3;
        H_out[0][0] = h00; H_out[0][1] = h01; H_out[0][2] = h02; H_out[0][3] = h03;
        H_out[1][0] = h01; H_out[1][1] = h11; H_out[1][2] = h12; H_out[1][3] = h13;
        H_out[2][0] = h02; H_out[2][1] = h12; H_out[2][2] = h22; H_out[2][3] = h23;
        H_out[3][0] = h03; H_out[3][1] = h13; H_out[3][2] = h23; H_out[3][3] = h33;
    }

    bool fit_4_mode(bool use_tau, bool has_warm, const double warm3[3],
                    double out_th[4], double& out_f) const {
        double x3[3], f3;
        if (!solve_3_mode(use_tau, has_warm, warm3, x3, f3)) return false;
        const double a0_3 = x3[0], a1_3 = x3[1], t2_3 = use_tau ? x3[2] : 0.0;
        double c3_val, dc3_unused;
        cap(a0_3, c3_val, dc3_unused);
        if (c3_val <= 1e-6) {
            out_th[0] = a0_3; out_th[1] = 0.0; out_th[2] = a1_3; out_th[3] = t2_3;
            out_f = f3;
            return true;
        }
        double dir_res = 0.0;
        const double sc_res = a1_3 * c3_val;
        for (int32_t k = 0; k < m; ++k) {
            const double lk = lp[k];
            const double qk = qp[k];
            const double wk = wnp[k];
            double d3 = a0_3 + a1_3 * lk + (use_tau ? t2_3 * lk2_at(k) : 0.0);
            if (d3 < 1e-12) d3 = 1e-12;
            const double inv3 = 1.0 / d3;
            double gw3;
            if (!robust) {
                gw3 = wk * (inv3 - qk * inv3 * inv3);
            } else {
                const double qd3 = qk * inv3;
                gw3 = wk * inv3 * (1.0 - 4.0 * qd3 / (c3_at(k) + qd3));
            }
            dir_res += gw3 * (sc_res * res_at(k));
        }
        if (dir_res >= 0.0) {
            out_th[0] = a0_3; out_th[1] = 0.0; out_th[2] = a1_3; out_th[3] = t2_3;
            out_f = f3;
            return true;
        }

        double v0 = std::max(a0_3, 0.0);
        double v1 = 0.5;
        double v2 = std::max(a1_3, 1.0);
        double v3 = use_tau ? std::max(t2_3, 0.0) : 0.0;
        double f0 = ob4(v0, v1, v2, v3, use_tau);
        double g[4] = {0.0, 0.0, 0.0, 0.0};
        double H[4][4];
        int32_t free_idx[4];
        int32_t nf = 0;

        for (int iter = 0; iter < 30; ++iter) {
            ev4(v0, v1, v2, v3, use_tau, false, f0, g, H);
            nf = 0;
            if (v0 > 1e-13 || g[0] < 0.0) free_idx[nf++] = 0;
            if ((v1 > 1e-13 || g[1] < 0.0) && (v1 < 1.0 - 1e-13 || g[1] > 0.0)) free_idx[nf++] = 1;
            if (v2 > 1.0 + 1e-13 || g[2] < 0.0) free_idx[nf++] = 2;
            if (use_tau && (v3 > 1e-13 || g[3] < 0.0)) free_idx[nf++] = 3;
            double max_g = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                const double ag = std::abs(g[free_idx[i]]);
                if (ag > max_g) max_g = ag;
            }
            if (nf == 0 || max_g < 1e-12) break;

            double sf[4];
            bool ok = solve_spd_small(H, g, free_idx, nf, sf);
            if (ok) {
                double dir = 0.0;
                for (int32_t i = 0; i < nf; ++i) dir += g[free_idx[i]] * sf[i];
                if (dir >= 0.0) ok = false;
            }
            if (!ok) {
                double f_tmp, g_tmp[4], H_fi[4][4];
                ev4(v0, v1, v2, v3, use_tau, true, f_tmp, g_tmp, H_fi);
                if (!solve_spd_small(H_fi, g, free_idx, nf, sf)) break;
            }
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                if (free_idx[i] == 0) s0 = sf[i];
                else if (free_idx[i] == 1) s1 = sf[i];
                else if (free_idx[i] == 2) s2 = sf[i];
                else s3 = sf[i];
            }
            double alpha = 1.0;
            bool accepted = false;
            while (alpha > 1e-8) {
                const double n0 = std::max(v0 + alpha * s0, 0.0);
                const double n1 = std::min(1.0, std::max(v1 + alpha * s1, 0.0));
                const double n2 = std::max(v2 + alpha * s2, 1.0);
                const double n3 = use_tau ? std::max(v3 + alpha * s3, 0.0) : 0.0;
                const double fn = ob4(n0, n1, n2, n3, use_tau);
                const double step_m = std::max({std::abs(n0 - v0), std::abs(n1 - v1), std::abs(n2 - v2), std::abs(n3 - v3)});
                if (fn <= f0 - 1e-15 || (fn <= f0 + 1e-14 * std::max(1.0, std::abs(f0)) && step_m < 1e-7)) {
                    v0 = n0; v1 = n1; v2 = n2; v3 = n3; f0 = fn;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        double max_g = 0.0;
        for (int32_t i = 0; i < nf; ++i) {
            const double ag = std::abs(g[free_idx[i]]);
            if (ag > max_g) max_g = ag;
        }
        if (nf > 0 && max_g >= 1e-10) return false;
        if (f3 <= f0) {
            out_th[0] = a0_3; out_th[1] = 0.0; out_th[2] = a1_3; out_th[3] = t2_3;
            out_f = f3;
            return true;
        }
        double c_f, dc_unused;
        cap(v0, c_f, dc_unused);
        out_th[0] = v0; out_th[1] = v1 * c_f * v2; out_th[2] = v2; out_th[3] = v3;
        out_f = f0;
        return true;
    }

    double ob_n0(double v1, double v2, bool use_tau) const {
        double f0 = 0.0;
        if (!robust) {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                double d = v1 * lk + (use_tau ? v2 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                f0 += wnp[k] * (std::log(d) + qp[k] / d);
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                double d = v1 * lk + (use_tau ? v2 * lk2_at(k) : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double c3k = c3_at(k);
                f0 += wnp[k] * (std::log(d) + 4.0 * std::log1p(qp[k] / (c3k * d)));
            }
        }
        return f0;
    }

    void ev_n0(double v1, double v2, bool use_tau, bool use_fi,
               double& f0_out, double g_out[4], double H_out[4][4]) const {
        double f0 = 0.0;
        double g1 = 0.0, g2 = 0.0;
        double h11 = 0.0, h12 = 0.0, h22 = 0.0;
        if (!robust) {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double lk2 = lk2_at(k);
                const double qk = qp[k];
                const double wk = wnp[k];
                double d = v1 * lk + (use_tau ? v2 * lk2 : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double inv = 1.0 / d;
                const double inv2 = inv * inv;
                f0 += wk * (std::log(d) + qk * inv);
                const double gw = wk * (inv - qk * inv2);
                const double hw = use_fi ? (wk * inv2) : (wk * (2.0 * qk * inv - 1.0) * inv2);
                g1 += gw * lk;
                h11 += hw * lk * lk;
                if (use_tau) {
                    g2 += gw * lk2;
                    h12 += hw * lk2 * lk;
                    h22 += hw * lk2 * lk2;
                }
            }
        } else {
            for (int32_t k = 0; k < m; ++k) {
                const double lk = lp[k];
                const double lk2 = lk2_at(k);
                const double qk = qp[k];
                const double wk = wnp[k];
                const double c3k = c3_at(k);
                double d = v1 * lk + (use_tau ? v2 * lk2 : 0.0);
                if (d < 1e-12) d = 1e-12;
                const double inv = 1.0 / d;
                const double inv2 = inv * inv;
                const double qd = qk * inv;
                const double inv_den = 1.0 / (c3k + qd);
                f0 += wk * (std::log(d) + 4.0 * std::log1p(qd / c3k));
                const double gw = wk * inv * (1.0 - 4.0 * qd * inv_den);
                double hw = wk * inv2 * (4.0 * qd * (2.0 * c3k + qd) * (inv_den * inv_den) - 1.0);
                if (use_fi && hw < 1e-14) hw = 1e-14;
                g1 += gw * lk;
                h11 += hw * lk * lk;
                if (use_tau) {
                    g2 += gw * lk2;
                    h12 += hw * lk2 * lk;
                    h22 += hw * lk2 * lk2;
                }
            }
        }
        f0_out = f0;
        g_out[0] = g1; g_out[1] = g2; g_out[2] = 0.0; g_out[3] = 0.0;
        H_out[0][0] = h11; H_out[0][1] = h12; H_out[0][2] = 0.0; H_out[0][3] = 0.0;
        H_out[1][0] = h12; H_out[1][1] = h22; H_out[1][2] = 0.0; H_out[1][3] = 0.0;
        H_out[2][0] = 0.0; H_out[2][1] = 0.0; H_out[2][2] = 0.0; H_out[2][3] = 0.0;
        H_out[3][0] = 0.0; H_out[3][1] = 0.0; H_out[3][2] = 0.0; H_out[3][3] = 0.0;
    }

    bool solve_no_a0(double a1_init, double t2_init, bool use_tau,
                     double& a1_out, double& t2_out, double& f_out) const {
        double a1 = std::max(a1_init, 1.0);
        double t2 = use_tau ? std::max(t2_init, 0.0) : 0.0;
        double f_cur = ob_n0(a1, t2, use_tau);
        double g[4] = {0.0, 0.0, 0.0, 0.0};
        double H[4][4];
        int32_t free_idx[4];
        int32_t nf = 0;

        for (int iter = 0; iter < 25; ++iter) {
            ev_n0(a1, t2, use_tau, false, f_cur, g, H);
            nf = 0;
            if (a1 > 1.0 + 1e-13 || g[0] < 0.0) free_idx[nf++] = 0;
            if (use_tau && (t2 > 1e-13 || g[1] < 0.0)) free_idx[nf++] = 1;
            double max_g = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                const double ag = std::abs(g[free_idx[i]]);
                if (ag > max_g) max_g = ag;
            }
            if (nf == 0 || max_g < 1e-12) break;

            double sf[4];
            bool ok = solve_spd_small(H, g, free_idx, nf, sf);
            if (ok) {
                double dir = 0.0;
                for (int32_t i = 0; i < nf; ++i) dir += g[free_idx[i]] * sf[i];
                if (dir >= 0.0) ok = false;
            }
            if (!ok) {
                double f_tmp, g_tmp[4], H_fi[4][4];
                ev_n0(a1, t2, use_tau, true, f_tmp, g_tmp, H_fi);
                if (!solve_spd_small(H_fi, g, free_idx, nf, sf)) break;
            }
            double s1 = 0.0, s2 = 0.0;
            for (int32_t i = 0; i < nf; ++i) {
                if (free_idx[i] == 0) s1 = sf[i];
                else s2 = sf[i];
            }
            double alpha = 1.0;
            bool accepted = false;
            while (alpha > 1e-8) {
                const double n1 = std::max(a1 + alpha * s1, 1.0);
                const double n2 = use_tau ? std::max(t2 + alpha * s2, 0.0) : 0.0;
                const double fn = ob_n0(n1, n2, use_tau);
                const double step_m = std::max(std::abs(n1 - a1), std::abs(n2 - t2));
                if (fn <= f_cur - 1e-15 || (fn <= f_cur + 1e-14 * std::max(1.0, std::abs(f_cur)) && step_m < 1e-7)) {
                    a1 = n1; t2 = n2; f_cur = fn;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        double max_g = 0.0;
        for (int32_t i = 0; i < nf; ++i) {
            const double ag = std::abs(g[free_idx[i]]);
            if (ag > max_g) max_g = ag;
        }
        a1_out = a1;
        t2_out = t2;
        f_out = f_cur;
        return !(nf > 0 && max_g >= 1e-10);
    }

    void solve_base_tau(double t2_init, double& t2_out, double& f_out) const {
        double t2 = std::max(t2_init, 0.0);
        auto ob0 = [&](double v2) -> double {
            double f0 = 0.0;
            if (!robust) {
                for (int32_t k = 0; k < m; ++k) {
                    const double lk = lp[k];
                    double d = lk + v2 * lk2_at(k);
                    if (d < 1e-12) d = 1e-12;
                    f0 += wnp[k] * (std::log(d) + qp[k] / d);
                }
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    const double lk = lp[k];
                    double d = lk + v2 * lk2_at(k);
                    if (d < 1e-12) d = 1e-12;
                    const double c3k = c3_at(k);
                    f0 += wnp[k] * (std::log(d) + 4.0 * std::log1p(qp[k] / (c3k * d)));
                }
            }
            return f0;
        };

        double f_cur = ob0(t2);
        for (int iter = 0; iter < 25; ++iter) {
            double g_s = 0.0;
            double h_s = 0.0;
            double h_fi = 0.0;
            if (!robust) {
                for (int32_t k = 0; k < m; ++k) {
                    const double lk = lp[k];
                    const double lk2 = lk2_at(k);
                    const double lk4 = lk2 * lk2;
                    const double qk = qp[k];
                    const double wk = wnp[k];
                    double d = lk + t2 * lk2;
                    if (d < 1e-12) d = 1e-12;
                    const double inv = 1.0 / d;
                    const double inv2 = inv * inv;
                    const double gw = wk * (inv - qk * inv2);
                    const double hw = wk * (2.0 * qk * inv - 1.0) * inv2;
                    g_s += gw * lk2;
                    h_s += hw * lk4;
                    h_fi += (wk * inv2) * lk4;
                }
            } else {
                for (int32_t k = 0; k < m; ++k) {
                    const double lk = lp[k];
                    const double lk2 = lk2_at(k);
                    const double lk4 = lk2 * lk2;
                    const double qk = qp[k];
                    const double wk = wnp[k];
                    const double c3k = c3_at(k);
                    double d = lk + t2 * lk2;
                    if (d < 1e-12) d = 1e-12;
                    const double inv = 1.0 / d;
                    const double inv2 = inv * inv;
                    const double qd = qk * inv;
                    const double inv_den = 1.0 / (c3k + qd);
                    const double gw = wk * inv * (1.0 - 4.0 * qd * inv_den);
                    const double hw = wk * inv2 * (4.0 * qd * (2.0 * c3k + qd) * (inv_den * inv_den) - 1.0);
                    g_s += gw * lk2;
                    h_s += hw * lk4;
                    h_fi += std::max(hw, 1e-14) * lk4;
                }
            }
            if ((t2 <= 1e-13 && g_s >= 0.0) || std::abs(g_s) < 1e-12) break;
            if (h_s <= 1e-14) h_s = h_fi;
            if (h_s <= 1e-18) break;
            const double step = -g_s / h_s;
            double alpha = 1.0;
            bool accepted = false;
            while (alpha > 1e-8) {
                const double n2 = std::max(t2 + alpha * step, 0.0);
                const double fn = ob0(n2);
                if (fn <= f_cur - 1e-15 || (fn <= f_cur + 1e-14 * std::max(1.0, std::abs(f_cur)) && std::abs(n2 - t2) < 1e-7)) {
                    t2 = n2;
                    f_cur = fn;
                    accepted = true;
                    break;
                }
                alpha *= 0.5;
            }
            if (!accepted) break;
        }
        t2_out = t2;
        f_out = f_cur;
    }

    bool apply_identifiability_shrink(double th[4], double f_full, double w_tot, bool use_tau, bool use_res) const {
        if (m == 0) {
            return true;
        }
        if (has_null) {
            const double a0_f = th[0];
            const double ar_f = th[1];
            const double a1_f = th[2];
            const double t2_f = use_tau ? th[3] : 0.0;
            double w_pos_frac = 0.0;
            for (int32_t k = 0; k < m; ++k) w_pos_frac += wnp[k];
            if (w_pos_frac <= 0.0) {
                return true;
            }
            const double inv_wpf = 1.0 / w_pos_frac;
            const double w_pos = w_tot * w_pos_frac;
            double mr = 0.0, er2 = 0.0, m2 = 0.0, e22 = 0.0;
            for (int32_t k = 0; k < m; ++k) {
                const double uk = wnp[k] * inv_wpf;
                const double inv_lk = 1.0 / std::max(lp[k], 1e-30);
                const double vr = res_at(k) * inv_lk;
                const double v2 = lk2_at(k) * inv_lk;
                mr += uk * vr;
                er2 += uk * vr * vr;
                m2 += uk * v2;
                e22 += uk * v2 * v2;
            }
            double vr_var = 0.0, v2_var = 0.0, cov_r2 = 0.0;
            for (int32_t k = 0; k < m; ++k) {
                const double uk = wnp[k] * inv_wpf;
                const double inv_lk = 1.0 / std::max(lp[k], 1e-30);
                const double dr = res_at(k) * inv_lk - mr;
                const double d2 = lk2_at(k) * inv_lk - m2;
                vr_var += uk * dr * dr;
                v2_var += uk * d2 * d2;
                cov_r2 += uk * dr * d2;
            }
            const double orth_res = (er2 > 1e-30) ? (vr_var / er2) : 0.0;
            const double orth_tau1 = (e22 > 1e-30) ? (v2_var / e22) : 0.0;
            double orth_tau = orth_tau1;
            if (use_res) {
                double c_a0, dc_unused;
                cap(a0_f, c_a0, dc_unused);
                double orth_tau1r = 0.0;
                if (vr_var > 1e-30 && e22 > 1e-30) {
                    const double v2_cond = std::max(0.0, v2_var - (cov_r2 * cov_r2) / vr_var);
                    orth_tau1r = v2_cond / e22;
                }
                orth_tau = (1.0 - c_a0) * orth_tau1 + c_a0 * orth_tau1r;
            }
            const double w_res = use_res ? (-std::expm1(-0.5 * w_pos * orth_res)) : 0.0;
            const double w_tau = use_tau ? (-std::expm1(-0.5 * w_pos * orth_tau)) : 0.0;
            if ((!use_res || w_res >= 1.0) && (!use_tau || w_tau >= 1.0)) {
                return true;
            }
            double dummy_w[3] = {0.0, 0.0, 0.0};
            double x3_0[3], f0;
            if (!solve_3_mode(false, false, dummy_w, x3_0, f0)) return false;
            const double a0_0 = x3_0[0];
            const double a1_0 = x3_0[1];
            if (!use_tau) {
                th[0] = (1.0 - w_res) * a0_0 + w_res * a0_f;
                th[1] = w_res * ar_f;
                th[2] = (1.0 - w_res) * a1_0 + w_res * a1_f;
                return true;
            }
            double a0_01 = a0_0, ar_01 = 0.0, a1_01 = a1_0;
            if (use_res && w_res > 0.0) {
                double out1[4], f1_tmp;
                double w3[3] = {a0_0, a1_0, 0.0};
                if (!fit_4_mode(false, true, w3, out1, f1_tmp)) return false;
                if (out1[1] > 0.0) {
                    a0_01 = (1.0 - w_res) * a0_0 + w_res * out1[0];
                    ar_01 = w_res * out1[1];
                    a1_01 = (1.0 - w_res) * a1_0 + w_res * out1[2];
                }
            }
            double th_t[4] = {a0_f, ar_f, a1_f, t2_f};
            if (use_res) {
                double x3_t[3], ft;
                if (!solve_3_mode(true, false, dummy_w, x3_t, ft)) return false;
                th_t[0] = (1.0 - w_res) * x3_t[0] + w_res * a0_f;
                th_t[1] = w_res * ar_f;
                th_t[2] = (1.0 - w_res) * x3_t[1] + w_res * a1_f;
                th_t[3] = (1.0 - w_res) * x3_t[2] + w_res * t2_f;
            }
            th[0] = (1.0 - w_tau) * a0_01 + w_tau * th_t[0];
            th[1] = (1.0 - w_tau) * ar_01 + w_tau * th_t[1];
            th[2] = (1.0 - w_tau) * a1_01 + w_tau * th_t[2];
            th[3] = w_tau * th_t[3];
            return true;
        }
        const double a0_f = th[0];
        const double ar_f = th[1];
        const double a1_f = th[2];
        const double t2_f = use_tau ? th[3] : 0.0;
        if (a0_f <= 0.0 && (!use_tau || a1_f <= 1.0)) {
            return true;
        }
        double a1_1 = a1_f, t2_1 = t2_f, f1 = f_full;
        double wa0 = 0.0;
        if (a0_f > 0.0) {
            if (!solve_no_a0(a1_f, t2_f + a0_f, use_tau, a1_1, t2_1, f1)) return false;
            if (use_tau) {
                double a1_1b, t2_1b, f1b;
                if (!solve_no_a0(a1_f + a0_f, t2_f, true, a1_1b, t2_1b, f1b)) return false;
                if (f1b < f1) {
                    a1_1 = a1_1b; t2_1 = t2_1b; f1 = f1b;
                }
            }
            const double lr_a0 = std::max(0.0, w_tot * (f1 - f_full));
            wa0 = -std::expm1(-0.5 * lr_a0);
        }
        double a1_01 = a1_1;
        double t2_01 = t2_1;
        if (use_tau && a1_1 > 1.0) {
            double t2_0, f0;
            solve_base_tau(t2_1 + std::max(0.0, a1_1 - 1.0), t2_0, f0);
            const double lr_a1 = std::max(0.0, w_tot * (f0 - f1));
            const double wa1 = -std::expm1(-0.5 * lr_a1);
            a1_01 = (1.0 - wa1) * 1.0 + wa1 * a1_1;
            t2_01 = (1.0 - wa1) * t2_0 + wa1 * t2_1;
        }
        th[0] = wa0 * a0_f;
        th[1] = wa0 * ar_f;
        th[2] = (1.0 - wa0) * a1_01 + wa0 * a1_f;
        if (use_tau) {
            th[3] = (1.0 - wa0) * t2_01 + wa0 * t2_f;
        }
        return true;
    }
};


// Implicit QL tridiagonal eigensolver tracking ONLY the first row z[0..m-1] of eigenvectors
// (exact Golub-Welsch Gauss quadrature nodes d[0..m-1] and weights z[r]^2, O(m^2) flops).
static void tql_first_row(int32_t m, double* d, double* e, double* z) {
    if (m <= 0) return;
    for (int32_t i = 0; i < m; ++i) {
        z[i] = (i == 0) ? 1.0 : 0.0;
    }
    if (m == 1) return;
    e[m - 1] = 0.0;
    const double eps = std::numeric_limits<double>::epsilon();
    for (int32_t l = 0; l < m; ++l) {
        int32_t iter = 0;
        while (true) {
            int32_t m_idx = l;
            for (; m_idx < m - 1; ++m_idx) {
                const double dd = std::abs(d[m_idx]) + std::abs(d[m_idx + 1]);
                if (std::abs(e[m_idx]) <= eps * dd || std::abs(e[m_idx]) <= 1e-300) {
                    break;
                }
            }
            if (m_idx == l) break;
            if (++iter > 40) break;
            double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
            double r = std::hypot(g, 1.0);
            g = d[m_idx] - d[l] + e[l] / (g + std::copysign(r, g));
            double s = 1.0, c = 1.0, p = 0.0;
            bool broke_early = false;
            for (int32_t i = m_idx - 1; i >= l; --i) {
                const double f = s * e[i];
                const double b = c * e[i];
                r = std::hypot(f, g);
                e[i + 1] = r;
                if (r == 0.0) {
                    d[i + 1] -= p;
                    e[m_idx] = 0.0;
                    broke_early = true;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1] = g + p;
                g = c * r - b;
                const double zi1 = z[i + 1];
                const double zi = z[i];
                z[i + 1] = s * zi + c * zi1;
                z[i] = c * zi - s * zi1;
            }
            if (broke_early) continue;
            d[l] -= p;
            e[l] = g;
            e[m_idx] = 0.0;
        }
    }
    // Convert to non-negative normalized weights and sort ascending by d
    double wsum = 0.0;
    for (int32_t i = 0; i < m; ++i) {
        z[i] = z[i] * z[i];
        wsum += z[i];
    }
    if (wsum > 0.0) {
        const double inv_w = 1.0 / wsum;
        for (int32_t i = 0; i < m; ++i) {
            z[i] *= inv_w;
        }
    }
    for (int32_t i = 1; i < m; ++i) {
        const double dk = d[i];
        const double wk = z[i];
        int32_t j = i - 1;
        while (j >= 0 && d[j] > dk) {
            d[j + 1] = d[j];
            z[j + 1] = z[j];
            --j;
        }
        d[j + 1] = dk;
        z[j + 1] = wk;
    }
}



}  // namespace

extern "C" {

// Exact vectorized SER marginal log-BF objective across a prior-variance grid v_grid[0..G-1].
// Parallelized strictly over disjoint grid indices g in [0, G). Single log1p pass per (g, j).
void apsidal_ser_grid_f64(
    const double* a,
    const double* z2,
    const double* lp,
    int32_t m,
    const double* v_grid,
    int32_t G,
    double lp_norm,
    double* out_obj,
    int32_t n_threads
) {
    if (m <= 0 || G <= 0) {
        return;
    }
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel num_threads(nt) if(nt > 1 && G >= 4)
#else
    (void)n_threads;
#endif
    {
        double stack_buf[2048];
        std::vector<double> heap_buf;
        double* buf = stack_buf;
        if (m > 2048) {
            heap_buf.resize(static_cast<std::size_t>(m));
            buf = heap_buf.data();
        }
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t g = 0; g < G; ++g) {
            out_obj[g] = ser_grid_eval_one(a, z2, lp, m, v_grid[g], lp_norm, buf);
        }
    }
}

// Fused exact empirical-Bayes single-effect regression (coarse 25 + fine 13 log-grid + posterior).
// Disjoint OpenMP over grid indices guarantees bit-identity across 1t == Nt.
void apsidal_ser_step_f64(
    const double* __restrict__ a,
    const double* __restrict__ c,
    const double* __restrict__ log_pi,
    int32_t p,
    const double* __restrict__ u25,
    const double* __restrict__ u13,
    double* __restrict__ out_alpha,
    double* __restrict__ out_mu,
    double* __restrict__ out_mu2,
    double* __restrict__ out_lbf_var,
    double* __restrict__ out_lbf_model,
    double* __restrict__ out_v_opt,
    int32_t n_threads
) {
    if (p <= 0) {
        *out_lbf_model = 0.0;
        *out_v_opt = 0.0;
        return;
    }

    auto fill_null = [&]() {
        double mx = -std::numeric_limits<double>::infinity();
        for (int32_t j = 0; j < p; ++j) {
            if (log_pi[j] > mx) mx = log_pi[j];
        }
        if (!std::isfinite(mx)) {
            const double inv_p = 1.0 / static_cast<double>(p);
            for (int32_t j = 0; j < p; ++j) out_alpha[j] = inv_p;
        } else {
            double s = 0.0;
            for (int32_t j = 0; j < p; ++j) {
                const double ex = std::exp(log_pi[j] - mx);
                out_alpha[j] = ex;
                s += ex;
            }
            if (s <= 0.0 || !std::isfinite(s)) {
                const double inv_p = 1.0 / static_cast<double>(p);
                for (int32_t j = 0; j < p; ++j) out_alpha[j] = inv_p;
            } else {
                const double inv_s = 1.0 / s;
                for (int32_t j = 0; j < p; ++j) out_alpha[j] *= inv_s;
            }
        }
        for (int32_t j = 0; j < p; ++j) {
            out_mu[j] = 0.0;
            out_mu2[j] = 0.0;
            out_lbf_var[j] = 0.0;
        }
        *out_lbf_model = 0.0;
        *out_v_opt = 0.0;
    };

    // Stack-backed scratch for p <= 2048 (zero heap malloc on typical fine-mapping loci!)
    double a_s[2048], z2_s[2048], lp_s[2048];
    int32_t idx_s[2048];
    std::vector<double> a_h, z2_h, lp_h;
    std::vector<int32_t> idx_h;
    double* a_pos = a_s;
    double* z2_pos = z2_s;
    double* lp_pos = lp_s;
    int32_t* pos_idx = idx_s;
    if (p > 2048) {
        a_h.resize(static_cast<std::size_t>(p));
        z2_h.resize(static_cast<std::size_t>(p));
        lp_h.resize(static_cast<std::size_t>(p));
        idx_h.resize(static_cast<std::size_t>(p));
        a_pos = a_h.data();
        z2_pos = z2_h.data();
        lp_pos = lp_h.data();
        pos_idx = idx_h.data();
    }

    int32_t m = 0;
    double v_max = 0.0;
    double a_min_pos = std::numeric_limits<double>::infinity();
    double lp_mx = -std::numeric_limits<double>::infinity();
    for (int32_t j = 0; j < p; ++j) {
        const double aj = a[j];
        const double lpj = log_pi[j];
        if (aj > 1e-12 && std::isfinite(lpj) && lpj > -1e9) {
            const double cj = c[j];
            const double z2j = (cj * cj) / aj;
            const double vm = (z2j > 1.0) ? ((z2j - 1.0) / aj) : 0.0;
            if (vm > v_max) v_max = vm;
            if (aj < a_min_pos) a_min_pos = aj;
            if (lpj > lp_mx) lp_mx = lpj;
            a_pos[m] = aj;
            z2_pos[m] = z2j;
            lp_pos[m] = lpj;
            pos_idx[m] = j;
            ++m;
        }
    }
    if (m == 0 || v_max <= 1e-12) {
        fill_null();
        return;
    }

    double lp_acc = 0.0;
    for (int32_t j = 0; j < m; ++j) {
        lp_acc += std::exp(lp_pos[j] - lp_mx);
    }
    const double lp_norm = lp_mx + std::log(lp_acc);

    const double v_hi = std::max(v_max * 4.0, 1.0 / std::max(a_min_pos, 1e-6));
    const double v_lo = std::max(1e-6, v_hi * 1e-8);
    const double log_ratio = std::log(v_hi / v_lo);

    double v_grid[25];
    double obj_g[25];
    for (int32_t g = 0; g < 25; ++g) {
        v_grid[g] = v_lo * std::exp(u25[g] * log_ratio);
    }

    apsidal_ser_grid_f64(a_pos, z2_pos, lp_pos, m, v_grid, 25, lp_norm, obj_g, n_threads);

    int32_t best_i = 0;
    double best_obj = obj_g[0];
    for (int32_t g = 1; g < 25; ++g) {
        if (obj_g[g] > best_obj) {
            best_obj = obj_g[g];
            best_i = g;
        }
    }
    double best_v = v_grid[best_i];

    const int32_t lo_i = (best_i > 0) ? (best_i - 1) : 0;
    const int32_t hi_i = (best_i < 24) ? (best_i + 1) : 24;
    const double v_f0 = v_grid[lo_i];
    const double f_ratio = std::max(v_grid[hi_i] / v_f0, 1.0);
    const double log_fr = std::log(f_ratio);
    double v_fine[13];
    double obj_f[13];
    for (int32_t g = 0; g < 13; ++g) {
        v_fine[g] = v_f0 * std::exp(u13[g] * log_fr);
    }

    apsidal_ser_grid_f64(a_pos, z2_pos, lp_pos, m, v_fine, 13, lp_norm, obj_f, n_threads);

    int32_t bf_i = 0;
    double bf_obj = obj_f[0];
    for (int32_t g = 1; g < 13; ++g) {
        if (obj_f[g] > bf_obj) {
            bf_obj = obj_f[g];
            bf_i = g;
        }
    }
    if (bf_obj > best_obj) {
        best_obj = bf_obj;
        best_v = v_fine[bf_i];
    }

    if (best_obj <= 1e-10 || best_v <= 0.0) {
        fill_null();
        return;
    }

    for (int32_t j = 0; j < p; ++j) {
        out_lbf_var[j] = 0.0;
        out_mu[j] = 0.0;
        out_mu2[j] = 0.0;
        out_alpha[j] = 0.0;
    }

    double logit_mx = -std::numeric_limits<double>::infinity();
    for (int32_t t = 0; t < m; ++t) {
        const int32_t j = pos_idx[t];
        const double av = a_pos[t] * best_v;
        const double inv1p = 1.0 / (1.0 + av);
        const double lv = 0.5 * (-std::log1p(av) + z2_pos[t] * (av * inv1p));
        const double pv = best_v * inv1p;
        const double muj = pv * c[j];
        out_lbf_var[j] = lv;
        out_mu[j] = muj;
        out_mu2[j] = muj * muj + pv;
        const double lg = lp_pos[t] + lv;
        z2_pos[t] = lg;  // reuse z2_pos buffer to hold logit for active indices
        if (lg > logit_mx) logit_mx = lg;
    }

    if (!std::isfinite(logit_mx)) {
        const double inv_p = 1.0 / static_cast<double>(p);
        for (int32_t j = 0; j < p; ++j) out_alpha[j] = inv_p;
        *out_lbf_model = logit_mx - lp_norm;
        *out_v_opt = best_v;
        return;
    }

    double sum_ex = 0.0;
    for (int32_t t = 0; t < m; ++t) {
        const double ex = std::exp(z2_pos[t] - logit_mx);
        out_alpha[pos_idx[t]] = ex;
        sum_ex += ex;
    }
    if (sum_ex <= 0.0 || !std::isfinite(sum_ex)) {
        const double inv_p = 1.0 / static_cast<double>(p);
        for (int32_t j = 0; j < p; ++j) out_alpha[j] = inv_p;
    } else {
        const double inv_s = 1.0 / sum_ex;
        for (int32_t t = 0; t < m; ++t) {
            out_alpha[pos_idx[t]] *= inv_s;
        }
    }
    *out_lbf_model = (logit_mx + std::log(sum_ex)) - lp_norm;
    *out_v_opt = best_v;
}

// Fused CSR Chebyshev step:
//   out[i, j] = alpha * sum_{k=indptr[i]}^{indptr[i+1]-1} data[k] * T1[indices[k], j]
//               + beta * T1[i, j] + gamma * T0[i, j]
// Disjoint-row OpenMP parallelism guarantees exact 1t == Nt bit-identity.
void apsidal_csr_cheb_step_f64(
    const double* __restrict__ data,
    const int32_t* __restrict__ indices,
    const int32_t* __restrict__ indptr,
    int32_t n_rows,
    int32_t n_cols,
    const double* __restrict__ T1,
    const double* __restrict__ T0,
    double alpha,
    double beta,
    double gamma,
    double* __restrict__ out,
    int32_t n_threads
) {
    if (n_rows <= 0 || n_cols <= 0) {
        return;
    }
    const std::size_t nc = static_cast<std::size_t>(n_cols);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && n_rows >= 256)
#else
    (void)n_threads;
#endif
    for (int32_t i = 0; i < n_rows; ++i) {
        const int32_t p0 = indptr[i];
        const int32_t p1 = indptr[i + 1];
        double* __restrict__ out_i = out + static_cast<std::size_t>(i) * nc;
        for (std::size_t j = 0; j < nc; ++j) {
            out_i[j] = 0.0;
        }
        for (int32_t k = p0; k < p1; ++k) {
            const double val = data[k];
            const double* __restrict__ src = T1 + static_cast<std::size_t>(indices[k]) * nc;
            for (std::size_t j = 0; j < nc; ++j) {
                out_i[j] += val * src[j];
            }
        }
        if (gamma != 0.0) {
            const double* __restrict__ t1_i = T1 + static_cast<std::size_t>(i) * nc;
            const double* __restrict__ t0_i = T0 + static_cast<std::size_t>(i) * nc;
            for (std::size_t j = 0; j < nc; ++j) {
                out_i[j] = alpha * out_i[j] + beta * t1_i[j] + gamma * t0_i[j];
            }
        } else if (beta != 0.0) {
            const double* __restrict__ t1_i = T1 + static_cast<std::size_t>(i) * nc;
            for (std::size_t j = 0; j < nc; ++j) {
                out_i[j] = alpha * out_i[j] + beta * t1_i[j];
            }
        } else if (alpha != 1.0) {
            for (std::size_t j = 0; j < nc; ++j) {
                out_i[j] *= alpha;
            }
        }
    }
}

// Fused exact Itakura-Saito / Student-t3 spectral basis MLE (returns 0 on exact convergence,
// 1 if Python L-BFGS-B fallback should be invoked).
int32_t apsidal_matern32_pool_f64(
    const double* __restrict__ x_sorted,
    const double* __restrict__ f_in,
    int32_t m,
    int32_t n_cols,
    double inv_h,
    double* __restrict__ f_out,
    double* __restrict__ nu_out
) {
    if (m <= 0 || n_cols <= 0) return 0;
    const int32_t nc = n_cols;
    std::vector<double> s0l((size_t)m * nc, 0.0), s1l((size_t)m * nc, 0.0);
    std::vector<double> s0r((size_t)m * nc, 0.0), s1r((size_t)m * nc, 0.0);
    std::vector<double> q0l(m, 0.0), q1l(m, 0.0), q2l(m, 0.0);
    std::vector<double> q0r(m, 0.0), q1r(m, 0.0), q2r(m, 0.0);

    for (int32_t c = 0; c < nc; ++c) s0l[c] = f_in[c];
    q0l[0] = 1.0;
    for (int32_t i = 1; i < m; ++i) {
        const double dt = (x_sorted[i] - x_sorted[i - 1]) * inv_h;
        const double e = std::exp(-dt);
        const double e2 = e * e;
        const size_t cur = (size_t)i * nc;
        const size_t prv = (size_t)(i - 1) * nc;
        for (int32_t c = 0; c < nc; ++c) {
            s0l[cur + c] = e * s0l[prv + c] + f_in[cur + c];
            s1l[cur + c] = e * (s1l[prv + c] + dt * s0l[prv + c]);
        }
        q0l[i] = e2 * q0l[i - 1] + 1.0;
        q1l[i] = e2 * (q1l[i - 1] + dt * q0l[i - 1]);
        q2l[i] = e2 * (q2l[i - 1] + 2.0 * dt * q1l[i - 1] + dt * dt * q0l[i - 1]);
    }
    for (int32_t i = m - 2; i >= 0; --i) {
        const double dt = (x_sorted[i + 1] - x_sorted[i]) * inv_h;
        const double e = std::exp(-dt);
        const double e2 = e * e;
        const size_t cur = (size_t)i * nc;
        const size_t nxt = (size_t)(i + 1) * nc;
        for (int32_t c = 0; c < nc; ++c) {
            const double t0 = s0r[nxt + c] + f_in[nxt + c];
            s0r[cur + c] = e * t0;
            s1r[cur + c] = e * (s1r[nxt + c] + dt * t0);
        }
        const double a0 = q0r[i + 1] + 1.0;
        const double a1 = q1r[i + 1] + dt * a0;
        const double a2 = q2r[i + 1] + 2.0 * dt * q1r[i + 1] + dt * dt * a0;
        q0r[i] = e2 * a0;
        q1r[i] = e2 * a1;
        q2r[i] = e2 * a2;
    }
    for (int32_t i = 0; i < m; ++i) {
        const size_t cur = (size_t)i * nc;
        const double denom = std::max(s0l[cur] + s1l[cur] + s0r[cur] + s1r[cur], 1e-30);
        const double inv_d = 1.0 / denom;
        for (int32_t c = 0; c < nc; ++c) {
            f_out[cur + c] = (s0l[cur + c] + s1l[cur + c] + s0r[cur + c] + s1r[cur + c]) * inv_d;
        }
        const double k2s = std::max((q0l[i] + 2.0 * q1l[i] + q2l[i]) + (q0r[i] + 2.0 * q1r[i] + q2r[i]), 1e-30);
        nu_out[i] = (denom * denom) / k2s;
    }
    return 0;
}

static int32_t fit_spectral_is_impl(
    const double* __restrict__ lp,
    const double* __restrict__ qp,
    const double* __restrict__ wnp,
    const double* __restrict__ c3,
    const double* __restrict__ lp2_p,
    const double* __restrict__ res_p,
    int32_t m,
    int32_t has_null_i,
    double w0_n,
    double q0_n,
    double w_tot,
    double K,
    int32_t allow_tau_i,
    int32_t robust_i,
    int32_t allow_res_i,
    int32_t c3_is_vec_i,
    double* __restrict__ out_th
) {
    SpectralISCtx ctx{
        lp, qp, wnp, c3, lp2_p, res_p, m,
        has_null_i != 0, w0_n, q0_n, K,
        robust_i != 0, c3_is_vec_i != 0
    };
    const bool allow_tau = (allow_tau_i != 0);
    const bool allow_res = (allow_res_i != 0);
    const bool robust = (robust_i != 0);
    double dummy_w[3] = {0.0, 0.0, 0.0};

    if (!allow_res) {
        double x3[3], f3;
        if (!ctx.solve_3_mode(allow_tau, false, dummy_w, x3, f3)) return 1;
        double th[4] = {x3[0], 0.0, x3[1], allow_tau ? x3[2] : 0.0};
        if (!ctx.apply_identifiability_shrink(th, f3, w_tot, allow_tau, false)) return 1;
        out_th[0] = th[0];
        out_th[1] = th[1];
        out_th[2] = th[2];
        if (allow_tau) out_th[3] = th[3];
        return 0;
    }
    if (!allow_tau) {
        double th[4], f0;
        if (!ctx.fit_4_mode(false, false, dummy_w, th, f0)) return 1;
        if (!ctx.apply_identifiability_shrink(th, f0, w_tot, false, true)) return 1;
        out_th[0] = th[0]; out_th[1] = th[1]; out_th[2] = th[2];
        return 0;
    }
    double th_tau[4], f_tau;
    if (!ctx.fit_4_mode(true, false, dummy_w, th_tau, f_tau)) return 1;
    if (!ctx.apply_identifiability_shrink(th_tau, f_tau, w_tot, true, true)) return 1;
    if (robust || th_tau[3] <= 0.0) {
        out_th[0] = th_tau[0]; out_th[1] = th_tau[1]; out_th[2] = th_tau[2]; out_th[3] = th_tau[3];
        return 0;
    }
    double th_no[4], f_notau;
    double warm[3] = {th_tau[0], th_tau[2], 0.0};
    if (!ctx.fit_4_mode(false, true, warm, th_no, f_notau)) return 1;
    const double lr_stat = std::max(0.0, w_tot * (f_notau - f_tau));
    out_th[0] = th_tau[0];
    out_th[1] = th_tau[1];
    out_th[2] = th_tau[2];
    out_th[3] = sigmoid_f64(lr_stat) * th_tau[3];
    return 0;
}

int32_t apsidal_fit_spectral_is_f64(
    const double* __restrict__ lp,
    const double* __restrict__ qp,
    const double* __restrict__ wnp,
    const double* __restrict__ c3,
    int32_t m,
    int32_t has_null_i,
    double w0_n,
    double q0_n,
    double w_tot,
    double K,
    int32_t allow_tau_i,
    int32_t robust_i,
    int32_t allow_res_i,
    int32_t c3_is_vec_i,
    double* __restrict__ out_th
) {
    return fit_spectral_is_impl(
        lp, qp, wnp, c3, nullptr, nullptr, m, has_null_i, w0_n, q0_n, w_tot, K,
        allow_tau_i, robust_i, allow_res_i, c3_is_vec_i, out_th
    );
}

int32_t apsidal_fit_spectral_is_basis_f64(
    const double* __restrict__ lp,
    const double* __restrict__ qp,
    const double* __restrict__ wnp,
    const double* __restrict__ c3,
    const double* __restrict__ lp2_p,
    const double* __restrict__ res_p,
    int32_t m,
    int32_t has_null_i,
    double w0_n,
    double q0_n,
    double w_tot,
    double K,
    int32_t allow_tau_i,
    int32_t robust_i,
    int32_t allow_res_i,
    int32_t c3_is_vec_i,
    double* __restrict__ out_th
) {
    return fit_spectral_is_impl(
        lp, qp, wnp, c3, lp2_p, res_p, m, has_null_i, w0_n, q0_n, w_tot, K,
        allow_tau_i, robust_i, allow_res_i, c3_is_vec_i, out_th
    );
}

// Single-pass zero-allocation dense LD validation.
// Returns: 0 = ok, 1 = non-finite, 2 = asymmetric, 3 = non-unit diagonal, 4 = entry outside [-1, 1].
int32_t apsidal_validate_dense_ld_f64(const double* __restrict__ R, int32_t p) {
    if (p <= 0) return 0;
    const std::size_t ps = static_cast<std::size_t>(p);
    bool asym = false;
    bool bad_diag = false;
    bool bad_range = false;
    for (int32_t i = 0; i < p; ++i) {
        const double* row_i = R + static_cast<std::size_t>(i) * ps;
        const double dii = row_i[i];
        if (!std::isfinite(dii)) return 1;
        if (std::abs(dii - 1.0) > 1e-3) bad_diag = true;
        if (std::abs(dii) > 1.0 + 1e-3) bad_range = true;
        for (int32_t j = i + 1; j < p; ++j) {
            const double rij = row_i[j];
            const double rji = R[static_cast<std::size_t>(j) * ps + static_cast<std::size_t>(i)];
            if (!std::isfinite(rij) || !std::isfinite(rji)) return 1;
            if (std::abs(rij - rji) > 1e-3) asym = true;
            if (std::abs(rij) > 1.0 + 1e-3 || std::abs(rji) > 1.0 + 1e-3) bad_range = true;
        }
    }
    // Preserve exact error precedence of validate_z_R: finite -> symmetric -> unit diag -> [-1, 1]
    if (asym) return 2;
    if (bad_diag) return 3;
    if (bad_range) return 4;
    return 0;
}

// Exact all-pairs (i != j) overlap-adjusted 2x2 bivariate H3 logsumexp, returning one
// exact row reduction per i in [0, k1-1]. Zero O(k1 * k2) heap allocation.
// Parallelized strictly over disjoint row indices i for exact 1t == Nt bit-identity.
void apsidal_coloc_h3_rows_f64(
    const double* m11,
    const double* m22,
    const double* s1,
    const double* s2,
    const double* lp1,
    const double* lp2,
    const double* A12,
    const int64_t* idx1,
    const int64_t* idx2,
    int32_t k1,
    int32_t k2,
    double sqrt_v12,
    double* out_row_lse,
    int32_t n_threads
) {
    if (k1 <= 0 || k2 <= 0) {
        return;
    }
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel num_threads(nt) if(nt > 1 && k1 >= 16)
#else
    (void)n_threads;
#endif
    {
        double stack_buf[512];
        std::vector<double> heap_buf;
        double* buf = stack_buf;
        if (k2 > 512) {
            heap_buf.resize(static_cast<std::size_t>(k2));
            buf = heap_buf.data();
        }
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t i = 0; i < k1; ++i) {
            const double a_i = m11[i];
            const double s1_i = s1[i];
            const double s1_sq = s1_i * s1_i;
            const double lp1_i = lp1[i];
            const int64_t id_i = idx1[i];
            const double* row_a12 = A12 + static_cast<std::size_t>(i) * static_cast<std::size_t>(k2);

            double mx = -std::numeric_limits<double>::infinity();
            for (int32_t j = 0; j < k2; ++j) {
                if (id_i == idx2[j]) {
                    buf[j] = -std::numeric_limits<double>::infinity();
                    continue;
                }
                const double b_j = m22[j];
                const double m12 = row_a12[j] * sqrt_v12;
                double det = a_i * b_j - m12 * m12;
                if (det < 1e-12) {
                    det = 1e-12;
                }
                const double s2_j = s2[j];
                const double quad = (b_j * s1_sq + a_i * (s2_j * s2_j) - 2.0 * m12 * s1_i * s2_j) / det;
                const double val = 0.5 * (-std::log(det) + quad) + lp1_i + lp2[j];
                buf[j] = val;
                if (val > mx) {
                    mx = val;
                }
            }
            if (!std::isfinite(mx)) {
                out_row_lse[i] = mx;
                continue;
            }
            double acc = 0.0;
            for (int32_t j = 0; j < k2; ++j) {
                if (id_i != idx2[j]) {
                    acc += std::exp(buf[j] - mx);
                }
            }
            out_row_lse[i] = mx + std::log(acc);
        }
    }
}


static void csr_local_lanczos_impl(
    const double* data,
    const int32_t* indices,
    const int32_t* indptr,
    int32_t n,
    const int32_t* subset_idx,
    int32_t k_sub,
    int32_t max_m,
    double s_probe,
    double tol_res,
    double* out_th,
    double* out_w,
    int32_t* out_k,
    int32_t n_threads
) {
    if (n <= 0 || k_sub <= 0 || max_m <= 0) {
        return;
    }
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
    #pragma omp parallel num_threads(nt) if(nt > 1 && k_sub >= 16)
#else
    (void)n_threads;
#endif
    {
        struct NodeState {
            double v_cur;
            double v_prev;
            double w;
            int32_t stamp;
        };
        std::vector<NodeState> nodes(static_cast<std::size_t>(n), NodeState{0.0, 0.0, 0.0, 0});
        std::vector<int32_t> active;
        std::vector<int32_t> next_active;
        active.reserve(512);
        next_active.reserve(128);
        std::vector<double> alphas(static_cast<std::size_t>(max_m), 0.0);
        std::vector<double> betas(static_cast<std::size_t>(max_m), 0.0);
        std::vector<double> z_row(static_cast<std::size_t>(max_m), 0.0);
        int32_t cur_stamp = 0;

#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (int32_t out_i = 0; out_i < k_sub; ++out_i) {
            const int32_t j = subset_idx ? subset_idx[out_i] : out_i;
            if (cur_stamp >= 2000000000) {
                for (auto& ns : nodes) ns.stamp = 0;
                cur_stamp = 0;
            }
            ++cur_stamp;
            active.clear();
            next_active.clear();

            nodes[static_cast<std::size_t>(j)] = NodeState{1.0, 0.0, 0.0, cur_stamp};
            active.push_back(j);

            double b_prev = 0.0;
            int32_t k_eff = 0;
            for (int32_t k = 0; k < max_m; ++k) {
                const std::size_t n_act = active.size();
                if (k == 0) {
                    for (std::size_t ai = 0; ai < n_act; ++ai) {
                        nodes[static_cast<std::size_t>(active[ai])].w = 0.0;
                    }
                } else {
                    for (std::size_t ai = 0; ai < n_act; ++ai) {
                        NodeState& ns = nodes[static_cast<std::size_t>(active[ai])];
                        ns.w = -b_prev * ns.v_prev;
                    }
                }

                for (std::size_t ai = 0; ai < n_act; ++ai) {
                    const int32_t idx = active[ai];
                    const double vc = nodes[static_cast<std::size_t>(idx)].v_cur;
                    const int32_t p0 = indptr[idx];
                    const int32_t p1 = indptr[idx + 1];
                    for (int32_t p = p0; p < p1; ++p) {
                        const int32_t col = indices[p];
                        NodeState& nc = nodes[static_cast<std::size_t>(col)];
                        if (nc.stamp != cur_stamp) {
                            nc.stamp = cur_stamp;
                            nc.v_cur = 0.0;
                            nc.v_prev = 0.0;
                            nc.w = data[p] * vc;
                            next_active.push_back(col);
                        } else {
                            nc.w += data[p] * vc;
                        }
                    }
                }
                if (!next_active.empty()) {
                    active.insert(active.end(), next_active.begin(), next_active.end());
                    next_active.clear();
                }

                double a_val = 0.0;
                for (std::size_t ai = 0; ai < n_act; ++ai) {
                    const NodeState& ns = nodes[static_cast<std::size_t>(active[ai])];
                    a_val += ns.v_cur * ns.w;
                }
                alphas[static_cast<std::size_t>(k)] = a_val;
                k_eff = k + 1;

                const std::size_t n_act2 = active.size();
                double b2 = 0.0;
                for (std::size_t ai = 0; ai < n_act2; ++ai) {
                    NodeState& ns = nodes[static_cast<std::size_t>(active[ai])];
                    const double wi = ns.w - a_val * ns.v_cur;
                    ns.w = wi;
                    b2 += wi * wi;
                }
                const double b_val = std::sqrt(b2);
                if (k == max_m - 1 || b_val <= 1e-13) {
                    betas[static_cast<std::size_t>(k)] = 0.0;
                    break;
                }
                betas[static_cast<std::size_t>(k)] = b_val;

                if (tol_res > 0.0 && k >= 5) {
                    const double s_eff = (s_probe > 0.0) ? s_probe : 0.05;
                    double c_sc = alphas[0] + s_eff;
                    if (c_sc > 1e-12) {
                        double prod_sc = 1.0;
                        double q_sc = 1.0 / c_sc;
                        double d_last = q_sc;
                        bool ok_sc = true;
                        for (int32_t ii = 1; ii < k_eff; ++ii) {
                            const double b_im1 = betas[static_cast<std::size_t>(ii - 1)];
                            const double ratio_sc = b_im1 / c_sc;
                            prod_sc *= ratio_sc * ratio_sc;
                            c_sc = (alphas[static_cast<std::size_t>(ii)] + s_eff) - b_im1 * ratio_sc;
                            if (!(c_sc > 1e-12) || !std::isfinite(prod_sc)) {
                                ok_sc = false;
                                break;
                            }
                            d_last = prod_sc / c_sc;
                            q_sc += d_last;
                        }
                        if (ok_sc) {
                            const double a_cur = std::max(1e-12, 1.0 - s_eff + s_eff * s_eff * q_sc);
                            if ((s_eff * s_eff * std::abs(d_last)) <= tol_res * a_cur) {
                                betas[static_cast<std::size_t>(k)] = 0.0;
                                break;
                            }
                        }
                    }
                }

                const double inv_b = 1.0 / b_val;
                for (std::size_t ai = 0; ai < n_act2; ++ai) {
                    NodeState& ns = nodes[static_cast<std::size_t>(active[ai])];
                    ns.v_prev = ns.v_cur;
                    ns.v_cur = ns.w * inv_b;
                }
                b_prev = b_val;
            }

            tql_first_row(k_eff, alphas.data(), betas.data(), z_row.data());
            const std::size_t base = static_cast<std::size_t>(out_i) * static_cast<std::size_t>(max_m);
            for (int32_t r = 0; r < k_eff; ++r) {
                out_th[base + static_cast<std::size_t>(r)] = alphas[static_cast<std::size_t>(r)];
                out_w[base + static_cast<std::size_t>(r)] = z_row[static_cast<std::size_t>(r)];
            }
            for (int32_t r = k_eff; r < max_m; ++r) {
                out_th[base + static_cast<std::size_t>(r)] = 0.0;
                out_w[base + static_cast<std::size_t>(r)] = 0.0;
            }
            out_k[out_i] = k_eff;
        }
    }
}

void apsidal_csr_local_lanczos_f64(
    const double* data,
    const int32_t* indices,
    const int32_t* indptr,
    int32_t n,
    int32_t max_m,
    double s_probe,
    double tol_res,
    double* out_th,
    double* out_w,
    int32_t* out_k,
    int32_t n_threads
) {
    csr_local_lanczos_impl(
        data, indices, indptr, n, nullptr, n, max_m, s_probe, tol_res,
        out_th, out_w, out_k, n_threads
    );
}

void apsidal_csr_local_lanczos_subset_f64(
    const double* data,
    const int32_t* indices,
    const int32_t* indptr,
    int32_t n,
    const int32_t* subset_idx,
    int32_t k_sub,
    int32_t max_m,
    double s_probe,
    double tol_res,
    double* out_th,
    double* out_w,
    int32_t* out_k,
    int32_t n_threads
) {
    csr_local_lanczos_impl(
        data, indices, indptr, n, subset_idx, k_sub, max_m, s_probe, tol_res,
        out_th, out_w, out_k, n_threads
    );
}

int32_t apsidal_csr_lanczos_f64(
    const double* data,
    const int32_t* indices,
    const int32_t* indptr,
    int32_t n,
    const double* v0,
    int32_t max_M,
    double* out_V,
    double* out_alphas,
    double* out_betas,
    double* out_norm,
    int32_t n_threads
) {
    if (n <= 0 || max_M <= 0) {
        *out_norm = 0.0;
        return 0;
    }
    constexpr int32_t CHUNK = 4096;
    const int32_t n_chunks = (n + CHUNK - 1) / CHUNK;
    std::vector<double> chunk_sums(static_cast<std::size_t>(n_chunks), 0.0);
    std::vector<double> w(static_cast<std::size_t>(n), 0.0);
#ifdef _OPENMP
    const int nt = (n_threads > 0) ? static_cast<int>(n_threads) : 1;
#else
    (void)n_threads;
#endif

    // Deterministic fixed-chunk norm of v0
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && n_chunks >= 2)
#endif
    for (int32_t c = 0; c < n_chunks; ++c) {
        const int32_t i0 = c * CHUNK;
        const int32_t i1 = std::min(n, i0 + CHUNK);
        double acc = 0.0;
        for (int32_t i = i0; i < i1; ++i) {
            acc += v0[i] * v0[i];
        }
        chunk_sums[static_cast<std::size_t>(c)] = acc;
    }
    double nrm2 = 0.0;
    for (int32_t c = 0; c < n_chunks; ++c) {
        nrm2 += chunk_sums[static_cast<std::size_t>(c)];
    }
    const double nrm = std::sqrt(nrm2);
    *out_norm = nrm;
    if (nrm <= 1e-30) {
        return 0;
    }
    const double inv_nrm = 1.0 / nrm;
    for (int32_t i = 0; i < n; ++i) {
        out_V[i] = v0[i] * inv_nrm;
    }

    double b_prev = 0.0;
    int32_t k_eff = 0;
    for (int32_t k = 0; k < max_M; ++k) {
        const double* u_cur = out_V + static_cast<std::size_t>(k) * static_cast<std::size_t>(n);
        const double* u_prev = (k > 0) ? (out_V + static_cast<std::size_t>(k - 1) * static_cast<std::size_t>(n)) : nullptr;

        // Row-parallel SpMV + deterministic chunk dot(u_cur, w)
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && n_chunks >= 2)
#endif
        for (int32_t c = 0; c < n_chunks; ++c) {
            const int32_t i0 = c * CHUNK;
            const int32_t i1 = std::min(n, i0 + CHUNK);
            double acc = 0.0;
            for (int32_t i = i0; i < i1; ++i) {
                const int32_t p0 = indptr[i];
                const int32_t p1 = indptr[i + 1];
                double sum = (u_prev != nullptr) ? (-b_prev * u_prev[i]) : 0.0;
                for (int32_t p = p0; p < p1; ++p) {
                    sum += data[p] * u_cur[indices[p]];
                }
                w[static_cast<std::size_t>(i)] = sum;
                acc += u_cur[i] * sum;
            }
            chunk_sums[static_cast<std::size_t>(c)] = acc;
        }
        double a_val = 0.0;
        for (int32_t c = 0; c < n_chunks; ++c) {
            a_val += chunk_sums[static_cast<std::size_t>(c)];
        }
        out_alphas[k] = a_val;
        k_eff = k + 1;

        if (k == max_M - 1) {
            break;
        }

        // Subtract a_val * u_cur and compute deterministic chunk norm(w)
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && n_chunks >= 2)
#endif
        for (int32_t c = 0; c < n_chunks; ++c) {
            const int32_t i0 = c * CHUNK;
            const int32_t i1 = std::min(n, i0 + CHUNK);
            double acc = 0.0;
            for (int32_t i = i0; i < i1; ++i) {
                const double wi = w[static_cast<std::size_t>(i)] - a_val * u_cur[i];
                w[static_cast<std::size_t>(i)] = wi;
                acc += wi * wi;
            }
            chunk_sums[static_cast<std::size_t>(c)] = acc;
        }
        double b2 = 0.0;
        for (int32_t c = 0; c < n_chunks; ++c) {
            b2 += chunk_sums[static_cast<std::size_t>(c)];
        }
        const double b_val = std::sqrt(b2);
        if (b_val <= 1e-13) {
            break;
        }
        out_betas[k] = b_val;
        const double inv_b = 1.0 / b_val;
        double* u_next = out_V + static_cast<std::size_t>(k + 1) * static_cast<std::size_t>(n);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) if(nt > 1 && n >= 4096)
#endif
        for (int32_t i = 0; i < n; ++i) {
            u_next[i] = w[static_cast<std::size_t>(i)] * inv_b;
        }
        b_prev = b_val;
    }
    return k_eff;
}


// ---------------------------------------------------------------------------
// Exact Matrix-Free 2-Effect Conditional-Gaussian Pair Kernel (M3)
// ---------------------------------------------------------------------------

static inline void apsidal_pair_eval_ordered(
    int32_t s,
    int32_t w,
    double xs,
    double xw,
    double r,
    double kap_corr,
    double kap_iso,
    double kap0,
    double phi,
    double block_scale,
    const double* l_score,
    int32_t p,
    double Vs,
    double Vw,
    double lp_sum,
    double* out_E,
    double* out_ks,
    double* out_P,
    double* out_h
) {
    const double ks = kap0 + Vs;
    const double r2 = r * r;
    const double c = (1.0 - r2 > 0.0) ? (1.0 - r2) : 0.0;
    const double y = xw - r * xs;
    const double bs = (Vs / ks) * xs;
    double phi_eff = phi;
    if (phi > 0.0 && block_scale > 0.0 && l_score != nullptr) {
        const double ls = l_score[s];
        const double lw = l_score[w];
        double l_pair = (ls > lw) ? ls : lw;
        if (l_pair < 1.0) l_pair = 1.0;
        const double ratio = static_cast<double>(p) / l_pair - 1.0;
        if (ratio > 0.0) {
            phi_eff = phi * (1.0 + block_scale * r2 * ratio);
        }
    }
    double D = kap_corr * c + kap_iso * (1.0 + r2) + phi_eff * (bs * bs);
    if (D < 1e-10) D = 1e-10;
    const double P = (1.0 / Vw) + (r2 / ks) + (c * c) / D;
    const double h = (r * xs) / ks + (c * y) / D;
    const double E = 0.5 * (xs * xs) * Vs / (kap0 * ks)
                   - 0.5 * std::log(ks / kap0)
                   - 0.5 * std::log(Vw * P)
                   + 0.5 * (h * h) / P
                   + lp_sum;
    *out_E = E;
    *out_ks = ks;
    *out_P = P;
    *out_h = h;
}

static inline void apsidal_pair_accum_one(
    double weight,
    int32_t s,
    int32_t w,
    double xs,
    double kap0,
    double ks,
    double P,
    double h,
    double r,
    double Vs,
    const double* sl,
    const double* sm,
    bool is_tie,
    int32_t p,
    double* out_6p
) {
    const double g = Vs / ks;
    const double mw = h / P;
    const double u = xs - r * mw;
    const double ms = g * u;
    const double es = g * kap0 + g * g * (u * u + (r * r) / P);
    const double ew = mw * mw + 1.0 / P;

    double o = 1.0;
    if (sl != nullptr && sm != nullptr) {
        const double a = sl[s] + sm[w];
        const double b = sl[w] + sm[s];
        const double diff = a - b;
        const double sc = std::max(1e-9, std::abs(a) + std::abs(b));
        if (std::abs(diff) <= 1e-11 * sc) {
            o = 0.5;
        } else {
            const double z_o = 200.0 * diff / sc;
            if (z_o > 40.0) o = 1.0;
            else if (z_o < -40.0) o = 0.0;
            else o = 1.0 / (1.0 + std::exp(-z_o));
        }
    } else if (is_tie) {
        o = 0.5;
    }

    const std::size_t sp = static_cast<std::size_t>(p);
    double* o00 = out_6p;
    double* o01 = out_6p + sp;
    double* o02 = out_6p + 2 * sp;
    double* o10 = out_6p + 3 * sp;
    double* o11 = out_6p + 4 * sp;
    double* o12 = out_6p + 5 * sp;

    if (o > 0.0) {
        const double t = weight * o;
        o00[s] += t;
        o01[s] += t * ms;
        o02[s] += t * es;
        o10[w] += t;
        o11[w] += t * mw;
        o12[w] += t * ew;
    }
    if (o < 1.0) {
        const double t = weight * (1.0 - o);
        o00[w] += t;
        o01[w] += t * mw;
        o02[w] += t * ew;
        o10[s] += t;
        o11[s] += t * ms;
        o12[s] += t * es;
    }
}

void apsidal_pair_csr_f64(
    const double* x,
    int32_t p,
    double kap_corr,
    double kap_iso,
    double phi,
    double block_scale,
    const double* l_score,
    const int64_t* ptr,
    const int32_t* idx,
    const double* val,
    double Vs,
    double Vw,
    const double* lp,
    const double* sl,
    const double* sm,
    double best_in,
    double cut,
    int32_t mode,
    double* out_6p,
    double* out_best,
    double* out_tot,
    int32_t* out_top_sw,
    double* out_top_m,
    double* out_top_E,
    int64_t* out_npairs
) {
    const double kap0 = std::max(1e-10, kap_corr + kap_iso);
    double best = best_in;
    double tot = 0.0;
    int32_t top_s = out_top_sw[0];
    int32_t top_w = out_top_sw[1];
    double top_ms = out_top_m[0];
    double top_mw = out_top_m[1];
    double top_E = *out_top_E;
    int64_t npairs = 0;

    for (int32_t i = 0; i < p; ++i) {
        if (!std::isfinite(lp[i])) continue;
        const double xi = x[i];
        const double xi2 = xi * xi;
        const int64_t p0 = ptr[i];
        const int64_t p1 = ptr[i + 1];
        for (int64_t t = p0; t < p1; ++t) {
            const int32_t j = idx[t];
            if (j <= i || !std::isfinite(lp[j])) continue;
            const double xj = x[j];
            const double xj2 = xj * xj;
            const double r = val[t];
            const double lp_sum = lp[i] + lp[j];
            const double mx2 = std::max(1.0, std::max(xi2, xj2));
            const bool is_tie = (std::abs(xi2 - xj2) <= 1e-12 * mx2);
            npairs += 1;

            if (is_tie) {
                double E1, ks1, P1, h1, E2, ks2, P2, h2;
                apsidal_pair_eval_ordered(i, j, xi, xj, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E1, &ks1, &P1, &h1);
                apsidal_pair_eval_ordered(j, i, xj, xi, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E2, &ks2, &P2, &h2);
                const double Em = std::max(E1, E2);
                if (mode == 0) {
                    if (Em > best) best = Em;
                } else {
                    if (E1 >= best_in - cut) {
                        const double q1 = 0.5 * std::exp(E1 - best_in);
                        tot += q1;
                        apsidal_pair_accum_one(q1, i, j, xi, kap0, ks1, P1, h1, r, Vs, sl, sm, true, p, out_6p);
                    }
                    if (E2 >= best_in - cut) {
                        const double q2 = 0.5 * std::exp(E2 - best_in);
                        tot += q2;
                        apsidal_pair_accum_one(q2, j, i, xj, kap0, ks2, P2, h2, r, Vs, sl, sm, true, p, out_6p);
                    }
                }
                if (Em > top_E) {
                    top_E = Em;
                    if (E1 >= E2) {
                        top_s = i; top_w = j;
                        const double mw_ = h1 / P1;
                        top_mw = mw_; top_ms = (Vs / ks1) * (xi - r * mw_);
                    } else {
                        top_s = j; top_w = i;
                        const double mw_ = h2 / P2;
                        top_mw = mw_; top_ms = (Vs / ks2) * (xj - r * mw_);
                    }
                }
            } else {
                const int32_t s = (xi2 > xj2) ? i : j;
                const int32_t w = (xi2 > xj2) ? j : i;
                const double xs = (xi2 > xj2) ? xi : xj;
                const double xw = (xi2 > xj2) ? xj : xi;
                double E, ks, P, h;
                apsidal_pair_eval_ordered(s, w, xs, xw, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E, &ks, &P, &h);
                if (mode == 0) {
                    if (E > best) best = E;
                } else if (E >= best_in - cut) {
                    const double q = std::exp(E - best_in);
                    tot += q;
                    apsidal_pair_accum_one(q, s, w, xs, kap0, ks, P, h, r, Vs, sl, sm, false, p, out_6p);
                }
                if (E > top_E) {
                    top_E = E;
                    top_s = s; top_w = w;
                    const double mw_ = h / P;
                    top_mw = mw_; top_ms = (Vs / ks) * (xs - r * mw_);
                }
            }
        }
    }
    *out_best = best;
    *out_tot = tot;
    out_top_sw[0] = top_s;
    out_top_sw[1] = top_w;
    out_top_m[0] = top_ms;
    out_top_m[1] = top_mw;
    *out_top_E = top_E;
    *out_npairs = npairs;
}

void apsidal_pair_rows_f64(
    const double* x,
    int32_t p,
    double kap_corr,
    double kap_iso,
    double phi,
    double block_scale,
    const double* l_score,
    const int32_t* S_idx,
    int32_t n_S,
    const int32_t* npre_S,
    const int32_t* C_idx,
    int32_t n_C,
    const double* RR,
    const int32_t* rank_arr,
    double rho,
    double Vs,
    double Vw,
    const double* lp,
    const double* sl,
    const double* sm,
    double best_in,
    double cut,
    int32_t mode,
    double* out_6p,
    double* out_best,
    double* out_tot,
    int32_t* out_top_sw,
    double* out_top_m,
    double* out_top_E,
    int64_t* out_npairs
) {
    const double kap0 = std::max(1e-10, kap_corr + kap_iso);
    double best = best_in;
    double tot = 0.0;
    int32_t top_s = out_top_sw[0];
    int32_t top_w = out_top_sw[1];
    double top_ms = out_top_m[0];
    double top_mw = out_top_m[1];
    double top_E = *out_top_E;
    int64_t npairs = 0;

    for (int32_t qi = 0; qi < n_S; ++qi) {
        const int32_t s = S_idx[qi];
        if (!std::isfinite(lp[s])) continue;
        const double xs = x[s];
        const double xs2 = xs * xs;
        const int32_t rs = rank_arr[s];
        const int32_t lim = std::min(npre_S[qi], n_C);
        const double* row = RR + static_cast<std::size_t>(qi) * static_cast<std::size_t>(n_C);
        for (int32_t t = 0; t < lim; ++t) {
            const int32_t w = C_idx[t];
            if (w == s || !std::isfinite(lp[w])) continue;
            const double r = row[t];
            if (std::abs(r) > rho) continue;
            const double xw = x[w];
            const double xw2 = xw * xw;
            const double mx2 = std::max(1.0, std::max(xs2, xw2));
            if (rank_arr[w] <= rs) continue;
            const bool is_tie = (std::abs(xs2 - xw2) <= 1e-12 * mx2);
            npairs += 1;
            const double lp_sum = lp[s] + lp[w];
            if (is_tie) {
                double E1, ks1, P1, h1, E2, ks2, P2, h2;
                apsidal_pair_eval_ordered(s, w, xs, xw, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E1, &ks1, &P1, &h1);
                apsidal_pair_eval_ordered(w, s, xw, xs, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E2, &ks2, &P2, &h2);
                const double Em = std::max(E1, E2);
                if (mode == 0) {
                    if (Em > best) best = Em;
                } else {
                    if (E1 >= best_in - cut) {
                        const double q1 = 0.5 * std::exp(E1 - best_in);
                        tot += q1;
                        apsidal_pair_accum_one(q1, s, w, xs, kap0, ks1, P1, h1, r, Vs, sl, sm, true, p, out_6p);
                    }
                    if (E2 >= best_in - cut) {
                        const double q2 = 0.5 * std::exp(E2 - best_in);
                        tot += q2;
                        apsidal_pair_accum_one(q2, w, s, xw, kap0, ks2, P2, h2, r, Vs, sl, sm, true, p, out_6p);
                    }
                }
                if (Em > top_E) {
                    top_E = Em;
                    if (E1 >= E2) {
                        top_s = s; top_w = w;
                        const double mw_ = h1 / P1;
                        top_mw = mw_; top_ms = (Vs / ks1) * (xs - r * mw_);
                    } else {
                        top_s = w; top_w = s;
                        const double mw_ = h2 / P2;
                        top_mw = mw_; top_ms = (Vs / ks2) * (xw - r * mw_);
                    }
                }
            } else {
                double E, ks, P, h;
                apsidal_pair_eval_ordered(s, w, xs, xw, r, kap_corr, kap_iso, kap0, phi, block_scale, l_score, p, Vs, Vw, lp_sum, &E, &ks, &P, &h);
                if (mode == 0) {
                    if (E > best) best = E;
                } else if (E >= best_in - cut) {
                    const double q = std::exp(E - best_in);
                    tot += q;
                    apsidal_pair_accum_one(q, s, w, xs, kap0, ks, P, h, r, Vs, sl, sm, false, p, out_6p);
                }
                if (E > top_E) {
                    top_E = E;
                    top_s = s; top_w = w;
                    const double mw_ = h / P;
                    top_mw = mw_; top_ms = (Vs / ks) * (xs - r * mw_);
                }
            }
        }
    }
    *out_best = best;
    *out_tot = tot;
    out_top_sw[0] = top_s;
    out_top_sw[1] = top_w;
    out_top_m[0] = top_ms;
    out_top_m[1] = top_mw;
    *out_top_E = top_E;
    *out_npairs = npairs;
}

int32_t apsidal_has_openmp(void) {
#ifdef _OPENMP
    return 1;
#else
    return 0;
#endif
}

}  // extern "C"
