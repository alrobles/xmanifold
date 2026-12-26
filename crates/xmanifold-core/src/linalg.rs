//! `#![no_std]` column-major dense linear algebra primitives for `xmanifold-core`.

use alloc::vec;
use alloc::vec::Vec;

use crate::types::ManifoldError;

#[inline]
pub(crate) fn idx(r: usize, c: usize, nrows: usize) -> usize {
    c * nrows + r
}

#[inline]
pub(crate) fn all_finite(xs: &[f64]) -> bool {
    xs.iter().all(|v| v.is_finite())
}

#[inline]
pub(crate) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut s = 0.0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
pub(crate) fn frob_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

#[inline]
pub(crate) fn set_identity(n: usize, out: &mut [f64]) {
    out.fill(0.0);
    for i in 0..n {
        out[idx(i, i, n)] = 1.0;
    }
}

/// `C = A * B` with `A: (m x k)`, `B: (k x n)`, `C: (m x n)` (column-major).
pub(crate) fn gemm_nn(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);
    for j in 0..n {
        let b_col = &b[j * k..(j + 1) * k];
        let c_col = &mut c[j * m..(j + 1) * m];
        for l in 0..k {
            let blj = b_col[l];
            if blj != 0.0 {
                let a_col = &a[l * m..(l + 1) * m];
                for i in 0..m {
                    c_col[i] += a_col[i] * blj;
                }
            }
        }
    }
}

/// `C = A^T * B` with `A: (m x k)`, `B: (m x n)`, `C: (k x n)` (column-major).
pub(crate) fn gemm_tn(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for j in 0..n {
        let b_col = &b[j * m..(j + 1) * m];
        for i in 0..k {
            let a_col = &a[i * m..(i + 1) * m];
            c[idx(i, j, k)] = dot(a_col, b_col);
        }
    }
}

/// `C = A * B^T` with `A: (m x k)`, `B: (n x k)`, `C: (m x n)` (column-major).
pub(crate) fn gemm_nt(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);
    for l in 0..k {
        let a_col = &a[l * m..(l + 1) * m];
        let b_col = &b[l * n..(l + 1) * n];
        for j in 0..n {
            let bjl = b_col[j];
            if bjl != 0.0 {
                let c_col = &mut c[j * m..(j + 1) * m];
                for i in 0..m {
                    c_col[i] += a_col[i] * bjl;
                }
            }
        }
    }
}

pub(crate) fn sym_part(n: usize, a: &[f64], out: &mut [f64]) {
    for j in 0..n {
        for i in j..n {
            let v = 0.5 * (a[idx(i, j, n)] + a[idx(j, i, n)]);
            out[idx(i, j, n)] = v;
            out[idx(j, i, n)] = v;
        }
    }
}

pub(crate) fn skew_part(n: usize, a: &[f64], out: &mut [f64]) {
    for j in 0..n {
        out[idx(j, j, n)] = 0.0;
        for i in (j + 1)..n {
            let v = 0.5 * (a[idx(i, j, n)] - a[idx(j, i, n)]);
            out[idx(i, j, n)] = v;
            out[idx(j, i, n)] = -v;
        }
    }
}

/// Solve `A * X = B` in-place on `A (n x n)` and `B (n x nrhs)` via partial-pivoted LU.
pub(crate) fn lu_solve_multi(
    n: usize,
    nrhs: usize,
    a: &mut [f64],
    b: &mut [f64],
) -> Result<(), ManifoldError> {
    if n == 0 || nrhs == 0 {
        return Ok(());
    }
    if !all_finite(a) || !all_finite(b) {
        return Err(ManifoldError::NumericalFailure("non-finite input in lu_solve_multi"));
    }
    let a_scale = a
        .iter()
        .map(|&v| libm::fabs(v))
        .fold(0.0_f64, |acc, v| if v > acc { v } else { acc });
    if a_scale == 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let piv_tol = 1e-15 * a_scale;
    for k in 0..n {
        let mut piv_row = k;
        let mut max_val = libm::fabs(a[idx(k, k, n)]);
        for i in (k + 1)..n {
            let v = libm::fabs(a[idx(i, k, n)]);
            if v > max_val {
                max_val = v;
                piv_row = i;
            }
        }
        if !max_val.is_finite() || max_val <= piv_tol {
            return Err(ManifoldError::SingularMatrix);
        }
        if piv_row != k {
            for j in k..n {
                a.swap(idx(k, j, n), idx(piv_row, j, n));
            }
            for j in 0..nrhs {
                b.swap(idx(k, j, n), idx(piv_row, j, n));
            }
        }
        let diag = a[idx(k, k, n)];
        for i in (k + 1)..n {
            let factor = a[idx(i, k, n)] / diag;
            a[idx(i, k, n)] = factor;
            for j in (k + 1)..n {
                let akj = a[idx(k, j, n)];
                a[idx(i, j, n)] -= factor * akj;
            }
            for j in 0..nrhs {
                let bkj = b[idx(k, j, n)];
                b[idx(i, j, n)] -= factor * bkj;
            }
        }
    }
    for j in 0..nrhs {
        for i in (0..n).rev() {
            let mut sum = b[idx(i, j, n)];
            for l in (i + 1)..n {
                sum -= a[idx(i, l, n)] * b[idx(l, j, n)];
            }
            b[idx(i, j, n)] = sum / a[idx(i, i, n)];
        }
    }
    Ok(())
}

/// Determinant of `A (n x n)` via partial-pivoted LU.
pub(crate) fn lu_det(n: usize, a_in: &[f64]) -> Result<f64, ManifoldError> {
    if n == 0 {
        return Ok(1.0);
    }
    if n == 1 {
        return Ok(a_in[0]);
    }
    let mut a = a_in.to_vec();
    let mut det = 1.0;
    for k in 0..n {
        let mut piv = k;
        let mut max_v = libm::fabs(a[idx(k, k, n)]);
        for i in (k + 1)..n {
            let v = libm::fabs(a[idx(i, k, n)]);
            if v > max_v {
                max_v = v;
                piv = i;
            }
        }
        if !max_v.is_finite() {
            return Err(ManifoldError::NumericalFailure("non-finite entry in lu_det"));
        }
        if max_v == 0.0 {
            return Ok(0.0);
        }
        if piv != k {
            for j in k..n {
                a.swap(idx(k, j, n), idx(piv, j, n));
            }
            det = -det;
        }
        let diag = a[idx(k, k, n)];
        det *= diag;
        for i in (k + 1)..n {
            let factor = a[idx(i, k, n)] / diag;
            for j in (k + 1)..n {
                let akj = a[idx(k, j, n)];
                a[idx(i, j, n)] -= factor * akj;
            }
        }
    }
    Ok(det)
}

/// Thin Householder QR of `A (p x k, p >= k)` enforcing `R_jj >= 0` (Mezzadri 2007 sign
/// stabilization). Returns `det_sign` (`+1` or `-1` when `p == k`, `+1` for `p > k`).
pub(crate) fn qr_pos_diag_thin(
    p: usize,
    k: usize,
    a: &[f64],
    q_out: &mut [f64],
    r_out: &mut [f64],
) -> Result<i32, ManifoldError> {
    if k == 0 || p < k {
        return Err(ManifoldError::InvalidParameter("qr requires p >= k >= 1"));
    }
    if !all_finite(a) {
        return Err(ManifoldError::NumericalFailure("non-finite matrix in QR"));
    }
    let mut mat_scale = 0.0_f64;
    for &v in a {
        let av = libm::fabs(v);
        if av > mat_scale {
            mat_scale = av;
        }
    }
    let col_tol = 1e-15 * (if mat_scale > 0.0 { mat_scale } else { 1.0 });
    let mut work = a.to_vec();
    let mut vs: Vec<Vec<f64>> = Vec::with_capacity(k);
    let mut betas: Vec<f64> = Vec::with_capacity(k);
    let mut det_sign: i32 = 1;

    for j in 0..k {
        let mut col_max = 0.0_f64;
        for i in j..p {
            let av = libm::fabs(work[idx(i, j, p)]);
            if av > col_max {
                col_max = av;
            }
        }
        if !col_max.is_finite() {
            return Err(ManifoldError::NumericalFailure("non-finite column in QR"));
        }
        let norm_x = if col_max == 0.0 {
            0.0
        } else {
            let mut scaled_sq = 0.0;
            for i in j..p {
                let s = work[idx(i, j, p)] / col_max;
                scaled_sq += s * s;
            }
            col_max * libm::sqrt(scaled_sq)
        };
        if !norm_x.is_finite() {
            return Err(ManifoldError::NumericalFailure("norm overflow in QR"));
        }
        if norm_x <= col_tol {
            vs.push(Vec::new());
            betas.push(0.0);
            continue;
        }
        let x0 = work[idx(j, j, p)];
        let alpha = if x0 >= 0.0 { -norm_x } else { norm_x };
        let len = p - j;
        let mut v = vec![0.0; len];
        v[0] = x0 - alpha;
        let mut v_sq = v[0] * v[0];
        for i in 1..len {
            let val = work[idx(j + i, j, p)];
            v[i] = val;
            v_sq += val * val;
        }
        if v_sq <= 1e-30 {
            vs.push(Vec::new());
            betas.push(0.0);
            continue;
        }
        let beta = 2.0 / v_sq;
        det_sign = -det_sign;
        work[idx(j, j, p)] = alpha;
        for i in (j + 1)..p {
            work[idx(i, j, p)] = 0.0;
        }
        for c in (j + 1)..k {
            let mut d = 0.0;
            for i in 0..len {
                d += v[i] * work[idx(j + i, c, p)];
            }
            let scale = beta * d;
            for i in 0..len {
                work[idx(j + i, c, p)] -= scale * v[i];
            }
        }
        vs.push(v);
        betas.push(beta);
    }

    q_out.fill(0.0);
    for j in 0..k {
        q_out[idx(j, j, p)] = 1.0;
    }
    for j in (0..k).rev() {
        let beta = betas[j];
        if beta == 0.0 {
            continue;
        }
        let v = &vs[j];
        let len = v.len();
        for c in j..k {
            let mut d = 0.0;
            for i in 0..len {
                d += v[i] * q_out[idx(j + i, c, p)];
            }
            let scale = beta * d;
            for i in 0..len {
                q_out[idx(j + i, c, p)] -= scale * v[i];
            }
        }
    }

    r_out.fill(0.0);
    for c in 0..k {
        for r in 0..=c {
            r_out[idx(r, c, k)] = work[idx(r, c, p)];
        }
    }

    for j in 0..k {
        if r_out[idx(j, j, k)] < 0.0 {
            for i in 0..p {
                q_out[idx(i, j, p)] = -q_out[idx(i, j, p)];
            }
            for c in j..k {
                r_out[idx(j, c, k)] = -r_out[idx(j, c, k)];
            }
            if p == k {
                det_sign = -det_sign;
            }
        }
    }

    Ok(det_sign)
}

/// Cyclic Jacobi symmetric eigensolver computing `S^{-1/2}` for a `k x k` SPD matrix.
pub(crate) fn sym_inv_sqrt(k: usize, s_in: &[f64]) -> Result<Vec<f64>, ManifoldError> {
    if k == 0 {
        return Ok(Vec::new());
    }
    if !all_finite(s_in) {
        return Err(ManifoldError::NumericalFailure("non-finite matrix in sym_inv_sqrt"));
    }
    let mut a = vec![0.0; k * k];
    sym_part(k, s_in, &mut a);
    let mut max_diag = 0.0_f64;
    for i in 0..k {
        let ad = libm::fabs(a[idx(i, i, k)]);
        if ad > max_diag {
            max_diag = ad;
        }
    }
    if max_diag == 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let inv_scale = 1.0 / max_diag;
    for v_a in &mut a {
        *v_a *= inv_scale;
    }
    let mut v = vec![0.0; k * k];
    set_identity(k, &mut v);

    let max_sweeps = 64;
    for _ in 0..max_sweeps {
        let mut off_max = 0.0;
        for q in 0..k {
            for p in 0..q {
                let apq = libm::fabs(a[idx(p, q, k)]);
                if apq > off_max {
                    off_max = apq;
                }
            }
        }
        if off_max <= 1e-15 {
            break;
        }
        for q in 0..k {
            for p in 0..q {
                let apq = a[idx(p, q, k)];
                if libm::fabs(apq) <= 1e-16 {
                    continue;
                }
                let app = a[idx(p, p, k)];
                let aqq = a[idx(q, q, k)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + libm::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / libm::sqrt(1.0 + t * t);
                let s = t * c;

                a[idx(p, p, k)] = app - t * apq;
                a[idx(q, q, k)] = aqq + t * apq;
                a[idx(p, q, k)] = 0.0;
                a[idx(q, p, k)] = 0.0;

                for r in 0..k {
                    if r != p && r != q {
                        let arp = a[idx(r, p, k)];
                        let arq = a[idx(r, q, k)];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[idx(r, p, k)] = np;
                        a[idx(p, r, k)] = np;
                        a[idx(r, q, k)] = nq;
                        a[idx(q, r, k)] = nq;
                    }
                    let vrp = v[idx(r, p, k)];
                    let vrq = v[idx(r, q, k)];
                    v[idx(r, p, k)] = c * vrp - s * vrq;
                    v[idx(r, q, k)] = s * vrp + c * vrq;
                }
            }
        }
    }

    let sqrt_scale = libm::sqrt(max_diag);
    let mut inv_sqrt_diag = vec![0.0; k];
    for i in 0..k {
        let lam = a[idx(i, i, k)];
        if !lam.is_finite() || lam <= 1e-15 {
            return Err(ManifoldError::SingularMatrix);
        }
        inv_sqrt_diag[i] = 1.0 / (sqrt_scale * libm::sqrt(lam));
    }

    let mut scaled_v = vec![0.0; k * k];
    for j in 0..k {
        let s = inv_sqrt_diag[j];
        for i in 0..k {
            scaled_v[idx(i, j, k)] = v[idx(i, j, k)] * s;
        }
    }
    let mut out = vec![0.0; k * k];
    gemm_nt(k, k, k, &scaled_v, &v, &mut out);
    Ok(out)
}

const PADE13_B: [f64; 14] = [
    64764752532480000.0,
    32382376266240000.0,
    7771770303897600.0,
    1187353796428800.0,
    129060195264000.0,
    10559470521600.0,
    670442572800.0,
    33522128640.0,
    1323241920.0,
    40840800.0,
    960960.0,
    16380.0,
    182.0,
    1.0,
];

/// Higham (2005) scaling-and-squaring Padé `[13/13]` matrix exponential for skew-symmetric
/// `S (p x p)`. Skew-symmetry is enforced before exponentiation.
pub(crate) fn expm_skew(p: usize, s_in: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
    if p == 0 {
        return Ok(());
    }
    if p == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    if !all_finite(s_in) {
        return Err(ManifoldError::NumericalFailure("non-finite skew matrix in expm"));
    }

    let n2 = p * p;
    let mut a = vec![0.0; n2];
    skew_part(p, s_in, &mut a);

    let mut norm1 = 0.0;
    for j in 0..p {
        let mut col_sum = 0.0;
        for i in 0..p {
            col_sum += libm::fabs(a[idx(i, j, p)]);
        }
        if col_sum > norm1 {
            norm1 = col_sum;
        }
    }

    if !norm1.is_finite() {
        return Err(ManifoldError::NumericalFailure("norm1 overflow in expm_skew"));
    }
    let theta_13 = 5.371920351148152;
    let mut s_pow: u32 = 0;
    if norm1 > theta_13 {
        let ratio = norm1 / theta_13;
        let ceil_log2 = libm::ceil(libm::log2(ratio));
        if !ceil_log2.is_finite() || ceil_log2 > 60.0 {
            return Err(ManifoldError::NumericalFailure("scaling overflow in expm_skew"));
        }
        s_pow = if ceil_log2 > 0.0 { ceil_log2 as u32 } else { 0 };
        let scale = libm::ldexp(1.0, -(s_pow as i32));
        for v in &mut a {
            *v *= scale;
        }
    }

    let mut a2 = vec![0.0; n2];
    let mut a4 = vec![0.0; n2];
    let mut a6 = vec![0.0; n2];
    gemm_nn(p, p, p, &a, &a, &mut a2);
    gemm_nn(p, p, p, &a2, &a2, &mut a4);
    gemm_nn(p, p, p, &a2, &a4, &mut a6);

    let mut w_high = vec![0.0; n2];
    let mut w_all = vec![0.0; n2];
    for i in 0..n2 {
        w_high[i] = PADE13_B[13] * a6[i] + PADE13_B[11] * a4[i] + PADE13_B[9] * a2[i];
    }
    gemm_nn(p, p, p, &a6, &w_high, &mut w_all);
    for i in 0..n2 {
        w_all[i] += PADE13_B[7] * a6[i] + PADE13_B[5] * a4[i] + PADE13_B[3] * a2[i];
    }
    for j in 0..p {
        w_all[idx(j, j, p)] += PADE13_B[1];
    }
    let mut u = vec![0.0; n2];
    gemm_nn(p, p, p, &a, &w_all, &mut u);

    let mut v_high = vec![0.0; n2];
    let mut v = vec![0.0; n2];
    for i in 0..n2 {
        v_high[i] = PADE13_B[12] * a6[i] + PADE13_B[10] * a4[i] + PADE13_B[8] * a2[i];
    }
    gemm_nn(p, p, p, &a6, &v_high, &mut v);
    for i in 0..n2 {
        v[i] += PADE13_B[6] * a6[i] + PADE13_B[4] * a4[i] + PADE13_B[2] * a2[i];
    }
    for j in 0..p {
        v[idx(j, j, p)] += PADE13_B[0];
    }

    let mut lhs = vec![0.0; n2];
    let mut rhs = vec![0.0; n2];
    for i in 0..n2 {
        lhs[i] = v[i] - u[i];
        rhs[i] = v[i] + u[i];
    }
    lu_solve_multi(p, p, &mut lhs, &mut rhs)?;

    let mut tmp = vec![0.0; n2];
    for _ in 0..s_pow {
        gemm_nn(p, p, p, &rhs, &rhs, &mut tmp);
        rhs.copy_from_slice(&tmp);
    }
    out.copy_from_slice(&rhs);
    Ok(())
}
