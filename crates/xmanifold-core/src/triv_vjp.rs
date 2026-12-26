//! Exact reverse-mode differentials (`d_expm_skew_vjp`, `d_cayley_skew_vjp`) and
//! isometric `so(p)` coordinate maps for `DynamicTrivialization`.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, gemm_nn, gemm_nt, gemm_tn, idx, lu_solve_multi, skew_part};
use crate::types::ManifoldError;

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

#[inline]
fn transpose_mat(p: usize, a: &[f64], out: &mut [f64]) {
    for j in 0..p {
        for i in 0..p {
            out[idx(i, j, p)] = a[idx(j, i, p)];
        }
    }
}

/// Convert isometric coordinates `s_vec` of length `p*(p-1)/2` into `p x p` skew matrix `S`
/// such that `||S||_F == ||s_vec||_2`.
pub fn vec_to_skew_isometric(p: usize, s_vec: &[f64], skew_out: &mut [f64]) -> Result<(), ManifoldError> {
    let m = p * (p.saturating_sub(1)) / 2;
    if s_vec.len() != m || skew_out.len() != p * p {
        return Err(ManifoldError::DimensionMismatch {
            expected: m,
            got: s_vec.len(),
        });
    }
    skew_out.fill(0.0);
    let inv_sqrt2 = 1.0 / libm::sqrt(2.0);
    let mut k = 0usize;
    for j in 0..p {
        for i in (j + 1)..p {
            let v = s_vec[k] * inv_sqrt2;
            skew_out[idx(i, j, p)] = v;
            skew_out[idx(j, i, p)] = -v;
            k += 1;
        }
    }
    Ok(())
}

/// Adjoint map of `vec_to_skew_isometric`: maps `p x p` matrix `M` to gradient w.r.t. `s_vec`
/// satisfying `<M, S(ds)>_F == <grad_s, ds>_2`.
pub fn skew_to_vec_isometric(p: usize, mat: &[f64], s_vec_out: &mut [f64]) -> Result<(), ManifoldError> {
    let m = p * (p.saturating_sub(1)) / 2;
    if mat.len() != p * p || s_vec_out.len() != m {
        return Err(ManifoldError::DimensionMismatch {
            expected: p * p,
            got: mat.len(),
        });
    }
    let sqrt2 = libm::sqrt(2.0);
    let mut k = 0usize;
    for j in 0..p {
        for i in (j + 1)..p {
            s_vec_out[k] = (mat[idx(i, j, p)] - mat[idx(j, i, p)]) / sqrt2;
            k += 1;
        }
    }
    Ok(())
}

/// Compute `R = exp(skew(s_in))` and the exact reverse-mode adjoint `(d exp_S)^*(cotangent_r)`.
pub fn d_expm_skew_vjp(
    p: usize,
    s_in: &[f64],
    cotangent_r: &[f64],
    exp_out: &mut [f64],
    grad_s_skew_out: &mut [f64],
) -> Result<(), ManifoldError> {
    let n2 = p * p;
    if s_in.len() != n2 || cotangent_r.len() != n2 || exp_out.len() != n2 || grad_s_skew_out.len() != n2 {
        return Err(ManifoldError::DimensionMismatch {
            expected: n2,
            got: s_in.len(),
        });
    }
    if p == 0 {
        return Ok(());
    }
    if p == 1 {
        exp_out[0] = 1.0;
        grad_s_skew_out[0] = 0.0;
        return Ok(());
    }
    if !all_finite(s_in) || !all_finite(cotangent_r) {
        return Err(ManifoldError::NumericalFailure("non-finite input in d_expm_skew_vjp"));
    }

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
    let theta_13 = 5.371920351148152;
    let mut s_pow: u32 = 0;
    let mut scale = 1.0;
    if norm1 > theta_13 {
        let ceil_log2 = libm::ceil(libm::log2(norm1 / theta_13));
        if !ceil_log2.is_finite() || ceil_log2 > 60.0 {
            return Err(ManifoldError::NumericalFailure("scaling overflow in d_expm_skew_vjp"));
        }
        s_pow = if ceil_log2 > 0.0 { ceil_log2 as u32 } else { 0 };
        scale = libm::ldexp(1.0, -(s_pow as i32));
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

    let mut lhs_orig = vec![0.0; n2];
    let mut rhs = vec![0.0; n2];
    for i in 0..n2 {
        lhs_orig[i] = v[i] - u[i];
        rhs[i] = v[i] + u[i];
    }
    let mut lhs_lu = lhs_orig.clone();
    lu_solve_multi(p, p, &mut lhs_lu, &mut rhs)?;

    let mut r_chain: Vec<Vec<f64>> = Vec::with_capacity(s_pow as usize);
    let mut cur = rhs;
    for _ in 0..s_pow {
        r_chain.push(cur.clone());
        let mut next = vec![0.0; n2];
        gemm_nn(p, p, p, &cur, &cur, &mut next);
        cur = next;
    }
    exp_out.copy_from_slice(&cur);

    // Reverse mode: 1) un-squaring
    let mut r_bar = cotangent_r.to_vec();
    let mut t1 = vec![0.0; n2];
    let mut t2 = vec![0.0; n2];
    for rl in r_chain.iter().rev() {
        gemm_nt(p, p, p, &r_bar, rl, &mut t1);
        gemm_tn(p, p, p, rl, &r_bar, &mut t2);
        for i in 0..n2 {
            r_bar[i] = t1[i] + t2[i];
        }
    }

    // 2) Reverse of L R_0 = B -> B_bar = L^{-T} R_bar, L_bar = -B_bar R_0^T
    let mut lhs_t = vec![0.0; n2];
    transpose_mat(p, &lhs_orig, &mut lhs_t);
    let mut b_bar = r_bar;
    lu_solve_multi(p, p, &mut lhs_t, &mut b_bar)?;
    let r0 = r_chain.first().map(|v| v.as_slice()).unwrap_or(exp_out);
    let mut l_bar = vec![0.0; n2];
    gemm_nt(p, p, p, &b_bar, r0, &mut l_bar);
    for x in &mut l_bar {
        *x = -*x;
    }

    let mut v_bar = vec![0.0; n2];
    let mut u_bar = vec![0.0; n2];
    for i in 0..n2 {
        v_bar[i] = b_bar[i] + l_bar[i];
        u_bar[i] = b_bar[i] - l_bar[i];
    }

    // 3) Reverse of U = A * W_all and V = A6 * V_high + ...
    let mut a_bar = vec![0.0; n2];
    let mut w_all_bar = vec![0.0; n2];
    gemm_nt(p, p, p, &u_bar, &w_all, &mut a_bar);
    gemm_tn(p, p, p, &a, &u_bar, &mut w_all_bar);

    let mut a6_bar = vec![0.0; n2];
    let mut w_high_bar = vec![0.0; n2];
    gemm_nt(p, p, p, &w_all_bar, &w_high, &mut a6_bar);
    gemm_tn(p, p, p, &a6, &w_all_bar, &mut w_high_bar);

    let mut v_a6_bar = vec![0.0; n2];
    let mut v_high_bar = vec![0.0; n2];
    gemm_nt(p, p, p, &v_bar, &v_high, &mut v_a6_bar);
    gemm_tn(p, p, p, &a6, &v_bar, &mut v_high_bar);

    let mut a4_bar = vec![0.0; n2];
    let mut a2_bar = vec![0.0; n2];
    for i in 0..n2 {
        a6_bar[i] += v_a6_bar[i]
            + PADE13_B[7] * w_all_bar[i]
            + PADE13_B[13] * w_high_bar[i]
            + PADE13_B[6] * v_bar[i]
            + PADE13_B[12] * v_high_bar[i];
        a4_bar[i] = PADE13_B[5] * w_all_bar[i]
            + PADE13_B[11] * w_high_bar[i]
            + PADE13_B[4] * v_bar[i]
            + PADE13_B[10] * v_high_bar[i];
        a2_bar[i] = PADE13_B[3] * w_all_bar[i]
            + PADE13_B[9] * w_high_bar[i]
            + PADE13_B[2] * v_bar[i]
            + PADE13_B[8] * v_high_bar[i];
    }

    // 4) Reverse of A6 = A2 * A4, A4 = A2 * A2, A2 = A * A
    gemm_nt(p, p, p, &a6_bar, &a4, &mut t1);
    gemm_tn(p, p, p, &a2, &a6_bar, &mut t2);
    for i in 0..n2 {
        a2_bar[i] += t1[i];
        a4_bar[i] += t2[i];
    }

    gemm_nt(p, p, p, &a4_bar, &a2, &mut t1);
    gemm_tn(p, p, p, &a2, &a4_bar, &mut t2);
    for i in 0..n2 {
        a2_bar[i] += t1[i] + t2[i];
    }

    gemm_nt(p, p, p, &a2_bar, &a, &mut t1);
    gemm_tn(p, p, p, &a, &a2_bar, &mut t2);
    for i in 0..n2 {
        a_bar[i] += t1[i] + t2[i];
    }

    skew_part(p, &a_bar, grad_s_skew_out);
    for v in grad_s_skew_out.iter_mut() {
        *v *= scale;
    }
    if !all_finite(grad_s_skew_out) {
        return Err(ManifoldError::NumericalFailure("non-finite gradient in d_expm_skew_vjp"));
    }
    Ok(())
}

/// Compute `C = cay(skew(s_in))` and the exact reverse-mode adjoint `(d cay_S)^*(cotangent_c)`.
pub fn d_cayley_skew_vjp(
    p: usize,
    s_in: &[f64],
    cotangent_c: &[f64],
    cay_out: &mut [f64],
    grad_s_skew_out: &mut [f64],
) -> Result<(), ManifoldError> {
    let n2 = p * p;
    if s_in.len() != n2 || cotangent_c.len() != n2 || cay_out.len() != n2 || grad_s_skew_out.len() != n2 {
        return Err(ManifoldError::DimensionMismatch {
            expected: n2,
            got: s_in.len(),
        });
    }
    if !all_finite(s_in) || !all_finite(cotangent_c) {
        return Err(ManifoldError::NumericalFailure("non-finite input in d_cayley_skew_vjp"));
    }
    if p <= 1 {
        if p == 1 {
            cay_out[0] = 1.0;
            grad_s_skew_out[0] = 0.0;
        }
        return Ok(());
    }
    let mut a = vec![0.0; n2];
    skew_part(p, s_in, &mut a);

    let mut lhs_orig = vec![0.0; n2];
    let mut rhs = vec![0.0; n2];
    for i in 0..n2 {
        lhs_orig[i] = -0.5 * a[i];
        rhs[i] = 0.5 * a[i];
    }
    for j in 0..p {
        lhs_orig[idx(j, j, p)] += 1.0;
        rhs[idx(j, j, p)] += 1.0;
    }
    let mut lhs_lu = lhs_orig.clone();
    lu_solve_multi(p, p, &mut lhs_lu, &mut rhs)?;
    cay_out.copy_from_slice(&rhs);

    let mut lhs_t = vec![0.0; n2];
    transpose_mat(p, &lhs_orig, &mut lhs_t);
    let mut b_bar = cotangent_c.to_vec();
    lu_solve_multi(p, p, &mut lhs_t, &mut b_bar)?;
    let mut l_bar = vec![0.0; n2];
    gemm_nt(p, p, p, &b_bar, cay_out, &mut l_bar);
    let mut a_bar = vec![0.0; n2];
    for i in 0..n2 {
        a_bar[i] = 0.5 * (b_bar[i] + l_bar[i]);
    }
    skew_part(p, &a_bar, grad_s_skew_out);
    if !all_finite(grad_s_skew_out) {
        return Err(ManifoldError::NumericalFailure("non-finite gradient in d_cayley_skew_vjp"));
    }
    Ok(())
}
