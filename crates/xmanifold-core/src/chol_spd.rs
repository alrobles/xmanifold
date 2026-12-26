//! Shared `#![no_std]` Cholesky, triangular solve, and symmetric eigendecomposition
//! (`sym_eigh`, `sym_expm`, `sym_logm_spd`, Daleckii-Krein `d_sym_expm`) helpers.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, gemm_nn, gemm_nt, gemm_tn, idx, set_identity, sym_part};
use crate::types::{check_len, ManifoldError};

/// Compute lower-triangular Cholesky factor `L` (`S = L L^T`, column-major `d x d`)
/// after symmetrizing `S`. Rejects non-SPD matrices with `ManifoldError::SingularMatrix`.
pub fn cholesky_lower(d: usize, s_colmajor: &[f64], l_out: &mut [f64]) -> Result<(), ManifoldError> {
    if d == 0 {
        return Err(ManifoldError::InvalidParameter("Cholesky requires d >= 1"));
    }
    check_len(s_colmajor.len(), d * d)?;
    check_len(l_out.len(), d * d)?;
    if !all_finite(s_colmajor) {
        return Err(ManifoldError::NumericalFailure("non-finite matrix in Cholesky"));
    }

    let mut max_diag = 0.0_f64;
    for i in 0..d {
        let di = s_colmajor[idx(i, i, d)];
        if di > max_diag {
            max_diag = di;
        }
    }
    if max_diag <= 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let diag_tol = 1e-15 * max_diag;

    l_out.fill(0.0);
    for j in 0..d {
        let mut diag_sq = s_colmajor[idx(j, j, d)];
        for k in 0..j {
            let ljk = l_out[idx(j, k, d)];
            diag_sq -= ljk * ljk;
        }
        if !diag_sq.is_finite() || diag_sq <= diag_tol {
            return Err(ManifoldError::SingularMatrix);
        }
        let ljj = libm::sqrt(diag_sq);
        l_out[idx(j, j, d)] = ljj;

        for i in (j + 1)..d {
            let mut sum = 0.5 * (s_colmajor[idx(i, j, d)] + s_colmajor[idx(j, i, d)]);
            for k in 0..j {
                sum -= l_out[idx(i, k, d)] * l_out[idx(j, k, d)];
            }
            l_out[idx(i, j, d)] = sum / ljj;
        }
    }
    Ok(())
}

/// Compute `S = L * L^T` exploiting lower-triangularity of `L (d x d, col-major)`.
pub fn lower_tri_mul_lt(d: usize, l_colmajor: &[f64], s_out: &mut [f64]) {
    assert_eq!(l_colmajor.len(), d * d, "lower_tri_mul_lt: l_colmajor length mismatch");
    assert_eq!(s_out.len(), d * d, "lower_tri_mul_lt: s_out length mismatch");
    s_out.fill(0.0);
    for j in 0..d {
        for i in j..d {
            let mut sum = 0.0;
            for k in 0..=j {
                sum += l_colmajor[idx(i, k, d)] * l_colmajor[idx(j, k, d)];
            }
            s_out[idx(i, j, d)] = sum;
            s_out[idx(j, i, d)] = sum;
        }
    }
}

/// Forward substitution solving `L * X = B` in-place for lower-triangular `L (d x d)` and
/// `B (d x nrhs)` in `O(d^2 * nrhs)`.
pub fn solve_lower_tri(
    d: usize,
    nrhs: usize,
    l_colmajor: &[f64],
    b_colmajor: &mut [f64],
) -> Result<(), ManifoldError> {
    check_len(l_colmajor.len(), d * d)?;
    check_len(b_colmajor.len(), d * nrhs)?;
    if d == 0 || nrhs == 0 {
        return Ok(());
    }
    if !all_finite(l_colmajor) || !all_finite(b_colmajor) {
        return Err(ManifoldError::NumericalFailure("non-finite input in solve_lower_tri"));
    }
    let mut max_diag = 0.0_f64;
    for i in 0..d {
        let ad = libm::fabs(l_colmajor[idx(i, i, d)]);
        if ad > max_diag {
            max_diag = ad;
        }
    }
    if max_diag == 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let tol = 1e-15 * max_diag;
    for j in 0..nrhs {
        for i in 0..d {
            let lii = l_colmajor[idx(i, i, d)];
            if !lii.is_finite() || libm::fabs(lii) <= tol {
                return Err(ManifoldError::SingularMatrix);
            }
            let mut sum = b_colmajor[idx(i, j, d)];
            for k in 0..i {
                sum -= l_colmajor[idx(i, k, d)] * b_colmajor[idx(k, j, d)];
            }
            b_colmajor[idx(i, j, d)] = sum / lii;
        }
    }
    Ok(())
}

/// Backward substitution solving `L^T * X = B` in-place for lower-triangular `L (d x d)`
/// and `B (d x nrhs)` in `O(d^2 * nrhs)`.
pub fn solve_lower_tri_transpose(
    d: usize,
    nrhs: usize,
    l_colmajor: &[f64],
    b_colmajor: &mut [f64],
) -> Result<(), ManifoldError> {
    check_len(l_colmajor.len(), d * d)?;
    check_len(b_colmajor.len(), d * nrhs)?;
    if d == 0 || nrhs == 0 {
        return Ok(());
    }
    if !all_finite(l_colmajor) || !all_finite(b_colmajor) {
        return Err(ManifoldError::NumericalFailure(
            "non-finite input in solve_lower_tri_transpose",
        ));
    }
    let mut max_diag = 0.0_f64;
    for i in 0..d {
        let ad = libm::fabs(l_colmajor[idx(i, i, d)]);
        if ad > max_diag {
            max_diag = ad;
        }
    }
    if max_diag == 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let tol = 1e-15 * max_diag;
    for j in 0..nrhs {
        for i in (0..d).rev() {
            let lii = l_colmajor[idx(i, i, d)];
            if !lii.is_finite() || libm::fabs(lii) <= tol {
                return Err(ManifoldError::SingularMatrix);
            }
            let mut sum = b_colmajor[idx(i, j, d)];
            for k in (i + 1)..d {
                sum -= l_colmajor[idx(k, i, d)] * b_colmajor[idx(k, j, d)];
            }
            b_colmajor[idx(i, j, d)] = sum / lii;
        }
    }
    Ok(())
}

/// Validate that `R (d x d, col-major)` is a symmetric, unit-diagonal, positive-definite
/// correlation matrix. Returns `max(|R_ij - R_ji|, |R_ii - 1|)`.
pub fn check_correlation_matrix(
    d: usize,
    r_colmajor: &[f64],
    tol: f64,
) -> Result<f64, ManifoldError> {
    if d == 0 {
        return Err(ManifoldError::InvalidParameter("correlation requires d >= 1"));
    }
    check_len(r_colmajor.len(), d * d)?;
    if !all_finite(r_colmajor) {
        return Err(ManifoldError::NumericalFailure("non-finite correlation matrix"));
    }
    let mut max_res = 0.0_f64;
    for j in 0..d {
        let diag_err = libm::fabs(r_colmajor[idx(j, j, d)] - 1.0);
        if diag_err > max_res {
            max_res = diag_err;
        }
        for i in (j + 1)..d {
            let sym_err = libm::fabs(r_colmajor[idx(i, j, d)] - r_colmajor[idx(j, i, d)]);
            if sym_err > max_res {
                max_res = sym_err;
            }
        }
    }
    if tol >= 0.0 && max_res > tol {
        return Err(ManifoldError::NotOnManifold { residual: max_res });
    }
    let mut l_tmp = vec![0.0; d * d];
    cholesky_lower(d, r_colmajor, &mut l_tmp).map_err(|_| ManifoldError::NotOnManifold {
        residual: if max_res > 1.0 { max_res } else { 1.0 },
    })?;
    Ok(max_res)
}

/// Scale-normalized cyclic Jacobi symmetric eigensolver returning `(evals, evecs_colmajor)`
/// such that `S_sym = V * diag(evals) * V^T`.
pub fn sym_eigh(d: usize, s_colmajor: &[f64]) -> Result<(Vec<f64>, Vec<f64>), ManifoldError> {
    if d == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    check_len(s_colmajor.len(), d * d)?;
    if !all_finite(s_colmajor) {
        return Err(ManifoldError::NumericalFailure("non-finite matrix in sym_eigh"));
    }
    let mut a = vec![0.0; d * d];
    sym_part(d, s_colmajor, &mut a);

    let mut max_abs = 0.0_f64;
    for &val in &a {
        let av = libm::fabs(val);
        if av > max_abs {
            max_abs = av;
        }
    }
    let mut v = vec![0.0; d * d];
    set_identity(d, &mut v);
    if max_abs == 0.0 {
        return Ok((vec![0.0; d], v));
    }

    let inv_scale = 1.0 / max_abs;
    for va in &mut a {
        *va *= inv_scale;
    }

    for _ in 0..64 {
        let mut off_max = 0.0;
        for q in 0..d {
            for p in 0..q {
                let apq = libm::fabs(a[idx(p, q, d)]);
                if apq > off_max {
                    off_max = apq;
                }
            }
        }
        if off_max <= 1e-15 {
            break;
        }
        for q in 0..d {
            for p in 0..q {
                let apq = a[idx(p, q, d)];
                if libm::fabs(apq) <= 1e-16 {
                    continue;
                }
                let app = a[idx(p, p, d)];
                let aqq = a[idx(q, q, d)];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + libm::sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + libm::sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / libm::sqrt(1.0 + t * t);
                let s = t * c;

                a[idx(p, p, d)] = app - t * apq;
                a[idx(q, q, d)] = aqq + t * apq;
                a[idx(p, q, d)] = 0.0;
                a[idx(q, p, d)] = 0.0;

                for r in 0..d {
                    if r != p && r != q {
                        let arp = a[idx(r, p, d)];
                        let arq = a[idx(r, q, d)];
                        let np = c * arp - s * arq;
                        let nq = s * arp + c * arq;
                        a[idx(r, p, d)] = np;
                        a[idx(p, r, d)] = np;
                        a[idx(r, q, d)] = nq;
                        a[idx(q, r, d)] = nq;
                    }
                    let vrp = v[idx(r, p, d)];
                    let vrq = v[idx(r, q, d)];
                    v[idx(r, p, d)] = c * vrp - s * vrq;
                    v[idx(r, q, d)] = s * vrp + c * vrq;
                }
            }
        }
    }

    let mut evals = vec![0.0; d];
    for i in 0..d {
        evals[i] = a[idx(i, i, d)] * max_abs;
    }
    Ok((evals, v))
}

/// Matrix exponential `exp(A)` of a real symmetric matrix `A (d x d)` via `sym_eigh`.
pub fn sym_expm(d: usize, a_sym: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
    check_len(a_sym.len(), d * d)?;
    check_len(out.len(), d * d)?;
    let (evals, v) = sym_eigh(d, a_sym)?;
    let mut scaled_v = vec![0.0; d * d];
    for j in 0..d {
        if evals[j] > 700.0 {
            return Err(ManifoldError::NumericalFailure("eigenvalue overflow in sym_expm"));
        }
        let ej = libm::exp(evals[j]);
        for i in 0..d {
            scaled_v[idx(i, j, d)] = v[idx(i, j, d)] * ej;
        }
    }
    gemm_nt(d, d, d, &scaled_v, &v, out);
    Ok(())
}

/// Matrix logarithm `log(S)` of an SPD matrix `S (d x d)` via `sym_eigh`.
pub fn sym_logm_spd(d: usize, s_spd: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
    check_len(s_spd.len(), d * d)?;
    check_len(out.len(), d * d)?;
    let (evals, v) = sym_eigh(d, s_spd)?;
    let max_ev = evals
        .iter()
        .copied()
        .fold(0.0_f64, |acc, x| if x > acc { x } else { acc });
    if max_ev <= 0.0 {
        return Err(ManifoldError::SingularMatrix);
    }
    let tol = 1e-15 * max_ev;
    let mut scaled_v = vec![0.0; d * d];
    for j in 0..d {
        if !evals[j].is_finite() || evals[j] <= tol {
            return Err(ManifoldError::SingularMatrix);
        }
        let lj = libm::log(evals[j]);
        for i in 0..d {
            scaled_v[idx(i, j, d)] = v[idx(i, j, d)] * lj;
        }
    }
    gemm_nt(d, d, d, &scaled_v, &v, out);
    Ok(())
}

/// Divided difference `(exp(lam_i) - exp(lam_j)) / (lam_i - lam_j)` with smooth
/// Taylor branch for `|lam_i - lam_j| < 1e-5`.
#[inline]
pub fn divided_diff_exp(lam_i: f64, lam_j: f64) -> f64 {
    let delta = lam_i - lam_j;
    if libm::fabs(delta) < 1e-5 {
        let mid = 0.5 * (lam_i + lam_j);
        let d2 = delta * delta;
        libm::exp(mid) * (1.0 + d2 / 24.0 + (d2 * d2) / 1920.0)
    } else {
        let (hi, lo) = if lam_i >= lam_j {
            (lam_i, lam_j)
        } else {
            (lam_j, lam_i)
        };
        libm::exp(hi) * (-libm::expm1(lo - hi)) / (hi - lo)
    }
}

/// Exact self-adjoint Daleckii-Krein Fréchet derivative `D exp(A)[E]` for symmetric `A, E`
/// given `A = V * diag(evals) * V^T`.
pub fn d_sym_expm_from_eigh(
    d: usize,
    evals: &[f64],
    evecs: &[f64],
    e_sym: &[f64],
    out: &mut [f64],
) {
    assert_eq!(evals.len(), d, "d_sym_expm_from_eigh: evals length mismatch");
    assert_eq!(evecs.len(), d * d, "d_sym_expm_from_eigh: evecs length mismatch");
    assert_eq!(e_sym.len(), d * d, "d_sym_expm_from_eigh: e_sym length mismatch");
    assert_eq!(out.len(), d * d, "d_sym_expm_from_eigh: out length mismatch");
    let mut tmp = vec![0.0; d * d];
    let mut e_eig = vec![0.0; d * d];
    gemm_tn(d, d, d, evecs, e_sym, &mut tmp);
    gemm_nn(d, d, d, &tmp, evecs, &mut e_eig);

    for j in 0..d {
        for i in j..d {
            let phi = divided_diff_exp(evals[i], evals[j]);
            let val = phi * 0.5 * (e_eig[idx(i, j, d)] + e_eig[idx(j, i, d)]);
            e_eig[idx(i, j, d)] = val;
            e_eig[idx(j, i, d)] = val;
        }
    }

    gemm_nn(d, d, d, evecs, &e_eig, &mut tmp);
    gemm_nt(d, d, d, &tmp, evecs, out);
}
