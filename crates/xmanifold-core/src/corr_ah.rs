//! Permutation-invariant `CorrArchakovHansen(d)` (`gamma = vecl(log R)`, Archakov & Hansen 2021)
//! with hybrid Banach/Newton `to_corr` inversion and exact Implicit Function Theorem VJP.

use alloc::vec;

use crate::chol_spd::{
    check_correlation_matrix, d_sym_expm_from_eigh, divided_diff_exp, sym_eigh, sym_expm,
    sym_logm_spd,
};
use crate::linalg::{all_finite, dot, idx, lu_solve_multi};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Column-major strictly lower-triangular index for `0 <= j < i < d`.
#[inline]
pub fn vecl_index(i: usize, j: usize, d: usize) -> usize {
    debug_assert!(j < i && i < d, "vecl_index requires 0 <= j < i < d");
    j * d - j * (j + 1) / 2 + (i - j - 1)
}

fn fill_a_matrix(d: usize, gamma: &[f64], diag_x: &[f64], out: &mut [f64]) {
    for i in 0..d {
        out[idx(i, i, d)] = diag_x[i];
        for j in 0..i {
            let v = gamma[vecl_index(i, j, d)];
            out[idx(i, j, d)] = v;
            out[idx(j, i, d)] = v;
        }
    }
}

fn build_diag_jacobian(d: usize, evals: &[f64], evecs: &[f64], j_out: &mut [f64]) {
    let mut phi = vec![0.0; d * d];
    for b in 0..d {
        for a in b..d {
            let val = divided_diff_exp(evals[a], evals[b]);
            phi[idx(a, b, d)] = val;
            phi[idx(b, a, d)] = val;
        }
    }
    // J_{ij} = sum_{a, b} (V_{i,a} V_{j,a}) Phi_{a,b} (V_{i,b} V_{j,b})
    let mut v_sq_row = vec![0.0; d];
    for i in 0..d {
        for j in i..d {
            for a in 0..d {
                v_sq_row[a] = evecs[idx(i, a, d)] * evecs[idx(j, a, d)];
            }
            let mut sum = 0.0;
            for b in 0..d {
                let vb = v_sq_row[b];
                let mut col_sum = 0.0;
                for a in 0..d {
                    col_sum += v_sq_row[a] * phi[idx(a, b, d)];
                }
                sum += col_sum * vb;
            }
            j_out[idx(i, j, d)] = sum;
            j_out[idx(j, i, d)] = sum;
        }
    }
}

/// Permutation-invariant correlation manifold via `gamma = vecl(log R)` (`Archakov & Hansen 2021`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CorrArchakovHansen {
    pub d: usize,
}

impl CorrArchakovHansen {
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        if d < 2 {
            return Err(ManifoldError::InvalidParameter(
                "CorrArchakovHansen requires d >= 2",
            ));
        }
        Ok(Self { d })
    }

    /// Map full-rank correlation matrix `R` to `gamma = vecl(log R)`.
    pub fn from_corr(&self, r_colmajor: &[f64], gamma_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(r_colmajor.len(), d * d)?;
        check_len(gamma_out.len(), self.ambient_dim())?;
        check_correlation_matrix(d, r_colmajor, 1e-6)?;

        let mut log_r = vec![0.0; d * d];
        sym_logm_spd(d, r_colmajor, &mut log_r)?;
        for j in 0..d {
            for i in (j + 1)..d {
                gamma_out[vecl_index(i, j, d)] = 0.5 * (log_r[idx(i, j, d)] + log_r[idx(j, i, d)]);
            }
        }
        Ok(())
    }

    /// Reconstruct correlation matrix `R = exp(A[x^*])` and equilibrium diagonal `x^*`.
    pub fn to_corr_and_diag(
        &self,
        gamma: &[f64],
        r_colmajor_out: &mut [f64],
        diag_x_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(gamma.len(), self.ambient_dim())?;
        check_len(r_colmajor_out.len(), d * d)?;
        check_len(diag_x_out.len(), d)?;
        if !all_finite(gamma) {
            return Err(ManifoldError::NumericalFailure("non-finite gamma in Archakov-Hansen"));
        }

        let mut x = vec![0.0; d];
        let mut a = vec![0.0; d * d];
        let mut exp_a = vec![0.0; d * d];
        let mut exp_cand = vec![0.0; d * d];
        let mut jac = vec![0.0; d * d];
        let mut converged = false;

        for _iter in 0..80 {
            fill_a_matrix(d, gamma, &x, &mut a);
            sym_expm(d, &a, &mut exp_a)?;

            let mut max_err = 0.0_f64;
            for i in 0..d {
                let dii = exp_a[idx(i, i, d)];
                if !dii.is_finite() || dii <= 0.0 {
                    return Err(ManifoldError::NumericalFailure("non-positive diag(exp(A))"));
                }
                let err = libm::fabs(dii - 1.0);
                if err > max_err {
                    max_err = err;
                }
            }
            if max_err <= 1e-13 {
                converged = true;
                break;
            }

            if max_err < 0.25 {
                let (evals, evecs) = sym_eigh(d, &a)?;
                build_diag_jacobian(d, &evals, &evecs, &mut jac);
                let mut rhs = vec![0.0; d];
                for i in 0..d {
                    rhs[i] = exp_a[idx(i, i, d)] - 1.0;
                }
                if lu_solve_multi(d, 1, &mut jac, &mut rhs).is_ok() {
                    let mut x_cand = vec![0.0; d];
                    for i in 0..d {
                        x_cand[i] = x[i] - rhs[i];
                    }
                    fill_a_matrix(d, gamma, &x_cand, &mut a);
                    if sym_expm(d, &a, &mut exp_cand).is_ok() {
                        let cand_err = (0..d)
                            .map(|i| libm::fabs(exp_cand[idx(i, i, d)] - 1.0))
                            .fold(0.0_f64, |acc, v| if v > acc { v } else { acc });
                        if cand_err < max_err {
                            x = x_cand;
                            exp_a.copy_from_slice(&exp_cand);
                            if cand_err <= 1e-13 {
                                converged = true;
                                break;
                            }
                            continue;
                        }
                    }
                }
            }

            // Banach contraction fallback: x <- x - log(diag(exp(A[x])))
            for i in 0..d {
                x[i] -= libm::log(exp_a[idx(i, i, d)]);
            }
        }

        if !converged {
            fill_a_matrix(d, gamma, &x, &mut a);
            sym_expm(d, &a, &mut exp_a)?;
            let final_err = (0..d)
                .map(|i| libm::fabs(exp_a[idx(i, i, d)] - 1.0))
                .fold(0.0_f64, |acc, v| if v > acc { v } else { acc });
            if final_err > 1e-11 {
                return Err(ManifoldError::NumericalFailure(
                    "Archakov-Hansen fixed-point solver did not converge",
                ));
            }
        }

        for j in 0..d {
            r_colmajor_out[idx(j, j, d)] = 1.0;
            for i in (j + 1)..d {
                let v = 0.5 * (exp_a[idx(i, j, d)] + exp_a[idx(j, i, d)]);
                r_colmajor_out[idx(i, j, d)] = v;
                r_colmajor_out[idx(j, i, d)] = v;
            }
        }
        diag_x_out.copy_from_slice(&x);
        Ok(())
    }

    /// Reconstruct correlation matrix `R = exp(A[x^*])`.
    pub fn to_corr(&self, gamma: &[f64], r_colmajor_out: &mut [f64]) -> Result<(), ManifoldError> {
        let mut diag_x = vec![0.0; self.d];
        self.to_corr_and_diag(gamma, r_colmajor_out, &mut diag_x)
    }

    /// Exact Implicit Function Theorem VJP from correlation gradient `egrad_r` to `egrad_gamma`.
    pub fn pullback_corr_grad(
        &self,
        gamma: &[f64],
        egrad_r_colmajor: &[f64],
        egrad_gamma_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(gamma.len(), self.ambient_dim())?;
        check_len(egrad_r_colmajor.len(), d * d)?;
        check_len(egrad_gamma_out.len(), self.ambient_dim())?;
        if !all_finite(egrad_r_colmajor) {
            return Err(ManifoldError::NumericalFailure("non-finite egrad_r in Archakov-Hansen"));
        }

        let mut r_mat = vec![0.0; d * d];
        let mut x_star = vec![0.0; d];
        self.to_corr_and_diag(gamma, &mut r_mat, &mut x_star)?;

        let mut a = vec![0.0; d * d];
        fill_a_matrix(d, gamma, &x_star, &mut a);
        let (evals, evecs) = sym_eigh(d, &a)?;

        let mut g_sym = vec![0.0; d * d];
        for j in 0..d {
            for i in j..d {
                let v = 0.5 * (egrad_r_colmajor[idx(i, j, d)] + egrad_r_colmajor[idx(j, i, d)]);
                g_sym[idx(i, j, d)] = v;
                g_sym[idx(j, i, d)] = v;
            }
        }

        let mut a_bar = vec![0.0; d * d];
        d_sym_expm_from_eigh(d, &evals, &evecs, &g_sym, &mut a_bar);

        let mut jac = vec![0.0; d * d];
        build_diag_jacobian(d, &evals, &evecs, &mut jac);
        let mut mu = vec![0.0; d];
        for i in 0..d {
            mu[i] = a_bar[idx(i, i, d)];
        }
        lu_solve_multi(d, 1, &mut jac, &mut mu)?;

        let mut g_adj = g_sym;
        for i in 0..d {
            g_adj[idx(i, i, d)] -= mu[i];
        }
        let mut a_tilde = vec![0.0; d * d];
        d_sym_expm_from_eigh(d, &evals, &evecs, &g_adj, &mut a_tilde);

        for j in 0..d {
            for i in (j + 1)..d {
                egrad_gamma_out[vecl_index(i, j, d)] =
                    a_tilde[idx(i, j, d)] + a_tilde[idx(j, i, d)];
            }
        }
        Ok(())
    }

    /// Permute `gamma` under variable permutation `perm` (`new_var[i] = old_var[perm[i]]`).
    pub fn permute_gamma(
        &self,
        gamma: &[f64],
        perm: &[usize],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(gamma.len(), self.ambient_dim())?;
        check_len(perm.len(), d)?;
        check_len(out.len(), self.ambient_dim())?;
        let mut seen = vec![false; d];
        for &p in perm {
            if p >= d || seen[p] {
                return Err(ManifoldError::InvalidParameter("invalid permutation"));
            }
            seen[p] = true;
        }
        for j in 0..d {
            for i in (j + 1)..d {
                let pi = perm[i];
                let pj = perm[j];
                let (hi, lo) = if pi > pj { (pi, pj) } else { (pj, pi) };
                out[vecl_index(i, j, d)] = gamma[vecl_index(hi, lo, d)];
            }
        }
        Ok(())
    }
}

impl Manifold for CorrArchakovHansen {
    fn name(&self) -> &'static str {
        "CorrArchakovHansen"
    }

    fn ambient_dim(&self) -> usize {
        self.d * (self.d - 1) / 2
    }

    fn intrinsic_dim(&self) -> usize {
        self.ambient_dim()
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Euclidean
    }

    fn default_retraction(&self) -> RetractionKind {
        RetractionKind::Exp
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Parallel
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        out.fill(0.0);
        Ok(())
    }

    fn check_point(&self, x: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite gamma"));
        }
        Ok(0.0)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite tangent gamma"));
        }
        Ok(0.0)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite gamma"));
        }
        out.copy_from_slice(x);
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite tangent gamma"));
        }
        out.copy_from_slice(u);
        Ok(())
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        self.proj_tangent(x, egrad, rgrad)
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        Ok(dot(xi, eta))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        if kind != RetractionKind::Exp && kind != RetractionKind::Normalized {
            return Err(ManifoldError::InvalidParameter(
                "CorrArchakovHansen supports Exp or Normalized retraction",
            ));
        }
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite retract input"));
        }
        for i in 0..self.ambient_dim() {
            out[i] = x[i] + xi[i];
        }
        Ok(())
    }

    fn vector_transport(
        &self,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
        x_new: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        check_len(x_new.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        out.copy_from_slice(eta);
        Ok(())
    }

    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(egrad.len(), self.ambient_dim())?;
        check_len(ehvp.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(rhvp.len(), self.ambient_dim())?;
        rhvp.copy_from_slice(ehvp);
        Ok(())
    }
}
