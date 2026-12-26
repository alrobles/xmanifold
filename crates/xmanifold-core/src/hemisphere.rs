//! Product of open upper hemispheres `HemisphereProduct(d) = \prod_{i=1}^{d-1} S_+^i`
//! (`x^{(i)} in R^{i+1}, ||x^{(i)}||_2 = 1, x^{(i)}_i >= eps_diag > 0`), reusing `Sphere`.

use alloc::vec;

use crate::chol_spd::{check_correlation_matrix, cholesky_lower, lower_tri_mul_lt};
use crate::linalg::{all_finite, dot, frob_sq, gemm_nn, idx};
use crate::sphere::Sphere;
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

#[inline]
fn hemi_row_range(i: usize) -> (usize, usize) {
    let start = i * (i + 1) / 2 - 1;
    (start, start + i + 1)
}

/// Product of open upper hemispheres `prod_{i=1}^{d-1} S_+^i` representing unit-row
/// Cholesky factors of full-rank correlation matrices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HemisphereProduct {
    pub d: usize,
    pub retraction: RetractionKind,
    eps_diag: f64,
}

impl HemisphereProduct {
    #[inline]
    pub fn eps_diag(&self) -> f64 {
        self.eps_diag
    }
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        Self::with_retraction(d, RetractionKind::Exp)
    }

    pub fn with_retraction(d: usize, retraction: RetractionKind) -> Result<Self, ManifoldError> {
        Self::with_eps_diag(d, retraction, 1.0e-7)
    }

    pub fn with_eps_diag(
        d: usize,
        retraction: RetractionKind,
        eps_diag: f64,
    ) -> Result<Self, ManifoldError> {
        if d < 2 {
            return Err(ManifoldError::InvalidParameter(
                "HemisphereProduct requires d >= 2",
            ));
        }
        if !eps_diag.is_finite() || eps_diag <= 0.0 || eps_diag >= 1.0 {
            return Err(ManifoldError::InvalidParameter(
                "HemisphereProduct eps_diag must be in (0, 1)",
            ));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Normalized => Ok(Self {
                d,
                retraction,
                eps_diag,
            }),
            _ => Err(ManifoldError::InvalidParameter(
                "HemisphereProduct supports Exp or Normalized retraction",
            )),
        }
    }

    fn clamp_upper_cap(&self, row: &mut [f64]) -> Result<(), ManifoldError> {
        let i = row.len() - 1;
        if row[i] >= self.eps_diag {
            return Ok(());
        }
        let off_norm = libm::sqrt(frob_sq(&row[..i]));
        if off_norm <= 1e-15 {
            row.fill(0.0);
            row[i] = 1.0;
            return Ok(());
        }
        let target_off = libm::sqrt(1.0 - self.eps_diag * self.eps_diag);
        let scale = target_off / off_norm;
        for v in &mut row[..i] {
            *v *= scale;
        }
        row[i] = self.eps_diag;
        Ok(())
    }

    /// Map hemisphere product state `x` to lower-triangular Cholesky factor `L` in `O(d^2)`.
    pub fn to_cholesky(&self, x: &[f64], l_colmajor_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(x.len(), self.ambient_dim())?;
        check_len(l_colmajor_out.len(), d * d)?;
        l_colmajor_out.fill(0.0);
        l_colmajor_out[0] = 1.0;
        for i in 1..d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let row = &x[s_idx..e_idx];
            for k in 0..=i {
                l_colmajor_out[idx(i, k, d)] = row[k];
            }
        }
        Ok(())
    }

    /// Map lower-triangular Cholesky factor `L` to hemisphere product state `x` in `O(d^2)`.
    pub fn from_cholesky(&self, l_colmajor: &[f64], x_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(l_colmajor.len(), d * d)?;
        check_len(x_out.len(), self.ambient_dim())?;
        if !all_finite(l_colmajor) {
            return Err(ManifoldError::NumericalFailure("non-finite Cholesky in Hemisphere"));
        }
        if l_colmajor[0] <= 0.0 || libm::fabs(l_colmajor[0] - 1.0) > 1e-6 {
            return Err(ManifoldError::NotOnManifold {
                residual: libm::fabs(l_colmajor[0] - 1.0),
            });
        }
        for i in 1..d {
            if l_colmajor[idx(i, i, d)] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let (s_idx, e_idx) = hemi_row_range(i);
            for k in 0..=i {
                x_out[s_idx + k] = l_colmajor[idx(i, k, d)];
            }
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            let mut norm_row = vec![0.0; i + 1];
            sp.project_point(&x_out[s_idx..e_idx], &mut norm_row)?;
            self.clamp_upper_cap(&mut norm_row)?;
            x_out[s_idx..e_idx].copy_from_slice(&norm_row);
        }
        Ok(())
    }

    /// Map hemisphere product state `x` to correlation matrix `R = L L^T`.
    pub fn to_corr(&self, x: &[f64], r_colmajor_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(r_colmajor_out.len(), d * d)?;
        let mut l = vec![0.0; d * d];
        self.to_cholesky(x, &mut l)?;
        lower_tri_mul_lt(d, &l, r_colmajor_out);
        for i in 0..d {
            r_colmajor_out[idx(i, i, d)] = 1.0;
        }
        Ok(())
    }

    /// Map full-rank correlation matrix `R` to hemisphere product state `x`.
    pub fn from_corr(&self, r_colmajor: &[f64], x_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_correlation_matrix(d, r_colmajor, 1e-6)?;
        let mut l = vec![0.0; d * d];
        cholesky_lower(d, r_colmajor, &mut l)?;
        self.from_cholesky(&l, x_out)
    }

    /// Pack Cholesky-space gradient `egrad_l` directly into ambient hemisphere gradient `egrad_x`.
    pub fn pullback_cholesky_grad(
        &self,
        egrad_l: &[f64],
        egrad_x_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(egrad_l.len(), d * d)?;
        check_len(egrad_x_out.len(), self.ambient_dim())?;
        if !all_finite(egrad_l) {
            return Err(ManifoldError::NumericalFailure("non-finite egrad_l in Hemisphere"));
        }
        for i in 1..d {
            let (s_idx, _) = hemi_row_range(i);
            for k in 0..=i {
                egrad_x_out[s_idx + k] = egrad_l[idx(i, k, d)];
            }
        }
        Ok(())
    }

    /// Pullback from correlation matrix gradient `egrad_r` to ambient hemisphere gradient `egrad_x`.
    pub fn pullback_corr_grad(
        &self,
        x: &[f64],
        egrad_r: &[f64],
        egrad_x_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(egrad_r.len(), d * d)?;
        if !all_finite(egrad_r) {
            return Err(ManifoldError::NumericalFailure("non-finite egrad_r in Hemisphere"));
        }
        let mut l = vec![0.0; d * d];
        self.to_cholesky(x, &mut l)?;
        let mut g_sym = vec![0.0; d * d];
        for j in 0..d {
            for i in j..d {
                let v = egrad_r[idx(i, j, d)] + egrad_r[idx(j, i, d)];
                g_sym[idx(i, j, d)] = v;
                g_sym[idx(j, i, d)] = v;
            }
        }
        let mut g_l = vec![0.0; d * d];
        gemm_nn(d, d, d, &g_sym, &l, &mut g_l);
        self.pullback_cholesky_grad(&g_l, egrad_x_out)
    }

    /// Exact spherical logarithmic map `Log_x(y)` per hemisphere factor.
    pub fn log_map(&self, x: &[f64], y: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(y.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.log_map(&x[s_idx..e_idx], &y[s_idx..e_idx], &mut out[s_idx..e_idx])?;
        }
        Ok(())
    }
}

impl Manifold for HemisphereProduct {
    fn name(&self) -> &'static str {
        "HemisphereProduct"
    }

    fn ambient_dim(&self) -> usize {
        self.d * (self.d + 1) / 2 - 1
    }

    fn intrinsic_dim(&self) -> usize {
        self.d * (self.d - 1) / 2
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Euclidean
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Parallel
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        out.fill(0.0);
        for i in 1..self.d {
            let (_, e_idx) = hemi_row_range(i);
            out[e_idx - 1] = 1.0;
        }
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        let mut max_res = 0.0_f64;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            let res = sp.check_point(&x[s_idx..e_idx], -1.0)?;
            if res > max_res {
                max_res = res;
            }
            let diag = x[e_idx - 1];
            if diag < self.eps_diag {
                let deficit = self.eps_diag - diag;
                if deficit > max_res {
                    max_res = deficit;
                }
            }
        }
        if tol >= 0.0 && max_res > tol {
            return Err(ManifoldError::NotOnManifold { residual: max_res });
        }
        Ok(max_res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        let mut max_res = 0.0_f64;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            let res = sp.check_tangent(&x[s_idx..e_idx], &xi[s_idx..e_idx], -1.0)?;
            if res > max_res {
                max_res = res;
            }
        }
        if tol >= 0.0 && max_res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: max_res });
        }
        Ok(max_res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.project_point(&x[s_idx..e_idx], &mut out[s_idx..e_idx])?;
            self.clamp_upper_cap(&mut out[s_idx..e_idx])?;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.proj_tangent(&x[s_idx..e_idx], &u[s_idx..e_idx], &mut out[s_idx..e_idx])?;
        }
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
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.retract_with(kind, &x[s_idx..e_idx], &xi[s_idx..e_idx], &mut out[s_idx..e_idx])?;
            self.clamp_upper_cap(&mut out[s_idx..e_idx])?;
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
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.vector_transport(
                &x[s_idx..e_idx],
                &xi[s_idx..e_idx],
                &eta[s_idx..e_idx],
                &x_new[s_idx..e_idx],
                &mut out[s_idx..e_idx],
            )?;
        }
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
        for i in 1..self.d {
            let (s_idx, e_idx) = hemi_row_range(i);
            let sp = Sphere::with_retraction(i + 1, self.retraction)?;
            sp.weingarten_hvp(
                &x[s_idx..e_idx],
                &egrad[s_idx..e_idx],
                &ehvp[s_idx..e_idx],
                &xi[s_idx..e_idx],
                &mut rhvp[s_idx..e_idx],
            )?;
        }
        Ok(())
    }
}
