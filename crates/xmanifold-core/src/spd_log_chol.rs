//! `SpdLogCholesky(d)` (`Lin 2019`, SIAM J. Matrix Anal. Appl.): `O(d^2)` closed-form
//! geodesics, `Exp`, `Log`, parallel transport, and Fréchet mean on SPD matrices `S_{++}^d`
//! parameterized in packed column-major lower-triangular Cholesky space `L_+^d`.

use alloc::vec;

use crate::chol_spd::{cholesky_lower, lower_tri_mul_lt};
use crate::linalg::{all_finite, gemm_nn, idx};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Packed column-major lower-triangular index for `0 <= j <= i < d`.
#[inline]
pub fn packed_chol_idx(i: usize, j: usize, d: usize) -> usize {
    debug_assert!(j <= i && i < d, "packed_chol_idx requires 0 <= j <= i < d");
    j * d - j * (j.saturating_sub(1)) / 2 + (i - j)
}

/// Log-Cholesky SPD manifold `S_{++}^d` represented by packed Cholesky factor `L in L_+^d`
/// of length `d(d + 1) / 2`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpdLogCholesky {
    pub d: usize,
    pub log_diag_bound: f64,
}

impl SpdLogCholesky {
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        if d == 0 {
            return Err(ManifoldError::InvalidParameter(
                "SpdLogCholesky requires d >= 1",
            ));
        }
        Ok(Self {
            d,
            log_diag_bound: 30.0,
        })
    }

    /// Unpack packed Cholesky vector `l_packed` into dense `d x d` column-major `L`.
    pub fn to_lower_dense(&self, l_packed: &[f64], l_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(l_packed.len(), self.ambient_dim())?;
        check_len(l_out.len(), d * d)?;
        l_out.fill(0.0);
        for j in 0..d {
            for i in j..d {
                l_out[idx(i, j, d)] = l_packed[packed_chol_idx(i, j, d)];
            }
        }
        Ok(())
    }

    /// Pack dense `d x d` lower-triangular `L` into packed Cholesky vector `l_packed`.
    pub fn from_lower_dense(
        &self,
        l_dense: &[f64],
        l_packed_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(l_dense.len(), d * d)?;
        check_len(l_packed_out.len(), self.ambient_dim())?;
        for j in 0..d {
            for i in j..d {
                l_packed_out[packed_chol_idx(i, j, d)] = l_dense[idx(i, j, d)];
            }
        }
        Ok(())
    }

    /// Convert packed Cholesky state `l_packed` to SPD matrix `P = L L^T`.
    pub fn to_spd(&self, l_packed: &[f64], spd_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(spd_out.len(), d * d)?;
        self.check_point(l_packed, -1.0)?;
        let mut l_dense = vec![0.0; d * d];
        self.to_lower_dense(l_packed, &mut l_dense)?;
        lower_tri_mul_lt(d, &l_dense, spd_out);
        Ok(())
    }

    /// Factor SPD matrix `P` into packed Cholesky state `l_packed`.
    pub fn from_spd(&self, spd: &[f64], l_packed_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(spd.len(), d * d)?;
        let mut l_dense = vec![0.0; d * d];
        cholesky_lower(d, spd, &mut l_dense)?;
        self.from_lower_dense(&l_dense, l_packed_out)
    }

    /// Pullback gradient `egrad_spd` on `P = L L^T` to Euclidean gradient `egrad_l_packed`.
    pub fn pullback_spd_grad(
        &self,
        l_packed: &[f64],
        egrad_spd: &[f64],
        egrad_l_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(egrad_spd.len(), d * d)?;
        check_len(egrad_l_out.len(), self.ambient_dim())?;
        if !all_finite(l_packed) || !all_finite(egrad_spd) {
            return Err(ManifoldError::NumericalFailure(
                "non-finite input in pullback_spd_grad",
            ));
        }
        let mut l_dense = vec![0.0; d * d];
        self.to_lower_dense(l_packed, &mut l_dense)?;
        let mut g_sym = vec![0.0; d * d];
        for j in 0..d {
            for i in j..d {
                let v = egrad_spd[idx(i, j, d)] + egrad_spd[idx(j, i, d)];
                g_sym[idx(i, j, d)] = v;
                g_sym[idx(j, i, d)] = v;
            }
        }
        let mut g_l = vec![0.0; d * d];
        gemm_nn(d, d, d, &g_sym, &l_dense, &mut g_l);
        self.from_lower_dense(&g_l, egrad_l_out)
    }

    /// Exact closed-form `O(d^2)` Riemannian logarithmic map `Log_L(K)`.
    pub fn log_map(&self, x: &[f64], y: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(y.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(x) || !all_finite(y) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky log_map"));
        }
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            let kjj = y[p_diag];
            if ljj <= 0.0 || kjj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            out[p_diag] = ljj * (libm::log(kjj) - libm::log(ljj));
            for i in (j + 1)..d {
                let p = packed_chol_idx(i, j, d);
                out[p] = y[p] - x[p];
            }
        }
        Ok(())
    }

    /// Exact closed-form `O(d^2)` Log-Cholesky geodesic distance `d(L, K)`.
    pub fn geodesic_distance(&self, x: &[f64], y: &[f64]) -> Result<f64, ManifoldError> {
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(y.len(), m)?;
        if !all_finite(x) || !all_finite(y) {
            return Err(ManifoldError::NumericalFailure(
                "non-finite input in SpdLogCholesky::geodesic_distance",
            ));
        }
        let mut sq = 0.0;
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            let kjj = y[p_diag];
            if !ljj.is_finite() || !kjj.is_finite() || ljj <= 0.0 || kjj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let dl = libm::log(ljj) - libm::log(kjj);
            sq += dl * dl;
            for i in (j + 1)..d {
                let p = packed_chol_idx(i, j, d);
                let diff = x[p] - y[p];
                sq += diff * diff;
            }
        }
        Ok(libm::sqrt(sq))
    }

    /// Closed-form Log-Cholesky Fréchet mean of a non-empty slice of packed Cholesky points.
    pub fn frechet_mean(&self, points: &[&[f64]], out: &mut [f64]) -> Result<(), ManifoldError> {
        if points.is_empty() {
            return Err(ManifoldError::InvalidParameter("frechet_mean requires >= 1 point"));
        }
        let d = self.d;
        let m = self.ambient_dim();
        check_len(out.len(), m)?;
        out.fill(0.0);
        let inv_n = 1.0 / (points.len() as f64);

        for &pt in points {
            check_len(pt.len(), m)?;
            if !all_finite(pt) {
                return Err(ManifoldError::NumericalFailure(
                    "non-finite point in SpdLogCholesky::frechet_mean",
                ));
            }
            for j in 0..d {
                let p_diag = packed_chol_idx(j, j, d);
                let ljj = pt[p_diag];
                if !ljj.is_finite() || ljj <= 0.0 {
                    return Err(ManifoldError::NotOnManifold { residual: 1.0 });
                }
                out[p_diag] += libm::log(ljj) * inv_n;
                for i in (j + 1)..d {
                    let p = packed_chol_idx(i, j, d);
                    out[p] += pt[p] * inv_n;
                }
            }
        }
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let clamped = out[p_diag].clamp(-self.log_diag_bound, self.log_diag_bound);
            out[p_diag] = libm::exp(clamped);
        }
        Ok(())
    }
}

impl Manifold for SpdLogCholesky {
    fn name(&self) -> &'static str {
        "SpdLogCholesky"
    }

    fn ambient_dim(&self) -> usize {
        self.d * (self.d + 1) / 2
    }

    fn intrinsic_dim(&self) -> usize {
        self.ambient_dim()
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Canonical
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
        for j in 0..self.d {
            out[packed_chol_idx(j, j, self.d)] = 1.0;
        }
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky point"));
        }
        let mut max_res = 0.0_f64;
        for j in 0..self.d {
            let ljj = x[packed_chol_idx(j, j, self.d)];
            if ljj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let excess = libm::fabs(libm::log(ljj)) - self.log_diag_bound;
            if excess > max_res {
                max_res = excess;
            }
        }
        if tol >= 0.0 && max_res > tol {
            return Err(ManifoldError::NotOnManifold { residual: max_res });
        }
        Ok(max_res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky tangent"));
        }
        Ok(0.0)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky point"));
        }
        out.copy_from_slice(x);
        for j in 0..self.d {
            let p_diag = packed_chol_idx(j, j, self.d);
            if out[p_diag] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let ld = libm::log(out[p_diag]).clamp(-self.log_diag_bound, self.log_diag_bound);
            out[p_diag] = libm::exp(ld);
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky tangent"));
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
        let d = self.d;
        check_len(x.len(), self.ambient_dim())?;
        check_len(egrad.len(), self.ambient_dim())?;
        check_len(rgrad.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(egrad) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky egrad"));
        }
        rgrad.copy_from_slice(egrad);
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            if ljj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            rgrad[p_diag] = ljj * ljj * egrad[p_diag];
        }
        Ok(())
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(eta.len(), m)?;
        if !all_finite(x) || !all_finite(xi) || !all_finite(eta) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky inner"));
        }
        let mut total = 0.0;
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            if ljj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            total += (xi[p_diag] / ljj) * (eta[p_diag] / ljj);
            for i in (j + 1)..d {
                let p = packed_chol_idx(i, j, d);
                total += xi[p] * eta[p];
            }
        }
        Ok(total)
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
                "SpdLogCholesky supports Exp or Normalized retraction",
            ));
        }
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky retract"));
        }
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            if ljj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let log_new =
                (libm::log(ljj) + xi[p_diag] / ljj).clamp(-self.log_diag_bound, self.log_diag_bound);
            out[p_diag] = libm::exp(log_new);
            for i in (j + 1)..d {
                let p = packed_chol_idx(i, j, d);
                out[p] = x[p] + xi[p];
            }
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
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(eta.len(), m)?;
        check_len(x_new.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(x) || !all_finite(eta) || !all_finite(x_new) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky transport"));
        }
        out.copy_from_slice(eta);
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            let kjj = x_new[p_diag];
            if ljj <= 0.0 || kjj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            out[p_diag] = (kjj / ljj) * eta[p_diag];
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
        let d = self.d;
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(egrad.len(), m)?;
        check_len(ehvp.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(rhvp.len(), m)?;
        if !all_finite(x) || !all_finite(egrad) || !all_finite(ehvp) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdLogCholesky HVP"));
        }
        rhvp.copy_from_slice(ehvp);
        for j in 0..d {
            let p_diag = packed_chol_idx(j, j, d);
            let ljj = x[p_diag];
            if ljj <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            rhvp[p_diag] = ljj * ljj * ehvp[p_diag] + ljj * egrad[p_diag] * xi[p_diag];
        }
        Ok(())
    }
}
