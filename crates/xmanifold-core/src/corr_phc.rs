//! Pole-free Poly-Hyperbolic-Cholesky (`CorrPolyHyperbolic`, Thanwerdas & Pennec 2022)
//! global `O(d^2)` Hadamard diffeomorphism on the full-rank correlation elliptope `C_d^+`.

use alloc::vec;

use crate::chol_spd::{check_correlation_matrix, cholesky_lower, lower_tri_mul_lt};
use crate::linalg::{all_finite, dot, gemm_nn, idx};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

#[inline]
fn scaled_l2_norm(xs: &[f64]) -> Result<f64, ManifoldError> {
    let mut max_abs = 0.0_f64;
    for &v in xs {
        let av = libm::fabs(v);
        if !av.is_finite() {
            return Err(ManifoldError::NumericalFailure("non-finite coordinate in PHC"));
        }
        if av > max_abs {
            max_abs = av;
        }
    }
    if max_abs == 0.0 {
        return Ok(0.0);
    }
    let mut sq = 0.0;
    for &v in xs {
        let s = v / max_abs;
        sq += s * s;
    }
    Ok(max_abs * libm::sqrt(sq))
}

#[inline]
fn row_range(i: usize) -> (usize, usize) {
    let start = i * (i - 1) / 2;
    (start, start + i)
}

#[inline]
fn clamp_radial(w: &mut [f64], r_max: f64) -> Result<(), ManifoldError> {
    let r = scaled_l2_norm(w)?;
    if r > r_max {
        let scale = r_max / r;
        for v in w.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

/// Poly-Hyperbolic-Cholesky (PHC) manifold on the open correlation elliptope `C_d^+`.
///
/// Unconstrained gnomonic coordinates `w in R^{d(d-1)/2}` pack rows `i = 1..d-1` of the
/// hyperbolic Cholesky factor: `L_{i, 0..i} = w^{(i)} / hypot(1, ||w^{(i)}||)`,
/// `L_{i, i} = 1 / hypot(1, ||w^{(i)}||) > 0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CorrPolyHyperbolic {
    pub d: usize,
    pub metric: MetricKind,
    pub r_max: f64,
}

impl CorrPolyHyperbolic {
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        Self::with_metric(d, MetricKind::Canonical)
    }

    pub fn with_metric(d: usize, metric: MetricKind) -> Result<Self, ManifoldError> {
        if d < 2 {
            return Err(ManifoldError::InvalidParameter(
                "CorrPolyHyperbolic requires d >= 2",
            ));
        }
        if metric == MetricKind::Mixed {
            return Err(ManifoldError::InvalidParameter(
                "CorrPolyHyperbolic metric must be Canonical or Euclidean",
            ));
        }
        Ok(Self {
            d,
            metric,
            r_max: 1.0e7,
        })
    }

    /// Map gnomonic coordinates `w` to unit-row lower-triangular Cholesky factor `L` in `O(d^2)`.
    pub fn to_cholesky(&self, w: &[f64], l_colmajor_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(w.len(), self.ambient_dim())?;
        check_len(l_colmajor_out.len(), d * d)?;
        l_colmajor_out.fill(0.0);
        l_colmajor_out[0] = 1.0;

        for i in 1..d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &w[s_idx..e_idx];
            let r_raw = scaled_l2_norm(wi)?;
            let scale_w = if r_raw > self.r_max {
                self.r_max / r_raw
            } else {
                1.0
            };
            let r = r_raw * scale_w;
            let s = libm::hypot(1.0, r);
            for (k, &wik) in wi.iter().enumerate() {
                l_colmajor_out[idx(i, k, d)] = (wik * scale_w) / s;
            }
            l_colmajor_out[idx(i, i, d)] = 1.0 / s;
        }
        Ok(())
    }

    /// Map unit-row lower-triangular Cholesky factor `L` to gnomonic `w` in `O(d^2)`.
    pub fn from_cholesky(&self, l_colmajor: &[f64], w_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(l_colmajor.len(), d * d)?;
        check_len(w_out.len(), self.ambient_dim())?;
        if !all_finite(l_colmajor) {
            return Err(ManifoldError::NumericalFailure("non-finite Cholesky in PHC"));
        }
        if l_colmajor[0] <= 0.0 || libm::fabs(l_colmajor[0] - 1.0) > 1e-6 {
            return Err(ManifoldError::NotOnManifold {
                residual: libm::fabs(l_colmajor[0] - 1.0),
            });
        }

        for i in 1..d {
            let lii = l_colmajor[idx(i, i, d)];
            if lii <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            let mut row_sq = lii * lii;
            for k in 0..i {
                let lik = l_colmajor[idx(i, k, d)];
                row_sq += lik * lik;
            }
            let row_norm = libm::sqrt(row_sq);
            if libm::fabs(row_norm - 1.0) > 1e-6 {
                return Err(ManifoldError::NotOnManifold {
                    residual: libm::fabs(row_norm - 1.0),
                });
            }
            let (s_idx, e_idx) = row_range(i);
            for k in 0..i {
                w_out[s_idx + k] = l_colmajor[idx(i, k, d)] / lii;
            }
            clamp_radial(&mut w_out[s_idx..e_idx], self.r_max)?;
        }
        Ok(())
    }

    /// Map gnomonic `w` to correlation matrix `R = L L^T`.
    pub fn to_corr(&self, w: &[f64], r_colmajor_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(r_colmajor_out.len(), d * d)?;
        let mut l = vec![0.0; d * d];
        self.to_cholesky(w, &mut l)?;
        lower_tri_mul_lt(d, &l, r_colmajor_out);
        for i in 0..d {
            r_colmajor_out[idx(i, i, d)] = 1.0;
        }
        Ok(())
    }

    /// Map full-rank correlation matrix `R` to gnomonic `w`.
    pub fn from_corr(&self, r_colmajor: &[f64], w_out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        check_correlation_matrix(d, r_colmajor, 1e-6)?;
        let mut l = vec![0.0; d * d];
        cholesky_lower(d, r_colmajor, &mut l)?;
        self.from_cholesky(&l, w_out)
    }

    /// Reverse-mode `O(d^2)` pullback from Cholesky gradient `egrad_l` to Euclidean gradient `egrad_w`.
    pub fn pullback_cholesky_grad(
        &self,
        w: &[f64],
        l_colmajor: &[f64],
        egrad_l: &[f64],
        egrad_w_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(w.len(), self.ambient_dim())?;
        check_len(l_colmajor.len(), d * d)?;
        check_len(egrad_l.len(), d * d)?;
        check_len(egrad_w_out.len(), self.ambient_dim())?;
        if !all_finite(w) || !all_finite(l_colmajor) || !all_finite(egrad_l) {
            return Err(ManifoldError::NumericalFailure("non-finite input in pullback_cholesky_grad"));
        }

        for i in 1..d {
            let lii = l_colmajor[idx(i, i, d)];
            let mut ci = lii * egrad_l[idx(i, i, d)];
            for k in 0..i {
                ci += l_colmajor[idx(i, k, d)] * egrad_l[idx(i, k, d)];
            }
            let (s_idx, _) = row_range(i);
            for k in 0..i {
                let lik = l_colmajor[idx(i, k, d)];
                egrad_w_out[s_idx + k] = lii * (egrad_l[idx(i, k, d)] - ci * lik);
            }
        }
        Ok(())
    }

    /// Pullback from correlation matrix gradient `egrad_r` to Euclidean gradient `egrad_w`.
    pub fn pullback_corr_grad(
        &self,
        w: &[f64],
        egrad_r: &[f64],
        egrad_w_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(egrad_r.len(), d * d)?;
        if !all_finite(egrad_r) {
            return Err(ManifoldError::NumericalFailure("non-finite egrad_r in pullback_corr_grad"));
        }
        let mut l = vec![0.0; d * d];
        self.to_cholesky(w, &mut l)?;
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
        self.pullback_cholesky_grad(w, &l, &g_l, egrad_w_out)
    }

    /// Convert gnomonic `w` to hyperbolic geodesic-normal coordinates `z`
    /// (`z^{(i)} = (asinh(r_i) / r_i) w^{(i)}`, ideal for flat Euclidean L-BFGS).
    pub fn to_normal_coords(&self, w: &[f64], z_out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(w.len(), self.ambient_dim())?;
        check_len(z_out.len(), self.ambient_dim())?;
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let r_raw = scaled_l2_norm(&w[s_idx..e_idx])?;
            let clamp_scale = if r_raw > self.r_max {
                self.r_max / r_raw
            } else {
                1.0
            };
            let r = r_raw * clamp_scale;
            let factor = if r < 1e-8 {
                1.0 - (r * r) / 6.0
            } else {
                libm::asinh(r) / r
            };
            for k in s_idx..e_idx {
                z_out[k] = factor * (w[k] * clamp_scale);
            }
        }
        Ok(())
    }

    /// Convert hyperbolic geodesic-normal coordinates `z` back to gnomonic `w`.
    pub fn from_normal_coords(&self, z: &[f64], w_out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(z.len(), self.ambient_dim())?;
        check_len(w_out.len(), self.ambient_dim())?;
        let psi_max = libm::asinh(self.r_max);
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let psi = scaled_l2_norm(&z[s_idx..e_idx])?.min(psi_max);
            let factor = if psi < 1e-8 {
                1.0 + (psi * psi) / 6.0
            } else {
                libm::sinh(psi) / psi
            };
            for k in s_idx..e_idx {
                w_out[k] = factor * z[k];
            }
            clamp_radial(&mut w_out[s_idx..e_idx], self.r_max)?;
        }
        Ok(())
    }

    /// Map geodesic-normal coordinates `z` directly to Cholesky factor `L` in `O(d^2)`.
    pub fn normal_coords_to_cholesky(
        &self,
        z: &[f64],
        l_colmajor_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(z.len(), self.ambient_dim())?;
        check_len(l_colmajor_out.len(), d * d)?;
        l_colmajor_out.fill(0.0);
        l_colmajor_out[0] = 1.0;
        let psi_max = libm::asinh(self.r_max);

        for i in 1..d {
            let (s_idx, e_idx) = row_range(i);
            let zi = &z[s_idx..e_idx];
            let psi_raw = scaled_l2_norm(zi)?;
            let scale_z = if psi_raw > psi_max {
                psi_max / psi_raw
            } else {
                1.0
            };
            let psi = psi_raw * scale_z;
            let (c_tp, sech_p) = if psi < 1e-7 {
                let p2 = psi * psi;
                (1.0 - p2 / 3.0, 1.0 - 0.5 * p2)
            } else {
                (libm::tanh(psi) / psi, 1.0 / libm::cosh(psi))
            };
            for (k, &zik) in zi.iter().enumerate() {
                l_colmajor_out[idx(i, k, d)] = c_tp * (zik * scale_z);
            }
            l_colmajor_out[idx(i, i, d)] = sech_p;
        }
        Ok(())
    }

    /// Reverse-mode `O(d^2)` pullback from Cholesky gradient `egrad_l` to geodesic-normal `z`.
    pub fn pullback_cholesky_grad_normal(
        &self,
        z: &[f64],
        egrad_l: &[f64],
        egrad_z_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        check_len(z.len(), self.ambient_dim())?;
        check_len(egrad_l.len(), d * d)?;
        check_len(egrad_z_out.len(), self.ambient_dim())?;
        if !all_finite(z) || !all_finite(egrad_l) {
            return Err(ManifoldError::NumericalFailure(
                "non-finite input in pullback_cholesky_grad_normal",
            ));
        }
        let psi_max = libm::asinh(self.r_max);

        for i in 1..d {
            let (s_idx, e_idx) = row_range(i);
            let zi = &z[s_idx..e_idx];
            let psi_raw = scaled_l2_norm(zi)?;
            let scale_z = if psi_raw > psi_max {
                psi_max / psi_raw
            } else {
                1.0
            };
            let psi = psi_raw * scale_z;
            let glii = egrad_l[idx(i, i, d)];
            let mut zg = 0.0;
            for (k, &zik) in zi.iter().enumerate() {
                zg += (zik * scale_z) * egrad_l[idx(i, k, d)];
            }
            if psi < 1e-7 {
                let p2 = psi * psi;
                let c0 = 1.0 - p2 / 3.0;
                let c_rad = (-2.0 / 3.0) * zg - glii;
                for (k, &zik) in zi.iter().enumerate() {
                    egrad_z_out[s_idx + k] =
                        scale_z * (c0 * egrad_l[idx(i, k, d)] + c_rad * (zik * scale_z));
                }
            } else {
                let th = libm::tanh(psi);
                let sh = 1.0 / libm::cosh(psi);
                let c_tp = th / psi;
                let dc_dpsi = (sh * sh * psi - th) / (psi * psi);
                let ug = zg / psi;
                let c_u = dc_dpsi * psi * ug - sh * th * glii;
                for (k, &zik) in zi.iter().enumerate() {
                    egrad_z_out[s_idx + k] = scale_z
                        * (c_tp * egrad_l[idx(i, k, d)] + c_u * ((zik * scale_z) / psi));
                }
            }
        }
        Ok(())
    }

    /// Exact Riemannian logarithmic map `Log_w(w_target)` on `CorrPolyHyperbolic`.
    pub fn log_map(
        &self,
        w: &[f64],
        w_target: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let m = self.ambient_dim();
        check_len(w.len(), m)?;
        check_len(w_target.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(w) || !all_finite(w_target) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC log_map input"));
        }
        if self.metric == MetricKind::Euclidean {
            for i in 0..m {
                out[i] = w_target[i] - w[i];
            }
            return Ok(());
        }

        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wa = &w[s_idx..e_idx];
            let wb = &w_target[s_idx..e_idx];
            let ra = scaled_l2_norm(wa)?;
            let rb = scaled_l2_norm(wb)?;
            let sa = libm::hypot(1.0, ra);
            let sb = libm::hypot(1.0, rb);
            let mut diff_vec = vec![0.0; i];
            for k in 0..i {
                diff_vec[k] = wa[k] - wb[k];
            }
            let diff_norm = scaled_l2_norm(&diff_vec)?;
            let diff2 = diff_norm * diff_norm;
            let dr2 = (ra - rb) * (ra + rb);
            let ds = sa + sb;
            let chord2 = (diff2 - (dr2 * dr2) / (ds * ds)).max(0.0);
            let theta = 2.0 * libm::asinh(0.5 * libm::sqrt(chord2));
            if theta < 1e-13 {
                for k in 0..i {
                    out[s_idx + k] = wb[k] - wa[k];
                }
            } else {
                let neg_q = libm::cosh(theta);
                let scale = theta / libm::sinh(theta);
                if !neg_q.is_finite() || !scale.is_finite() {
                    return Err(ManifoldError::NumericalFailure("overflow in PHC log_map"));
                }
                for k in 0..i {
                    out[s_idx + k] = scale * (wb[k] - neg_q * wa[k]);
                }
            }
        }
        Ok(())
    }

    /// Exact geodesic distance `d(w_a, w_b)` in `O(d^2)`.
    pub fn geodesic_distance(&self, w_a: &[f64], w_b: &[f64]) -> Result<f64, ManifoldError> {
        let mut xi = vec![0.0; self.ambient_dim()];
        self.log_map(w_a, w_b, &mut xi)?;
        self.norm(w_a, &xi)
    }
}

impl Manifold for CorrPolyHyperbolic {
    fn name(&self) -> &'static str {
        "CorrPolyHyperbolic"
    }

    fn ambient_dim(&self) -> usize {
        self.d * (self.d - 1) / 2
    }

    fn intrinsic_dim(&self) -> usize {
        self.ambient_dim()
    }

    fn metric_kind(&self) -> MetricKind {
        self.metric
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

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC point"));
        }
        let mut max_excess = 0.0_f64;
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let r = scaled_l2_norm(&x[s_idx..e_idx])?;
            if r > self.r_max {
                let ex = r - self.r_max;
                if ex > max_excess {
                    max_excess = ex;
                }
            }
        }
        if tol >= 0.0 && max_excess > tol {
            return Err(ManifoldError::NotOnManifold {
                residual: max_excess,
            });
        }
        Ok(max_excess)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC tangent"));
        }
        Ok(0.0)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC point"));
        }
        out.copy_from_slice(x);
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            clamp_radial(&mut out[s_idx..e_idx], self.r_max)?;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC tangent"));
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
        check_len(x.len(), self.ambient_dim())?;
        check_len(egrad.len(), self.ambient_dim())?;
        check_len(rgrad.len(), self.ambient_dim())?;
        if !all_finite(x) || !all_finite(egrad) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC egrad"));
        }
        if self.metric == MetricKind::Euclidean {
            rgrad.copy_from_slice(egrad);
            return Ok(());
        }
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &x[s_idx..e_idx];
            let gi = &egrad[s_idx..e_idx];
            let wg = dot(wi, gi);
            for k in 0..i {
                rgrad[s_idx + k] = gi[k] + wg * wi[k];
            }
        }
        Ok(())
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(eta.len(), m)?;
        if self.metric == MetricKind::Euclidean {
            return Ok(dot(xi, eta));
        }
        let mut total = 0.0;
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &x[s_idx..e_idx];
            let xii = &xi[s_idx..e_idx];
            let eti = &eta[s_idx..e_idx];
            let r = scaled_l2_norm(wi)?;
            if r > 0.0 {
                // Cancellation-free decomposition into radial u and orthogonal subspace
                let inv_r = 1.0 / r;
                let mut beta_x = 0.0;
                let mut beta_e = 0.0;
                for k in 0..i {
                    let uk = wi[k] * inv_r;
                    beta_x += uk * xii[k];
                    beta_e += uk * eti[k];
                }
                let mut perp_dot = 0.0;
                for k in 0..i {
                    let uk = wi[k] * inv_r;
                    perp_dot += (xii[k] - beta_x * uk) * (eti[k] - beta_e * uk);
                }
                total += perp_dot + (beta_x * beta_e) / (1.0 + r * r);
            } else {
                total += dot(xii, eti);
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
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC retract input"));
        }
        if self.metric == MetricKind::Euclidean || kind == RetractionKind::Normalized {
            if kind != RetractionKind::Exp && kind != RetractionKind::Normalized {
                return Err(ManifoldError::InvalidParameter(
                    "CorrPolyHyperbolic supports Exp or Normalized retraction",
                ));
            }
            for i in 0..m {
                out[i] = x[i] + xi[i];
            }
            for i in 1..self.d {
                let (s_idx, e_idx) = row_range(i);
                clamp_radial(&mut out[s_idx..e_idx], self.r_max)?;
            }
            return Ok(());
        }
        if kind != RetractionKind::Exp {
            return Err(ManifoldError::InvalidParameter(
                "CorrPolyHyperbolic supports Exp or Normalized retraction",
            ));
        }

        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &x[s_idx..e_idx];
            let xii = &xi[s_idx..e_idx];
            let r = scaled_l2_norm(wi)?;
            if r > 0.0 {
                let s = libm::hypot(1.0, r);
                let inv_r = 1.0 / r;
                let mut beta = 0.0;
                for k in 0..i {
                    beta += (wi[k] * inv_r) * xii[k];
                }
                let mut perp = vec![0.0; i];
                for k in 0..i {
                    perp[k] = xii[k] - beta * (wi[k] * inv_r);
                }
                let b = beta / s;
                let np = scaled_l2_norm(&perp)?;
                let th_raw = libm::hypot(np, b);
                let step_scale = if th_raw > 30.0 { 30.0 / th_raw } else { 1.0 };
                let th = th_raw * step_scale;
                let b_s = b * step_scale;
                let np_s = np * step_scale;
                if th < 1e-8 {
                    for k in 0..i {
                        out[s_idx + k] = wi[k] + xii[k] * step_scale;
                    }
                } else {
                    let ch = libm::cosh(th);
                    let sh = libm::sinh(th);
                    let sh_th = sh / th;
                    let c_rad = if b_s >= 0.0 {
                        r * ch + (b_s * s) * sh_th
                    } else {
                        let sh_th2 = sh_th * sh_th;
                        let num = r * r + sh_th2 * (r * r * np_s * np_s - b_s * b_s);
                        let den = r * ch + (-b_s * s) * sh_th;
                        num / den
                    };
                    for k in 0..i {
                        out[s_idx + k] = c_rad * (wi[k] * inv_r) + (sh_th * step_scale) * perp[k];
                    }
                }
            } else {
                let th_raw = scaled_l2_norm(xii)?;
                let step_scale = if th_raw > 30.0 { 30.0 / th_raw } else { 1.0 };
                let th = th_raw * step_scale;
                let sh_th = if th < 1e-8 {
                    1.0 + th * th / 6.0
                } else {
                    libm::sinh(th) / th
                };
                for k in 0..i {
                    out[s_idx + k] = (sh_th * step_scale) * xii[k];
                }
            }
            clamp_radial(&mut out[s_idx..e_idx], self.r_max)?;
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
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(eta.len(), m)?;
        check_len(x_new.len(), m)?;
        check_len(out.len(), m)?;
        if !all_finite(x) || !all_finite(eta) || !all_finite(x_new) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC transport input"));
        }
        if self.metric == MetricKind::Euclidean {
            out.copy_from_slice(eta);
            return Ok(());
        }

        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &x[s_idx..e_idx];
            let wni = &x_new[s_idx..e_idx];
            let eti = &eta[s_idx..e_idx];

            let r1 = scaled_l2_norm(wi)?;
            let r2 = scaled_l2_norm(wni)?;
            let sw = libm::hypot(1.0, r1);
            let swn = libm::hypot(1.0, r2);

            // O(i) cancellation-free -Q(h_1, h_2) = 1 + 0.5 * chord^2
            let mut diff_vec = vec![0.0; i];
            for k in 0..i {
                diff_vec[k] = wi[k] - wni[k];
            }
            let diff_norm = scaled_l2_norm(&diff_vec)?;
            let dr2 = (r1 - r2) * (r1 + r2);
            let ds = sw + swn;
            let chord2 = (diff_norm * diff_norm - (dr2 * dr2) / (ds * ds)).max(0.0);
            let minus_q = 1.0 + 0.5 * chord2;

            let mut q_hn_v = 0.0;
            for k in 0..i {
                q_hn_v += (wni[k] - (swn / sw) * wi[k]) * eti[k];
            }
            let coeff = q_hn_v / (1.0 + minus_q);
            for k in 0..i {
                out[s_idx + k] = eti[k] + coeff * (wi[k] + wni[k]);
            }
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
        let m = self.ambient_dim();
        check_len(x.len(), m)?;
        check_len(egrad.len(), m)?;
        check_len(ehvp.len(), m)?;
        check_len(xi.len(), m)?;
        check_len(rhvp.len(), m)?;
        if !all_finite(x) || !all_finite(egrad) || !all_finite(ehvp) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite PHC weingarten input"));
        }
        if self.metric == MetricKind::Euclidean {
            rhvp.copy_from_slice(ehvp);
            return Ok(());
        }
        for i in 1..self.d {
            let (s_idx, e_idx) = row_range(i);
            let wi = &x[s_idx..e_idx];
            let gi = &egrad[s_idx..e_idx];
            let hi = &ehvp[s_idx..e_idx];
            let xii = &xi[s_idx..e_idx];
            let wh = dot(wi, hi);
            let wg = dot(wi, gi);
            for k in 0..i {
                rhvp[s_idx + k] = hi[k] + wh * wi[k] + wg * xii[k];
            }
        }
        Ok(())
    }
}
