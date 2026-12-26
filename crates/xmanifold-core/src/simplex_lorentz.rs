//! Fisher-Rao open probability simplex `Delta^{k-1}` (`Amari 1998`) and
//! Lorentz hyperboloid `H^d` (`Nickel & Kiela 2018`).

use alloc::vec;

use crate::linalg::{all_finite, dot, frob_sq};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Fisher-Rao statistical simplex `Delta^{k-1} = { p in R^k : p_i >= eps_min > 0, sum p_i = 1 }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FisherRaoSimplex {
    pub k: usize,
    pub retraction: RetractionKind,
    eps_min: f64,
}

impl FisherRaoSimplex {
    pub fn new(k: usize) -> Result<Self, ManifoldError> {
        Self::with_options(k, RetractionKind::Exp, 1e-12)
    }

    pub fn with_options(
        k: usize,
        retraction: RetractionKind,
        eps_min: f64,
    ) -> Result<Self, ManifoldError> {
        if k == 0 {
            return Err(ManifoldError::InvalidParameter(
                "FisherRaoSimplex requires k >= 1",
            ));
        }
        if !eps_min.is_finite() || eps_min <= 0.0 || eps_min * (k as f64) >= 0.5 {
            return Err(ManifoldError::InvalidParameter(
                "FisherRaoSimplex eps_min invalid for dimension k",
            ));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Normalized => Ok(Self {
                k,
                retraction,
                eps_min,
            }),
            _ => Err(ManifoldError::InvalidParameter(
                "FisherRaoSimplex supports Exp or Normalized retraction",
            )),
        }
    }

    #[inline]
    pub fn eps_min(&self) -> f64 {
        self.eps_min
    }

    /// Exact Fisher-Rao geodesic distance `2 * arccos(sum sqrt(p_i * q_i))`.
    pub fn fisher_rao_distance(&self, p: &[f64], q: &[f64]) -> Result<f64, ManifoldError> {
        check_len(p.len(), self.k)?;
        check_len(q.len(), self.k)?;
        if !all_finite(p) || !all_finite(q) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex point"));
        }
        let mut bc = 0.0;
        for i in 0..self.k {
            if p[i] <= 0.0 || q[i] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            bc += libm::sqrt(p[i] * q[i]);
        }
        Ok(2.0 * libm::acos(bc.clamp(-1.0, 1.0)))
    }
}

impl Manifold for FisherRaoSimplex {
    fn name(&self) -> &'static str {
        "FisherRaoSimplex"
    }

    fn ambient_dim(&self) -> usize {
        self.k
    }

    fn intrinsic_dim(&self) -> usize {
        self.k - 1
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Canonical
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Parallel
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.k)?;
        out.fill(1.0 / (self.k as f64));
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.k)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex point"));
        }
        let mut sum = 0.0;
        let mut min_def = 0.0_f64;
        for &pi in x {
            if pi <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            sum += pi;
            if pi < self.eps_min {
                min_def = min_def.max(self.eps_min - pi);
            }
        }
        let res = libm::fabs(sum - 1.0).max(min_def);
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(xi.len(), self.k)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex tangent"));
        }
        let sum: f64 = xi.iter().copied().sum();
        let res = libm::fabs(sum);
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(out.len(), self.k)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex point"));
        }
        let mut sum = 0.0;
        for i in 0..self.k {
            let v = x[i].max(self.eps_min);
            out[i] = v;
            sum += v;
        }
        if !sum.is_finite() || sum <= 0.0 {
            return Err(ManifoldError::NumericalFailure("simplex normalization failed"));
        }
        let inv = 1.0 / sum;
        for v in out.iter_mut() {
            *v *= inv;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(u.len(), self.k)?;
        check_len(out.len(), self.k)?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex tangent"));
        }
        let mean = u.iter().copied().sum::<f64>() / (self.k as f64);
        for i in 0..self.k {
            out[i] = u[i] - mean;
        }
        Ok(())
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(egrad.len(), self.k)?;
        check_len(rgrad.len(), self.k)?;
        if !all_finite(x) || !all_finite(egrad) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex egrad"));
        }
        let g_bar = dot(x, egrad);
        let mut sum = 0.0;
        for i in 0..self.k {
            let v = x[i] * (egrad[i] - g_bar);
            rgrad[i] = v;
            sum += v;
        }
        let shift = sum / (self.k as f64);
        for v in rgrad.iter_mut() {
            *v -= shift;
        }
        Ok(())
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(xi.len(), self.k)?;
        check_len(eta.len(), self.k)?;
        let mut acc = 0.0;
        for i in 0..self.k {
            if !x[i].is_finite() || x[i] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            acc += (xi[i] * eta[i]) / x[i];
        }
        Ok(acc)
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(xi.len(), self.k)?;
        check_len(out.len(), self.k)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite simplex retract input"));
        }
        if self.k == 1 {
            out[0] = 1.0;
            return Ok(());
        }
        let mut xi_t = vec![0.0; self.k];
        self.proj_tangent(x, xi, &mut xi_t)?;

        match kind {
            RetractionKind::Exp => {
                // Sphere isometry s_i = sqrt(p_i), v_i = xi_i / (2 s_i)
                let mut s = vec![0.0; self.k];
                let mut v = vec![0.0; self.k];
                for i in 0..self.k {
                    if x[i] <= 0.0 {
                        return Err(ManifoldError::NotOnManifold { residual: 1.0 });
                    }
                    s[i] = libm::sqrt(x[i]);
                    v[i] = 0.5 * xi_t[i] / s[i];
                }
                let sv = dot(&s, &v);
                for i in 0..self.k {
                    v[i] -= sv * s[i];
                }
                let theta = libm::sqrt(frob_sq(&v));
                if theta <= 1e-16 {
                    out.copy_from_slice(x);
                    return Ok(());
                }
                let c = libm::cos(theta);
                let sinc = if theta < 1e-4 {
                    let t2 = theta * theta;
                    1.0 - t2 / 6.0 + (t2 * t2) / 120.0
                } else {
                    libm::sin(theta) / theta
                };
                let min_s = libm::sqrt(self.eps_min);
                let mut sum = 0.0;
                for i in 0..self.k {
                    let si_new = c * s[i] + sinc * v[i];
                    if !si_new.is_finite() || si_new <= min_s {
                        return Err(ManifoldError::CutLocus);
                    }
                    let p_new = si_new * si_new;
                    out[i] = p_new;
                    sum += p_new;
                }
                let inv = 1.0 / sum;
                for v_o in out.iter_mut() {
                    *v_o *= inv;
                }
                Ok(())
            }
            RetractionKind::Normalized => {
                // Mirror-descent exponential retraction staying strictly inside simplex
                let mut max_log = f64::NEG_INFINITY;
                let mut log_p = vec![0.0; self.k];
                for i in 0..self.k {
                    if x[i] <= 0.0 {
                        return Err(ManifoldError::NotOnManifold { residual: 1.0 });
                    }
                    let delta = (xi_t[i] / x[i]).clamp(-40.0, 40.0);
                    let lp = libm::log(x[i]) + delta;
                    log_p[i] = lp;
                    if lp > max_log {
                        max_log = lp;
                    }
                }
                let mut sum = 0.0;
                for i in 0..self.k {
                    let val = libm::exp(log_p[i] - max_log).max(self.eps_min);
                    out[i] = val;
                    sum += val;
                }
                let inv = 1.0 / sum;
                for v_o in out.iter_mut() {
                    *v_o = (*v_o * inv).max(self.eps_min);
                }
                let sum2: f64 = out.iter().sum();
                let inv2 = 1.0 / sum2;
                for v_o in out.iter_mut() {
                    *v_o *= inv2;
                }
                Ok(())
            }
            _ => Err(ManifoldError::InvalidParameter(
                "FisherRaoSimplex supports Exp or Normalized retraction",
            )),
        }
    }

    fn vector_transport(
        &self,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
        x_new: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(xi.len(), self.k)?;
        check_len(eta.len(), self.k)?;
        check_len(x_new.len(), self.k)?;
        check_len(out.len(), self.k)?;
        if self.k == 1 {
            out[0] = 0.0;
            return Ok(());
        }
        let mut s = vec![0.0; self.k];
        let mut s_new = vec![0.0; self.k];
        let mut v = vec![0.0; self.k];
        for i in 0..self.k {
            if x[i] <= 0.0 || x_new[i] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            s[i] = libm::sqrt(x[i]);
            s_new[i] = libm::sqrt(x_new[i]);
            v[i] = 0.5 * eta[i] / s[i];
        }
        let sv = dot(&s, &v);
        for i in 0..self.k {
            v[i] -= sv * s[i];
        }
        // Householder parallel transport on unit sphere from s -> s_new
        let denom = 1.0 + dot(&s, &s_new);
        let mut v_new = v.clone();
        if denom > 1e-12 {
            let snew_v = dot(&s_new, &v);
            let coeff = snew_v / denom;
            for i in 0..self.k {
                v_new[i] = v[i] - coeff * (s[i] + s_new[i]);
            }
        }
        let mut raw = vec![0.0; self.k];
        for i in 0..self.k {
            raw[i] = 2.0 * s_new[i] * v_new[i];
        }
        self.proj_tangent(x_new, &raw, out)
    }

    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.k)?;
        check_len(egrad.len(), self.k)?;
        check_len(ehvp.len(), self.k)?;
        check_len(xi.len(), self.k)?;
        check_len(rhvp.len(), self.k)?;
        let mut xi_t = vec![0.0; self.k];
        self.proj_tangent(x, xi, &mut xi_t)?;
        let g_bar = dot(x, egrad);
        let mut w = vec![0.0; self.k];
        for i in 0..self.k {
            if x[i] <= 0.0 {
                return Err(ManifoldError::NotOnManifold { residual: 1.0 });
            }
            w[i] = ehvp[i] + 0.5 * (egrad[i] - g_bar) * xi_t[i] / x[i];
        }
        self.egrad_to_rgrad(x, &w, rhvp)
    }
}

#[inline]
fn lorentz_dot(a: &[f64], b: &[f64]) -> f64 {
    -a[0] * b[0] + dot(&a[1..], &b[1..])
}

/// Lorentz hyperboloid model `H^d = { x in R^{d+1} : <x, x>_L = -1, x_0 > 0 }`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LorentzHyperbolic {
    pub d: usize,
    pub retraction: RetractionKind,
    max_x0: f64,
}

impl LorentzHyperbolic {
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        Self::with_options(d, RetractionKind::Exp, 1e7)
    }

    pub fn with_options(
        d: usize,
        retraction: RetractionKind,
        max_x0: f64,
    ) -> Result<Self, ManifoldError> {
        if d == 0 {
            return Err(ManifoldError::InvalidParameter(
                "LorentzHyperbolic requires d >= 1",
            ));
        }
        if !max_x0.is_finite() || max_x0 <= 1.0 {
            return Err(ManifoldError::InvalidParameter(
                "LorentzHyperbolic max_x0 must be > 1",
            ));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Normalized => Ok(Self {
                d,
                retraction,
                max_x0,
            }),
            _ => Err(ManifoldError::InvalidParameter(
                "LorentzHyperbolic supports Exp or Normalized retraction",
            )),
        }
    }

    #[inline]
    pub fn max_x0(&self) -> f64 {
        self.max_x0
    }

    /// Exact Lorentz hyperbolic geodesic distance `acosh(-<x, y>_L)`.
    pub fn lorentz_distance(&self, x: &[f64], y: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(y.len(), self.d + 1)?;
        if !all_finite(x) || !all_finite(y) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz point"));
        }
        let neg_ld = (-lorentz_dot(x, y)).max(1.0);
        Ok(libm::acosh(neg_ld))
    }

    /// Isometric diffeomorphism to the Poincaré ball `B^d`: `u = x_{1..} / (x_0 + 1)`.
    pub fn to_poincare_ball(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(out.len(), self.d)?;
        let denom = x[0] + 1.0;
        if !denom.is_finite() || denom <= 1e-12 {
            return Err(ManifoldError::NotOnManifold { residual: 1.0 });
        }
        for i in 0..self.d {
            out[i] = x[i + 1] / denom;
        }
        Ok(())
    }

    /// Inverse Poincaré ball -> Lorentz hyperboloid map.
    pub fn from_poincare_ball(&self, u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(u.len(), self.d)?;
        check_len(out.len(), self.d + 1)?;
        let u2 = frob_sq(u);
        if !u2.is_finite() || u2 >= 1.0 - 1e-15 {
            return Err(ManifoldError::InvalidParameter("Poincaré point norm must be < 1"));
        }
        let denom = 1.0 - u2;
        out[0] = (1.0 + u2) / denom;
        for i in 0..self.d {
            out[i + 1] = 2.0 * u[i] / denom;
        }
        Ok(())
    }
}

impl Manifold for LorentzHyperbolic {
    fn name(&self) -> &'static str {
        "LorentzHyperbolic"
    }

    fn ambient_dim(&self) -> usize {
        self.d + 1
    }

    fn intrinsic_dim(&self) -> usize {
        self.d
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Canonical
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Parallel
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.d + 1)?;
        out.fill(0.0);
        out[0] = 1.0;
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz point"));
        }
        let mut res = libm::fabs(lorentz_dot(x, x) + 1.0);
        if x[0] <= 0.0 {
            res = res.max(1.0 - x[0]);
        }
        if x[0] > self.max_x0 {
            res = res.max(x[0] - self.max_x0);
        }
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(xi.len(), self.d + 1)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz tangent"));
        }
        let res = libm::fabs(lorentz_dot(x, xi));
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(out.len(), self.d + 1)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz point"));
        }
        let max_sp = libm::sqrt(self.max_x0 * self.max_x0 - 1.0);
        let sp = libm::sqrt(frob_sq(&x[1..]));
        let scale = if sp > max_sp && sp > 0.0 { max_sp / sp } else { 1.0 };
        for i in 1..=self.d {
            out[i] = x[i] * scale;
        }
        let sp_clamped = sp.min(max_sp);
        out[0] = libm::hypot(1.0, sp_clamped);
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(u.len(), self.d + 1)?;
        check_len(out.len(), self.d + 1)?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz tangent"));
        }
        let lx = lorentz_dot(x, u);
        for i in 0..=self.d {
            out[i] = u[i] + lx * x[i];
        }
        Ok(())
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(egrad.len(), self.d + 1)?;
        check_len(rgrad.len(), self.d + 1)?;
        if !all_finite(x) || !all_finite(egrad) {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz egrad"));
        }
        let mut h = egrad.to_vec();
        h[0] = -h[0];
        self.proj_tangent(x, &h, rgrad)
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(xi.len(), self.d + 1)?;
        check_len(eta.len(), self.d + 1)?;
        // Cancellation-free spatial decomposition along x_{1..} / ||x_{1..}||:
        // <xi, eta>_L = <xi_perp, eta_perp> + (beta_xi * beta_eta) / x_0^2
        let sp = libm::sqrt(frob_sq(&x[1..]));
        if sp > 1e-12 && x[0] > 0.0 {
            let inv_sp = 1.0 / sp;
            let mut b_xi = 0.0;
            let mut b_eta = 0.0;
            for i in 1..=self.d {
                let ui = x[i] * inv_sp;
                b_xi += ui * xi[i];
                b_eta += ui * eta[i];
            }
            let mut perp = 0.0;
            for i in 1..=self.d {
                let ui = x[i] * inv_sp;
                perp += (xi[i] - b_xi * ui) * (eta[i] - b_eta * ui);
            }
            Ok(perp + (b_xi * b_eta) / (x[0] * x[0]))
        } else {
            Ok(dot(&xi[1..], &eta[1..]))
        }
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(xi.len(), self.d + 1)?;
        check_len(out.len(), self.d + 1)?;
        if kind != RetractionKind::Exp && kind != RetractionKind::Normalized {
            return Err(ManifoldError::InvalidParameter(
                "LorentzHyperbolic supports Exp or Normalized retraction",
            ));
        }
        let mut v = vec![0.0; self.d + 1];
        self.proj_tangent(x, xi, &mut v)?;
        let mut theta = self.norm(x, &v)?;
        if !theta.is_finite() {
            return Err(ManifoldError::NumericalFailure("non-finite Lorentz tangent norm"));
        }
        if theta > 30.0 {
            let s = 30.0 / theta;
            for vi in &mut v {
                *vi *= s;
            }
            theta = 30.0;
        }
        if theta <= 1e-16 {
            return self.project_point(x, out);
        }

        if kind == RetractionKind::Normalized {
            let mut cand = vec![0.0; self.d + 1];
            for i in 0..=self.d {
                cand[i] = x[i] + v[i];
            }
            let neg_sq = -lorentz_dot(&cand, &cand);
            if neg_sq > 1e-12 && cand[0] > 0.0 {
                let inv = 1.0 / libm::sqrt(neg_sq);
                for ci in &mut cand {
                    *ci *= inv;
                }
                return self.project_point(&cand, out);
            }
        }

        let c = libm::cosh(theta);
        let sh = if theta < 1e-4 {
            let t2 = theta * theta;
            1.0 + t2 / 6.0 + (t2 * t2) / 120.0
        } else {
            libm::sinh(theta) / theta
        };
        let mut raw = vec![0.0; self.d + 1];
        for i in 0..=self.d {
            raw[i] = c * x[i] + sh * v[i];
        }
        self.project_point(&raw, out)
    }

    fn vector_transport(
        &self,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
        x_new: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(xi.len(), self.d + 1)?;
        check_len(eta.len(), self.d + 1)?;
        check_len(x_new.len(), self.d + 1)?;
        check_len(out.len(), self.d + 1)?;
        let mut eta_t = vec![0.0; self.d + 1];
        self.proj_tangent(x, eta, &mut eta_t)?;
        let denom = 1.0 - lorentz_dot(x, x_new);
        if !denom.is_finite() || denom <= 1e-12 {
            return Err(ManifoldError::NotOnManifold { residual: 1.0 });
        }
        let alpha = lorentz_dot(x_new, &eta_t) / denom;
        let mut raw = vec![0.0; self.d + 1];
        for i in 0..=self.d {
            raw[i] = eta_t[i] + alpha * (x[i] + x_new[i]);
        }
        self.proj_tangent(x_new, &raw, out)
    }

    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.d + 1)?;
        check_len(egrad.len(), self.d + 1)?;
        check_len(ehvp.len(), self.d + 1)?;
        check_len(xi.len(), self.d + 1)?;
        check_len(rhvp.len(), self.d + 1)?;
        let mut v = vec![0.0; self.d + 1];
        self.proj_tangent(x, xi, &mut v)?;
        let mut rhvp_e = vec![0.0; self.d + 1];
        self.egrad_to_rgrad(x, ehvp, &mut rhvp_e)?;
        let gx = dot(egrad, x);
        for i in 0..=self.d {
            rhvp[i] = rhvp_e[i] + gx * v[i];
        }
        Ok(())
    }
}
