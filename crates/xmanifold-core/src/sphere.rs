//! Euclidean, Unit Hypersphere `S^{n-1}`, and Oblique `Ob(d, r) = (S^{r-1})^d` manifolds.

use crate::linalg::{all_finite, dot, frob_sq};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Unconstrained Euclidean space `R^n`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Euclidean {
    pub n: usize,
}

impl Euclidean {
    pub fn new(n: usize) -> Result<Self, ManifoldError> {
        if n == 0 {
            return Err(ManifoldError::InvalidParameter("Euclidean n must be >= 1"));
        }
        Ok(Self { n })
    }
}

impl Manifold for Euclidean {
    fn name(&self) -> &'static str {
        "Euclidean"
    }

    fn ambient_dim(&self) -> usize {
        self.n
    }

    fn intrinsic_dim(&self) -> usize {
        self.n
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
        check_len(out.len(), self.n)?;
        out.fill(0.0);
        Ok(())
    }

    fn check_point(&self, x: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.n)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Euclidean point"));
        }
        Ok(0.0)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], _tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite Euclidean tangent"));
        }
        Ok(0.0)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(out.len(), self.n)?;
        out.copy_from_slice(x);
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(u.len(), self.n)?;
        check_len(out.len(), self.n)?;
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
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(eta.len(), self.n)?;
        Ok(dot(xi, eta))
    }

    fn retract_with(
        &self,
        _kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(out.len(), self.n)?;
        for i in 0..self.n {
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
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(eta.len(), self.n)?;
        check_len(x_new.len(), self.n)?;
        check_len(out.len(), self.n)?;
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
        check_len(x.len(), self.n)?;
        check_len(egrad.len(), self.n)?;
        check_len(ehvp.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(rhvp.len(), self.n)?;
        rhvp.copy_from_slice(ehvp);
        Ok(())
    }
}

/// Unit hypersphere `S^{n-1} = { x in R^n : ||x||_2 = 1 }`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sphere {
    pub n: usize,
    pub retraction: RetractionKind,
}

impl Sphere {
    pub fn new(n: usize) -> Result<Self, ManifoldError> {
        if n == 0 {
            return Err(ManifoldError::InvalidParameter("Sphere n must be >= 1"));
        }
        Ok(Self {
            n,
            retraction: RetractionKind::Exp,
        })
    }

    pub fn with_retraction(n: usize, retraction: RetractionKind) -> Result<Self, ManifoldError> {
        if n == 0 {
            return Err(ManifoldError::InvalidParameter("Sphere n must be >= 1"));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Normalized => Ok(Self { n, retraction }),
            _ => Err(ManifoldError::InvalidParameter(
                "Sphere supports Exp or Normalized retraction",
            )),
        }
    }

    /// Exact Riemannian logarithmic map `Log_x(y)` on `S^{n-1}`.
    pub fn log_map(&self, x: &[f64], y: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(y.len(), self.n)?;
        check_len(out.len(), self.n)?;
        if !all_finite(x) || !all_finite(y) {
            return Err(ManifoldError::NumericalFailure("non-finite Sphere log_map input"));
        }
        let c = dot(x, y).clamp(-1.0, 1.0);
        let mut u = alloc::vec![0.0; self.n];
        for i in 0..self.n {
            u[i] = y[i] - c * x[i];
        }
        let u_norm = libm::sqrt(frob_sq(&u));
        if u_norm < 1e-14 {
            if c < 0.0 {
                return Err(ManifoldError::CutLocus);
            }
            out.fill(0.0);
            return Ok(());
        }
        let theta = libm::atan2(u_norm, c);
        let scale = theta / u_norm;
        for i in 0..self.n {
            out[i] = scale * u[i];
        }
        Ok(())
    }
}

impl Manifold for Sphere {
    fn name(&self) -> &'static str {
        "Sphere"
    }

    fn ambient_dim(&self) -> usize {
        self.n
    }

    fn intrinsic_dim(&self) -> usize {
        self.n - 1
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
        check_len(out.len(), self.n)?;
        out.fill(0.0);
        out[0] = 1.0;
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.n)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Sphere point"));
        }
        let res = libm::fabs(libm::sqrt(frob_sq(x)) - 1.0);
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite Sphere tangent"));
        }
        let res = libm::fabs(dot(x, xi));
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(out.len(), self.n)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Sphere point"));
        }
        let mut max_abs = 0.0_f64;
        for &v in x {
            let av = libm::fabs(v);
            if av > max_abs {
                max_abs = av;
            }
        }
        if max_abs == 0.0 {
            return Err(ManifoldError::SingularMatrix);
        }
        let mut scaled_sq = 0.0;
        for &v in x {
            let s = v / max_abs;
            scaled_sq += s * s;
        }
        let nrm = max_abs * libm::sqrt(scaled_sq);
        if !nrm.is_finite() || nrm == 0.0 {
            return Err(ManifoldError::NumericalFailure("norm overflow in Sphere::project_point"));
        }
        for i in 0..self.n {
            out[i] = x[i] / nrm;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(u.len(), self.n)?;
        check_len(out.len(), self.n)?;
        let d = dot(x, u);
        for i in 0..self.n {
            out[i] = u[i] - d * x[i];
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
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(eta.len(), self.n)?;
        Ok(dot(xi, eta))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(out.len(), self.n)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite Sphere retract input"));
        }
        let mut xi_t = alloc::vec![0.0; self.n];
        self.proj_tangent(x, xi, &mut xi_t)?;

        match kind {
            RetractionKind::Exp => {
                let theta = libm::sqrt(frob_sq(&xi_t));
                if !theta.is_finite() {
                    return Err(ManifoldError::NumericalFailure("non-finite Sphere tangent norm"));
                }
                let (cx, sx) = if theta < 1e-8 {
                    let t2 = theta * theta;
                    let t4 = t2 * t2;
                    (1.0 - 0.5 * t2 + t4 / 24.0, 1.0 - t2 / 6.0 + t4 / 120.0)
                } else {
                    (libm::cos(theta), libm::sin(theta) / theta)
                };
                for i in 0..self.n {
                    out[i] = cx * x[i] + sx * xi_t[i];
                }
                let nrm = libm::sqrt(frob_sq(out));
                if !nrm.is_finite() || nrm <= 1e-15 {
                    return Err(ManifoldError::NumericalFailure("invalid norm in Sphere Exp retract"));
                }
                for v in out.iter_mut() {
                    *v /= nrm;
                }
                Ok(())
            }
            RetractionKind::Normalized => {
                for i in 0..self.n {
                    out[i] = x[i] + xi_t[i];
                }
                let nrm = libm::sqrt(frob_sq(out));
                if !nrm.is_finite() || nrm <= 1e-15 {
                    return Err(ManifoldError::NumericalFailure("invalid norm in Sphere Normalized retract"));
                }
                for v in out.iter_mut() {
                    *v /= nrm;
                }
                Ok(())
            }
            _ => Err(ManifoldError::InvalidParameter(
                "unsupported retraction for Sphere",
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
        check_len(x.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(eta.len(), self.n)?;
        check_len(x_new.len(), self.n)?;
        check_len(out.len(), self.n)?;
        let mut eta_t = alloc::vec![0.0; self.n];
        self.proj_tangent(x, eta, &mut eta_t)?;

        let denom = 1.0 + dot(x, x_new);
        if denom > 1e-12 {
            let alpha = dot(x_new, &eta_t) / denom;
            for i in 0..self.n {
                out[i] = eta_t[i] - alpha * (x[i] + x_new[i]);
            }
        } else {
            self.proj_tangent(x_new, &eta_t, out)?;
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
        check_len(x.len(), self.n)?;
        check_len(egrad.len(), self.n)?;
        check_len(ehvp.len(), self.n)?;
        check_len(xi.len(), self.n)?;
        check_len(rhvp.len(), self.n)?;
        let mut xi_t = alloc::vec![0.0; self.n];
        self.proj_tangent(x, xi, &mut xi_t)?;
        self.proj_tangent(x, ehvp, rhvp)?;
        let xg = dot(x, egrad);
        for i in 0..self.n {
            rhvp[i] -= xg * xi_t[i];
        }
        Ok(())
    }
}

/// Oblique manifold `Ob(d, r) = (S^{r-1})^d` stored as column-major `r x d` matrix
/// where each of the `d` columns has unit Euclidean norm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Oblique {
    pub d: usize,
    pub r: usize,
    pub retraction: RetractionKind,
}

impl Oblique {
    pub fn new(d: usize, r: usize) -> Result<Self, ManifoldError> {
        if d == 0 || r == 0 {
            return Err(ManifoldError::InvalidParameter("Oblique d and r must be >= 1"));
        }
        Ok(Self {
            d,
            r,
            retraction: RetractionKind::Exp,
        })
    }

    #[inline]
    fn col_sphere(&self) -> Sphere {
        Sphere {
            n: self.r,
            retraction: self.retraction,
        }
    }
}

impl Manifold for Oblique {
    fn name(&self) -> &'static str {
        "Oblique"
    }

    fn ambient_dim(&self) -> usize {
        self.r * self.d
    }

    fn intrinsic_dim(&self) -> usize {
        self.d * (self.r - 1)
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
        let sp = self.col_sphere();
        for j in 0..self.d {
            sp.base_point(&mut out[j * self.r..(j + 1) * self.r])?;
        }
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        let sp = self.col_sphere();
        let mut max_res = 0.0;
        for j in 0..self.d {
            let res = sp.check_point(&x[j * self.r..(j + 1) * self.r], -1.0)?;
            if res > max_res {
                max_res = res;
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
        let sp = self.col_sphere();
        let mut max_res = 0.0;
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            let res = sp.check_tangent(&x[s..e], &xi[s..e], -1.0)?;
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
        let sp = self.col_sphere();
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            sp.project_point(&x[s..e], &mut out[s..e])?;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        let sp = self.col_sphere();
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            sp.proj_tangent(&x[s..e], &u[s..e], &mut out[s..e])?;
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
        let sp = self.col_sphere();
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            sp.retract_with(kind, &x[s..e], &xi[s..e], &mut out[s..e])?;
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
        let sp = self.col_sphere();
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            sp.vector_transport(&x[s..e], &xi[s..e], &eta[s..e], &x_new[s..e], &mut out[s..e])?;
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
        let sp = self.col_sphere();
        for j in 0..self.d {
            let s = j * self.r;
            let e = s + self.r;
            sp.weingarten_hvp(&x[s..e], &egrad[s..e], &ehvp[s..e], &xi[s..e], &mut rhvp[s..e])?;
        }
        Ok(())
    }
}
