//! Core `Manifold` trait with statically bound metric and Weingarten HVP conversion.

use crate::types::{ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Smooth Riemannian manifold with statically bound metric and retraction dispatch.
pub trait Manifold {
    /// Human-readable manifold identifier.
    fn name(&self) -> &'static str;

    /// Ambient Euclidean representation dimension.
    fn ambient_dim(&self) -> usize;

    /// Intrinsic manifold dimension.
    fn intrinsic_dim(&self) -> usize;

    /// Metric convention bound to this manifold instance.
    fn metric_kind(&self) -> MetricKind;

    /// Default retraction used by [`Manifold::retract`].
    fn default_retraction(&self) -> RetractionKind;

    /// Vector transport strategy implemented by [`Manifold::vector_transport`].
    fn transport_kind(&self) -> TransportKind {
        TransportKind::Projection
    }

    /// Write a canonical base point (e.g. `I` or `e_1`) into `out`.
    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError>;

    /// Compute the manifold feasibility residual at `x` (always returns residual;
    /// callers may check against `tol`, and returns `Err` if non-finite or `residual > tol`
    /// when `tol >= 0.0`).
    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError>;

    /// Compute the tangent-space feasibility residual of `xi` at `x`.
    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError>;

    /// Project an arbitrary ambient point `x` onto the manifold.
    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError>;

    /// Orthogonally project ambient vector `u` onto `T_x M`.
    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError>;

    /// Convert Euclidean gradient `egrad` at `x` to the metric-consistent Riemannian gradient.
    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError>;

    /// Riemannian inner product `<xi, eta>_x` under `self.metric_kind()`.
    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError>;

    /// Riemannian norm `sqrt(<xi, xi>_x)`.
    fn norm(&self, x: &[f64], xi: &[f64]) -> Result<f64, ManifoldError> {
        let sq = self.inner(x, xi, xi)?;
        Ok(libm::sqrt(if sq > 0.0 { sq } else { 0.0 }))
    }

    /// Retract tangent vector `xi` from `x` onto the manifold using `kind`.
    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError>;

    /// Retract tangent vector `xi` from `x` using [`Manifold::default_retraction`].
    fn retract(&self, x: &[f64], xi: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        self.retract_with(self.default_retraction(), x, xi, out)
    }

    /// Transport tangent vector `eta` at `x` to `T_{x_new} M`, where `x_new = R_x(xi)`.
    fn vector_transport(
        &self,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
        x_new: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError>;

    /// Convert Euclidean gradient `egrad` and Euclidean HVP `ehvp = \nabla^2 f(x)[xi]`
    /// into the exact metric-consistent Riemannian Hessian action `rhvp = Hess f(x)[xi]`.
    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError>;

    /// Zero out a tangent vector buffer of length `ambient_dim()`.
    fn zero_tangent(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.ambient_dim();
        if out.len() != d {
            return Err(ManifoldError::DimensionMismatch {
                expected: d,
                got: out.len(),
            });
        }
        out.fill(0.0);
        Ok(())
    }

    /// Number of independent product blocks (1 for atomic manifolds).
    fn num_blocks(&self) -> usize {
        1
    }

    /// Ambient slice range `[start, end)` for `block_idx`.
    fn block_range(&self, _block_idx: usize) -> (usize, usize) {
        (0, self.ambient_dim())
    }

    /// Block-local Riemannian inner product `<xi_b, eta_b>_{x_b}` for `R-Adam`/`R-AMSGrad`.
    fn block_inner(
        &self,
        _block_idx: usize,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
    ) -> Result<f64, ManifoldError> {
        self.inner(x, xi, eta)
    }
}
