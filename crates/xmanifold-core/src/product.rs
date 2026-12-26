//! Static `ProductManifold` via closed `enum ManifoldBlock` (zero `Box<dyn Manifold>`)
//! and generic `Product2<A, B>`.

use alloc::vec::Vec;

use crate::corr_ah::CorrArchakovHansen;
use crate::corr_phc::CorrPolyHyperbolic;
use crate::grassmann::Grassmann;
use crate::hemisphere::HemisphereProduct;
use crate::simplex_lorentz::{FisherRaoSimplex, LorentzHyperbolic};
use crate::so::SpecialOrthogonal;
use crate::spd_bures::SpdBuresWasserstein;
use crate::spd_log_chol::SpdLogCholesky;
use crate::sphere::{Euclidean, Oblique, Sphere};
use crate::stiefel::Stiefel;
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Closed enum of built-in manifolds for zero-trait-object `ProductManifold` dispatch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ManifoldBlock {
    Euclidean(Euclidean),
    Sphere(Sphere),
    Oblique(Oblique),
    SpecialOrthogonal(SpecialOrthogonal),
    Stiefel(Stiefel),
    CorrPolyHyperbolic(CorrPolyHyperbolic),
    HemisphereProduct(HemisphereProduct),
    CorrArchakovHansen(CorrArchakovHansen),
    SpdLogCholesky(SpdLogCholesky),
    Grassmann(Grassmann),
    SpdBuresWasserstein(SpdBuresWasserstein),
    FisherRaoSimplex(FisherRaoSimplex),
    LorentzHyperbolic(LorentzHyperbolic),
}

macro_rules! dispatch_block {
    ($self:expr, $m:ident => $body:expr) => {
        match $self {
            Self::Euclidean($m) => $body,
            Self::Sphere($m) => $body,
            Self::Oblique($m) => $body,
            Self::SpecialOrthogonal($m) => $body,
            Self::Stiefel($m) => $body,
            Self::CorrPolyHyperbolic($m) => $body,
            Self::HemisphereProduct($m) => $body,
            Self::CorrArchakovHansen($m) => $body,
            Self::SpdLogCholesky($m) => $body,
            Self::Grassmann($m) => $body,
            Self::SpdBuresWasserstein($m) => $body,
            Self::FisherRaoSimplex($m) => $body,
            Self::LorentzHyperbolic($m) => $body,
        }
    };
}

impl Manifold for ManifoldBlock {
    fn name(&self) -> &'static str {
        dispatch_block!(self, m => m.name())
    }

    fn ambient_dim(&self) -> usize {
        dispatch_block!(self, m => m.ambient_dim())
    }

    fn intrinsic_dim(&self) -> usize {
        dispatch_block!(self, m => m.intrinsic_dim())
    }

    fn metric_kind(&self) -> MetricKind {
        dispatch_block!(self, m => m.metric_kind())
    }

    fn default_retraction(&self) -> RetractionKind {
        dispatch_block!(self, m => m.default_retraction())
    }

    fn transport_kind(&self) -> TransportKind {
        dispatch_block!(self, m => m.transport_kind())
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.base_point(out))
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        dispatch_block!(self, m => m.check_point(x, tol))
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        dispatch_block!(self, m => m.check_tangent(x, xi, tol))
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.project_point(x, out))
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.proj_tangent(x, u, out))
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.egrad_to_rgrad(x, egrad, rgrad))
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        dispatch_block!(self, m => m.inner(x, xi, eta))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.retract_with(kind, x, xi, out))
    }

    fn retract(&self, x: &[f64], xi: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.retract(x, xi, out))
    }

    fn vector_transport(
        &self,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
        x_new: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.vector_transport(x, xi, eta, x_new, out))
    }

    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError> {
        dispatch_block!(self, m => m.weingarten_hvp(x, egrad, ehvp, xi, rhvp))
    }
}

/// Cartesian product manifold `M_1 x ... x M_b` with flat concatenated state vectors.
#[derive(Debug, Clone, PartialEq)]
pub struct ProductManifold {
    blocks: Vec<ManifoldBlock>,
    offsets: Vec<usize>,
    intrinsic: usize,
}

impl ProductManifold {
    pub fn new(blocks: Vec<ManifoldBlock>) -> Result<Self, ManifoldError> {
        if blocks.is_empty() {
            return Err(ManifoldError::InvalidParameter(
                "ProductManifold requires at least one block",
            ));
        }
        let mut offsets = Vec::with_capacity(blocks.len() + 1);
        offsets.push(0);
        let mut total_amb = 0usize;
        let mut total_int = 0usize;
        for b in &blocks {
            total_amb += b.ambient_dim();
            total_int += b.intrinsic_dim();
            offsets.push(total_amb);
        }
        Ok(Self {
            blocks,
            offsets,
            intrinsic: total_int,
        })
    }

    pub fn blocks(&self) -> &[ManifoldBlock] {
        &self.blocks
    }

    pub fn offsets(&self) -> &[usize] {
        &self.offsets
    }
}

impl Manifold for ProductManifold {
    fn name(&self) -> &'static str {
        "ProductManifold"
    }

    fn ambient_dim(&self) -> usize {
        *self.offsets.last().unwrap_or(&0)
    }

    fn intrinsic_dim(&self) -> usize {
        self.intrinsic
    }

    fn metric_kind(&self) -> MetricKind {
        let first = self.blocks[0].metric_kind();
        if self.blocks.iter().all(|b| b.metric_kind() == first) {
            first
        } else {
            MetricKind::Mixed
        }
    }

    fn default_retraction(&self) -> RetractionKind {
        self.blocks[0].default_retraction()
    }

    fn transport_kind(&self) -> TransportKind {
        let mut has_isometric = false;
        for b in &self.blocks {
            match b.transport_kind() {
                TransportKind::Projection => return TransportKind::Projection,
                TransportKind::Isometric => has_isometric = true,
                TransportKind::Parallel => {}
            }
        }
        if has_isometric {
            TransportKind::Isometric
        } else {
            TransportKind::Parallel
        }
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        for (i, b) in self.blocks.iter().enumerate() {
            b.base_point(&mut out[self.offsets[i]..self.offsets[i + 1]])?;
        }
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        let mut max_res = 0.0;
        for (i, b) in self.blocks.iter().enumerate() {
            let res = b.check_point(&x[self.offsets[i]..self.offsets[i + 1]], -1.0)?;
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
        let mut max_res = 0.0;
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            let res = b.check_tangent(&x[s..e], &xi[s..e], -1.0)?;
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
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.project_point(&x[s..e], &mut out[s..e])?;
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.proj_tangent(&x[s..e], &u[s..e], &mut out[s..e])?;
        }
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
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.egrad_to_rgrad(&x[s..e], &egrad[s..e], &mut rgrad[s..e])?;
        }
        Ok(())
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        let mut total = 0.0;
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            total += b.inner(&x[s..e], &xi[s..e], &eta[s..e])?;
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
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.retract_with(kind, &x[s..e], &xi[s..e], &mut out[s..e])?;
        }
        Ok(())
    }

    fn retract(&self, x: &[f64], xi: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.retract(&x[s..e], &xi[s..e], &mut out[s..e])?;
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
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.vector_transport(&x[s..e], &xi[s..e], &eta[s..e], &x_new[s..e], &mut out[s..e])?;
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
        for (i, b) in self.blocks.iter().enumerate() {
            let (s, e) = (self.offsets[i], self.offsets[i + 1]);
            b.weingarten_hvp(&x[s..e], &egrad[s..e], &ehvp[s..e], &xi[s..e], &mut rhvp[s..e])?;
        }
        Ok(())
    }

    fn num_blocks(&self) -> usize {
        self.blocks.len()
    }

    fn block_range(&self, block_idx: usize) -> (usize, usize) {
        if block_idx < self.blocks.len() {
            (self.offsets[block_idx], self.offsets[block_idx + 1])
        } else {
            (0, 0)
        }
    }

    fn block_inner(
        &self,
        block_idx: usize,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
    ) -> Result<f64, ManifoldError> {
        if block_idx >= self.blocks.len() {
            return Err(ManifoldError::InvalidParameter("block_idx out of bounds"));
        }
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        let (s, e) = (self.offsets[block_idx], self.offsets[block_idx + 1]);
        self.blocks[block_idx].inner(&x[s..e], &xi[s..e], &eta[s..e])
    }
}

/// Zero-allocation static two-block product `A x B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Product2<A: Manifold, B: Manifold> {
    pub first: A,
    pub second: B,
}

impl<A: Manifold, B: Manifold> Manifold for Product2<A, B> {
    fn name(&self) -> &'static str {
        "Product2"
    }

    fn ambient_dim(&self) -> usize {
        self.first.ambient_dim() + self.second.ambient_dim()
    }

    fn intrinsic_dim(&self) -> usize {
        self.first.intrinsic_dim() + self.second.intrinsic_dim()
    }

    fn metric_kind(&self) -> MetricKind {
        if self.first.metric_kind() == self.second.metric_kind() {
            self.first.metric_kind()
        } else {
            MetricKind::Mixed
        }
    }

    fn default_retraction(&self) -> RetractionKind {
        self.first.default_retraction()
    }

    fn transport_kind(&self) -> TransportKind {
        match (self.first.transport_kind(), self.second.transport_kind()) {
            (TransportKind::Projection, _) | (_, TransportKind::Projection) => {
                TransportKind::Projection
            }
            (TransportKind::Isometric, _) | (_, TransportKind::Isometric) => {
                TransportKind::Isometric
            }
            _ => TransportKind::Parallel,
        }
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        self.first.base_point(&mut out[..d1])?;
        self.second.base_point(&mut out[d1..])
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        let r1 = self.first.check_point(&x[..d1], -1.0)?;
        let r2 = self.second.check_point(&x[d1..], -1.0)?;
        let res = if r1 > r2 { r1 } else { r2 };
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        let r1 = self.first.check_tangent(&x[..d1], &xi[..d1], -1.0)?;
        let r2 = self.second.check_tangent(&x[d1..], &xi[d1..], -1.0)?;
        let res = if r1 > r2 { r1 } else { r2 };
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        self.first.project_point(&x[..d1], &mut out[..d1])?;
        self.second.project_point(&x[d1..], &mut out[d1..])
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(u.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        self.first.proj_tangent(&x[..d1], &u[..d1], &mut out[..d1])?;
        self.second.proj_tangent(&x[d1..], &u[d1..], &mut out[d1..])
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
        let d1 = self.first.ambient_dim();
        self.first
            .egrad_to_rgrad(&x[..d1], &egrad[..d1], &mut rgrad[..d1])?;
        self.second
            .egrad_to_rgrad(&x[d1..], &egrad[d1..], &mut rgrad[d1..])
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        Ok(self.first.inner(&x[..d1], &xi[..d1], &eta[..d1])?
            + self.second.inner(&x[d1..], &xi[d1..], &eta[d1..])?)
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
        let d1 = self.first.ambient_dim();
        self.first
            .retract_with(kind, &x[..d1], &xi[..d1], &mut out[..d1])?;
        self.second
            .retract_with(kind, &x[d1..], &xi[d1..], &mut out[d1..])
    }

    fn retract(&self, x: &[f64], xi: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(out.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        self.first.retract(&x[..d1], &xi[..d1], &mut out[..d1])?;
        self.second.retract(&x[d1..], &xi[d1..], &mut out[d1..])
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
        let d1 = self.first.ambient_dim();
        self.first
            .vector_transport(&x[..d1], &xi[..d1], &eta[..d1], &x_new[..d1], &mut out[..d1])?;
        self.second
            .vector_transport(&x[d1..], &xi[d1..], &eta[d1..], &x_new[d1..], &mut out[d1..])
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
        let d1 = self.first.ambient_dim();
        self.first
            .weingarten_hvp(&x[..d1], &egrad[..d1], &ehvp[..d1], &xi[..d1], &mut rhvp[..d1])?;
        self.second
            .weingarten_hvp(&x[d1..], &egrad[d1..], &ehvp[d1..], &xi[d1..], &mut rhvp[d1..])
    }

    fn num_blocks(&self) -> usize {
        2
    }

    fn block_range(&self, block_idx: usize) -> (usize, usize) {
        let d1 = self.first.ambient_dim();
        if block_idx == 0 {
            (0, d1)
        } else {
            (d1, d1 + self.second.ambient_dim())
        }
    }

    fn block_inner(
        &self,
        block_idx: usize,
        x: &[f64],
        xi: &[f64],
        eta: &[f64],
    ) -> Result<f64, ManifoldError> {
        check_len(x.len(), self.ambient_dim())?;
        check_len(xi.len(), self.ambient_dim())?;
        check_len(eta.len(), self.ambient_dim())?;
        let d1 = self.first.ambient_dim();
        match block_idx {
            0 => self.first.inner(&x[..d1], &xi[..d1], &eta[..d1]),
            1 => self.second.inner(&x[d1..], &xi[d1..], &eta[d1..]),
            _ => Err(ManifoldError::InvalidParameter("Product2 block_idx must be 0 or 1")),
        }
    }
}
