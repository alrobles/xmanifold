//! Grassmann manifold `Gr(p, k) = St(p, k) / O(k)` (`Edelman, Arias & Smith 1998`)
//! with singularity-free spectral geodesic `Exp`, QR, and Polar retractions.

use alloc::vec;

use crate::chol_spd::sym_eigh;
use crate::linalg::{
    all_finite, dot, frob_sq, gemm_nn, gemm_nt, gemm_tn, idx, qr_pos_diag_thin, sym_inv_sqrt,
    sym_part,
};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Grassmann manifold `Gr(p, k)` represented by orthonormal `p x k` frames (`X^T X = I_k`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Grassmann {
    pub p: usize,
    pub k: usize,
    pub retraction: RetractionKind,
}

impl Grassmann {
    pub fn new(p: usize, k: usize) -> Result<Self, ManifoldError> {
        Self::with_retraction(p, k, RetractionKind::Exp)
    }

    pub fn with_retraction(
        p: usize,
        k: usize,
        retraction: RetractionKind,
    ) -> Result<Self, ManifoldError> {
        if k == 0 || p < k {
            return Err(ManifoldError::InvalidParameter(
                "Grassmann(p, k) requires p >= k >= 1",
            ));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::QrPosDiag | RetractionKind::Polar => Ok(Self {
                p,
                k,
                retraction,
            }),
            _ => Err(ManifoldError::InvalidParameter(
                "Grassmann supports Exp, QrPosDiag, or Polar retraction",
            )),
        }
    }

    /// Projection/chordal Frobenius subspace distance `||X X^T - Y Y^T||_F / sqrt(2)`.
    pub fn subspace_distance(&self, x: &[f64], y: &[f64]) -> Result<f64, ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(y.len(), p * k)?;
        if !all_finite(x) || !all_finite(y) {
            return Err(ManifoldError::NumericalFailure("non-finite Grassmann frame"));
        }
        let mut xty = vec![0.0; k * k];
        gemm_tn(p, k, k, x, y, &mut xty);
        let diff_sq = ((k as f64) - frob_sq(&xty)).max(0.0);
        Ok(libm::sqrt(diff_sq))
    }
}

impl Manifold for Grassmann {
    fn name(&self) -> &'static str {
        "Grassmann"
    }

    fn ambient_dim(&self) -> usize {
        self.p * self.k
    }

    fn intrinsic_dim(&self) -> usize {
        (self.p - self.k) * self.k
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Euclidean
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Projection
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        out.fill(0.0);
        for j in 0..self.k {
            out[idx(j, j, self.p)] = 1.0;
        }
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite Grassmann point"));
        }
        let mut xtx = vec![0.0; k * k];
        gemm_tn(p, k, k, x, x, &mut xtx);
        for i in 0..k {
            xtx[idx(i, i, k)] -= 1.0;
        }
        let res = libm::sqrt(frob_sq(&xtx));
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(xi.len(), p * k)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite Grassmann tangent"));
        }
        let mut xtxi = vec![0.0; k * k];
        gemm_tn(p, k, k, x, xi, &mut xtxi);
        let res = libm::sqrt(frob_sq(&xtxi));
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(out.len(), p * k)?;
        let mut xtx = vec![0.0; k * k];
        gemm_tn(p, k, k, x, x, &mut xtx);
        let inv_sqrt = sym_inv_sqrt(k, &xtx)?;
        gemm_nn(p, k, k, x, &inv_sqrt, out);
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(u.len(), p * k)?;
        check_len(out.len(), p * k)?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite Grassmann tangent"));
        }
        let mut xtu = vec![0.0; k * k];
        let mut x_xtu = vec![0.0; p * k];
        gemm_tn(p, k, k, x, u, &mut xtu);
        gemm_nn(p, k, k, x, &xtu, &mut x_xtu);
        for i in 0..(p * k) {
            out[i] = u[i] - x_xtu[i];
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
        let n = self.ambient_dim();
        check_len(x.len(), n)?;
        check_len(xi.len(), n)?;
        check_len(eta.len(), n)?;
        Ok(dot(xi, eta))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(xi.len(), p * k)?;
        check_len(out.len(), p * k)?;

        let mut delta = vec![0.0; p * k];
        self.proj_tangent(x, xi, &mut delta)?;

        match kind {
            RetractionKind::Exp => {
                if frob_sq(&delta) <= 1e-30 {
                    out.copy_from_slice(x);
                    return Ok(());
                }
                // Singularity-free Edelman-Arias-Smith (1998) geodesic:
                // Y = X * V cos(Sigma) V^T + Delta * V sinc(Sigma) V^T
                // where Delta^T Delta = V Sigma^2 V^T.
                let mut dtd = vec![0.0; k * k];
                gemm_tn(p, k, k, &delta, &delta, &mut dtd);
                let (evals, vecs) = sym_eigh(k, &dtd)?;

                let mut v_cos = vec![0.0; k * k];
                let mut v_sinc = vec![0.0; k * k];
                for j in 0..k {
                    let lam = if evals[j] > 0.0 { evals[j] } else { 0.0 };
                    let sig = libm::sqrt(lam);
                    let c = libm::cos(sig);
                    let s = if sig < 1e-4 {
                        let s2 = lam;
                        1.0 - s2 / 6.0 + (s2 * s2) / 120.0
                    } else {
                        libm::sin(sig) / sig
                    };
                    for i in 0..k {
                        let vij = vecs[idx(i, j, k)];
                        v_cos[idx(i, j, k)] = vij * c;
                        v_sinc[idx(i, j, k)] = vij * s;
                    }
                }
                let mut c_mat = vec![0.0; k * k];
                let mut s_mat = vec![0.0; k * k];
                gemm_nt(k, k, k, &v_cos, &vecs, &mut c_mat);
                gemm_nt(k, k, k, &v_sinc, &vecs, &mut s_mat);

                let mut xc = vec![0.0; p * k];
                let mut ds = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &c_mat, &mut xc);
                gemm_nn(p, k, k, &delta, &s_mat, &mut ds);
                for i in 0..(p * k) {
                    out[i] = xc[i] + ds[i];
                }
                Ok(())
            }
            RetractionKind::QrPosDiag => {
                let mut cand = vec![0.0; p * k];
                for i in 0..(p * k) {
                    cand[i] = x[i] + delta[i];
                }
                let mut r = vec![0.0; k * k];
                qr_pos_diag_thin(p, k, &cand, out, &mut r)?;
                Ok(())
            }
            RetractionKind::Polar => {
                let mut cand = vec![0.0; p * k];
                for i in 0..(p * k) {
                    cand[i] = x[i] + delta[i];
                }
                let mut dtd = vec![0.0; k * k];
                gemm_tn(p, k, k, &delta, &delta, &mut dtd);
                for j in 0..k {
                    dtd[idx(j, j, k)] += 1.0;
                }
                let inv_sqrt = sym_inv_sqrt(k, &dtd)?;
                gemm_nn(p, k, k, &cand, &inv_sqrt, out);
                Ok(())
            }
            _ => Err(ManifoldError::InvalidParameter(
                "Grassmann supports Exp, QrPosDiag, or Polar retraction",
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
        let n = self.ambient_dim();
        check_len(x.len(), n)?;
        check_len(xi.len(), n)?;
        check_len(eta.len(), n)?;
        check_len(x_new.len(), n)?;
        check_len(out.len(), n)?;
        self.proj_tangent(x_new, eta, out)
    }

    fn weingarten_hvp(
        &self,
        x: &[f64],
        egrad: &[f64],
        ehvp: &[f64],
        xi: &[f64],
        rhvp: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(egrad.len(), p * k)?;
        check_len(ehvp.len(), p * k)?;
        check_len(xi.len(), p * k)?;
        check_len(rhvp.len(), p * k)?;

        let mut delta = vec![0.0; p * k];
        self.proj_tangent(x, xi, &mut delta)?;

        let mut xtg = vec![0.0; k * k];
        let mut sym_xtg = vec![0.0; k * k];
        gemm_tn(p, k, k, x, egrad, &mut xtg);
        sym_part(k, &xtg, &mut sym_xtg);

        let mut dm = vec![0.0; p * k];
        gemm_nn(p, k, k, &delta, &sym_xtg, &mut dm);
        let mut w = vec![0.0; p * k];
        for i in 0..(p * k) {
            w[i] = ehvp[i] - dm[i];
        }
        self.proj_tangent(x, &w, rhvp)
    }
}
