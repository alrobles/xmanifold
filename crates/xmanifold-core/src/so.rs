//! Special Orthogonal group `SO(p) = { O in R^{p x p} : O^T O = I, det(O) = +1 }`.

use alloc::vec;

use crate::linalg::{
    all_finite, expm_skew, frob_sq, gemm_nn, gemm_tn, idx, lu_det, lu_solve_multi,
    qr_pos_diag_thin, set_identity, skew_part, sym_part,
};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Closed-form Rodrigues matrix exponential on `so(3) -> SO(3)` with 4-term Taylor
/// branch for small angles `theta < 1e-4`. Input `omega_colmajor` is `3 x 3` skew-symmetric.
pub fn rodrigues_expm_so3(omega_colmajor: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
    check_len(omega_colmajor.len(), 9)?;
    check_len(out.len(), 9)?;
    // Enforce skew-symmetry from off-diagonals:
    // w_x = O_{2,1}, w_y = O_{0,2}, w_z = O_{1,0}
    let wx = 0.5 * (omega_colmajor[idx(2, 1, 3)] - omega_colmajor[idx(1, 2, 3)]);
    let wy = 0.5 * (omega_colmajor[idx(0, 2, 3)] - omega_colmajor[idx(2, 0, 3)]);
    let wz = 0.5 * (omega_colmajor[idx(1, 0, 3)] - omega_colmajor[idx(0, 1, 3)]);
    let theta2 = wx * wx + wy * wy + wz * wz;
    if !theta2.is_finite() {
        return Err(ManifoldError::NumericalFailure("non-finite so(3) element"));
    }

    let (c1, c2) = if theta2 < 1e-8 {
        let t4 = theta2 * theta2;
        (
            1.0 - theta2 / 6.0 + t4 / 120.0,
            0.5 - theta2 / 24.0 + t4 / 720.0,
        )
    } else {
        let theta = libm::sqrt(theta2);
        (
            libm::sin(theta) / theta,
            (1.0 - libm::cos(theta)) / theta2,
        )
    };

    // O = [0, -wz, wy; wz, 0, -wx; -wy, wx, 0]
    // O^2 = w w^T - theta^2 I
    let xx = wx * wx;
    let yy = wy * wy;
    let zz = wz * wz;
    let xy = wx * wy;
    let xz = wx * wz;
    let yz = wy * wz;

    out[idx(0, 0, 3)] = 1.0 - c2 * (yy + zz);
    out[idx(1, 0, 3)] = c1 * wz + c2 * xy;
    out[idx(2, 0, 3)] = -c1 * wy + c2 * xz;

    out[idx(0, 1, 3)] = -c1 * wz + c2 * xy;
    out[idx(1, 1, 3)] = 1.0 - c2 * (xx + zz);
    out[idx(2, 1, 3)] = c1 * wx + c2 * yz;

    out[idx(0, 2, 3)] = c1 * wy + c2 * xz;
    out[idx(1, 2, 3)] = -c1 * wx + c2 * yz;
    out[idx(2, 2, 3)] = 1.0 - c2 * (xx + yy);
    Ok(())
}

/// Public Higham Padé `[13/13]` matrix exponential on `so(p) -> SO(p)` (for benchmarking/parity).
pub fn pade13_expm_so(p: usize, omega_colmajor: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
    check_len(omega_colmajor.len(), p * p)?;
    check_len(out.len(), p * p)?;
    expm_skew(p, omega_colmajor, out)
}

/// Special Orthogonal group `SO(p)` with Frobenius Euclidean metric.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialOrthogonal {
    pub p: usize,
    pub retraction: RetractionKind,
}

impl SpecialOrthogonal {
    pub fn new(p: usize) -> Result<Self, ManifoldError> {
        if p == 0 {
            return Err(ManifoldError::InvalidParameter("SO(p) requires p >= 1"));
        }
        Ok(Self {
            p,
            retraction: RetractionKind::Exp,
        })
    }

    pub fn with_retraction(p: usize, retraction: RetractionKind) -> Result<Self, ManifoldError> {
        if p == 0 {
            return Err(ManifoldError::InvalidParameter("SO(p) requires p >= 1"));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Cayley | RetractionKind::QrPosDiag => {
                Ok(Self { p, retraction })
            }
            _ => Err(ManifoldError::InvalidParameter(
                "SO(p) supports Exp, Cayley, or QrPosDiag retraction",
            )),
        }
    }
}

impl Manifold for SpecialOrthogonal {
    fn name(&self) -> &'static str {
        "SpecialOrthogonal"
    }

    fn ambient_dim(&self) -> usize {
        self.p * self.p
    }

    fn intrinsic_dim(&self) -> usize {
        self.p * (self.p - 1) / 2
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Euclidean
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Isometric
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        set_identity(self.p, out);
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let p = self.p;
        check_len(x.len(), p * p)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite SO(p) matrix"));
        }
        let mut xtx = vec![0.0; p * p];
        gemm_tn(p, p, p, x, x, &mut xtx);
        for i in 0..p {
            xtx[idx(i, i, p)] -= 1.0;
        }
        let orth_res = libm::sqrt(frob_sq(&xtx));
        let det_res = libm::fabs(lu_det(p, x)? - 1.0);
        let res = if orth_res > det_res { orth_res } else { det_res };
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(xi.len(), p * p)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SO(p) tangent"));
        }
        let mut xtxi = vec![0.0; p * p];
        let mut sym = vec![0.0; p * p];
        gemm_tn(p, p, p, x, xi, &mut xtxi);
        sym_part(p, &xtxi, &mut sym);
        let res = libm::sqrt(frob_sq(&sym));
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(out.len(), p * p)?;
        if p == 1 {
            out[0] = 1.0;
            return Ok(());
        }
        let mut r = vec![0.0; p * p];
        let det_sign = qr_pos_diag_thin(p, p, x, out, &mut r)?;
        if det_sign < 0 {
            for i in 0..p {
                out[idx(i, 0, p)] = -out[idx(i, 0, p)];
            }
        }
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(u.len(), p * p)?;
        check_len(out.len(), p * p)?;
        if p == 1 {
            out[0] = 0.0;
            return Ok(());
        }
        let mut xtu = vec![0.0; p * p];
        let mut sk = vec![0.0; p * p];
        gemm_tn(p, p, p, x, u, &mut xtu);
        skew_part(p, &xtu, &mut sk);
        gemm_nn(p, p, p, x, &sk, out);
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
        let d = self.ambient_dim();
        check_len(x.len(), d)?;
        check_len(xi.len(), d)?;
        check_len(eta.len(), d)?;
        Ok(crate::linalg::dot(xi, eta))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(xi.len(), p * p)?;
        check_len(out.len(), p * p)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SO(p) retract input"));
        }

        let mut xtxi = vec![0.0; p * p];
        let mut omega = vec![0.0; p * p];
        gemm_tn(p, p, p, x, xi, &mut xtxi);
        skew_part(p, &xtxi, &mut omega);

        match kind {
            RetractionKind::Exp => {
                if p == 1 {
                    out[0] = 1.0;
                    return Ok(());
                }
                let mut step = vec![0.0; p * p];
                if p == 2 {
                    let theta = omega[idx(1, 0, 2)];
                    if !theta.is_finite() {
                        return Err(ManifoldError::NumericalFailure("non-finite SO(2) angle"));
                    }
                    let c = libm::cos(theta);
                    let s = libm::sin(theta);
                    step[0] = c;
                    step[1] = s;
                    step[2] = -s;
                    step[3] = c;
                } else if p == 3 {
                    rodrigues_expm_so3(&omega, &mut step)?;
                } else {
                    expm_skew(p, &omega, &mut step)?;
                }
                gemm_nn(p, p, p, x, &step, out);
                Ok(())
            }
            RetractionKind::Cayley => {
                if p == 1 {
                    out[0] = 1.0;
                    return Ok(());
                }
                let n2 = p * p;
                let mut lhs = vec![0.0; n2];
                let mut rhs = vec![0.0; n2];
                for i in 0..n2 {
                    lhs[i] = -0.5 * omega[i];
                    rhs[i] = 0.5 * omega[i];
                }
                for j in 0..p {
                    lhs[idx(j, j, p)] += 1.0;
                    rhs[idx(j, j, p)] += 1.0;
                }
                lu_solve_multi(p, p, &mut lhs, &mut rhs)?;
                gemm_nn(p, p, p, x, &rhs, out);
                Ok(())
            }
            RetractionKind::QrPosDiag => {
                if p == 1 {
                    out[0] = 1.0;
                    return Ok(());
                }
                let mut sum = vec![0.0; p * p];
                let mut xi_t = vec![0.0; p * p];
                gemm_nn(p, p, p, x, &omega, &mut xi_t);
                for i in 0..(p * p) {
                    sum[i] = x[i] + xi_t[i];
                }
                let mut r = vec![0.0; p * p];
                let det_sign = qr_pos_diag_thin(p, p, &sum, out, &mut r)?;
                if det_sign < 0 {
                    for i in 0..p {
                        out[idx(i, 0, p)] = -out[idx(i, 0, p)];
                    }
                }
                Ok(())
            }
            _ => Err(ManifoldError::InvalidParameter(
                "unsupported retraction for SpecialOrthogonal",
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
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(xi.len(), p * p)?;
        check_len(eta.len(), p * p)?;
        check_len(x_new.len(), p * p)?;
        check_len(out.len(), p * p)?;
        if p == 1 {
            out[0] = 0.0;
            return Ok(());
        }
        // Isometric left-translation transport: X_new * skew(X^T eta)
        let mut xt_eta = vec![0.0; p * p];
        let mut sk = vec![0.0; p * p];
        gemm_tn(p, p, p, x, eta, &mut xt_eta);
        skew_part(p, &xt_eta, &mut sk);
        gemm_nn(p, p, p, x_new, &sk, out);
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
        let p = self.p;
        check_len(x.len(), p * p)?;
        check_len(egrad.len(), p * p)?;
        check_len(ehvp.len(), p * p)?;
        check_len(xi.len(), p * p)?;
        check_len(rhvp.len(), p * p)?;
        if p == 1 {
            rhvp[0] = 0.0;
            return Ok(());
        }
        let mut xi_t = vec![0.0; p * p];
        self.proj_tangent(x, xi, &mut xi_t)?;

        let mut xtg = vec![0.0; p * p];
        let mut sym_xtg = vec![0.0; p * p];
        gemm_tn(p, p, p, x, egrad, &mut xtg);
        sym_part(p, &xtg, &mut sym_xtg);

        let mut wg = vec![0.0; p * p];
        gemm_nn(p, p, p, &xi_t, &sym_xtg, &mut wg);
        let mut ambient_w = vec![0.0; p * p];
        for i in 0..(p * p) {
            ambient_w[i] = ehvp[i] - wg[i];
        }
        self.proj_tangent(x, &ambient_w, rhvp)
    }
}
