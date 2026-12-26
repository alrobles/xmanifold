//! Stiefel manifold `St(p, k) = { X in R^{p x k} : X^T X = I_k }` with static metric
//! (`Euclidean` or `Canonical`), Cayley (`O(p k^2)` Sherman-Morrison), QR, Polar, and Exp.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{
    all_finite, dot, expm_skew, frob_sq, gemm_nn, gemm_tn, idx, lu_solve_multi,
    qr_pos_diag_thin, sym_inv_sqrt, sym_part,
};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind};

/// Stiefel manifold `St(p, k)` with `p >= k >= 1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stiefel {
    pub p: usize,
    pub k: usize,
    pub metric: MetricKind,
    pub retraction: RetractionKind,
}

impl Stiefel {
    pub fn new(
        p: usize,
        k: usize,
        metric: MetricKind,
        retraction: RetractionKind,
    ) -> Result<Self, ManifoldError> {
        if k == 0 || p < k {
            return Err(ManifoldError::InvalidParameter(
                "Stiefel(p, k) requires p >= k >= 1",
            ));
        }
        if metric == MetricKind::Mixed {
            return Err(ManifoldError::InvalidParameter(
                "Stiefel(p, k) metric must be Euclidean or Canonical",
            ));
        }
        match retraction {
            RetractionKind::Cayley
            | RetractionKind::QrPosDiag
            | RetractionKind::Polar
            | RetractionKind::Exp => Ok(Self {
                p,
                k,
                metric,
                retraction,
            }),
            _ => Err(ManifoldError::InvalidParameter(
                "Stiefel supports Cayley, QrPosDiag, Polar, or Exp retraction",
            )),
        }
    }
}

impl Manifold for Stiefel {
    fn name(&self) -> &'static str {
        "Stiefel"
    }

    fn ambient_dim(&self) -> usize {
        self.p * self.k
    }

    fn intrinsic_dim(&self) -> usize {
        self.p * self.k - self.k * (self.k + 1) / 2
    }

    fn metric_kind(&self) -> MetricKind {
        self.metric
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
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
            return Err(ManifoldError::NumericalFailure("non-finite Stiefel matrix"));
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
            return Err(ManifoldError::NumericalFailure("non-finite Stiefel tangent"));
        }
        let mut xtxi = vec![0.0; k * k];
        let mut sym = vec![0.0; k * k];
        gemm_tn(p, k, k, x, xi, &mut xtxi);
        sym_part(k, &xtxi, &mut sym);
        let res = libm::sqrt(frob_sq(&sym));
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
        let mut xtu = vec![0.0; k * k];
        let mut sym = vec![0.0; k * k];
        let mut x_sym = vec![0.0; p * k];
        gemm_tn(p, k, k, x, u, &mut xtu);
        sym_part(k, &xtu, &mut sym);
        gemm_nn(p, k, k, x, &sym, &mut x_sym);
        for i in 0..(p * k) {
            out[i] = u[i] - x_sym[i];
        }
        Ok(())
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        match self.metric {
            MetricKind::Euclidean => self.proj_tangent(x, egrad, rgrad),
            MetricKind::Canonical => {
                let (p, k) = (self.p, self.k);
                check_len(x.len(), p * k)?;
                check_len(egrad.len(), p * k)?;
                check_len(rgrad.len(), p * k)?;
                // grad_c = G - X * G^T * X
                let mut gtx = vec![0.0; k * k];
                let mut x_gtx = vec![0.0; p * k];
                gemm_tn(p, k, k, egrad, x, &mut gtx);
                gemm_nn(p, k, k, x, &gtx, &mut x_gtx);
                for i in 0..(p * k) {
                    rgrad[i] = egrad[i] - x_gtx[i];
                }
                Ok(())
            }
            MetricKind::Mixed => Err(ManifoldError::InvalidParameter("Stiefel metric cannot be Mixed")),
        }
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        let (p, k) = (self.p, self.k);
        check_len(x.len(), p * k)?;
        check_len(xi.len(), p * k)?;
        check_len(eta.len(), p * k)?;
        let euc = dot(xi, eta);
        match self.metric {
            MetricKind::Euclidean => Ok(euc),
            MetricKind::Canonical => {
                // tr(xi^T (I - 0.5 X X^T) eta) = tr(xi^T eta) - 0.5 * tr((X^T xi)^T (X^T eta))
                let mut xt_xi = vec![0.0; k * k];
                let mut xt_eta = vec![0.0; k * k];
                gemm_tn(p, k, k, x, xi, &mut xt_xi);
                gemm_tn(p, k, k, x, eta, &mut xt_eta);
                Ok(euc - 0.5 * dot(&xt_xi, &xt_eta))
            }
            MetricKind::Mixed => Err(ManifoldError::InvalidParameter("Stiefel metric cannot be Mixed")),
        }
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

        let mut xi_t = vec![0.0; p * k];
        self.proj_tangent(x, xi, &mut xi_t)?;

        match kind {
            RetractionKind::QrPosDiag => {
                let mut cand = vec![0.0; p * k];
                for i in 0..(p * k) {
                    cand[i] = x[i] + xi_t[i];
                }
                let mut r = vec![0.0; k * k];
                qr_pos_diag_thin(p, k, &cand, out, &mut r)?;
                Ok(())
            }
            RetractionKind::Polar => {
                let mut cand = vec![0.0; p * k];
                for i in 0..(p * k) {
                    cand[i] = x[i] + xi_t[i];
                }
                let mut xit_xi = vec![0.0; k * k];
                gemm_tn(p, k, k, &xi_t, &xi_t, &mut xit_xi);
                for j in 0..k {
                    xit_xi[idx(j, j, k)] += 1.0;
                }
                let inv_sqrt = sym_inv_sqrt(k, &xit_xi)?;
                gemm_nn(p, k, k, &cand, &inv_sqrt, out);
                Ok(())
            }
            RetractionKind::Cayley => {
                // Wen & Yin (2013) O(p k^2) Sherman-Morrison-Woodbury Cayley retraction:
                // W = (I - 0.5 X X^T) xi_t * X^T - X * ((I - 0.5 X X^T) xi_t)^T = U V^T
                // where z = xi_t - 0.5 X (X^T xi_t), U = [z, X], V = [X, -z].
                // Y = X + U (I_{2k} - 0.5 V^T U)^{-1} (V^T X)
                let mut xt_xi = vec![0.0; k * k];
                gemm_tn(p, k, k, x, &xi_t, &mut xt_xi);
                let mut x_xtxi = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &xt_xi, &mut x_xtxi);
                let mut z = vec![0.0; p * k];
                for i in 0..(p * k) {
                    z[i] = xi_t[i] - 0.5 * x_xtxi[i];
                }

                let m = 2 * k;
                let mut u = vec![0.0; p * m];
                let mut v = vec![0.0; p * m];
                u[..p * k].copy_from_slice(&z);
                u[p * k..].copy_from_slice(x);
                v[..p * k].copy_from_slice(x);
                for (dst, &src) in v[p * k..].iter_mut().zip(z.iter()) {
                    *dst = -src;
                }

                let mut vtu = vec![0.0; m * m];
                gemm_tn(p, m, m, &v, &u, &mut vtu);
                let mut sys = vec![0.0; m * m];
                for i in 0..(m * m) {
                    sys[i] = -0.5 * vtu[i];
                }
                for i in 0..m {
                    sys[idx(i, i, m)] += 1.0;
                }

                let mut vtx = vec![0.0; m * k];
                gemm_tn(p, m, k, &v, x, &mut vtx);
                lu_solve_multi(m, k, &mut sys, &mut vtx)?;

                let mut delta = vec![0.0; p * k];
                gemm_nn(p, m, k, &u, &vtx, &mut delta);
                for i in 0..(p * k) {
                    out[i] = x[i] + delta[i];
                }
                Ok(())
            }
            RetractionKind::Exp => {
                // Edelman, Arias & Smith (1998) canonical Stiefel geodesic (eq. 2.25):
                // A = X^T xi_t (k x k skew), K = (I - X X^T) xi_t.
                // Construct a rank-revealing orthonormal basis Q_r (p x r, r <= min(k, p-k))
                // strictly orthogonal to X (X^T Q_r = 0) and R_r = Q_r^T K (r x k), then
                // exponentiate M = [[A, -R_r^T], [R_r, 0]] in so(k + r).
                let mut a_skew = vec![0.0; k * k];
                gemm_tn(p, k, k, x, &xi_t, &mut a_skew);
                let mut x_a = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &a_skew, &mut x_a);
                let mut k_mat = vec![0.0; p * k];
                for i in 0..(p * k) {
                    k_mat[i] = xi_t[i] - x_a[i];
                }

                if p == k || frob_sq(&k_mat) <= 1e-28 {
                    let mut exp_a = vec![0.0; k * k];
                    expm_skew(k, &a_skew, &mut exp_a)?;
                    gemm_nn(p, k, k, x, &exp_a, out);
                    return Ok(());
                }

                // Re-orthogonalize k_mat against X to remove O(eps * ||xi||) span(X) leakage.
                let mut xt_k = vec![0.0; k * k];
                gemm_tn(p, k, k, x, &k_mat, &mut xt_k);
                let mut x_xtk = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &xt_k, &mut x_xtk);
                for i in 0..(p * k) {
                    k_mat[i] -= x_xtk[i];
                }

                let k_scale = libm::sqrt(frob_sq(&k_mat));
                let rank_tol = 1e-13 * (if k_scale > 0.0 { k_scale } else { 1.0 });
                let max_r = if p - k < k { p - k } else { k };
                let mut qr_cols: Vec<f64> = Vec::with_capacity(p * max_r);
                let mut r_rank = 0usize;

                for c in 0..k {
                    if r_rank >= max_r {
                        break;
                    }
                    let mut v = k_mat[c * p..(c + 1) * p].to_vec();
                    // Two-pass Modified Gram-Schmidt against X and accepted Q_r columns.
                    for _ in 0..2 {
                        for jx in 0..k {
                            let x_col = &x[jx * p..(jx + 1) * p];
                            let d = dot(&v, x_col);
                            for i in 0..p {
                                v[i] -= d * x_col[i];
                            }
                        }
                        for jq in 0..r_rank {
                            let q_col = &qr_cols[jq * p..(jq + 1) * p];
                            let d = dot(&v, q_col);
                            for i in 0..p {
                                v[i] -= d * q_col[i];
                            }
                        }
                    }
                    let vn = libm::sqrt(frob_sq(&v));
                    if vn > rank_tol {
                        for vi in &mut v {
                            *vi /= vn;
                        }
                        qr_cols.extend_from_slice(&v);
                        r_rank += 1;
                    }
                }

                if r_rank == 0 {
                    let mut exp_a = vec![0.0; k * k];
                    expm_skew(k, &a_skew, &mut exp_a)?;
                    gemm_nn(p, k, k, x, &exp_a, out);
                    return Ok(());
                }

                let mut rr = vec![0.0; r_rank * k];
                gemm_tn(p, r_rank, k, &qr_cols, &k_mat, &mut rr);

                let m_dim = k + r_rank;
                let mut m_blk = vec![0.0; m_dim * m_dim];
                for j in 0..k {
                    for i in 0..k {
                        m_blk[idx(i, j, m_dim)] = a_skew[idx(i, j, k)];
                    }
                    for i in 0..r_rank {
                        let val = rr[idx(i, j, r_rank)];
                        m_blk[idx(k + i, j, m_dim)] = val;
                        m_blk[idx(j, k + i, m_dim)] = -val;
                    }
                }

                let mut exp_m = vec![0.0; m_dim * m_dim];
                expm_skew(m_dim, &m_blk, &mut exp_m)?;

                let mut m_top = vec![0.0; k * k];
                let mut m_bot = vec![0.0; r_rank * k];
                for j in 0..k {
                    for i in 0..k {
                        m_top[idx(i, j, k)] = exp_m[idx(i, j, m_dim)];
                    }
                    for i in 0..r_rank {
                        m_bot[idx(i, j, r_rank)] = exp_m[idx(k + i, j, m_dim)];
                    }
                }
                let mut t1 = vec![0.0; p * k];
                let mut t2 = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &m_top, &mut t1);
                gemm_nn(p, r_rank, k, &qr_cols, &m_bot, &mut t2);
                for i in 0..(p * k) {
                    out[i] = t1[i] + t2[i];
                }
                Ok(())
            }
            _ => Err(ManifoldError::InvalidParameter(
                "unsupported retraction for Stiefel",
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
        let d = self.ambient_dim();
        check_len(x.len(), d)?;
        check_len(xi.len(), d)?;
        check_len(eta.len(), d)?;
        check_len(x_new.len(), d)?;
        check_len(out.len(), d)?;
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

        let mut xi_t = vec![0.0; p * k];
        self.proj_tangent(x, xi, &mut xi_t)?;

        let mut xtg = vec![0.0; k * k];
        let mut sym_xtg = vec![0.0; k * k];
        gemm_tn(p, k, k, x, egrad, &mut xtg);
        sym_part(k, &xtg, &mut sym_xtg);

        let mut xi_sym = vec![0.0; p * k];
        gemm_nn(p, k, k, &xi_t, &sym_xtg, &mut xi_sym);

        match self.metric {
            MetricKind::Euclidean => {
                let mut w = vec![0.0; p * k];
                for i in 0..(p * k) {
                    w[i] = ehvp[i] - xi_sym[i];
                }
                self.proj_tangent(x, &w, rhvp)
            }
            MetricKind::Canonical => {
                // Exact canonical Weingarten HVP:
                // W = ehvp + 0.5 * (X * (xi_t^T G) - G * (X^T xi_t)) - (I - X X^T) xi_t sym(X^T G)
                // rhvp = egrad_to_rgrad_c(X, W) = W - X * W^T * X
                let mut xit_g = vec![0.0; k * k];
                let mut xt_xi = vec![0.0; k * k];
                gemm_tn(p, k, k, &xi_t, egrad, &mut xit_g);
                gemm_tn(p, k, k, x, &xi_t, &mut xt_xi);

                let mut x_xitg = vec![0.0; p * k];
                let mut g_xtxi = vec![0.0; p * k];
                gemm_nn(p, k, k, x, &xit_g, &mut x_xitg);
                gemm_nn(p, k, k, egrad, &xt_xi, &mut g_xtxi);

                let mut xt_xisym = vec![0.0; k * k];
                let mut x_xt_xisym = vec![0.0; p * k];
                gemm_tn(p, k, k, x, &xi_sym, &mut xt_xisym);
                gemm_nn(p, k, k, x, &xt_xisym, &mut x_xt_xisym);

                let mut w = vec![0.0; p * k];
                for i in 0..(p * k) {
                    let normal_part = xi_sym[i] - x_xt_xisym[i];
                    w[i] = ehvp[i] + 0.5 * (x_xitg[i] - g_xtxi[i]) - normal_part;
                }
                self.egrad_to_rgrad(x, &w, rhvp)
            }
            MetricKind::Mixed => Err(ManifoldError::InvalidParameter("Stiefel metric cannot be Mixed")),
        }
    }
}
