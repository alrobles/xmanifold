//! Bures-Wasserstein SPD manifold `Sym_++(d)` (`Bhatia, Jain & Lim 2018`;
//! `Malagò, Montrucchio & Pistone 2018`) with Lyapunov metric, exact Exp/Log, and Weingarten HVP.

use alloc::vec;

use crate::chol_spd::sym_eigh;
use crate::linalg::{all_finite, dot, frob_sq, gemm_nn, gemm_nt, idx, set_identity, sym_part};
use crate::traits::Manifold;
use crate::types::{check_len, ManifoldError, MetricKind, RetractionKind, TransportKind};

/// Solve the continuous Lyapunov equation `S * Sigma + Sigma * S = R_sym` for symmetric `S`
/// given SPD `Sigma (d x d)` and symmetric `R_sym (d x d)`.
pub fn solve_lyapunov_spd(
    d: usize,
    sigma: &[f64],
    rhs_sym: &[f64],
    out: &mut [f64],
) -> Result<(), ManifoldError> {
    let n2 = d * d;
    check_len(sigma.len(), n2)?;
    check_len(rhs_sym.len(), n2)?;
    check_len(out.len(), n2)?;
    if d == 0 {
        return Ok(());
    }
    if !all_finite(sigma) || !all_finite(rhs_sym) {
        return Err(ManifoldError::NumericalFailure("non-finite input in solve_lyapunov_spd"));
    }
    let mut sig_s = vec![0.0; n2];
    let mut r_s = vec![0.0; n2];
    sym_part(d, sigma, &mut sig_s);
    sym_part(d, rhs_sym, &mut r_s);

    let (evals, q) = sym_eigh(d, &sig_s)?;
    if evals[0] <= 1e-13 {
        return Err(ManifoldError::NotOnManifold { residual: 1.0 });
    }

    // R_tilde = Q^T R_s Q; S_tilde_{ij} = R_tilde_{ij} / (lam_i + lam_j)
    let mut rq = vec![0.0; n2];
    gemm_nn(d, d, d, &r_s, &q, &mut rq);
    let mut r_tilde = vec![0.0; n2];
    crate::linalg::gemm_tn(d, d, d, &q, &rq, &mut r_tilde);

    for j in 0..d {
        for i in 0..d {
            r_tilde[idx(i, j, d)] /= evals[i] + evals[j];
        }
    }

    let mut q_st = vec![0.0; n2];
    let mut raw = vec![0.0; n2];
    gemm_nn(d, d, d, &q, &r_tilde, &mut q_st);
    gemm_nt(d, d, d, &q_st, &q, &mut raw);
    sym_part(d, &raw, out);
    Ok(())
}

/// SPD manifold `(Sym_++(d), g_BW)` endowed with the Bures-Wasserstein Riemannian metric
/// `g_Sigma(U, V) = 0.5 * tr(L_Sigma[U] * V)` where `L_Sigma[U] Sigma + Sigma L_Sigma[U] = U`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpdBuresWasserstein {
    pub d: usize,
    pub retraction: RetractionKind,
}

impl SpdBuresWasserstein {
    pub fn new(d: usize) -> Result<Self, ManifoldError> {
        Self::with_retraction(d, RetractionKind::Exp)
    }

    pub fn with_retraction(d: usize, retraction: RetractionKind) -> Result<Self, ManifoldError> {
        if d == 0 {
            return Err(ManifoldError::InvalidParameter(
                "SpdBuresWasserstein requires d >= 1",
            ));
        }
        match retraction {
            RetractionKind::Exp | RetractionKind::Normalized => Ok(Self { d, retraction }),
            _ => Err(ManifoldError::InvalidParameter(
                "SpdBuresWasserstein supports Exp or Normalized retraction",
            )),
        }
    }

    /// Exact Riemannian logarithmic map `Log_Sigma(B)` in the Bures-Wasserstein geometry.
    pub fn log_map(&self, sigma: &[f64], target: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(sigma.len(), n2)?;
        check_len(target.len(), n2)?;
        check_len(out.len(), n2)?;

        let mut sig_s = vec![0.0; n2];
        let mut b_s = vec![0.0; n2];
        sym_part(d, sigma, &mut sig_s);
        sym_part(d, target, &mut b_s);

        let (lam_s, q_s) = sym_eigh(d, &sig_s)?;
        if lam_s[0] <= 1e-13 {
            return Err(ManifoldError::NotOnManifold { residual: 1.0 });
        }
        let mut q_half = vec![0.0; n2];
        let mut q_invhalf = vec![0.0; n2];
        for j in 0..d {
            let sq = libm::sqrt(lam_s[j]);
            let inv_sq = 1.0 / sq;
            for i in 0..d {
                let v = q_s[idx(i, j, d)];
                q_half[idx(i, j, d)] = v * sq;
                q_invhalf[idx(i, j, d)] = v * inv_sq;
            }
        }
        let mut s_half = vec![0.0; n2];
        let mut s_invhalf = vec![0.0; n2];
        gemm_nt(d, d, d, &q_half, &q_s, &mut s_half);
        gemm_nt(d, d, d, &q_invhalf, &q_s, &mut s_invhalf);

        // M = (S^{1/2} B S^{1/2})^{1/2}
        let mut sb = vec![0.0; n2];
        let mut sbs = vec![0.0; n2];
        gemm_nn(d, d, d, &s_half, &b_s, &mut sb);
        gemm_nn(d, d, d, &sb, &s_half, &mut sbs);
        let mut sbs_sym = vec![0.0; n2];
        sym_part(d, &sbs, &mut sbs_sym);
        let (lam_m, q_m) = sym_eigh(d, &sbs_sym)?;
        if lam_m[0] <= 1e-14 {
            return Err(ManifoldError::NotOnManifold { residual: 1.0 });
        }
        let mut qm_half = vec![0.0; n2];
        for j in 0..d {
            let sq = libm::sqrt(lam_m[j]);
            for i in 0..d {
                qm_half[idx(i, j, d)] = q_m[idx(i, j, d)] * sq;
            }
        }
        let mut m_mat = vec![0.0; n2];
        gemm_nt(d, d, d, &qm_half, &q_m, &mut m_mat);

        // T = S^{-1/2} M S^{-1/2}, Log = T Sigma + Sigma T - 2 Sigma
        let mut sm = vec![0.0; n2];
        let mut t_mat = vec![0.0; n2];
        gemm_nn(d, d, d, &s_invhalf, &m_mat, &mut sm);
        gemm_nn(d, d, d, &sm, &s_invhalf, &mut t_mat);

        let mut ts = vec![0.0; n2];
        gemm_nn(d, d, d, &t_mat, &sig_s, &mut ts);
        let mut raw = vec![0.0; n2];
        for j in 0..d {
            for i in 0..d {
                raw[idx(i, j, d)] = ts[idx(i, j, d)] + ts[idx(j, i, d)] - 2.0 * sig_s[idx(i, j, d)];
            }
        }
        sym_part(d, &raw, out);
        Ok(())
    }

    /// Exact Bures-Wasserstein geodesic distance `d_BW(Sigma, B)`.
    pub fn bures_distance(&self, a: &[f64], b: &[f64]) -> Result<f64, ManifoldError> {
        let mut log_v = vec![0.0; self.ambient_dim()];
        self.log_map(a, b, &mut log_v)?;
        self.norm(a, &log_v)
    }
}

impl Manifold for SpdBuresWasserstein {
    fn name(&self) -> &'static str {
        "SpdBuresWasserstein"
    }

    fn ambient_dim(&self) -> usize {
        self.d * self.d
    }

    fn intrinsic_dim(&self) -> usize {
        self.d * (self.d + 1) / 2
    }

    fn metric_kind(&self) -> MetricKind {
        MetricKind::Canonical
    }

    fn default_retraction(&self) -> RetractionKind {
        self.retraction
    }

    fn transport_kind(&self) -> TransportKind {
        TransportKind::Projection
    }

    fn base_point(&self, out: &mut [f64]) -> Result<(), ManifoldError> {
        check_len(out.len(), self.ambient_dim())?;
        set_identity(self.d, out);
        Ok(())
    }

    fn check_point(&self, x: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures point"));
        }
        let mut sym = vec![0.0; n2];
        sym_part(d, x, &mut sym);
        let mut asym = 0.0;
        for i in 0..n2 {
            let df = x[i] - sym[i];
            asym += df * df;
        }
        let asym_res = libm::sqrt(asym);
        let (evals, _) = sym_eigh(d, &sym)?;
        let min_ev = evals[0];
        let spd_res = if min_ev <= 1e-13 { 1.0 - min_ev } else { 0.0 };
        let res = asym_res.max(spd_res);
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotOnManifold { residual: res });
        }
        Ok(res)
    }

    fn check_tangent(&self, x: &[f64], xi: &[f64], tol: f64) -> Result<f64, ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(xi.len(), n2)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures tangent"));
        }
        let mut sym = vec![0.0; n2];
        sym_part(d, xi, &mut sym);
        let mut diff_sq = 0.0;
        for i in 0..n2 {
            let df = xi[i] - sym[i];
            diff_sq += df * df;
        }
        let res = libm::sqrt(diff_sq);
        if tol >= 0.0 && res > tol {
            return Err(ManifoldError::NotInTangentSpace { residual: res });
        }
        Ok(res)
    }

    fn project_point(&self, x: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(out.len(), n2)?;
        if !all_finite(x) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures point"));
        }
        let mut sym = vec![0.0; n2];
        sym_part(d, x, &mut sym);
        let (evals, q) = sym_eigh(d, &sym)?;
        let mut q_lam = vec![0.0; n2];
        for j in 0..d {
            let lam = evals[j].max(1e-10);
            for i in 0..d {
                q_lam[idx(i, j, d)] = q[idx(i, j, d)] * lam;
            }
        }
        let mut raw = vec![0.0; n2];
        gemm_nt(d, d, d, &q_lam, &q, &mut raw);
        sym_part(d, &raw, out);
        Ok(())
    }

    fn proj_tangent(&self, x: &[f64], u: &[f64], out: &mut [f64]) -> Result<(), ManifoldError> {
        let n2 = self.ambient_dim();
        check_len(x.len(), n2)?;
        check_len(u.len(), n2)?;
        check_len(out.len(), n2)?;
        if !all_finite(x) || !all_finite(u) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures tangent"));
        }
        sym_part(self.d, u, out);
        Ok(())
    }

    fn egrad_to_rgrad(
        &self,
        x: &[f64],
        egrad: &[f64],
        rgrad: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(egrad.len(), n2)?;
        check_len(rgrad.len(), n2)?;
        if !all_finite(x) || !all_finite(egrad) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures egrad"));
        }
        let mut sig_s = vec![0.0; n2];
        let mut g_s = vec![0.0; n2];
        sym_part(d, x, &mut sig_s);
        sym_part(d, egrad, &mut g_s);
        let mut gs = vec![0.0; n2];
        gemm_nn(d, d, d, &g_s, &sig_s, &mut gs);
        let mut raw = vec![0.0; n2];
        for j in 0..d {
            for i in 0..d {
                raw[idx(i, j, d)] = 2.0 * (gs[idx(i, j, d)] + gs[idx(j, i, d)]);
            }
        }
        sym_part(d, &raw, rgrad);
        Ok(())
    }

    fn inner(&self, x: &[f64], xi: &[f64], eta: &[f64]) -> Result<f64, ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(xi.len(), n2)?;
        check_len(eta.len(), n2)?;
        let mut v_s = vec![0.0; n2];
        sym_part(d, eta, &mut v_s);
        let mut s_u = vec![0.0; n2];
        solve_lyapunov_spd(d, x, xi, &mut s_u)?;
        Ok(0.5 * dot(&s_u, &v_s))
    }

    fn retract_with(
        &self,
        kind: RetractionKind,
        x: &[f64],
        xi: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(xi.len(), n2)?;
        check_len(out.len(), n2)?;
        if !all_finite(x) || !all_finite(xi) {
            return Err(ManifoldError::NumericalFailure("non-finite SpdBures retract input"));
        }
        if kind != RetractionKind::Exp && kind != RetractionKind::Normalized {
            return Err(ManifoldError::InvalidParameter(
                "SpdBuresWasserstein supports Exp or Normalized retraction",
            ));
        }

        let mut sig_s = vec![0.0; n2];
        sym_part(d, x, &mut sig_s);
        let mut s_mat = vec![0.0; n2];
        solve_lyapunov_spd(d, &sig_s, xi, &mut s_mat)?;

        let mut a_mat = s_mat;
        for i in 0..d {
            a_mat[idx(i, i, d)] += 1.0;
        }
        let (evals, q) = sym_eigh(d, &a_mat)?;
        if evals[0] <= 1e-4 {
            if kind == RetractionKind::Exp {
                return Err(ManifoldError::CutLocus);
            }
            // Smooth positive eigenvalue floor for Normalized retraction
            let mut q_floored = vec![0.0; n2];
            for j in 0..d {
                let mu = evals[j];
                let pos = 0.5 * (mu + libm::sqrt(mu * mu + 1e-6));
                for i in 0..d {
                    q_floored[idx(i, j, d)] = q[idx(i, j, d)] * pos;
                }
            }
            gemm_nt(d, d, d, &q_floored, &q, &mut a_mat);
        }

        let mut a_sig = vec![0.0; n2];
        let mut raw = vec![0.0; n2];
        gemm_nn(d, d, d, &a_mat, &sig_s, &mut a_sig);
        gemm_nn(d, d, d, &a_sig, &a_mat, &mut raw);
        sym_part(d, &raw, out);
        if !all_finite(out) || frob_sq(out) == 0.0 {
            return Err(ManifoldError::NumericalFailure("SpdBures retraction overflow"));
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
        let n2 = self.ambient_dim();
        check_len(x.len(), n2)?;
        check_len(xi.len(), n2)?;
        check_len(eta.len(), n2)?;
        check_len(x_new.len(), n2)?;
        check_len(out.len(), n2)?;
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
        let d = self.d;
        let n2 = d * d;
        check_len(x.len(), n2)?;
        check_len(egrad.len(), n2)?;
        check_len(ehvp.len(), n2)?;
        check_len(xi.len(), n2)?;
        check_len(rhvp.len(), n2)?;

        let mut sig_s = vec![0.0; n2];
        let mut g_s = vec![0.0; n2];
        let mut h_s = vec![0.0; n2];
        sym_part(d, x, &mut sig_s);
        sym_part(d, egrad, &mut g_s);
        sym_part(d, ehvp, &mut h_s);

        let mut s_v = vec![0.0; n2];
        solve_lyapunov_spd(d, &sig_s, xi, &mut s_v)?;

        // Hess f(Sigma)[V] = 2(H_s Sigma + Sigma H_s) + 2(Sigma S_V G_s + G_s S_V Sigma)
        let mut h_sig = vec![0.0; n2];
        gemm_nn(d, d, d, &h_s, &sig_s, &mut h_sig);

        let mut sv_g = vec![0.0; n2];
        let mut sig_sv_g = vec![0.0; n2];
        gemm_nn(d, d, d, &s_v, &g_s, &mut sv_g);
        gemm_nn(d, d, d, &sig_s, &sv_g, &mut sig_sv_g);

        let mut raw = vec![0.0; n2];
        for j in 0..d {
            for i in 0..d {
                let p1 = h_sig[idx(i, j, d)] + h_sig[idx(j, i, d)];
                let p2 = sig_sv_g[idx(i, j, d)] + sig_sv_g[idx(j, i, d)];
                raw[idx(i, j, d)] = 2.0 * (p1 + p2);
            }
        }
        sym_part(d, &raw, rhvp);
        Ok(())
    }
}
