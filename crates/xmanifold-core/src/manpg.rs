//! Manifold Proximal Gradient (`ManPG`, `Chen, Ma, So & Zhang 2020`) for
//! nonsmooth composite optimization `min_{X in St(p, k)} f(X) + sum W_{ij} |X_{ij}|`
//! via Adaptive Regularized Semi-Smooth Newton (ASSN) on the tangent-space dual.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, dot, frob_sq, gemm_nn, gemm_tn, idx, sym_part};
use crate::optim_types::{map_eval_err, RiemannianObjective, SolveStatus};
use crate::stiefel::Stiefel;
use crate::traits::Manifold;
use crate::types::{MetricKind, RetractionKind};

/// Elementwise L1 penalty weight specification for `ManPG`.
#[derive(Debug, Clone, Copy)]
pub enum L1Penalty<'a> {
    Uniform(f64),
    Weighted(&'a [f64]),
}

impl<'a> L1Penalty<'a> {
    fn validate(&self, n: usize) -> bool {
        match *self {
            Self::Uniform(mu) => mu.is_finite() && mu >= 0.0,
            Self::Weighted(w) => {
                w.len() == n && w.iter().all(|&wi| wi.is_finite() && wi >= 0.0)
            }
        }
    }

    #[inline]
    fn weight_at(&self, i: usize) -> f64 {
        match *self {
            Self::Uniform(mu) => mu,
            Self::Weighted(w) => w[i],
        }
    }

    fn eval(&self, x: &[f64]) -> f64 {
        match *self {
            Self::Uniform(mu) => mu * x.iter().map(|&v| libm::fabs(v)).sum::<f64>(),
            Self::Weighted(w) => w
                .iter()
                .zip(x.iter())
                .map(|(&wi, &xi)| wi * libm::fabs(xi))
                .sum(),
        }
    }
}

/// Options for `minimize_manpg_stiefel`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ManPgOptions {
    pub grad_tol: f64,
    pub max_iters: usize,
    pub max_evals: usize,
    pub init_t: f64,
    pub ssn_tol: f64,
    pub max_ssn_iters: usize,
    pub retraction: RetractionKind,
}

impl Default for ManPgOptions {
    fn default() -> Self {
        Self {
            grad_tol: 1e-7,
            max_iters: 1000,
            max_evals: 5000,
            init_t: 1.0,
            ssn_tol: 1e-10,
            max_ssn_iters: 40,
            retraction: RetractionKind::QrPosDiag,
        }
    }
}

impl ManPgOptions {
    pub fn validate(&self) -> bool {
        self.grad_tol.is_finite()
            && self.grad_tol >= 0.0
            && self.init_t.is_finite()
            && self.init_t > 0.0
            && self.ssn_tol.is_finite()
            && self.ssn_tol > 0.0
    }
}

/// Result report returned by `minimize_manpg_stiefel`.
#[derive(Debug, Clone, PartialEq)]
pub struct ManPgReport {
    pub x: Vec<f64>,
    pub f_smooth: f64,
    pub h_nonsmooth: f64,
    pub total_cost: f64,
    pub kkt_residual: f64,
    pub orth_residual: f64,
    pub nnz: usize,
    pub sparsity_fraction: f64,
    pub status: SolveStatus,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub ssn_iters: usize,
}

impl ManPgReport {
    fn invalid(x0: &[f64]) -> Self {
        Self {
            x: x0.to_vec(),
            f_smooth: f64::NAN,
            h_nonsmooth: f64::NAN,
            total_cost: f64::NAN,
            kkt_residual: f64::NAN,
            orth_residual: f64::NAN,
            nnz: x0.len(),
            sparsity_fraction: 0.0,
            status: SolveStatus::InvalidInput,
            iterations: 0,
            f_evals: 0,
            g_evals: 0,
            ssn_iters: 0,
        }
    }
}

struct DualEval {
    psi: f64,
    err_sym: Vec<f64>,
    v_mat: Vec<f64>,
    mask: Vec<bool>,
}

fn eval_dual_subproblem(
    p: usize,
    k: usize,
    x: &[f64],
    egrad: &[f64],
    penalty: &L1Penalty<'_>,
    t: f64,
    lam: &[f64],
) -> DualEval {
    let n = p * k;
    let mut x_lam = vec![0.0; n];
    gemm_nn(p, k, k, x, lam, &mut x_lam);

    let mut b_mat = vec![0.0; n];
    let mut y_mat = vec![0.0; n];
    let mut v_mat = vec![0.0; n];
    let mut mask = vec![false; n];
    let mut yb_sq = 0.0;
    let mut h_y = 0.0;

    for i in 0..n {
        let b_val = x[i] - t * (egrad[i] - 2.0 * x_lam[i]);
        let thresh = t * penalty.weight_at(i);
        let y_val = if b_val > thresh {
            mask[i] = true;
            b_val - thresh
        } else if b_val < -thresh {
            mask[i] = true;
            b_val + thresh
        } else {
            0.0
        };
        let diff = y_val - b_val;
        yb_sq += diff * diff;
        h_y += penalty.weight_at(i) * libm::fabs(y_val);
        b_mat[i] = b_val;
        y_mat[i] = y_val;
        v_mat[i] = y_val - x[i];
    }

    let mut tr_lam = 0.0;
    for j in 0..k {
        tr_lam += lam[idx(j, j, k)];
    }
    let psi = (0.5 / t) * (frob_sq(&b_mat) - yb_sq) - h_y - 2.0 * tr_lam;

    let mut vtx = vec![0.0; k * k];
    gemm_tn(p, k, k, &v_mat, x, &mut vtx);
    let mut err_sym = vec![0.0; k * k];
    sym_part(k, &vtx, &mut err_sym);
    for e in &mut err_sym {
        *e *= 2.0;
    }

    DualEval {
        psi,
        err_sym,
        v_mat,
        mask,
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_dual_hessian(
    p: usize,
    k: usize,
    x: &[f64],
    mask: &[bool],
    t: f64,
    reg: f64,
    dlam: &[f64],
    out: &mut [f64],
) {
    let n = p * k;
    let mut x_dlam = vec![0.0; n];
    gemm_nn(p, k, k, x, dlam, &mut x_dlam);
    for i in 0..n {
        x_dlam[i] = if mask[i] { 2.0 * t * x_dlam[i] } else { 0.0 };
    }
    let mut m_tx = vec![0.0; k * k];
    gemm_tn(p, k, k, &x_dlam, x, &mut m_tx);
    sym_part(k, &m_tx, out);
    for i in 0..(k * k) {
        out[i] = 2.0 * out[i] + reg * dlam[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_assn_subproblem(
    p: usize,
    k: usize,
    x: &[f64],
    egrad: &[f64],
    penalty: &L1Penalty<'_>,
    t: f64,
    lam: &mut [f64],
    opts: &ManPgOptions,
) -> (Vec<f64>, usize) {
    let k2 = k * k;
    let mut state = eval_dual_subproblem(p, k, x, egrad, penalty, t, lam);
    let mut ssn_iters = 0usize;

    for _ in 0..opts.max_ssn_iters {
        let e_norm = libm::sqrt(frob_sq(&state.err_sym));
        if !e_norm.is_finite() || e_norm <= opts.ssn_tol {
            break;
        }
        ssn_iters += 1;

        // Solve (H + reg * I) dlam = -err_sym via CG
        let reg = (1e-5 * e_norm.min(1.0)).max(1e-12);
        let mut dlam = vec![0.0; k2];
        let mut r = vec![0.0; k2];
        for i in 0..k2 {
            r[i] = -state.err_sym[i];
        }
        let mut p_cg = r.clone();
        let mut r_sq = frob_sq(&r);
        let mut hp = vec![0.0; k2];
        let cg_target = (0.1 * e_norm).min(1e-6);

        for _ in 0..(k2 + 4) {
            apply_dual_hessian(p, k, x, &state.mask, t, reg, &p_cg, &mut hp);
            let php = dot(&p_cg, &hp);
            if !php.is_finite() || php <= 1e-30 {
                break;
            }
            let alpha = r_sq / php;
            for i in 0..k2 {
                dlam[i] += alpha * p_cg[i];
                r[i] -= alpha * hp[i];
            }
            let r_sq_new = frob_sq(&r);
            if libm::sqrt(r_sq_new) <= cg_target {
                break;
            }
            let beta = r_sq_new / r_sq.max(1e-30);
            for i in 0..k2 {
                p_cg[i] = r[i] + beta * p_cg[i];
            }
            r_sq = r_sq_new;
        }

        // Backtracking Armijo on smooth convex dual psi
        let dir_slope = dot(&state.err_sym, &dlam);
        let use_dlam = if dir_slope < 0.0 {
            dlam
        } else {
            let mut neg = vec![0.0; k2];
            for i in 0..k2 {
                neg[i] = -state.err_sym[i];
            }
            neg
        };
        let slope_neg = dot(&state.err_sym, &use_dlam).min(0.0);

        let mut step = 1.0;
        let mut lam_try = vec![0.0; k2];
        let mut accepted = false;
        for _ in 0..16 {
            for i in 0..k2 {
                lam_try[i] = lam[i] + step * use_dlam[i];
            }
            let cand = eval_dual_subproblem(p, k, x, egrad, penalty, t, &lam_try);
            if cand.psi <= state.psi + 1e-4 * step * slope_neg {
                lam.copy_from_slice(&lam_try);
                state = cand;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted {
            break;
        }
    }

    (state.v_mat, ssn_iters)
}

/// Minimize `f(X) + h(X)` (`L1Penalty`) over `Stiefel(p, k)` via `ManPG` (`Chen et al. 2020`).
pub fn minimize_manpg_stiefel<O: RiemannianObjective>(
    stiefel: &Stiefel,
    obj: &mut O,
    penalty: L1Penalty<'_>,
    x0: &[f64],
    opts: &ManPgOptions,
) -> ManPgReport {
    let (p, k) = (stiefel.p, stiefel.k);
    let n = p * k;
    if x0.len() != n || !all_finite(x0) || !penalty.validate(n) || !opts.validate() {
        return ManPgReport::invalid(x0);
    }
    let st_work = match Stiefel::new(p, k, MetricKind::Euclidean, opts.retraction) {
        Ok(s) => s,
        Err(_) => return ManPgReport::invalid(x0),
    };
    let mut x = vec![0.0; n];
    if st_work.project_point(x0, &mut x).is_err() {
        return ManPgReport::invalid(x0);
    }

    let mut f_evals = 0usize;
    let mut g_evals = 0usize;
    let mut egrad = vec![0.0; n];
    let mut f_smooth = match obj.eval_cost_egrad(&x, &mut egrad) {
        Ok(v) if v.is_finite() && all_finite(&egrad) => v,
        Ok(_) => {
            let mut r = ManPgReport::invalid(&x);
            r.status = SolveStatus::EvalFailed;
            return r;
        }
        Err(e) => {
            let mut r = ManPgReport::invalid(&x);
            r.status = map_eval_err(e);
            return r;
        }
    };
    f_evals += 1;
    g_evals += 1;
    let mut h_val = penalty.eval(&x);
    let mut total_cost = f_smooth + h_val;

    let mut lam = vec![0.0; k * k];
    let mut t = opts.init_t;
    let mut iterations = 0usize;
    let mut ssn_iters = 0usize;
    let mut kkt_residual = f64::NAN;
    let mut status = SolveStatus::MaxIter;

    for iter in 0..opts.max_iters {
        if f_evals >= opts.max_evals {
            status = SolveStatus::MaxEvals;
            break;
        }
        iterations = iter + 1;

        let (mut v_k, ssn_used) = solve_assn_subproblem(p, k, &x, &egrad, &penalty, t, &mut lam, opts);
        ssn_iters += ssn_used;

        let v_norm = libm::sqrt(frob_sq(&v_k));
        kkt_residual = v_norm / t;
        if !kkt_residual.is_finite() {
            status = SolveStatus::EvalFailed;
            break;
        }
        if kkt_residual <= opts.grad_tol {
            status = SolveStatus::ConvergedGrad;
            break;
        }

        // Tangent cleanup before retraction
        let mut v_t = vec![0.0; n];
        if st_work.proj_tangent(&x, &v_k, &mut v_t).is_ok() {
            v_k = v_t;
        }

        let mut alpha = 1.0;
        let mut x_cand = vec![0.0; n];
        let mut step_buf = vec![0.0; n];
        let mut accepted = false;
        let suff_base = (0.5 / t) * v_norm * v_norm;

        for _ in 0..24 {
            if f_evals >= opts.max_evals || alpha < 1e-14 {
                break;
            }
            for i in 0..n {
                step_buf[i] = alpha * v_k[i];
            }
            if st_work.retract(&x, &step_buf, &mut x_cand).is_err() {
                alpha *= 0.5;
                continue;
            }
            match obj.eval_cost(&x_cand) {
                Ok(fc) if fc.is_finite() => {
                    f_evals += 1;
                    let hc = penalty.eval(&x_cand);
                    let tc = fc + hc;
                    if tc <= total_cost - alpha * suff_base {
                        x = x_cand.clone();
                        f_smooth = fc;
                        h_val = hc;
                        total_cost = tc;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
                Ok(_) => {
                    f_evals += 1;
                    alpha *= 0.5;
                }
                Err(e) => {
                    f_evals += 1;
                    status = map_eval_err(e);
                    accepted = false;
                    break;
                }
            }
        }

        if !accepted {
            if status == SolveStatus::MaxIter {
                status = if f_evals >= opts.max_evals {
                    SolveStatus::MaxEvals
                } else {
                    SolveStatus::LineSearchStalled
                };
            }
            break;
        }

        if alpha < 0.1 {
            t = (t * 0.5).max(1e-6);
        } else if alpha >= 1.0 {
            t = (t * 1.1).min(10.0);
        }

        match obj.eval_cost_egrad(&x, &mut egrad) {
            Ok(fv) if fv.is_finite() && all_finite(&egrad) => {
                f_smooth = fv;
                total_cost = f_smooth + h_val;
                f_evals += 1;
                g_evals += 1;
            }
            Ok(_) => {
                status = SolveStatus::EvalFailed;
                break;
            }
            Err(e) => {
                status = map_eval_err(e);
                break;
            }
        }
    }

    // Threshold tiny sub-1e-8 numerical noise for exact L1 sparsity reporting
    let nnz = x.iter().filter(|&&v| libm::fabs(v) > 1e-8).count();
    let sparsity_fraction = 1.0 - (nnz as f64) / (n as f64);
    let orth_residual = st_work.check_point(&x, -1.0).unwrap_or(f64::NAN);

    ManPgReport {
        x,
        f_smooth,
        h_nonsmooth: h_val,
        total_cost,
        kkt_residual,
        orth_residual,
        nnz,
        sparsity_fraction,
        status,
        iterations,
        f_evals,
        g_evals,
        ssn_iters,
    }
}
