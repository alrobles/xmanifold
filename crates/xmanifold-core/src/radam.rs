//! Riemannian Adaptive Optimization (`R-Adam` & `R-AMSGrad`, `Bécigneul & Ganea 2019`)
//! with block-wise second-moment adaptivity on `ProductManifold` and contraction-clamped
//! momentum transport.

use alloc::vec;

use crate::linalg::all_finite;
use crate::optim_types::{
    map_eval_err, retract_with_opt, RiemannianObjective, RiemannianSolveReport,
    RiemannianSolverOptions, SolveStatus,
};
use crate::rlbfgs::compute_orth_residual;
use crate::traits::Manifold;

/// Configuration options for `R-Adam` and `R-AMSGrad`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RAdamOptions {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub amsgrad: bool,
    pub lr_decay_sqrt: bool,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub max_iters: usize,
    pub max_evals: usize,
}

impl Default for RAdamOptions {
    fn default() -> Self {
        Self {
            lr: 5e-2,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            amsgrad: false,
            lr_decay_sqrt: false,
            grad_tol: 1e-8,
            step_tol: 1e-12,
            max_iters: 2000,
            max_evals: 5000,
        }
    }
}

impl RAdamOptions {
    pub fn validate(&self) -> bool {
        self.lr.is_finite()
            && self.lr > 0.0
            && self.beta1.is_finite()
            && self.beta1 >= 0.0
            && self.beta1 < 1.0
            && self.beta2.is_finite()
            && self.beta2 >= 0.0
            && self.beta2 < 1.0
            && self.eps.is_finite()
            && self.eps > 0.0
            && self.grad_tol.is_finite()
            && self.grad_tol >= 0.0
            && self.step_tol.is_finite()
            && self.step_tol >= 0.0
    }
}

/// Minimize `obj` using `R-Adam` or `R-AMSGrad` (`Bécigneul & Ganea 2019`).
pub fn minimize_radam_with_opts<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RAdamOptions,
    solver_opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let n = manifold.ambient_dim();
    if x0.len() != n || !all_finite(x0) || !opts.validate() {
        return RiemannianSolveReport::invalid(x0);
    }
    let mut x = vec![0.0; n];
    if manifold.project_point(x0, &mut x).is_err() {
        return RiemannianSolveReport::invalid(x0);
    }

    let mut f_evals = 0usize;
    let mut g_evals = 0usize;
    let mut egrad = vec![0.0; n];
    let mut f = match obj.eval_cost_egrad(&x, &mut egrad) {
        Ok(v) if v.is_finite() && all_finite(&egrad) => v,
        Ok(_) => {
            let mut r = RiemannianSolveReport::invalid(&x);
            r.status = SolveStatus::EvalFailed;
            return r;
        }
        Err(e) => {
            let mut r = RiemannianSolveReport::invalid(&x);
            r.status = map_eval_err(e);
            return r;
        }
    };
    f_evals += 1;
    g_evals += 1;

    let mut rgrad = vec![0.0; n];
    if manifold.egrad_to_rgrad(&x, &egrad, &mut rgrad).is_err() {
        let mut r = RiemannianSolveReport::invalid(&x);
        r.status = SolveStatus::ManifoldFailed;
        return r;
    }
    let mut rgrad_norm = manifold.norm(&x, &rgrad).unwrap_or(f64::NAN);
    if !rgrad_norm.is_finite() {
        let mut r = RiemannianSolveReport::invalid(&x);
        r.status = SolveStatus::EvalFailed;
        return r;
    }

    let nb = manifold.num_blocks().max(1);
    let mut m_vec = vec![0.0; n];
    let mut tau_prev = vec![0.0; n];
    let mut v_blk = vec![0.0_f64; nb];
    let mut v_hat_blk = vec![0.0_f64; nb];
    let mut b1_pow = 1.0_f64;
    let mut b2_pow = 1.0_f64;

    let mut iterations = 0usize;
    let mut status = SolveStatus::MaxIter;

    if rgrad_norm <= opts.grad_tol {
        status = SolveStatus::ConvergedGrad;
    } else {
        for iter in 0..opts.max_iters {
            if f_evals >= opts.max_evals {
                status = SolveStatus::MaxEvals;
                break;
            }
            iterations = iter + 1;
            b1_pow *= opts.beta1;
            b2_pow *= opts.beta2;
            let bc1 = (1.0 - b1_pow).max(1e-12);
            let bc2 = (1.0 - b2_pow).max(1e-12);
            let lr_t = if opts.lr_decay_sqrt {
                opts.lr / libm::sqrt(iterations as f64)
            } else {
                opts.lr
            };

            let mut dir = vec![0.0; n];
            for b in 0..nb {
                let (s, e) = manifold.block_range(b);
                if s >= e || e > n {
                    continue;
                }
                for i in s..e {
                    m_vec[i] = opts.beta1 * tau_prev[i] + (1.0 - opts.beta1) * rgrad[i];
                }
                let g_sq = manifold
                    .block_inner(b, &x, &rgrad, &rgrad)
                    .unwrap_or(0.0)
                    .max(0.0);
                v_blk[b] = opts.beta2 * v_blk[b] + (1.0 - opts.beta2) * g_sq;
                let v_corr = v_blk[b] / bc2;
                let v_eff = if opts.amsgrad {
                    v_hat_blk[b] = v_hat_blk[b].max(v_corr);
                    v_hat_blk[b]
                } else {
                    v_corr
                };
                let step_scale = -lr_t / (bc1 * (libm::sqrt(v_eff) + opts.eps));
                for i in s..e {
                    dir[i] = step_scale * m_vec[i];
                }
            }

            let mut alpha = 1.0;
            let mut step = vec![0.0; n];
            let mut x_next = vec![0.0; n];
            let mut egrad_next = vec![0.0; n];
            let mut f_next = f;
            let mut accepted = false;

            for _ in 0..10 {
                if f_evals >= opts.max_evals {
                    status = SolveStatus::MaxEvals;
                    break;
                }
                for i in 0..n {
                    step[i] = alpha * dir[i];
                }
                if retract_with_opt(manifold, solver_opts, &x, &step, &mut x_next).is_err() {
                    alpha *= 0.5;
                    continue;
                }
                match obj.eval_cost_egrad(&x_next, &mut egrad_next) {
                    Ok(v) if v.is_finite() && all_finite(&egrad_next) => {
                        f_evals += 1;
                        g_evals += 1;
                        f_next = v;
                        accepted = true;
                        break;
                    }
                    Ok(_) => {
                        f_evals += 1;
                        g_evals += 1;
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
                    status = SolveStatus::LineSearchStalled;
                }
                break;
            }

            let step_norm = manifold.norm(&x, &step).unwrap_or(0.0);
            let mut rgrad_next = vec![0.0; n];
            if manifold
                .egrad_to_rgrad(&x_next, &egrad_next, &mut rgrad_next)
                .is_err()
            {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            let rgrad_next_norm = manifold.norm(&x_next, &rgrad_next).unwrap_or(f64::NAN);
            if !rgrad_next_norm.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }

            // Transport momentum with per-block contraction clamping
            if manifold
                .vector_transport(&x, &step, &m_vec, &x_next, &mut tau_prev)
                .is_err()
            {
                tau_prev.fill(0.0);
            } else {
                for b in 0..nb {
                    let (s, e) = manifold.block_range(b);
                    if s >= e || e > n {
                        continue;
                    }
                    let m_n = libm::sqrt(
                        manifold
                            .block_inner(b, &x, &m_vec, &m_vec)
                            .unwrap_or(0.0)
                            .max(0.0),
                    );
                    let t_n = libm::sqrt(
                        manifold
                            .block_inner(b, &x_next, &tau_prev, &tau_prev)
                            .unwrap_or(0.0)
                            .max(0.0),
                    );
                    if t_n > m_n && t_n > 1e-30 {
                        let scale = m_n / t_n;
                        for v in &mut tau_prev[s..e] {
                            *v *= scale;
                        }
                    }
                }
            }

            x = x_next;
            f = f_next;
            rgrad = rgrad_next;
            rgrad_norm = rgrad_next_norm;

            if rgrad_norm <= opts.grad_tol {
                status = SolveStatus::ConvergedGrad;
                break;
            }
            if step_norm <= opts.step_tol && iterations > 5 {
                status = SolveStatus::ConvergedStep;
                break;
            }
        }
    }

    let orth_residual = compute_orth_residual(manifold, &x);
    RiemannianSolveReport {
        x,
        f_val: f,
        rgrad,
        rgrad_norm,
        orth_residual,
        max_orth_error: orth_residual,
        status,
        iterations,
        f_evals,
        g_evals,
        hvp_evals: 0,
        recenters: 0,
        accepted_qn_pairs: 0,
        min_sy_curvature: f64::INFINITY,
    }
}

/// Convenience wrapper running `R-Adam` (`amsgrad = false`) from `RiemannianSolverOptions`.
pub fn minimize_radam<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let ro = RAdamOptions {
        amsgrad: false,
        grad_tol: opts.grad_tol,
        step_tol: opts.step_tol,
        max_iters: opts.max_iters,
        max_evals: opts.max_evals,
        ..Default::default()
    };
    minimize_radam_with_opts(manifold, obj, x0, &ro, opts)
}

/// Convenience wrapper running `R-AMSGrad` (`amsgrad = true`) from `RiemannianSolverOptions`.
pub fn minimize_ramsgrad<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let ro = RAdamOptions {
        amsgrad: true,
        grad_tol: opts.grad_tol,
        step_tol: opts.step_tol,
        max_iters: opts.max_iters,
        max_evals: opts.max_evals,
        ..Default::default()
    };
    minimize_radam_with_opts(manifold, obj, x0, &ro, opts)
}
