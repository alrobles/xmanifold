//! `#![no_std]` integration bridges for `xgrad` (Euclidean AD `(g, Hv)` -> Riemannian
//! `(grad, Weingarten Hess)`) and `xsolver` (box-bounded outer-restarted `DynamicTrivialization`).

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, frob_sq, gemm_nn, gemm_tn};
use crate::optim_types::{
    EvalError, RiemannianHvpObjective, RiemannianObjective, RiemannianSolveReport,
    RiemannianSolverOptions, SolveStatus, TrivializationMap,
};
use crate::so::SpecialOrthogonal;
use crate::traits::Manifold;
use crate::triv_vjp::{
    d_cayley_skew_vjp, d_expm_skew_vjp, skew_to_vec_isometric, vec_to_skew_isometric,
};
use crate::types::ManifoldError;

/// Convert Euclidean `(egrad)` at `x` into metric-consistent Riemannian gradient (`xgrad` bridge).
pub fn xgrad_to_riemannian_fg<M: Manifold>(
    manifold: &M,
    x: &[f64],
    egrad: &[f64],
    rgrad_out: &mut [f64],
) -> Result<(), ManifoldError> {
    manifold.egrad_to_rgrad(x, egrad, rgrad_out)
}

/// Convert Euclidean `(egrad, ehvp)` along `xi` at `x` into `(rgrad, rhvp)` (`xgrad` bridge).
pub fn xgrad_to_riemannian_fg_rhvp<M: Manifold>(
    manifold: &M,
    x: &[f64],
    egrad: &[f64],
    ehvp: &[f64],
    xi: &[f64],
    rgrad_out: &mut [f64],
    rhvp_out: &mut [f64],
) -> Result<(), ManifoldError> {
    manifold.egrad_to_rgrad(x, egrad, rgrad_out)?;
    manifold.weingarten_hvp(x, egrad, ehvp, xi, rhvp_out)
}

/// Adapter wrapping Euclidean `xgrad`-style closures `(eval_fg, eval_ehvp)` as a
/// `RiemannianObjective` + `RiemannianHvpObjective`.
pub struct EuclideanAdAdapter<Fg, Fhvp> {
    pub eval_fg_fn: Fg,
    pub eval_ehvp_fn: Fhvp,
}

impl<Fg, Fhvp> RiemannianObjective for EuclideanAdAdapter<Fg, Fhvp>
where
    Fg: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
{
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        (self.eval_fg_fn)(x, egrad_out)
    }
}

impl<Fg, Fhvp> RiemannianHvpObjective for EuclideanAdAdapter<Fg, Fhvp>
where
    Fg: FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>,
    Fhvp: FnMut(&[f64], &[f64], &mut [f64]) -> Result<(), EvalError>,
{
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        (self.eval_ehvp_fn)(x, v, ehvp_out)
    }
}

/// Outcome returned by an external box-bounded Euclidean solver (`xsolver` / L-BFGS-B).
pub struct BoxSolveOutput {
    pub x: Vec<f64>,
    pub f: f64,
    pub f_evals: usize,
    pub g_evals: usize,
    pub iterations: usize,
}

/// Objective+gradient callback type used by [`ExternalBoxSolver::minimize_box`].
pub type BoxEvalFn<'a> = &'a mut dyn FnMut(&[f64], &mut [f64]) -> Result<f64, EvalError>;

/// Abstract interface for an external box-bounded Euclidean solver (implemented over
/// `xsolver_abi.h` in `crates/xmanifold` without any Cargo dependency on `xsolver`).
pub trait ExternalBoxSolver {
    #[allow(clippy::too_many_arguments)]
    fn minimize_box(
        &mut self,
        dim: usize,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        grad_tol: f64,
        max_iters: usize,
        max_evals: usize,
        eval_fg: BoxEvalFn<'_>,
    ) -> Result<BoxSolveOutput, SolveStatus>;
}

/// Outer-restarted `DynamicTrivialization` on `SO(p)` backed by an external box-bounded
/// Euclidean solver (`xsolver_abi_v1`), enforcing `||S||_F <= tau <= 1.0 < pi` on every
/// inner epoch and discarding stale secants at each recentering.
pub fn minimize_dyntriv_with_box_solver<O: RiemannianObjective, S: ExternalBoxSolver>(
    p: usize,
    obj: &mut O,
    box_solver: &mut S,
    o_base0: &[f64],
    s0_opt: Option<&[f64]>,
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let so = match SpecialOrthogonal::new(p) {
        Ok(m) => m,
        Err(_) => return RiemannianSolveReport::invalid(o_base0),
    };
    let n2 = p * p;
    let m = so.intrinsic_dim();
    if o_base0.len() != n2 || !all_finite(o_base0) || !opts.validate() {
        return RiemannianSolveReport::invalid(o_base0);
    }

    let mut o_base = vec![0.0; n2];
    if so.project_point(o_base0, &mut o_base).is_err() {
        return RiemannianSolveReport::invalid(o_base0);
    }
    let mut s = s0_opt.map(|v| v.to_vec()).unwrap_or_else(|| vec![0.0; m]);
    if s.len() != m || !all_finite(&s) {
        return RiemannianSolveReport::invalid(o_base0);
    }

    let mut recenters = 0usize;
    let mut total_f_evals = 0usize;
    let mut total_g_evals = 0usize;
    let mut total_iters = 0usize;
    let mut status = SolveStatus::MaxIter;

    let mut o_cur = o_base.clone();
    let mut egrad_o = vec![0.0; n2];
    let mut rgrad_o = vec![0.0; n2];
    let mut f_cur = f64::NAN;
    let mut rgrad_norm = f64::NAN;

    // Helper closure-free recenter helper
    let recenter = |o_b: &mut [f64], s_v: &mut [f64]| -> Result<(), SolveStatus> {
        let mut s_skew = vec![0.0; n2];
        let mut phi_s = vec![0.0; n2];
        let zero_b = vec![0.0; n2];
        let mut dummy = vec![0.0; n2];
        vec_to_skew_isometric(p, s_v, &mut s_skew).map_err(|_| SolveStatus::ManifoldFailed)?;
        match opts.dyntriv_map {
            TrivializationMap::Exp => d_expm_skew_vjp(p, &s_skew, &zero_b, &mut phi_s, &mut dummy),
            TrivializationMap::Cayley => {
                d_cayley_skew_vjp(p, &s_skew, &zero_b, &mut phi_s, &mut dummy)
            }
        }
        .map_err(|_| SolveStatus::ManifoldFailed)?;
        let mut prod = vec![0.0; n2];
        gemm_nn(p, p, p, o_b, &phi_s, &mut prod);
        let mut proj = vec![0.0; n2];
        so.project_point(&prod, &mut proj)
            .map_err(|_| SolveStatus::ManifoldFailed)?;
        o_b.copy_from_slice(&proj);
        s_v.fill(0.0);
        Ok(())
    };

    if libm::sqrt(frob_sq(&s)) > opts.dyntriv_tau {
        if let Err(st) = recenter(&mut o_base, &mut s) {
            let mut r = RiemannianSolveReport::invalid(&o_base);
            r.status = st;
            return r;
        }
        recenters += 1;
    }

    if m == 0 {
        if let Ok(fv) = obj.eval_cost_egrad(&o_base, &mut egrad_o) {
            f_cur = fv;
            total_f_evals = 1;
            total_g_evals = 1;
        }
        let orth = so.check_point(&o_base, -1.0).unwrap_or(0.0);
        return RiemannianSolveReport {
            x: o_base,
            f_val: f_cur,
            rgrad: vec![0.0; n2],
            rgrad_norm: 0.0,
            orth_residual: orth,
            max_orth_error: orth,
            status: SolveStatus::ConvergedGrad,
            iterations: 0,
            f_evals: total_f_evals,
            g_evals: total_g_evals,
            hvp_evals: 0,
            recenters,
            accepted_qn_pairs: 0,
            min_sy_curvature: f64::INFINITY,
        };
    }

    // Box radius tau / sqrt(m) guarantees ||S(s)||_F = ||s||_2 <= tau < pi inside the box
    let box_half = opts.dyntriv_tau / libm::sqrt(m as f64);
    let lower = vec![-box_half; m];
    let upper = vec![box_half; m];
    let s_zero = vec![0.0; m];

    let max_epochs = 64usize;
    for _epoch in 0..max_epochs {
        if total_f_evals >= opts.max_evals {
            status = SolveStatus::MaxEvals;
            break;
        }
        let budget = opts.max_evals.saturating_sub(total_f_evals);
        let it_budget = opts.max_iters.saturating_sub(total_iters).max(1);

        let mut eval_err: Option<SolveStatus> = None;
        let out = box_solver.minimize_box(
            m,
            &s_zero,
            &lower,
            &upper,
            opts.grad_tol,
            it_budget,
            budget,
            &mut |s_try, grad_s_out| {
                let mut s_skew = vec![0.0; n2];
                let mut phi_s = vec![0.0; n2];
                let zero_b = vec![0.0; n2];
                let mut dummy = vec![0.0; n2];
                vec_to_skew_isometric(p, s_try, &mut s_skew)
                    .map_err(|_| EvalError::DomainError)?;
                match opts.dyntriv_map {
                    TrivializationMap::Exp => {
                        d_expm_skew_vjp(p, &s_skew, &zero_b, &mut phi_s, &mut dummy)
                    }
                    TrivializationMap::Cayley => {
                        d_cayley_skew_vjp(p, &s_skew, &zero_b, &mut phi_s, &mut dummy)
                    }
                }
                .map_err(|_| EvalError::DomainError)?;
                let mut o_try = vec![0.0; n2];
                let mut eg_try = vec![0.0; n2];
                gemm_nn(p, p, p, &o_base, &phi_s, &mut o_try);
                let fv = match obj.eval_cost_egrad(&o_try, &mut eg_try) {
                    Ok(v) => v,
                    Err(e) => {
                        if e == EvalError::CallbackAborted {
                            eval_err = Some(SolveStatus::CallbackAborted);
                        }
                        return Err(e);
                    }
                };
                if !fv.is_finite() || !all_finite(&eg_try) {
                    return Err(EvalError::NonFinite);
                }
                let mut cot_phi = vec![0.0; n2];
                gemm_tn(p, p, p, &o_base, &eg_try, &mut cot_phi);
                let mut grad_skew = vec![0.0; n2];
                match opts.dyntriv_map {
                    TrivializationMap::Exp => {
                        d_expm_skew_vjp(p, &s_skew, &cot_phi, &mut dummy, &mut grad_skew)
                    }
                    TrivializationMap::Cayley => {
                        d_cayley_skew_vjp(p, &s_skew, &cot_phi, &mut dummy, &mut grad_skew)
                    }
                }
                .map_err(|_| EvalError::DomainError)?;
                skew_to_vec_isometric(p, &grad_skew, grad_s_out)
                    .map_err(|_| EvalError::DomainError)?;
                Ok(fv)
            },
        );

        let box_out = match out {
            Ok(b) => b,
            Err(st) => {
                status = eval_err.unwrap_or(st);
                break;
            }
        };
        total_f_evals += box_out.f_evals;
        total_g_evals += box_out.g_evals;
        total_iters += box_out.iterations.max(1);

        // Evaluate true manifold point and Riemannian gradient
        s.copy_from_slice(&box_out.x);
        if let Err(st) = recenter(&mut o_base, &mut s) {
            status = st;
            break;
        }
        recenters += 1;
        o_cur.copy_from_slice(&o_base);
        match obj.eval_cost_egrad(&o_cur, &mut egrad_o) {
            Ok(fv) if fv.is_finite() && all_finite(&egrad_o) => {
                f_cur = fv;
                total_f_evals += 1;
                total_g_evals += 1;
            }
            Ok(_) => {
                status = SolveStatus::EvalFailed;
                break;
            }
            Err(e) => {
                status = crate::optim_types::map_eval_err(e);
                break;
            }
        }
        if so.egrad_to_rgrad(&o_cur, &egrad_o, &mut rgrad_o).is_err() {
            status = SolveStatus::ManifoldFailed;
            break;
        }
        rgrad_norm = so.norm(&o_cur, &rgrad_o).unwrap_or(f64::NAN);
        if rgrad_norm <= opts.grad_tol {
            status = SolveStatus::ConvergedGrad;
            break;
        }
        if total_iters >= opts.max_iters {
            status = SolveStatus::MaxIter;
            break;
        }
    }

    let orth_residual = so.check_point(&o_cur, -1.0).unwrap_or(f64::NAN);
    RiemannianSolveReport {
        x: o_cur,
        f_val: f_cur,
        rgrad: rgrad_o,
        rgrad_norm,
        orth_residual,
        max_orth_error: orth_residual,
        status,
        iterations: total_iters,
        f_evals: total_f_evals,
        g_evals: total_g_evals,
        hvp_evals: 0,
        recenters,
        accepted_qn_pairs: 0,
        min_sy_curvature: f64::INFINITY,
    }
}
