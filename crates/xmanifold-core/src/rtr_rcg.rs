//! Second-order Riemannian Trust-Region Steihaug-Toint CG (`R-TR-CG`,
//! `Absil, Mahony & Sepulchre 2008` / `Boumal 2023`) and Nonlinear Riemannian
//! Conjugate Gradient (`R-CG`, `Sato 2022` Dai-Yuan & Hager-Zhang).

use alloc::vec;

use crate::linalg::all_finite;
use crate::linesearch::{riemannian_wolfe_linesearch, LockedTransportStep};
use crate::optim_types::{
    map_eval_err, retract_with_opt, FiniteDiffEhvp, RCgVariant, RiemannianHvpObjective,
    RiemannianObjective, RiemannianSolveReport, RiemannianSolverOptions, SolveStatus,
};
use crate::rlbfgs::compute_orth_residual;
use crate::traits::Manifold;

/// Cancellation-free positive root `tau > 0` of `||eta + tau * p||^2 = delta^2`.
#[inline]
fn boundary_tau(ee: f64, ep: f64, pp: f64, delta_sq: f64) -> f64 {
    if pp <= 0.0 {
        return 0.0;
    }
    let rem = (delta_sq - ee).max(0.0);
    let disc = libm::sqrt((ep * ep + pp * rem).max(0.0));
    if ep >= 0.0 {
        let denom = ep + disc;
        if denom > 0.0 { rem / denom } else { 0.0 }
    } else {
        (-ep + disc) / pp
    }
}

struct SteihaugResult {
    eta: alloc::vec::Vec<f64>,
    pred: f64,
    hit_boundary: bool,
    hvp_evals: usize,
}

#[allow(clippy::too_many_arguments)]
fn solve_steihaug_cg<M: Manifold, O: RiemannianHvpObjective>(
    manifold: &M,
    obj: &mut O,
    x: &[f64],
    egrad: &[f64],
    rgrad: &[f64],
    rgrad_norm: f64,
    delta: f64,
    max_cg_iters: usize,
) -> Result<SteihaugResult, SolveStatus> {
    let n = manifold.ambient_dim();
    let delta_sq = delta * delta;
    let d_int = manifold.intrinsic_dim().max(1);
    let cg_cap = max_cg_iters.min(d_int.saturating_mul(2).max(10));
    let target_r = rgrad_norm * rgrad_norm.min(0.1);

    let mut eta = vec![0.0; n];
    let mut h_eta = vec![0.0; n];
    let mut r = rgrad.to_vec();
    let mut p = vec![0.0; n];
    for i in 0..n {
        p[i] = -r[i];
    }
    let mut r_norm_sq = rgrad_norm * rgrad_norm;
    let mut hit_boundary = false;
    let mut hvp_evals = 0usize;

    let mut ehvp = vec![0.0; n];
    let mut hp = vec![0.0; n];

    for j in 0..cg_cap {
        if j > 0 && j % 20 == 0 {
            let mut p_proj = vec![0.0; n];
            manifold
                .proj_tangent(x, &p, &mut p_proj)
                .map_err(|_| SolveStatus::ManifoldFailed)?;
            p = p_proj;
        }
        obj.eval_ehvp(x, &p, &mut ehvp).map_err(map_eval_err)?;
        hvp_evals += 1;
        manifold
            .weingarten_hvp(x, egrad, &ehvp, &p, &mut hp)
            .map_err(|_| SolveStatus::ManifoldFailed)?;

        let p_hp = manifold
            .inner(x, &p, &hp)
            .map_err(|_| SolveStatus::ManifoldFailed)?;
        let pp = manifold
            .inner(x, &p, &p)
            .map_err(|_| SolveStatus::ManifoldFailed)?;
        if !p_hp.is_finite() || !pp.is_finite() || pp <= 1e-30 {
            break;
        }

        let ee = manifold
            .inner(x, &eta, &eta)
            .map_err(|_| SolveStatus::ManifoldFailed)?;
        let ep = manifold
            .inner(x, &eta, &p)
            .map_err(|_| SolveStatus::ManifoldFailed)?;

        if p_hp <= 1e-30 * pp {
            let tau = boundary_tau(ee, ep, pp, delta_sq);
            for i in 0..n {
                eta[i] += tau * p[i];
                h_eta[i] += tau * hp[i];
            }
            hit_boundary = true;
            break;
        }

        let alpha = r_norm_sq / p_hp;
        let eta_next_sq = ee + 2.0 * alpha * ep + alpha * alpha * pp;
        if eta_next_sq >= delta_sq {
            let tau = boundary_tau(ee, ep, pp, delta_sq);
            for i in 0..n {
                eta[i] += tau * p[i];
                h_eta[i] += tau * hp[i];
            }
            hit_boundary = true;
            break;
        }

        for i in 0..n {
            eta[i] += alpha * p[i];
            h_eta[i] += alpha * hp[i];
            r[i] += alpha * hp[i];
        }
        let r_norm_sq_new = manifold
            .inner(x, &r, &r)
            .map_err(|_| SolveStatus::ManifoldFailed)?;
        if !r_norm_sq_new.is_finite() {
            break;
        }
        if libm::sqrt(r_norm_sq_new.max(0.0)) <= target_r {
            break;
        }

        let beta = r_norm_sq_new / r_norm_sq.max(1e-30);
        for i in 0..n {
            p[i] = -r[i] + beta * p[i];
        }
        r_norm_sq = r_norm_sq_new;
    }

    let g_eta = manifold
        .inner(x, rgrad, &eta)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    let eta_heta = manifold
        .inner(x, &eta, &h_eta)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    let pred = -(g_eta + 0.5 * eta_heta);

    Ok(SteihaugResult {
        eta,
        pred,
        hit_boundary,
        hvp_evals,
    })
}

/// Riemannian Trust-Region with truncated Steihaug-Toint CG consuming `Manifold::weingarten_hvp`.
pub fn minimize_rtr_cg<M: Manifold, O: RiemannianHvpObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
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
    let mut hvp_evals = 0usize;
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
    let mut delta = opts.tr_delta0;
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

            let cg = match solve_steihaug_cg(
                manifold,
                obj,
                &x,
                &egrad,
                &rgrad,
                rgrad_norm,
                delta,
                opts.max_cg_iters,
            ) {
                Ok(res) => res,
                Err(st) => {
                    status = st;
                    break;
                }
            };
            hvp_evals += cg.hvp_evals;

            let eta_norm = manifold.norm(&x, &cg.eta).unwrap_or(0.0);
            if !cg.pred.is_finite() || cg.pred <= 0.0 || eta_norm <= 1e-30 {
                delta *= 0.25;
                if delta <= 1e-15 {
                    status = SolveStatus::LineSearchStalled;
                    break;
                }
                continue;
            }

            let mut x_cand = vec![0.0; n];
            if retract_with_opt(manifold, opts, &x, &cg.eta, &mut x_cand).is_err() {
                delta *= 0.25;
                if delta <= 1e-15 {
                    status = SolveStatus::LineSearchStalled;
                    break;
                }
                continue;
            }
            let f_cand = match obj.eval_cost(&x_cand) {
                Ok(v) if v.is_finite() => {
                    f_evals += 1;
                    v
                }
                Ok(_) => {
                    f_evals += 1;
                    delta *= 0.25;
                    if delta <= 1e-15 {
                        status = SolveStatus::LineSearchStalled;
                        break;
                    }
                    continue;
                }
                Err(e) => {
                    f_evals += 1;
                    status = map_eval_err(e);
                    break;
                }
            };

            let ared = f - f_cand;
            let eps_f = 64.0 * f64::EPSILON * (1.0 + libm::fabs(f));
            let rho = if cg.pred <= eps_f && ared >= -eps_f {
                1.0
            } else {
                ared / cg.pred
            };

            if rho < 0.25 {
                delta = 0.25 * eta_norm.min(delta);
            } else if rho > 0.75 && cg.hit_boundary {
                delta = (2.0 * delta).min(opts.tr_delta_max);
            }

            if rho > opts.tr_eta_accept {
                x = x_cand;
                f = f_cand;
                match obj.eval_cost_egrad(&x, &mut egrad) {
                    Ok(v) if v.is_finite() && all_finite(&egrad) => {
                        f = v;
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
                f_evals += 1;
                g_evals += 1;
                if manifold.egrad_to_rgrad(&x, &egrad, &mut rgrad).is_err() {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
                rgrad_norm = manifold.norm(&x, &rgrad).unwrap_or(f64::NAN);
                if !rgrad_norm.is_finite() {
                    status = SolveStatus::EvalFailed;
                    break;
                }
                if rgrad_norm <= opts.grad_tol {
                    status = SolveStatus::ConvergedGrad;
                    break;
                }
                if eta_norm <= opts.step_tol && delta <= 1e-6 {
                    status = SolveStatus::ConvergedStep;
                    break;
                }
            } else if delta <= 1e-15 {
                status = SolveStatus::LineSearchStalled;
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
        hvp_evals,
        recenters: 0,
        accepted_qn_pairs: 0,
        min_sy_curvature: f64::INFINITY,
    }
}

/// Convenience wrapper running `minimize_rtr_cg` with central finite-difference HVP.
pub fn minimize_rtr_cg_fd<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let mut fd = FiniteDiffEhvp::new(obj);
    minimize_rtr_cg(manifold, &mut fd, x0, opts)
}

/// Nonlinear Riemannian Conjugate Gradient (`Sato 2022`: Dai-Yuan & Hager-Zhang)
/// with contraction-scaled vector transport and strong-Wolfe line search.
pub fn minimize_rcg<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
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
    let mut dir = vec![0.0; n];
    for i in 0..n {
        dir[i] = -rgrad[i];
    }

    let restart_period = manifold.intrinsic_dim().max(1);
    let c2_cg = opts.c2_wolfe.min(0.1).max(opts.c1_armijo + 1e-4);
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

            let slope0 = manifold.inner(&x, &rgrad, &dir).unwrap_or(0.0);
            let dir_norm = manifold.norm(&x, &dir).unwrap_or(0.0);
            let (use_dir, use_slope) =
                if !slope0.is_finite() || dir_norm <= 1e-30 || slope0 >= -1e-6 * rgrad_norm * dir_norm
                {
                    for i in 0..n {
                        dir[i] = -rgrad[i];
                    }
                    (&dir[..], -(rgrad_norm * rgrad_norm))
                } else {
                    (&dir[..], slope0)
                };

            let alpha0 = if iter == 0 && rgrad_norm > 1.0 {
                (1.0 / rgrad_norm).max(1e-4)
            } else {
                1.0
            };
            let budget = opts.max_evals.saturating_sub(f_evals);
            let ls = match riemannian_wolfe_linesearch(
                manifold,
                obj,
                opts,
                &x,
                f,
                use_dir,
                use_slope,
                alpha0,
                Some(c2_cg),
                true,
                budget,
            ) {
                Ok(out) => out,
                Err(st) => {
                    status = st;
                    break;
                }
            };
            f_evals += ls.f_evals;
            g_evals += ls.g_evals;

            let mut s_k = vec![0.0; n];
            for i in 0..n {
                s_k[i] = ls.alpha * dir[i];
            }
            let step_norm = manifold.norm(&x, &s_k).unwrap_or(0.0);
            let dir_norm_old = manifold.norm(&x, &dir).unwrap_or(0.0);

            let mut dir_t = vec![0.0; n];
            if manifold
                .vector_transport(&x, &s_k, &dir, &ls.x_new, &mut dir_t)
                .is_err()
            {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            let dir_t_norm = manifold.norm(&ls.x_new, &dir_t).unwrap_or(0.0);
            if dir_t_norm > 1e-30 && dir_t_norm > dir_norm_old {
                let s_scale = dir_norm_old / dir_t_norm;
                for v in &mut dir_t {
                    *v *= s_scale;
                }
            }

            let g_new_norm = manifold.norm(&ls.x_new, &ls.rgrad_new).unwrap_or(f64::NAN);
            if !g_new_norm.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }

            if g_new_norm <= opts.grad_tol {
                x = ls.x_new;
                f = ls.f_new;
                rgrad = ls.rgrad_new;
                rgrad_norm = g_new_norm;
                status = SolveStatus::ConvergedGrad;
                break;
            }
            if step_norm <= opts.step_tol {
                x = ls.x_new;
                f = ls.f_new;
                rgrad = ls.rgrad_new;
                rgrad_norm = g_new_norm;
                status = SolveStatus::ConvergedStep;
                break;
            }

            // Compute CG beta using Sato's contraction-scaled transported gradient & direction
            let locked = match LockedTransportStep::new(manifold, &x, &s_k, &ls.x_new) {
                Ok(l) => l,
                Err(_) => {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
            };
            let mut g_old_t = vec![0.0; n];
            if locked.transport(manifold, &rgrad, &mut g_old_t).is_err() {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            let mut y_k = vec![0.0; n];
            for i in 0..n {
                y_k[i] = ls.rgrad_new[i] - g_old_t[i];
            }

            let yd = manifold.inner(&ls.x_new, &y_k, &dir_t).unwrap_or(0.0);
            let mut beta = 0.0;
            if (iter + 1) % restart_period != 0 && yd > 1e-30 {
                beta = match opts.rcg_variant {
                    RCgVariant::DaiYuan => (g_new_norm * g_new_norm) / yd,
                    RCgVariant::HagerZhang => {
                        let yy = manifold.inner(&ls.x_new, &y_k, &y_k).unwrap_or(0.0);
                        let yg = manifold.inner(&ls.x_new, &y_k, &ls.rgrad_new).unwrap_or(0.0);
                        let dg = manifold.inner(&ls.x_new, &dir_t, &ls.rgrad_new).unwrap_or(0.0);
                        let raw_hz = (yg - 2.0 * dg * (yy / yd)) / yd;
                        let dt_n = manifold.norm(&ls.x_new, &dir_t).unwrap_or(1.0).max(1e-12);
                        let eta_hz = -1.0 / (dt_n * rgrad_norm.clamp(1e-12, 0.01));
                        if raw_hz.is_finite() { raw_hz.max(eta_hz) } else { 0.0 }
                    }
                };
                if !beta.is_finite() {
                    beta = 0.0;
                }
            }

            for i in 0..n {
                dir[i] = -ls.rgrad_new[i] + beta * dir_t[i];
            }
            x = ls.x_new;
            f = ls.f_new;
            rgrad = ls.rgrad_new;
            rgrad_norm = g_new_norm;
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
