//! Outer-restarted `DynamicTrivialization` on `SO(p)` (`Lezcano-Casado 2019`).

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, dot, expm_skew, frob_sq, gemm_nn, gemm_tn, idx, lu_solve_multi, skew_part};
use crate::optim_types::{
    map_eval_err, RiemannianObjective, RiemannianSolveReport, RiemannianSolverOptions, SolveStatus,
    TrivializationMap,
};
use crate::so::SpecialOrthogonal;
use crate::traits::Manifold;
use crate::triv_vjp::{
    d_cayley_skew_vjp, d_expm_skew_vjp, skew_to_vec_isometric, vec_to_skew_isometric,
};

fn cayley_skew_forward(p: usize, s_in: &[f64], out: &mut [f64]) -> Result<(), crate::types::ManifoldError> {
    if p <= 1 {
        if p == 1 {
            out[0] = 1.0;
        }
        return Ok(());
    }
    let n2 = p * p;
    let mut a = vec![0.0; n2];
    skew_part(p, s_in, &mut a);
    let mut lhs = vec![0.0; n2];
    let mut rhs = vec![0.0; n2];
    for i in 0..n2 {
        lhs[i] = -0.5 * a[i];
        rhs[i] = 0.5 * a[i];
    }
    for j in 0..p {
        lhs[idx(j, j, p)] += 1.0;
        rhs[idx(j, j, p)] += 1.0;
    }
    lu_solve_multi(p, p, &mut lhs, &mut rhs)?;
    out.copy_from_slice(&rhs);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn eval_triv_fg<O: RiemannianObjective>(
    p: usize,
    map: TrivializationMap,
    o_base: &[f64],
    s_vec: &[f64],
    obj: &mut O,
    o_out: &mut [f64],
    egrad_o_out: &mut [f64],
    grad_s_out: &mut [f64],
) -> Result<f64, SolveStatus> {
    let n2 = p * p;
    let mut s_skew = vec![0.0; n2];
    vec_to_skew_isometric(p, s_vec, &mut s_skew).map_err(|_| SolveStatus::ManifoldFailed)?;

    let mut phi_s = vec![0.0; n2];
    match map {
        TrivializationMap::Exp => expm_skew(p, &s_skew, &mut phi_s),
        TrivializationMap::Cayley => cayley_skew_forward(p, &s_skew, &mut phi_s),
    }
    .map_err(|_| SolveStatus::ManifoldFailed)?;

    gemm_nn(p, p, p, o_base, &phi_s, o_out);
    let f = obj
        .eval_cost_egrad(o_out, egrad_o_out)
        .map_err(map_eval_err)?;
    if !f.is_finite() || !all_finite(egrad_o_out) {
        return Err(SolveStatus::EvalFailed);
    }

    // Cotangent w.r.t. phi_s is O_base^T * egrad_O
    let mut cot_phi = vec![0.0; n2];
    gemm_tn(p, p, p, o_base, egrad_o_out, &mut cot_phi);

    let mut dummy_phi = vec![0.0; n2];
    let mut grad_skew = vec![0.0; n2];
    match map {
        TrivializationMap::Exp => {
            d_expm_skew_vjp(p, &s_skew, &cot_phi, &mut dummy_phi, &mut grad_skew)
        }
        TrivializationMap::Cayley => {
            d_cayley_skew_vjp(p, &s_skew, &cot_phi, &mut dummy_phi, &mut grad_skew)
        }
    }
    .map_err(|_| SolveStatus::ManifoldFailed)?;

    skew_to_vec_isometric(p, &grad_skew, grad_s_out).map_err(|_| SolveStatus::ManifoldFailed)?;
    if !all_finite(grad_s_out) {
        return Err(SolveStatus::EvalFailed);
    }
    Ok(f)
}

struct TrivStep {
    s: Vec<f64>,
    f: f64,
    o_mat: Vec<f64>,
    egrad: Vec<f64>,
    grad_s: Vec<f64>,
    evals: usize,
}

#[allow(clippy::too_many_arguments)]
fn euc_strong_wolfe_ls<O: RiemannianObjective>(
    p: usize,
    map: TrivializationMap,
    o_base: &[f64],
    s: &[f64],
    f0: f64,
    dir: &[f64],
    slope0: f64,
    opts: &RiemannianSolverOptions,
    obj: &mut O,
    eval_budget: usize,
) -> Result<TrivStep, SolveStatus> {
    let m = s.len();
    let n2 = p * p;
    let mut alpha = 1.0;
    let mut alpha_prev = 0.0;
    let mut f_prev = f0;
    let mut evals = 0usize;

    let mut s_try = vec![0.0; m];
    let mut o_try = vec![0.0; n2];
    let mut eg_try = vec![0.0; n2];
    let mut gs_try = vec![0.0; m];

    let mut best: Option<TrivStep> = None;

    for iter in 0..12 {
        if evals >= eval_budget {
            break;
        }
        for i in 0..m {
            s_try[i] = s[i] + alpha * dir[i];
        }
        match eval_triv_fg(p, map, o_base, &s_try, obj, &mut o_try, &mut eg_try, &mut gs_try) {
            Ok(f) => {
                evals += 1;
                let slope = dot(&gs_try, dir);
                let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
                let armijo = f <= f0 + opts.c1_armijo * alpha * slope0
                    || (f <= f0 + eps_f && slope >= slope0 && slope <= (2.0 * opts.c1_armijo - 1.0) * slope0);
                let wolfe = libm::fabs(slope) <= opts.c2_wolfe * libm::fabs(slope0);
                if armijo && wolfe {
                    return Ok(TrivStep {
                        s: s_try,
                        f,
                        o_mat: o_try,
                        egrad: eg_try,
                        grad_s: gs_try,
                        evals,
                    });
                }
                if armijo && best.as_ref().is_none_or(|b| f < b.f) {
                    best = Some(TrivStep {
                        s: s_try.clone(),
                        f,
                        o_mat: o_try.clone(),
                        egrad: eg_try.clone(),
                        grad_s: gs_try.clone(),
                        evals,
                    });
                }
                if !armijo || (iter > 0 && f >= f_prev) {
                    let mut a_lo = alpha_prev;
                    let mut f_lo = f_prev;
                    let mut a_hi = alpha;
                    for _ in 0..14 {
                        if evals >= eval_budget || libm::fabs(a_hi - a_lo) <= 1e-15 * a_hi.max(1.0) {
                            break;
                        }
                        let a_mid = 0.5 * (a_lo + a_hi);
                        for i in 0..m {
                            s_try[i] = s[i] + a_mid * dir[i];
                        }
                        let fm = match eval_triv_fg(
                            p, map, o_base, &s_try, obj, &mut o_try, &mut eg_try, &mut gs_try,
                        ) {
                            Ok(v) => {
                                evals += 1;
                                v
                            }
                            Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
                            Err(_) => {
                                a_hi = a_mid;
                                continue;
                            }
                        };
                        let sm = dot(&gs_try, dir);
                        let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
                        let arm_m = fm <= f0 + opts.c1_armijo * a_mid * slope0
                            || (fm <= f0 + eps_f && sm >= slope0 && sm <= (2.0 * opts.c1_armijo - 1.0) * slope0);
                        if !arm_m || fm >= f_lo {
                            a_hi = a_mid;
                        } else {
                            if libm::fabs(sm) <= opts.c2_wolfe * libm::fabs(slope0) {
                                return Ok(TrivStep {
                                    s: s_try,
                                    f: fm,
                                    o_mat: o_try,
                                    egrad: eg_try,
                                    grad_s: gs_try,
                                    evals,
                                });
                            }
                            if best.as_ref().is_none_or(|b| fm < b.f) {
                                best = Some(TrivStep {
                                    s: s_try.clone(),
                                    f: fm,
                                    o_mat: o_try.clone(),
                                    egrad: eg_try.clone(),
                                    grad_s: gs_try.clone(),
                                    evals,
                                });
                            }
                            a_lo = a_mid;
                            f_lo = fm;
                        }
                    }
                    break;
                }
                alpha_prev = alpha;
                f_prev = f;
                alpha *= 2.0;
                if alpha > 1e6 {
                    break;
                }
            }
            Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
            Err(_) => {
                alpha *= 0.5;
                if alpha < 1e-16 {
                    break;
                }
            }
        }
    }

    if let Some(mut b) = best {
        b.evals = evals;
        return Ok(b);
    }

    let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
    let mut a = 0.25;
    for _ in 0..24 {
        if evals >= eval_budget || a < 1e-16 {
            break;
        }
        for i in 0..m {
            s_try[i] = s[i] + a * dir[i];
        }
        match eval_triv_fg(p, map, o_base, &s_try, obj, &mut o_try, &mut eg_try, &mut gs_try) {
            Ok(f) => {
                evals += 1;
                let sm = dot(&gs_try, dir);
                if f <= f0 + opts.c1_armijo * a * slope0
                    || (f <= f0 + eps_f && libm::fabs(sm) < libm::fabs(slope0))
                {
                    return Ok(TrivStep {
                        s: s_try,
                        f,
                        o_mat: o_try,
                        egrad: eg_try,
                        grad_s: gs_try,
                        evals,
                    });
                }
            }
            Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
            Err(_) => {
                evals += 1;
            }
        }
        a *= 0.5;
    }
    Err(SolveStatus::LineSearchStalled)
}

fn run_trivialized_so<O: RiemannianObjective>(
    p: usize,
    obj: &mut O,
    o_base0: &[f64],
    s0_opt: Option<&[f64]>,
    opts: &RiemannianSolverOptions,
    dynamic_recenter: bool,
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
    if let Some(s0) = s0_opt {
        if s0.len() != m || !all_finite(s0) {
            return RiemannianSolveReport::invalid(o_base0);
        }
    }

    let mut o_base = vec![0.0; n2];
    if so.project_point(o_base0, &mut o_base).is_err() {
        return RiemannianSolveReport::invalid(o_base0);
    }
    let mut s = s0_opt.map(|v| v.to_vec()).unwrap_or_else(|| vec![0.0; m]);

    let mut f_evals = 0usize;
    let mut g_evals = 0usize;
    let mut recenters = 0usize;
    let mut iterations = 0usize;
    let mut accepted_qn_pairs = 0usize;
    let mut min_sy_curvature = f64::INFINITY;
    let mut status = SolveStatus::MaxIter;

    let mut o_cur = vec![0.0; n2];
    let mut egrad_o = vec![0.0; n2];
    let mut rgrad_o = vec![0.0; n2];
    let mut grad_s = vec![0.0; m];

    // If starting outside trust ball tau in dynamic mode, recenter immediately before inner L-BFGS
    if dynamic_recenter {
        let s_norm = libm::sqrt(frob_sq(&s));
        if s_norm > opts.dyntriv_tau {
            let mut s_skew = vec![0.0; n2];
            let mut phi_s = vec![0.0; n2];
            let zero_buf = vec![0.0; n2];
            let mut dummy = vec![0.0; n2];
            if vec_to_skew_isometric(p, &s, &mut s_skew).is_err() {
                return RiemannianSolveReport::invalid(o_base0);
            }
            let vjp_res = match opts.dyntriv_map {
                TrivializationMap::Exp => d_expm_skew_vjp(p, &s_skew, &zero_buf, &mut phi_s, &mut dummy),
                TrivializationMap::Cayley => {
                    d_cayley_skew_vjp(p, &s_skew, &zero_buf, &mut phi_s, &mut dummy)
                }
            };
            if vjp_res.is_err() {
                let mut r = RiemannianSolveReport::invalid(&o_base);
                r.status = SolveStatus::ManifoldFailed;
                return r;
            }
            let mut prod = vec![0.0; n2];
            gemm_nn(p, p, p, &o_base, &phi_s, &mut prod);
            if so.project_point(&prod, &mut o_base).is_err() {
                return RiemannianSolveReport::invalid(o_base0);
            }
            s.fill(0.0);
            recenters += 1;
        }
    }

    let mut f = match eval_triv_fg(
        p, opts.dyntriv_map, &o_base, &s, obj, &mut o_cur, &mut egrad_o, &mut grad_s,
    ) {
        Ok(v) => v,
        Err(st) => {
            let mut r = RiemannianSolveReport::invalid(&o_base);
            r.status = st;
            return r;
        }
    };
    f_evals += 1;
    g_evals += 1;
    if so.egrad_to_rgrad(&o_cur, &egrad_o, &mut rgrad_o).is_err() {
        let mut r = RiemannianSolveReport::invalid(&o_cur);
        r.status = SolveStatus::ManifoldFailed;
        return r;
    }
    let mut rgrad_norm = so.norm(&o_cur, &rgrad_o).unwrap_or(f64::NAN);
    if !rgrad_norm.is_finite() {
        let mut r = RiemannianSolveReport::invalid(&o_cur);
        r.status = SolveStatus::EvalFailed;
        return r;
    }

    let mut ring_s: Vec<Vec<f64>> = Vec::with_capacity(opts.history_size.max(1));
    let mut ring_y: Vec<Vec<f64>> = Vec::with_capacity(opts.history_size.max(1));
    let mut ring_rho: Vec<f64> = Vec::with_capacity(opts.history_size.max(1));

    if rgrad_norm <= opts.grad_tol || m == 0 {
        status = SolveStatus::ConvergedGrad;
    } else {
        for iter in 0..opts.max_iters {
            if f_evals >= opts.max_evals {
                status = SolveStatus::MaxEvals;
                break;
            }
            iterations = iter + 1;

            // Euclidean L-BFGS two-loop in s-coordinates
            let mut q = grad_s.clone();
            let hlen = ring_s.len();
            let mut alphas = vec![0.0; hlen];
            for i in (0..hlen).rev() {
                let a = ring_rho[i] * dot(&ring_s[i], &q);
                alphas[i] = a;
                for j in 0..m {
                    q[j] -= a * ring_y[i][j];
                }
            }
            if let (Some(sl), Some(yl)) = (ring_s.last(), ring_y.last()) {
                let sy = dot(sl, yl);
                let yy = dot(yl, yl);
                if sy > 0.0 && yy > 1e-30 {
                    let gamma = sy / yy;
                    for v in &mut q {
                        *v *= gamma;
                    }
                }
            }
            for i in 0..hlen {
                let b = ring_rho[i] * dot(&ring_y[i], &q);
                let diff = alphas[i] - b;
                for j in 0..m {
                    q[j] += diff * ring_s[i][j];
                }
            }
            let mut dir = vec![0.0; m];
            for j in 0..m {
                dir[j] = -q[j];
            }

            let mut slope0 = dot(&grad_s, &dir);
            let gs_norm = libm::sqrt(frob_sq(&grad_s));
            let d_norm = libm::sqrt(frob_sq(&dir));
            if !slope0.is_finite() || d_norm <= 1e-30 || slope0 >= -1e-12 * gs_norm * d_norm {
                ring_s.clear();
                ring_y.clear();
                ring_rho.clear();
                for j in 0..m {
                    dir[j] = -grad_s[j];
                }
                slope0 = -(gs_norm * gs_norm);
            }

            if gs_norm <= 1e-15 && rgrad_norm > opts.grad_tol {
                // Static trivialization stalled at a conjugate point where d_exp_S is singular!
                status = SolveStatus::LineSearchStalled;
                break;
            }

            let budget = opts.max_evals.saturating_sub(f_evals);
            let step = match euc_strong_wolfe_ls(
                p,
                opts.dyntriv_map,
                &o_base,
                &s,
                f,
                &dir,
                slope0,
                opts,
                obj,
                budget,
            ) {
                Ok(out) => out,
                Err(st) => {
                    status = st;
                    break;
                }
            };
            let s_next = step.s;
            let f_next = step.f;
            let o_next = step.o_mat;
            let eg_next = step.egrad;
            let gs_next = step.grad_s;
            f_evals += step.evals;
            g_evals += step.evals;

            let mut ds = vec![0.0; m];
            let mut dy = vec![0.0; m];
            for j in 0..m {
                ds[j] = s_next[j] - s[j];
                dy[j] = gs_next[j] - grad_s[j];
            }
            let step_norm = libm::sqrt(frob_sq(&ds));
            let sy = dot(&ds, &dy);
            let sn = step_norm;
            let yn = libm::sqrt(frob_sq(&dy));

            s = s_next;
            f = f_next;
            o_cur = o_next;
            egrad_o = eg_next;
            grad_s = gs_next;
            if so.egrad_to_rgrad(&o_cur, &egrad_o, &mut rgrad_o).is_err() {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            rgrad_norm = so.norm(&o_cur, &rgrad_o).unwrap_or(f64::NAN);
            if !rgrad_norm.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }

            if rgrad_norm <= opts.grad_tol {
                status = SolveStatus::ConvergedGrad;
                break;
            }

            // Outer-restarted DynamicTrivialization: if ||S||_F > tau, recenter O_base,
            // reset S <- 0, discard stale Euclidean secants, and warm-restart.
            let s_norm = libm::sqrt(frob_sq(&s));
            if dynamic_recenter && s_norm > opts.dyntriv_tau {
                let mut o_proj = vec![0.0; n2];
                if so.project_point(&o_cur, &mut o_proj).is_err() {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
                o_base = o_proj;
                s.fill(0.0);
                ring_s.clear();
                ring_y.clear();
                ring_rho.clear();
                recenters += 1;

                match eval_triv_fg(
                    p, opts.dyntriv_map, &o_base, &s, obj, &mut o_cur, &mut egrad_o, &mut grad_s,
                ) {
                    Ok(fv) => {
                        f = fv;
                        f_evals += 1;
                        g_evals += 1;
                        if so.egrad_to_rgrad(&o_cur, &egrad_o, &mut rgrad_o).is_err() {
                            status = SolveStatus::ManifoldFailed;
                            break;
                        }
                        rgrad_norm = so.norm(&o_cur, &rgrad_o).unwrap_or(f64::NAN);
                        if !rgrad_norm.is_finite() {
                            status = SolveStatus::EvalFailed;
                            break;
                        }
                        if rgrad_norm <= opts.grad_tol {
                            status = SolveStatus::ConvergedGrad;
                            break;
                        }
                    }
                    Err(st) => {
                        status = st;
                        break;
                    }
                }
                continue;
            }

            if opts.history_size > 0 && sy.is_finite() && sy > opts.cautious_eps * sn * yn && sy > 1e-30 {
                if ring_s.len() == opts.history_size {
                    ring_s.remove(0);
                    ring_y.remove(0);
                    ring_rho.remove(0);
                }
                ring_s.push(ds);
                ring_y.push(dy);
                ring_rho.push(1.0 / sy);
                accepted_qn_pairs += 1;
                if sy < min_sy_curvature {
                    min_sy_curvature = sy;
                }
            }

            if step_norm <= opts.step_tol && ring_s.is_empty() {
                status = SolveStatus::ConvergedStep;
                break;
            }
            if step_norm <= opts.step_tol {
                ring_s.clear();
                ring_y.clear();
                ring_rho.clear();
            }
        }
    }

    let orth_residual = so.check_point(&o_cur, -1.0).unwrap_or(f64::NAN);
    RiemannianSolveReport {
        x: o_cur,
        f_val: f,
        rgrad: rgrad_o,
        rgrad_norm,
        orth_residual,
        max_orth_error: orth_residual,
        status,
        iterations,
        f_evals,
        g_evals,
        hvp_evals: 0,
        recenters,
        accepted_qn_pairs,
        min_sy_curvature,
    }
}

/// Outer-restarted `DynamicTrivialization` on `SO(p)` (`Lezcano-Casado 2019`):
/// halts inner L-BFGS whenever `||S||_F > tau <= 1.0 < pi`, recenters `O_base`,
/// clears stale secants, and warm-restarts cleanly.
pub fn minimize_dynamic_triv_so<O: RiemannianObjective>(
    p: usize,
    obj: &mut O,
    o_base0: &[f64],
    s0_opt: Option<&[f64]>,
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    run_trivialized_so(p, obj, o_base0, s0_opt, opts, true)
}

/// Static trivialization baseline (`O(S) = O_base * phi(S)`, no recentering) for
/// conjugate-point stress comparison against `minimize_dynamic_triv_so`.
pub fn minimize_static_triv_so<O: RiemannianObjective>(
    p: usize,
    obj: &mut O,
    o_base0: &[f64],
    s0_opt: Option<&[f64]>,
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    run_trivialized_so(p, obj, o_base0, s0_opt, opts, false)
}
