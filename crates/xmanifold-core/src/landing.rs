//! Retraction-free GEMM-only `LandingFlow` (`Ablin & Peyré 2022`;
//! `Gao, Vary, Ablin & Absil 2022`; `Vary, Ablin, Gao & Absil 2024`) on `St(p, k)` and `SO(p)`.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, dot, frob_sq, gemm_nn, gemm_tn, idx, lu_det, sym_part};
use crate::optim_types::{
    map_eval_err, RiemannianObjective, RiemannianSolveReport, RiemannianSolverOptions, SolveStatus,
};
use crate::so::SpecialOrthogonal;
use crate::stiefel::Stiefel;
use crate::traits::Manifold;
use crate::types::{MetricKind, RetractionKind};

struct LandingFields {
    psi: Vec<f64>,
    lambda_field: Vec<f64>,
    sym_xtg: Vec<f64>,
    h_mat: Vec<f64>,
    h_norm: f64,
    psi_norm: f64,
    xh_norm: f64,
    lambda_norm: f64,
}

fn eval_landing_fields(
    p: usize,
    k: usize,
    x: &[f64],
    egrad: &[f64],
    lambda: f64,
) -> Result<LandingFields, SolveStatus> {
    let mut xtx = vec![0.0; k * k];
    gemm_tn(p, k, k, x, x, &mut xtx);
    let mut h_mat = xtx;
    for i in 0..k {
        h_mat[idx(i, i, k)] -= 1.0;
    }
    let h_norm = libm::sqrt(frob_sq(&h_mat));

    // m1 = X^T X, m2 = G^T X
    let mut m1 = h_mat.clone();
    for i in 0..k {
        m1[idx(i, i, k)] += 1.0;
    }
    let mut m2 = vec![0.0; k * k];
    gemm_tn(p, k, k, egrad, x, &mut m2);

    let mut sym_xtg = vec![0.0; k * k];
    sym_part(k, &m2, &mut sym_xtg);

    // Psi(X) = G * (X^T X) - X * (G^T X) = 2 * skew(G * X^T) * X
    let mut gm1 = vec![0.0; p * k];
    let mut xm2 = vec![0.0; p * k];
    gemm_nn(p, k, k, egrad, &m1, &mut gm1);
    gemm_nn(p, k, k, x, &m2, &mut xm2);

    let mut psi = vec![0.0; p * k];
    for i in 0..(p * k) {
        psi[i] = gm1[i] - xm2[i];
    }
    let mut x_h = vec![0.0; p * k];
    gemm_nn(p, k, k, x, &h_mat, &mut x_h);

    let mut lambda_field = vec![0.0; p * k];
    for i in 0..(p * k) {
        lambda_field[i] = psi[i] + lambda * x_h[i];
    }

    let psi_norm = libm::sqrt(frob_sq(&psi));
    let xh_norm = libm::sqrt(frob_sq(&x_h));
    let lambda_norm = libm::sqrt(frob_sq(&lambda_field));

    if !all_finite(&psi)
        || !all_finite(&lambda_field)
        || !h_norm.is_finite()
        || !psi_norm.is_finite()
        || !xh_norm.is_finite()
        || !lambda_norm.is_finite()
    {
        return Err(SolveStatus::EvalFailed);
    }

    Ok(LandingFields {
        psi,
        lambda_field,
        sym_xtg,
        h_mat,
        h_norm,
        psi_norm,
        xh_norm,
        lambda_norm,
    })
}

/// Safe step-size safeguard from `Vary, Ablin, Gao & Absil (2024)` Lemma 2.5 & Prop. 3.1
/// keeping `||X_next^T X_next - I_k||_F <= eps_max`.
#[inline]
fn safe_step_bound(fields: &LandingFields, lambda: f64, eps_max: f64) -> f64 {
    let lam_sq = fields.lambda_norm * fields.lambda_norm;
    if lam_sq <= 1e-30 {
        return 1.0;
    }
    let ln = 4.0 + 6.0 * eps_max;
    let omega = 0.5 * lambda;
    let grad_n_sq = 4.0 * fields.xh_norm * fields.xh_norm;
    let slack = (eps_max * eps_max - fields.h_norm * fields.h_norm).max(0.0);
    let term = omega * grad_n_sq;
    let disc = libm::sqrt((term * term + ln * lam_sq * slack).max(0.0));
    (term + disc) / (ln * lam_sq)
}

#[inline]
fn fletcher_merit(f: f64, fields: &LandingFields, beta: f64) -> f64 {
    f - dot(&fields.h_mat, &fields.sym_xtg) + 0.5 * beta * fields.h_norm * fields.h_norm
}

#[inline]
fn orth_error(p: usize, k: usize, x: &[f64]) -> f64 {
    let mut xtx = vec![0.0; k * k];
    gemm_tn(p, k, k, x, x, &mut xtx);
    for i in 0..k {
        xtx[idx(i, i, k)] -= 1.0;
    }
    libm::sqrt(frob_sq(&xtx))
}

fn run_landing<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    p: usize,
    k: usize,
    is_so: bool,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let n = p * k;
    if x0.len() != n || !all_finite(x0) || !opts.validate() {
        return RiemannianSolveReport::invalid(x0);
    }

    let mut x = x0.to_vec();
    let init_orth = orth_error(p, k, &x);
    if !init_orth.is_finite() || init_orth > opts.landing_eps_max {
        return RiemannianSolveReport::invalid(x0);
    }
    if is_so && lu_det(p, &x).unwrap_or(0.0) <= 0.0 {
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

    let mut fields = match eval_landing_fields(p, k, &x, &egrad, opts.landing_lambda) {
        Ok(lf) => lf,
        Err(st) => {
            let mut r = RiemannianSolveReport::invalid(&x);
            r.status = st;
            return r;
        }
    };
    let mut max_orth_error = fields.h_norm;
    let mut merit_history = Vec::with_capacity(10);
    let mut beta_merit = (2.0 * opts.landing_lambda).max(4.0);
    let mut eta_prev = opts.landing_initial_step;
    let mut prev_x: Option<Vec<f64>> = None;
    let mut prev_lambda_field: Option<Vec<f64>> = None;

    let mut iterations = 0usize;
    let mut status = SolveStatus::MaxIter;

    let conv_tol = opts.grad_tol;
    if fields.psi_norm <= conv_tol && fields.h_norm <= conv_tol {
        status = SolveStatus::ConvergedGrad;
    } else {
        for iter in 0..opts.max_iters {
            if f_evals >= opts.max_evals {
                status = SolveStatus::MaxEvals;
                break;
            }
            iterations = iter + 1;

            let eta_safe = 0.98 * safe_step_bound(&fields, opts.landing_lambda, opts.landing_eps_max);
            if !eta_safe.is_finite() || eta_safe <= 0.0 {
                status = SolveStatus::EvalFailed;
                break;
            }
            let min_eta = 1e-10_f64.min(eta_safe);
            let mut eta_try = if let (Some(px), Some(pl)) = (&prev_x, &prev_lambda_field) {
                let mut dx = vec![0.0; n];
                let mut dl = vec![0.0; n];
                for i in 0..n {
                    dx[i] = x[i] - px[i];
                    dl[i] = fields.lambda_field[i] - pl[i];
                }
                let s_l = dot(&dx, &dl);
                let bb = if iter % 2 == 0 {
                    let s_s = dot(&dx, &dx);
                    if s_l > 1e-30 { s_s / s_l } else { eta_prev }
                } else {
                    let l_l = dot(&dl, &dl);
                    if l_l > 1e-30 && s_l > 1e-30 { s_l / l_l } else { eta_prev }
                };
                if bb.is_finite() && bb > 0.0 {
                    bb.clamp(min_eta, eta_safe)
                } else {
                    eta_prev.min(eta_safe)
                }
            } else {
                eta_prev.min(eta_safe)
            };
            if eta_try <= 0.0 || !eta_try.is_finite() {
                eta_try = eta_safe.min(0.1);
            }

            let cur_merit = fletcher_merit(f, &fields, beta_merit);
            if !cur_merit.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }
            if merit_history.len() == 10 {
                merit_history.remove(0);
            }
            merit_history.push(cur_merit);
            let ref_merit = merit_history
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, |a, b| if b > a { b } else { a });

            let desc_proxy =
                0.5 * fields.psi_norm * fields.psi_norm + opts.landing_lambda * fields.xh_norm * fields.xh_norm;

            let mut accepted = false;
            let mut x_next = vec![0.0; n];
            let mut egrad_next = vec![0.0; n];
            let mut f_next = f;
            let mut fields_next_opt: Option<LandingFields> = None;

            for _ls in 0..24 {
                if f_evals >= opts.max_evals || eta_try < 1e-15 {
                    break;
                }
                for i in 0..n {
                    x_next[i] = x[i] - eta_try * fields.lambda_field[i];
                }
                let trial_orth = orth_error(p, k, &x_next);
                if !trial_orth.is_finite() || trial_orth > opts.landing_eps_max {
                    eta_try *= 0.5;
                    continue;
                }
                if is_so && lu_det(p, &x_next).unwrap_or(0.0) <= 0.0 {
                    eta_try *= 0.5;
                    continue;
                }
                match obj.eval_cost_egrad(&x_next, &mut egrad_next) {
                    Ok(v) if v.is_finite() && all_finite(&egrad_next) => {
                        f_evals += 1;
                        g_evals += 1;
                        f_next = v;
                    }
                    Ok(_) => {
                        f_evals += 1;
                        g_evals += 1;
                        eta_try *= 0.5;
                        continue;
                    }
                    Err(e) => {
                        status = map_eval_err(e);
                        accepted = false;
                        break;
                    }
                }

                let fnx = match eval_landing_fields(p, k, &x_next, &egrad_next, opts.landing_lambda) {
                    Ok(lf) => lf,
                    Err(_) => {
                        eta_try *= 0.5;
                        continue;
                    }
                };
                let next_merit = fletcher_merit(f_next, &fnx, beta_merit);
                if next_merit.is_finite() && next_merit <= ref_merit - 1e-4 * eta_try * desc_proxy {
                    fields_next_opt = Some(fnx);
                    accepted = true;
                    break;
                }
                eta_try *= 0.5;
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

            let fnx = match fields_next_opt {
                Some(lf) => lf,
                None => match eval_landing_fields(p, k, &x_next, &egrad_next, opts.landing_lambda) {
                    Ok(lf) => lf,
                    Err(st) => {
                        status = st;
                        break;
                    }
                },
            };
            if fnx.h_norm > max_orth_error {
                max_orth_error = fnx.h_norm;
            }

            // If normal error grew noticeably, increase merit penalty weight monotonically
            if fnx.h_norm > fields.h_norm && fnx.h_norm > 0.1 * opts.landing_eps_max {
                beta_merit = (beta_merit * 1.5).min(1e6);
                merit_history.clear();
            }

            let step_norm = eta_try * fields.lambda_norm;
            prev_x = Some(x);
            prev_lambda_field = Some(fields.lambda_field);
            x = x_next;
            egrad = egrad_next;
            f = f_next;
            fields = fnx;
            eta_prev = eta_try;

            if fields.psi_norm <= conv_tol && fields.h_norm <= conv_tol {
                status = SolveStatus::ConvergedGrad;
                break;
            }
            if step_norm <= opts.step_tol && fields.h_norm <= opts.grad_tol {
                status = SolveStatus::ConvergedStep;
                break;
            }
        }
    }

    if opts.landing_polish {
        let mut x_pol = vec![0.0; n];
        if manifold.project_point(&x, &mut x_pol).is_ok() {
            let mut eg_pol = vec![0.0; n];
            if let Ok(fv) = obj.eval_cost_egrad(&x_pol, &mut eg_pol) {
                if fv.is_finite() && all_finite(&eg_pol) {
                    if let Ok(lf) = eval_landing_fields(p, k, &x_pol, &eg_pol, opts.landing_lambda) {
                        x = x_pol;
                        f = fv;
                        egrad = eg_pol;
                        f_evals += 1;
                        g_evals += 1;
                        fields = lf;
                    }
                }
            }
        }
    }

    let mut rgrad = vec![0.0; n];
    let _ = manifold.egrad_to_rgrad(&x, &egrad, &mut rgrad);
    let rgrad_norm = manifold
        .norm(&x, &rgrad)
        .unwrap_or_else(|_| libm::sqrt(frob_sq(&fields.psi)));
    let orth_residual = orth_error(p, k, &x);

    RiemannianSolveReport {
        x,
        f_val: f,
        rgrad,
        rgrad_norm,
        orth_residual,
        max_orth_error,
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

/// Retraction-free GEMM-only Landing solver on `Stiefel(p, k)`.
pub fn minimize_landing_stiefel<O: RiemannianObjective>(
    manifold: &Stiefel,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    run_landing(manifold, manifold.p, manifold.k, false, obj, x0, opts)
}

/// Retraction-free GEMM-only Landing solver on `SpecialOrthogonal(p)`.
pub fn minimize_landing_so<O: RiemannianObjective>(
    manifold: &SpecialOrthogonal,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    run_landing(manifold, manifold.p, manifold.p, true, obj, x0, opts)
}

/// Dispatch `LandingFlow` via a `Stiefel(p, k)` or `SpecialOrthogonal(p)` specification.
pub fn minimize_landing_generic<O: RiemannianObjective>(
    p: usize,
    k: usize,
    is_so: bool,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    if is_so {
        match SpecialOrthogonal::new(p) {
            Ok(m) => minimize_landing_so(&m, obj, x0, opts),
            Err(_) => RiemannianSolveReport::invalid(x0),
        }
    } else {
        match Stiefel::new(p, k, MetricKind::Canonical, RetractionKind::Cayley) {
            Ok(m) => minimize_landing_stiefel(&m, obj, x0, opts),
            Err(_) => RiemannianSolveReport::invalid(x0),
        }
    }
}
