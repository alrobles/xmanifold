//! Intrinsic Riemannian L-BFGS (`Huang, Gallivan & Absil 2015`) with locking
//! isometric transport + cautious update, and dense `R-BFGS-HZ` in a transported
//! orthonormal tangent frame.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, dot};
use crate::linesearch::{riemannian_wolfe_linesearch, LockedTransportStep};
use crate::optim_types::{
    map_eval_err, RiemannianObjective, RiemannianSolveReport, RiemannianSolverOptions, SolveStatus,
};
use crate::traits::Manifold;

struct SecantPair {
    s: Vec<f64>,
    y: Vec<f64>,
    rho: f64,
}

pub(crate) fn compute_orth_residual<M: Manifold>(manifold: &M, x: &[f64]) -> f64 {
    manifold.check_point(x, -1.0).unwrap_or(f64::NAN)
}

/// Intrinsic Riemannian L-BFGS (`Huang, Gallivan & Absil 2015`) with locking
/// isometric vector transport and cautious curvature guard (`<s, y> > eps * ||s|| ||y||`).
pub fn minimize_rlbfgs<M: Manifold, O: RiemannianObjective>(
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

    let mut history: Vec<SecantPair> = Vec::with_capacity(opts.history_size.max(1));
    let mut accepted_qn_pairs = 0usize;
    let mut min_sy_curvature = f64::INFINITY;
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

            // Two-loop recursion in (T_x M, <., .>_x)
            let mut q = rgrad.clone();
            let m = history.len();
            let mut alphas = vec![0.0; m];
            for i in (0..m).rev() {
                let sq = manifold.inner(&x, &history[i].s, &q).unwrap_or(0.0);
                let a = history[i].rho * sq;
                alphas[i] = a;
                for j in 0..n {
                    q[j] -= a * history[i].y[j];
                }
            }
            if let Some(last) = history.last() {
                let sy = manifold.inner(&x, &last.s, &last.y).unwrap_or(0.0);
                let yy = manifold.inner(&x, &last.y, &last.y).unwrap_or(0.0);
                if sy > 0.0 && yy > 1e-30 {
                    let gamma = sy / yy;
                    for v in &mut q {
                        *v *= gamma;
                    }
                }
            }
            for i in 0..m {
                let yq = manifold.inner(&x, &history[i].y, &q).unwrap_or(0.0);
                let beta = history[i].rho * yq;
                let diff = alphas[i] - beta;
                for j in 0..n {
                    q[j] += diff * history[i].s[j];
                }
            }
            let mut dir = vec![0.0; n];
            for j in 0..n {
                dir[j] = -q[j];
            }

            let mut slope0 = manifold.inner(&x, &rgrad, &dir).unwrap_or(0.0);
            let dir_norm = manifold.norm(&x, &dir).unwrap_or(0.0);
            if !slope0.is_finite()
                || !dir_norm.is_finite()
                || dir_norm <= 1e-30
                || slope0 >= -1e-12 * rgrad_norm * dir_norm
            {
                history.clear();
                for j in 0..n {
                    dir[j] = -rgrad[j];
                }
                slope0 = -(rgrad_norm * rgrad_norm);
            }

            let alpha0 = if history.is_empty() && rgrad_norm > 1.0 {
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
                &dir,
                slope0,
                alpha0,
                None,
                false,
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
            for j in 0..n {
                s_k[j] = ls.alpha * dir[j];
            }
            let step_norm = manifold.norm(&x, &s_k).unwrap_or(0.0);

            let locked = match LockedTransportStep::new(manifold, &x, &s_k, &ls.x_new) {
                Ok(l) => l,
                Err(_) => {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
            };

            let mut y_k = vec![0.0; n];
            if locked
                .secant_y(manifold, &rgrad, &ls.rgrad_new, &mut y_k)
                .is_err()
            {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            let mut hat_s = vec![0.0; n];
            locked.write_hat_s(&mut hat_s);

            // Transport existing secant ring buffer to T_{x_new} M
            if !history.is_empty() {
                let mut kept = Vec::with_capacity(history.len());
                for pair in &history {
                    let mut st = vec![0.0; n];
                    let mut yt = vec![0.0; n];
                    if locked.transport(manifold, &pair.s, &mut st).is_ok()
                        && locked.transport(manifold, &pair.y, &mut yt).is_ok()
                    {
                        let sy_t = manifold.inner(&ls.x_new, &st, &yt).unwrap_or(0.0);
                        let sn_t = manifold.norm(&ls.x_new, &st).unwrap_or(0.0);
                        let yn_t = manifold.norm(&ls.x_new, &yt).unwrap_or(0.0);
                        if sy_t > opts.cautious_eps * sn_t * yn_t && sy_t > 1e-30 {
                            kept.push(SecantPair {
                                s: st,
                                y: yt,
                                rho: 1.0 / sy_t,
                            });
                        }
                    }
                }
                history = kept;
            }

            let sy = manifold.inner(&ls.x_new, &hat_s, &y_k).unwrap_or(0.0);
            let sn = manifold.norm(&ls.x_new, &hat_s).unwrap_or(0.0);
            let yn = manifold.norm(&ls.x_new, &y_k).unwrap_or(0.0);
            if opts.history_size > 0
                && sy.is_finite()
                && sy > opts.cautious_eps * sn * yn
                && sy > 1e-30
            {
                if history.len() == opts.history_size {
                    history.remove(0);
                }
                history.push(SecantPair {
                    s: hat_s,
                    y: y_k,
                    rho: 1.0 / sy,
                });
                accepted_qn_pairs += 1;
                if sy < min_sy_curvature {
                    min_sy_curvature = sy;
                }
            }

            x = ls.x_new;
            f = ls.f_new;
            rgrad = ls.rgrad_new;
            rgrad_norm = manifold.norm(&x, &rgrad).unwrap_or(f64::NAN);
            if !rgrad_norm.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }
            if rgrad_norm <= opts.grad_tol {
                status = SolveStatus::ConvergedGrad;
                break;
            }
            if step_norm <= opts.step_tol {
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
        accepted_qn_pairs,
        min_sy_curvature,
    }
}

fn build_orthonormal_tangent_basis<M: Manifold>(
    manifold: &M,
    x: &[f64],
    d_int: usize,
) -> Option<Vec<Vec<f64>>> {
    let n = manifold.ambient_dim();
    let mut basis: Vec<Vec<f64>> = Vec::with_capacity(d_int);
    let mut unit = vec![0.0; n];
    let mut cand = vec![0.0; n];

    for col in 0..n {
        if basis.len() == d_int {
            break;
        }
        unit.fill(0.0);
        unit[col] = 1.0;
        manifold.proj_tangent(x, &unit, &mut cand).ok()?;
        for _ in 0..2 {
            for b in &basis {
                let c = manifold.inner(x, &cand, b).ok()?;
                for i in 0..n {
                    cand[i] -= c * b[i];
                }
            }
        }
        let cn = manifold.norm(x, &cand).ok()?;
        if cn > 1e-10 {
            let inv = 1.0 / cn;
            for v in &mut cand {
                *v *= inv;
            }
            basis.push(cand.clone());
        }
    }
    if basis.len() == d_int {
        Some(basis)
    } else {
        None
    }
}

fn orthonormalize_basis<M: Manifold>(
    manifold: &M,
    x: &[f64],
    basis: &mut [Vec<f64>],
) -> Result<(), ()> {
    let n = manifold.ambient_dim();
    for i in 0..basis.len() {
        for _ in 0..2 {
            for j in 0..i {
                let c = manifold.inner(x, &basis[i], &basis[j]).map_err(|_| ())?;
                for k in 0..n {
                    basis[i][k] -= c * basis[j][k];
                }
            }
        }
        let norm = manifold.norm(x, &basis[i]).map_err(|_| ())?;
        if !norm.is_finite() || norm <= 1e-14 {
            return Err(());
        }
        let inv = 1.0 / norm;
        for v in &mut basis[i] {
            *v *= inv;
        }
    }
    Ok(())
}

/// Dense Riemannian BFGS in a transported orthonormal tangent frame with
/// locking-aligned transport, cautious update, and strong-Wolfe line search.
/// Falls back to `minimize_rlbfgs` if `intrinsic_dim > opts.max_dense_dim`.
pub fn minimize_rbfgs_hz<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    let d_int = manifold.intrinsic_dim();
    if d_int == 0 || d_int > opts.max_dense_dim {
        return minimize_rlbfgs(manifold, obj, x0, opts);
    }
    let n = manifold.ambient_dim();
    if x0.len() != n || !all_finite(x0) || !opts.validate() {
        return RiemannianSolveReport::invalid(x0);
    }
    let mut x = vec![0.0; n];
    if manifold.project_point(x0, &mut x).is_err() {
        return RiemannianSolveReport::invalid(x0);
    }

    let mut basis = match build_orthonormal_tangent_basis(manifold, &x, d_int) {
        Some(b) => b,
        None => return minimize_rlbfgs(manifold, obj, x0, opts),
    };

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

    // Dense d_int x d_int inverse Hessian H = I
    let mut h_mat = vec![0.0; d_int * d_int];
    for i in 0..d_int {
        h_mat[i * d_int + i] = 1.0;
    }
    let mut h_initialized = false;
    let mut accepted_qn_pairs = 0usize;
    let mut min_sy_curvature = f64::INFINITY;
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

            let mut g_bar = vec![0.0; d_int];
            for i in 0..d_int {
                g_bar[i] = manifold.inner(&x, &basis[i], &rgrad).unwrap_or(0.0);
            }
            let mut eta_bar = vec![0.0; d_int];
            for i in 0..d_int {
                let mut sum = 0.0;
                for j in 0..d_int {
                    sum += h_mat[j * d_int + i] * g_bar[j];
                }
                eta_bar[i] = -sum;
            }
            let mut dir = vec![0.0; n];
            for i in 0..d_int {
                let c = eta_bar[i];
                for k in 0..n {
                    dir[k] += c * basis[i][k];
                }
            }

            let mut slope0 = manifold.inner(&x, &rgrad, &dir).unwrap_or(0.0);
            let dir_norm = manifold.norm(&x, &dir).unwrap_or(0.0);
            if !slope0.is_finite()
                || !dir_norm.is_finite()
                || dir_norm <= 1e-30
                || slope0 >= -1e-12 * rgrad_norm * dir_norm
            {
                h_mat.fill(0.0);
                for i in 0..d_int {
                    h_mat[i * d_int + i] = 1.0;
                    eta_bar[i] = -g_bar[i];
                }
                h_initialized = false;
                for k in 0..n {
                    dir[k] = -rgrad[k];
                }
                slope0 = -(rgrad_norm * rgrad_norm);
            }

            let alpha0 = if !h_initialized && rgrad_norm > 1.0 {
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
                &dir,
                slope0,
                alpha0,
                None,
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
            for k in 0..n {
                s_k[k] = ls.alpha * dir[k];
            }
            let step_norm = manifold.norm(&x, &s_k).unwrap_or(0.0);

            let locked = match LockedTransportStep::new(manifold, &x, &s_k, &ls.x_new) {
                Ok(l) => l,
                Err(_) => {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
            };

            let mut y_k = vec![0.0; n];
            if locked
                .secant_y(manifold, &rgrad, &ls.rgrad_new, &mut y_k)
                .is_err()
            {
                status = SolveStatus::ManifoldFailed;
                break;
            }
            let mut hat_s = vec![0.0; n];
            locked.write_hat_s(&mut hat_s);

            // Transport orthonormal tangent basis to T_{x_new} M and re-orthonormalize
            let mut new_basis = vec![vec![0.0; n]; d_int];
            let mut basis_ok = true;
            for i in 0..d_int {
                if locked
                    .transport(manifold, &basis[i], &mut new_basis[i])
                    .is_err()
                {
                    basis_ok = false;
                    break;
                }
            }
            if !basis_ok || orthonormalize_basis(manifold, &ls.x_new, &mut new_basis).is_err() {
                if let Some(rebuilt) = build_orthonormal_tangent_basis(manifold, &ls.x_new, d_int) {
                    new_basis = rebuilt;
                    h_mat.fill(0.0);
                    for i in 0..d_int {
                        h_mat[i * d_int + i] = 1.0;
                    }
                    h_initialized = false;
                } else {
                    status = SolveStatus::ManifoldFailed;
                    break;
                }
            }
            basis = new_basis;

            // Exact frame-locking alignment E_{k+1} = E_tilde * Q_{a->b} so E_{k+1} * a = u_hat
            let eta_bar_norm = libm::sqrt(dot(&eta_bar, &eta_bar).max(0.0));
            let hat_s_norm = manifold.norm(&ls.x_new, &hat_s).unwrap_or(0.0);
            if eta_bar_norm > 1e-30 && hat_s_norm > 1e-30 {
                let mut a = vec![0.0; d_int];
                let mut b = vec![0.0; d_int];
                for i in 0..d_int {
                    a[i] = eta_bar[i] / eta_bar_norm;
                    b[i] = manifold.inner(&ls.x_new, &basis[i], &hat_s).unwrap_or(0.0) / hat_s_norm;
                }
                let bn = libm::sqrt(dot(&b, &b).max(0.0));
                if bn > 1e-30 {
                    for v in &mut b {
                        *v /= bn;
                    }
                    let c = dot(&a, &b);
                    if 1.0 + c > 1e-12 {
                        let inv_1pc = 1.0 / (1.0 + c);
                        let mut v_ab = vec![0.0; n];
                        let mut v_b = vec![0.0; n];
                        for i in 0..d_int {
                            let ab = a[i] + b[i];
                            let bi = b[i];
                            for k in 0..n {
                                v_ab[k] += ab * basis[i][k];
                                v_b[k] += bi * basis[i][k];
                            }
                        }
                        for j in 0..d_int {
                            let c1 = (a[j] + b[j]) * inv_1pc;
                            let c2 = 2.0 * a[j];
                            for k in 0..n {
                                basis[j][k] = basis[j][k] - c1 * v_ab[k] + c2 * v_b[k];
                            }
                        }
                    } else {
                        let mut v_a = vec![0.0; n];
                        for i in 0..d_int {
                            let ai = a[i];
                            for k in 0..n {
                                v_a[k] += ai * basis[i][k];
                            }
                        }
                        for j in 0..d_int {
                            let c2 = 2.0 * a[j];
                            for k in 0..n {
                                basis[j][k] -= c2 * v_a[k];
                            }
                        }
                    }
                }
            }

            // Project hat_s and y_k onto the new orthonormal tangent frame
            let mut s_bar = vec![0.0; d_int];
            let mut y_bar = vec![0.0; d_int];
            for i in 0..d_int {
                s_bar[i] = manifold.inner(&ls.x_new, &basis[i], &hat_s).unwrap_or(0.0);
                y_bar[i] = manifold.inner(&ls.x_new, &basis[i], &y_k).unwrap_or(0.0);
            }
            let sy = dot(&s_bar, &y_bar);
            let sn = libm::sqrt(dot(&s_bar, &s_bar).max(0.0));
            let yn = libm::sqrt(dot(&y_bar, &y_bar).max(0.0));

            if sy.is_finite() && sy > opts.cautious_eps * sn * yn && sy > 1e-30 {
                let yy = dot(&y_bar, &y_bar);
                if !h_initialized && yy > 1e-30 {
                    let scale = sy / yy;
                    h_mat.fill(0.0);
                    for i in 0..d_int {
                        h_mat[i * d_int + i] = scale;
                    }
                    h_initialized = true;
                }
                let rho = 1.0 / sy;
                let mut hy = vec![0.0; d_int];
                for i in 0..d_int {
                    let mut sum = 0.0;
                    for j in 0..d_int {
                        sum += h_mat[j * d_int + i] * y_bar[j];
                    }
                    hy[i] = sum;
                }
                let yhy = dot(&y_bar, &hy);
                let coeff = rho + rho * rho * yhy;
                for j in 0..d_int {
                    for i in 0..d_int {
                        h_mat[j * d_int + i] +=
                            coeff * s_bar[i] * s_bar[j] - rho * (hy[i] * s_bar[j] + s_bar[i] * hy[j]);
                    }
                }
                accepted_qn_pairs += 1;
                if sy < min_sy_curvature {
                    min_sy_curvature = sy;
                }
            }

            x = ls.x_new;
            f = ls.f_new;
            rgrad = ls.rgrad_new;
            rgrad_norm = manifold.norm(&x, &rgrad).unwrap_or(f64::NAN);
            if !rgrad_norm.is_finite() {
                status = SolveStatus::EvalFailed;
                break;
            }
            if rgrad_norm <= opts.grad_tol {
                status = SolveStatus::ConvergedGrad;
                break;
            }
            if step_norm <= opts.step_tol {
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
        accepted_qn_pairs,
        min_sy_curvature,
    }
}
