//! Locking-compliant isometric vector transport (`Huang, Gallivan & Absil 2015`)
//! and Riemannian Wolfe / Armijo backtracking line search.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::all_finite;
use crate::optim_types::{map_eval_err, retract_with_opt, RiemannianObjective, RiemannianSolverOptions, SolveStatus};
use crate::traits::Manifold;
use crate::types::ManifoldError;

/// Isometric vector transport operator locked to a step `s_k = x_k -> x_new`.
///
/// Guarantees:
/// 1. Locking: `T_hat(s_k) = (||s_k|| / ||T(s_k)||) * T(s_k)` has exact norm `||s_k||`.
/// 2. Isometry: `<T_hat(u), T_hat(v)>_{x_new} = <u, v>_{x_k}` for `u = s_k` and all `v`,
///    and `||T_hat(v)||_{x_new} = ||v||_{x_k}` for every tangent vector `v`.
pub(crate) struct LockedTransportStep {
    pub x_k: Vec<f64>,
    pub s_k: Vec<f64>,
    pub x_new: Vec<f64>,
    pub u_k: Vec<f64>,
    pub u_hat: Vec<f64>,
    pub norm_s: f64,
    pub beta: f64,
    pub trivial: bool,
}

impl LockedTransportStep {
    pub fn new<M: Manifold>(
        manifold: &M,
        x_k: &[f64],
        s_k: &[f64],
        x_new: &[f64],
    ) -> Result<Self, ManifoldError> {
        let n = manifold.ambient_dim();
        let norm_s = manifold.norm(x_k, s_k)?;
        if !norm_s.is_finite() || norm_s <= 1e-30 {
            return Ok(Self {
                x_k: x_k.to_vec(),
                s_k: s_k.to_vec(),
                x_new: x_new.to_vec(),
                u_k: vec![0.0; n],
                u_hat: vec![0.0; n],
                norm_s: 0.0,
                beta: 1.0,
                trivial: true,
            });
        }
        let mut u_k = vec![0.0; n];
        let inv_s = 1.0 / norm_s;
        for i in 0..n {
            u_k[i] = s_k[i] * inv_s;
        }
        let mut tilde_s = vec![0.0; n];
        manifold.vector_transport(x_k, s_k, s_k, x_new, &mut tilde_s)?;
        let norm_tilde = manifold.norm(x_new, &tilde_s)?;
        if !norm_tilde.is_finite() || norm_tilde <= 1e-30 {
            return Ok(Self {
                x_k: x_k.to_vec(),
                s_k: s_k.to_vec(),
                x_new: x_new.to_vec(),
                u_k,
                u_hat: vec![0.0; n],
                norm_s,
                beta: 1.0,
                trivial: true,
            });
        }
        let mut u_hat = vec![0.0; n];
        let inv_tilde = 1.0 / norm_tilde;
        for i in 0..n {
            u_hat[i] = tilde_s[i] * inv_tilde;
        }
        Ok(Self {
            x_k: x_k.to_vec(),
            s_k: s_k.to_vec(),
            x_new: x_new.to_vec(),
            u_k,
            u_hat,
            norm_s,
            beta: norm_tilde * inv_s,
            trivial: false,
        })
    }

    pub fn write_hat_s(&self, out: &mut [f64]) {
        if self.trivial {
            out.copy_from_slice(&self.s_k);
        } else {
            for (dst, &u) in out.iter_mut().zip(self.u_hat.iter()) {
                *dst = self.norm_s * u;
            }
        }
    }

    pub fn transport<M: Manifold>(
        &self,
        manifold: &M,
        v: &[f64],
        out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        if self.trivial {
            return manifold.vector_transport(&self.x_k, &self.s_k, v, &self.x_new, out);
        }
        let n = manifold.ambient_dim();
        let v_sq = manifold.inner(&self.x_k, v, v)?;
        if v_sq <= 0.0 {
            out.fill(0.0);
            return Ok(());
        }
        let gamma = manifold.inner(&self.x_k, v, &self.u_k)?;
        let mut v_perp = vec![0.0; n];
        for i in 0..n {
            v_perp[i] = v[i] - gamma * self.u_k[i];
        }
        let perp_sq = manifold.inner(&self.x_k, &v_perp, &v_perp)?.max(0.0);
        if perp_sq <= 1e-28 * v_sq {
            for i in 0..n {
                out[i] = gamma * self.u_hat[i];
            }
            return Ok(());
        }
        let mut w = vec![0.0; n];
        manifold.vector_transport(&self.x_k, &self.s_k, &v_perp, &self.x_new, &mut w)?;
        let leak = manifold.inner(&self.x_new, &w, &self.u_hat)?;
        for i in 0..n {
            w[i] -= leak * self.u_hat[i];
        }
        let w_norm = manifold.norm(&self.x_new, &w)?;
        let target_perp = libm::sqrt(perp_sq);
        if w_norm > 1e-30 {
            let scale = target_perp / w_norm;
            for i in 0..n {
                out[i] = gamma * self.u_hat[i] + scale * w[i];
            }
        } else {
            for i in 0..n {
                out[i] = gamma * self.u_hat[i];
            }
        }
        Ok(())
    }

    pub fn secant_y<M: Manifold>(
        &self,
        manifold: &M,
        g_k: &[f64],
        g_k1: &[f64],
        y_out: &mut [f64],
    ) -> Result<(), ManifoldError> {
        let mut g_k_t = vec![0.0; g_k.len()];
        self.transport(manifold, g_k, &mut g_k_t)?;
        for i in 0..y_out.len() {
            y_out[i] = self.beta * g_k1[i] - g_k_t[i];
        }
        Ok(())
    }
}

pub(crate) struct LineSearchOutcome {
    pub alpha: f64,
    pub x_new: Vec<f64>,
    pub f_new: f64,
    pub rgrad_new: Vec<f64>,
    pub f_evals: usize,
    pub g_evals: usize,
}

struct TrialPoint {
    alpha: f64,
    x: Vec<f64>,
    f: f64,
    rgrad: Vec<f64>,
    slope: f64,
}

#[allow(clippy::too_many_arguments)]
fn eval_along_ray<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    opts: &RiemannianSolverOptions,
    x: &[f64],
    dir: &[f64],
    alpha: f64,
    f_evals: &mut usize,
    g_evals: &mut usize,
) -> Result<TrialPoint, SolveStatus> {
    let n = manifold.ambient_dim();
    let mut step = vec![0.0; n];
    for i in 0..n {
        step[i] = alpha * dir[i];
    }
    let mut x_cand = vec![0.0; n];
    retract_with_opt(manifold, opts, x, &step, &mut x_cand)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    let mut egrad = vec![0.0; n];
    let f = obj.eval_cost_egrad(&x_cand, &mut egrad).map_err(map_eval_err)?;
    *f_evals += 1;
    *g_evals += 1;
    if !f.is_finite() || !all_finite(&egrad) {
        return Err(SolveStatus::EvalFailed);
    }
    let mut rgrad = vec![0.0; n];
    manifold
        .egrad_to_rgrad(&x_cand, &egrad, &mut rgrad)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    let mut dir_t = vec![0.0; n];
    manifold
        .vector_transport(x, &step, dir, &x_cand, &mut dir_t)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    let slope = manifold
        .inner(&x_cand, &rgrad, &dir_t)
        .map_err(|_| SolveStatus::ManifoldFailed)?;
    if !slope.is_finite() {
        return Err(SolveStatus::EvalFailed);
    }
    Ok(TrialPoint {
        alpha,
        x: x_cand,
        f,
        rgrad,
        slope,
    })
}

fn finish_trial(tp: TrialPoint, f_evals: usize, g_evals: usize) -> LineSearchOutcome {
    LineSearchOutcome {
        alpha: tp.alpha,
        x_new: tp.x,
        f_new: tp.f,
        rgrad_new: tp.rgrad,
        f_evals,
        g_evals,
    }
}

/// Riemannian Wolfe line search (strong or weak) with safe Armijo backtracking fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn riemannian_wolfe_linesearch<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    opts: &RiemannianSolverOptions,
    x: &[f64],
    f0: f64,
    dir: &[f64],
    slope0: f64,
    alpha0: f64,
    c2_override: Option<f64>,
    strong_wolfe: bool,
    eval_budget: usize,
) -> Result<LineSearchOutcome, SolveStatus> {
    if slope0 >= 0.0 || !slope0.is_finite() || alpha0 <= 0.0 {
        return Err(SolveStatus::LineSearchStalled);
    }
    let c1 = opts.c1_armijo;
    let c2 = c2_override.unwrap_or(opts.c2_wolfe);
    let mut f_evals = 0usize;
    let mut g_evals = 0usize;

    let mut alpha_prev = 0.0;
    let mut f_prev = f0;
    let mut slope_prev = slope0;
    let mut alpha = alpha0;
    let mut best_armijo: Option<TrialPoint> = None;

    let max_bracket = 12usize;
    for iter in 0..max_bracket {
        if f_evals >= eval_budget {
            break;
        }
        let tp = match eval_along_ray(manifold, obj, opts, x, dir, alpha, &mut f_evals, &mut g_evals) {
            Ok(tp) => tp,
            Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
            Err(_) => {
                alpha *= 0.5;
                if alpha < 1e-16 {
                    break;
                }
                continue;
            }
        };

        let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
        let armijo_ok = tp.f <= f0 + c1 * tp.alpha * slope0
            || (tp.f <= f0 + eps_f && tp.slope >= slope0 && tp.slope <= (2.0 * c1 - 1.0) * slope0);
        let curv_ok = if strong_wolfe {
            libm::fabs(tp.slope) <= c2 * libm::fabs(slope0)
        } else {
            tp.slope >= c2 * slope0
        };

        if armijo_ok && curv_ok {
            return Ok(finish_trial(tp, f_evals, g_evals));
        }
        if armijo_ok && best_armijo.as_ref().is_none_or(|b| tp.f < b.f) {
            best_armijo = Some(TrialPoint {
                alpha: tp.alpha,
                x: tp.x.clone(),
                f: tp.f,
                rgrad: tp.rgrad.clone(),
                slope: tp.slope,
            });
        }

        if !armijo_ok || (iter > 0 && tp.f >= f_prev) {
            let mut a_lo = alpha_prev;
            let mut f_lo = f_prev;
            let mut s_lo = slope_prev;
            let mut a_hi = tp.alpha;
            let mut f_hi = tp.f;
            let mut s_hi = tp.slope;

            for _ in 0..16 {
                if f_evals >= eval_budget || libm::fabs(a_hi - a_lo) <= 1e-15 * a_hi.max(1.0) {
                    break;
                }
                // Safeguarded quadratic interpolation / bisection
                let denom = 2.0 * (f_hi - f_lo - (a_hi - a_lo) * s_lo);
                let mut a_try = if denom.is_finite() && libm::fabs(denom) > 1e-30 {
                    let q = a_lo - s_lo * (a_hi - a_lo) * (a_hi - a_lo) / denom;
                    let lo_b = a_lo + 0.1 * (a_hi - a_lo);
                    let hi_b = a_hi - 0.1 * (a_hi - a_lo);
                    if q.is_finite() && q >= lo_b && q <= hi_b {
                        q
                    } else {
                        0.5 * (a_lo + a_hi)
                    }
                } else {
                    0.5 * (a_lo + a_hi)
                };
                if !a_try.is_finite() || a_try <= a_lo || a_try >= a_hi {
                    a_try = 0.5 * (a_lo + a_hi);
                }

                let ztp = match eval_along_ray(manifold, obj, opts, x, dir, a_try, &mut f_evals, &mut g_evals) {
                    Ok(z) => z,
                    Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
                    Err(_) => {
                        a_hi = a_try;
                        continue;
                    }
                };
                let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
                let z_armijo = ztp.f <= f0 + c1 * ztp.alpha * slope0
                    || (ztp.f <= f0 + eps_f && ztp.slope >= slope0 && ztp.slope <= (2.0 * c1 - 1.0) * slope0);
                if !z_armijo || ztp.f >= f_lo {
                    a_hi = ztp.alpha;
                    f_hi = ztp.f;
                    s_hi = ztp.slope;
                } else {
                    let z_curv = if strong_wolfe {
                        libm::fabs(ztp.slope) <= c2 * libm::fabs(slope0)
                    } else {
                        ztp.slope >= c2 * slope0
                    };
                    if z_curv {
                        return Ok(finish_trial(ztp, f_evals, g_evals));
                    }
                    if best_armijo.as_ref().is_none_or(|b| ztp.f < b.f) {
                        best_armijo = Some(TrialPoint {
                            alpha: ztp.alpha,
                            x: ztp.x.clone(),
                            f: ztp.f,
                            rgrad: ztp.rgrad.clone(),
                            slope: ztp.slope,
                        });
                    }
                    if ztp.slope * (a_hi - a_lo) >= 0.0 {
                        a_hi = a_lo;
                        f_hi = f_lo;
                        s_hi = s_lo;
                    }
                    a_lo = ztp.alpha;
                    f_lo = ztp.f;
                    s_lo = ztp.slope;
                }
            }
            let _ = (f_hi, s_hi);
            break;
        }

        if tp.slope >= 0.0 {
            // In weak/strong Wolfe bracket with positive slope: zoom [alpha, alpha_prev]
            let mut a_lo = tp.alpha;
            let mut f_lo = tp.f;
            let mut a_hi = alpha_prev;
            for _ in 0..16 {
                if f_evals >= eval_budget || libm::fabs(a_lo - a_hi) <= 1e-15 * a_lo.max(1.0) {
                    break;
                }
                let a_try = 0.5 * (a_lo + a_hi);
                let ztp = match eval_along_ray(manifold, obj, opts, x, dir, a_try, &mut f_evals, &mut g_evals) {
                    Ok(z) => z,
                    Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
                    Err(_) => {
                        a_hi = a_try;
                        continue;
                    }
                };
                let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
                let z_armijo = ztp.f <= f0 + c1 * ztp.alpha * slope0
                    || (ztp.f <= f0 + eps_f && ztp.slope >= slope0 && ztp.slope <= (2.0 * c1 - 1.0) * slope0);
                let z_curv = if strong_wolfe {
                    libm::fabs(ztp.slope) <= c2 * libm::fabs(slope0)
                } else {
                    ztp.slope >= c2 * slope0
                };
                if z_armijo && z_curv {
                    return Ok(finish_trial(ztp, f_evals, g_evals));
                }
                if !z_armijo || ztp.f >= f_lo {
                    a_hi = ztp.alpha;
                } else {
                    if best_armijo.as_ref().is_none_or(|b| ztp.f < b.f) {
                        best_armijo = Some(TrialPoint {
                            alpha: ztp.alpha,
                            x: ztp.x.clone(),
                            f: ztp.f,
                            rgrad: ztp.rgrad.clone(),
                            slope: ztp.slope,
                        });
                    }
                    if ztp.slope * (a_hi - a_lo) >= 0.0 {
                        a_hi = a_lo;
                    }
                    a_lo = ztp.alpha;
                    f_lo = ztp.f;
                }
            }
            break;
        }

        alpha_prev = tp.alpha;
        f_prev = tp.f;
        slope_prev = tp.slope;
        alpha *= 2.0;
        if alpha > 1e8 {
            break;
        }
    }

    if let Some(tp) = best_armijo {
        return Ok(finish_trial(tp, f_evals, g_evals));
    }

    // Final short Armijo backtracking rescue from min(alpha0, 1.0)
    let eps_f = 1e-13 * (1.0 + libm::fabs(f0));
    let mut a = alpha0.min(1.0) * 0.25;
    for _ in 0..28 {
        if f_evals >= eval_budget || a < 1e-16 {
            break;
        }
        match eval_along_ray(manifold, obj, opts, x, dir, a, &mut f_evals, &mut g_evals) {
            Ok(tp) => {
                if tp.f <= f0 + c1 * tp.alpha * slope0
                    || (tp.f <= f0 + eps_f && libm::fabs(tp.slope) < libm::fabs(slope0))
                {
                    return Ok(finish_trial(tp, f_evals, g_evals));
                }
            }
            Err(SolveStatus::CallbackAborted) => return Err(SolveStatus::CallbackAborted),
            Err(_) => {}
        }
        a *= 0.5;
    }

    Err(SolveStatus::LineSearchStalled)
}
