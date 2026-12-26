//! Clean-room MIT `#![no_std] + alloc` Riemannian geometry and manifold
//! optimization core for `xmanifold`.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod bridges;
pub mod chol_spd;
pub mod corr_ah;
pub mod corr_phc;
pub mod dyn_triv;
pub mod grassmann;
pub mod haar_quotient;
pub mod hemisphere;
pub mod landing;
pub mod linalg;
pub mod linesearch;
pub mod manpg;
pub mod multistart;
pub mod optim_types;
pub mod product;
pub mod radam;
pub mod rlbfgs;
pub mod rtr_rcg;
pub mod simplex_lorentz;
pub mod so;
pub mod spd_bures;
pub mod spd_log_chol;
pub mod sphere;
pub mod stiefel;
pub mod traits;
pub mod triv_vjp;
pub mod types;

pub use bridges::{
    minimize_dyntriv_with_box_solver, xgrad_to_riemannian_fg, xgrad_to_riemannian_fg_rhvp,
    BoxEvalFn, BoxSolveOutput, EuclideanAdAdapter, ExternalBoxSolver,
};
pub use chol_spd::{
    check_correlation_matrix, cholesky_lower, d_sym_expm_from_eigh, divided_diff_exp,
    lower_tri_mul_lt, solve_lower_tri, solve_lower_tri_transpose, sym_eigh, sym_expm, sym_logm_spd,
};
pub use corr_ah::{vecl_index, CorrArchakovHansen};
pub use corr_phc::CorrPolyHyperbolic;
pub use dyn_triv::{minimize_dynamic_triv_so, minimize_static_triv_so};
pub use grassmann::Grassmann;
pub use haar_quotient::{
    align_b_plus_quotient, canonicalize_b_plus, dedup_b_plus_solutions, haar_so_from_unit,
    haar_stiefel_from_unit, hungarian_lsap, normal_icdf, quotient_distance_b_plus,
    AsymEllipsoidState, SplitMix64,
};
pub use hemisphere::HemisphereProduct;
pub use landing::{minimize_landing_generic, minimize_landing_so, minimize_landing_stiefel};
pub use manpg::{minimize_manpg_stiefel, L1Penalty, ManPgOptions, ManPgReport};
pub use multistart::{
    generate_manifold_starts, sample_block_from_unit, sample_product_from_unit,
    xm_multistart_batch, ManifoldBasinReport, ManifoldMultistartOptions,
    ManifoldMultistartReport, QuotientKind,
};
pub use optim_types::{
    EvalError, FiniteDiffEhvp, RCgVariant, RiemannianHvpObjective, RiemannianObjective,
    RiemannianSolveReport, RiemannianSolverOptions, SolveStatus, SolverMethod, TrivializationMap,
};
pub use product::{ManifoldBlock, Product2, ProductManifold};
pub use radam::{minimize_radam, minimize_radam_with_opts, minimize_ramsgrad, RAdamOptions};
pub use rlbfgs::{minimize_rbfgs_hz, minimize_rlbfgs};
pub use rtr_rcg::{minimize_rcg, minimize_rtr_cg, minimize_rtr_cg_fd};
pub use simplex_lorentz::{FisherRaoSimplex, LorentzHyperbolic};
pub use so::{pade13_expm_so, rodrigues_expm_so3, SpecialOrthogonal};
pub use spd_bures::{solve_lyapunov_spd, SpdBuresWasserstein};
pub use spd_log_chol::{packed_chol_idx, SpdLogCholesky};
pub use triv_vjp::{
    d_cayley_skew_vjp, d_expm_skew_vjp, skew_to_vec_isometric, vec_to_skew_isometric,
};
pub use sphere::{Euclidean, Oblique, Sphere};
pub use stiefel::Stiefel;
pub use traits::Manifold;
pub use types::{ManifoldError, MetricKind, RetractionKind, TransportKind};

#[allow(clippy::manual_is_multiple_of)]
fn infer_stiefel_pk(ambient_dim: usize, intrinsic_dim: usize) -> Option<(usize, usize)> {
    if ambient_dim < intrinsic_dim {
        return None;
    }
    let two_diff = 2usize.checked_mul(ambient_dim - intrinsic_dim)?;
    let k = ((libm::sqrt(1.0 + 4.0 * (two_diff as f64)) - 1.0) * 0.5 + 0.5) as usize;
    if k == 0 || k * (k + 1) != two_diff || ambient_dim % k != 0 {
        return None;
    }
    let p = ambient_dim / k;
    if p >= k { Some((p, k)) } else { None }
}

fn infer_so_p(ambient_dim: usize) -> Option<usize> {
    let p = (libm::sqrt(ambient_dim as f64) + 0.5) as usize;
    if p >= 1 && p * p == ambient_dim { Some(p) } else { None }
}

/// Top-level solver dispatcher for first-order Riemannian objectives.
pub fn minimize_riemannian<M: Manifold, O: RiemannianObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    match opts.method {
        SolverMethod::Auto | SolverMethod::RLbfgs => minimize_rlbfgs(manifold, obj, x0, opts),
        SolverMethod::RBfgsHz => minimize_rbfgs_hz(manifold, obj, x0, opts),
        SolverMethod::RCg => minimize_rcg(manifold, obj, x0, opts),
        SolverMethod::RTrCg => minimize_rtr_cg_fd(manifold, obj, x0, opts),
        SolverMethod::Landing => match manifold.name() {
            "SpecialOrthogonal" => match infer_so_p(manifold.ambient_dim()) {
                Some(p) => minimize_landing_generic(p, p, true, obj, x0, opts),
                None => RiemannianSolveReport::invalid(x0),
            },
            "Stiefel" => match infer_stiefel_pk(manifold.ambient_dim(), manifold.intrinsic_dim()) {
                Some((p, k)) => minimize_landing_generic(p, k, false, obj, x0, opts),
                None => RiemannianSolveReport::invalid(x0),
            },
            _ => RiemannianSolveReport::invalid(x0),
        },
        SolverMethod::DynTriv => {
            if manifold.name() == "SpecialOrthogonal" {
                match infer_so_p(manifold.ambient_dim()) {
                    Some(p) => minimize_dynamic_triv_so(p, obj, x0, None, opts),
                    None => RiemannianSolveReport::invalid(x0),
                }
            } else {
                RiemannianSolveReport::invalid(x0)
            }
        }
        SolverMethod::RAdam => minimize_radam(manifold, obj, x0, opts),
        SolverMethod::RAmsGrad => minimize_ramsgrad(manifold, obj, x0, opts),
    }
}

/// Top-level solver dispatcher for second-order (HVP) Riemannian objectives.
pub fn minimize_riemannian_hvp<M: Manifold, O: RiemannianHvpObjective>(
    manifold: &M,
    obj: &mut O,
    x0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    match opts.method {
        SolverMethod::RTrCg => minimize_rtr_cg(manifold, obj, x0, opts),
        _ => minimize_riemannian(manifold, obj, x0, opts),
    }
}
