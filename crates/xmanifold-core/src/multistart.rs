//! Two-stage Haar QMC / LHS manifold multi-start (`xm_multistart`) with
//! quotient-space deduplication (`B_p^+` hyperoctahedral mirror collapse, Grassmann
//! subspace invariance, and sign-flip equivalence).

use alloc::vec;
use alloc::vec::Vec;

use crate::grassmann::Grassmann;
use crate::haar_quotient::{
    canonicalize_b_plus, haar_so_from_unit, haar_stiefel_from_unit, normal_icdf,
    quotient_distance_b_plus, AsymEllipsoidState, SplitMix64,
};
use crate::linalg::frob_sq;
use crate::optim_types::{RiemannianSolveReport, RiemannianSolverOptions, SolveStatus};
use crate::product::{ManifoldBlock, ProductManifold};
use crate::traits::Manifold;
use crate::types::ManifoldError;

/// Equivalence-relation quotient selector for deduplicating symmetric manifold basins.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum QuotientKind {
    None,
    SignFlip,
    GrassmannSubspace { p: usize, k: usize },
    HyperoctahedralBpPlus {
        p: usize,
        has_asym_ellipsoid_prefix: bool,
        weight_sigma: f64,
    },
}

/// Configuration for two-stage `xm_multistart`.
#[derive(Debug, Clone)]
pub struct ManifoldMultistartOptions {
    pub n_starts: usize,
    pub top_k: usize,
    pub seed: u64,
    pub unit_samples_colmajor: Option<Vec<f64>>,
    pub custom_starts: Option<Vec<Vec<f64>>>,
    pub sample_radius: f64,
    pub explore_max_iters: usize,
    pub explore_max_evals: usize,
    pub explore_grad_tol: f64,
    pub pre_dedup_x_tol: f64,
    pub pre_dedup_f_tol: f64,
    pub post_dedup_x_tol: f64,
    pub post_dedup_f_tol: f64,
    pub quotient: QuotientKind,
    pub n_threads: usize,
}

impl Default for ManifoldMultistartOptions {
    fn default() -> Self {
        Self {
            n_starts: 16,
            top_k: 4,
            seed: 42,
            unit_samples_colmajor: None,
            custom_starts: None,
            sample_radius: 1.0,
            explore_max_iters: 40,
            explore_max_evals: 200,
            explore_grad_tol: 1e-3,
            pre_dedup_x_tol: 1e-2,
            pre_dedup_f_tol: 1e-2,
            post_dedup_x_tol: 1e-3,
            post_dedup_f_tol: 1e-5,
            quotient: QuotientKind::None,
            n_threads: 1,
        }
    }
}

/// Deduplicated local basin summary.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldBasinReport {
    pub start_index: usize,
    pub x_start: Vec<f64>,
    pub report: RiemannianSolveReport,
    pub multiplicity: usize,
}

/// Full report returned by `xm_multistart*`.
#[derive(Debug, Clone, PartialEq)]
pub struct ManifoldMultistartReport {
    pub best: RiemannianSolveReport,
    pub basins: Vec<ManifoldBasinReport>,
    pub starts: Vec<Vec<f64>>,
    pub total_f_evals: usize,
    pub total_g_evals: usize,
    pub total_hvp_evals: usize,
    pub n_explored: usize,
    pub n_polished: usize,
    pub n_mirror_collapsed: usize,
    pub collapse_ratio: f64,
    pub n_threads_used: usize,
    pub status: SolveStatus,
}

fn lhs_unit_colmajor(dim: usize, count: usize, seed: u64) -> Vec<f64> {
    if dim == 0 || count == 0 {
        return Vec::new();
    }
    let mut rng = SplitMix64::new(seed ^ 0x9e37_79b9_7f4a_7c15);
    let mut out = vec![0.0; dim * count];
    let mut perm: Vec<usize> = (0..count).collect();
    for d in 0..dim {
        for i in (1..count).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        for (c, &slot) in perm.iter().enumerate() {
            let u = ((slot as f64) + rng.next_unit_open()) / (count as f64);
            out[c * dim + d] = u;
        }
    }
    out
}

/// Sample a single point on `ManifoldBlock` from unit-hypercube coordinates `u in [0, 1]^n`.
pub fn sample_block_from_unit(
    block: &ManifoldBlock,
    u_slice: &[f64],
    radius: f64,
    out: &mut [f64],
) -> Result<(), ManifoldError> {
    let n = block.ambient_dim();
    if u_slice.len() != n || out.len() != n {
        return Err(ManifoldError::DimensionMismatch {
            expected: n,
            got: u_slice.len(),
        });
    }
    match block {
        ManifoldBlock::SpecialOrthogonal(so) => haar_so_from_unit(so.p, u_slice, out),
        ManifoldBlock::Stiefel(st) => haar_stiefel_from_unit(st.p, st.k, u_slice, out),
        ManifoldBlock::Grassmann(gr) => haar_stiefel_from_unit(gr.p, gr.k, u_slice, out),
        ManifoldBlock::FisherRaoSimplex(_) => {
            let mut raw = vec![0.0; n];
            for i in 0..n {
                let u = u_slice[i].clamp(1e-12, 1.0 - 1e-12);
                raw[i] = -libm::log(u);
            }
            block.project_point(&raw, out)
        }
        ManifoldBlock::LorentzHyperbolic(lh) => {
            let mut raw = vec![0.0; n];
            raw[0] = 1.0;
            for i in 1..=lh.d {
                raw[i] = normal_icdf(u_slice[i]) * radius;
            }
            block.project_point(&raw, out)
        }
        ManifoldBlock::Euclidean(_)
        | ManifoldBlock::Sphere(_)
        | ManifoldBlock::Oblique(_)
        | ManifoldBlock::HemisphereProduct(_) => {
            let mut raw = vec![0.0; n];
            for i in 0..n {
                raw[i] = normal_icdf(u_slice[i]) * radius;
            }
            block.project_point(&raw, out)
        }
        ManifoldBlock::CorrPolyHyperbolic(_) | ManifoldBlock::CorrArchakovHansen(_) => {
            let mut raw = vec![0.0; n];
            for i in 0..n {
                raw[i] = normal_icdf(u_slice[i]) * (0.3 * radius);
            }
            block.project_point(&raw, out)
        }
        ManifoldBlock::SpdLogCholesky(_) => {
            block.base_point(out)?;
            for i in 0..n {
                out[i] += normal_icdf(u_slice[i]) * (0.15 * radius);
            }
            let mut tmp = out.to_vec();
            block.project_point(&tmp, out)?;
            let _ = &mut tmp;
            Ok(())
        }
        ManifoldBlock::SpdBuresWasserstein(bw) => {
            let mut raw = vec![0.0; n];
            block.base_point(&mut raw)?;
            let d = bw.d;
            for j in 0..d {
                for i in j..d {
                    let v = normal_icdf(u_slice[j * d + i]) * (0.15 * radius);
                    raw[j * d + i] += v;
                    if i != j {
                        raw[i * d + j] += v;
                    }
                }
            }
            block.project_point(&raw, out)
        }
    }
}

/// Sample a single point on `ProductManifold` from unit-hypercube coordinates `u in [0, 1]^n`.
pub fn sample_product_from_unit(
    product: &ProductManifold,
    u_slice: &[f64],
    radius: f64,
    out: &mut [f64],
) -> Result<(), ManifoldError> {
    let n = product.ambient_dim();
    if u_slice.len() != n || out.len() != n {
        return Err(ManifoldError::DimensionMismatch {
            expected: n,
            got: u_slice.len(),
        });
    }
    for (idx_b, blk) in product.blocks().iter().enumerate() {
        let (s, e) = product.block_range(idx_b);
        sample_block_from_unit(blk, &u_slice[s..e], radius, &mut out[s..e])?;
    }
    Ok(())
}

/// Generate `n_starts` manifold starts (including `x0` as start `0` when provided).
pub fn generate_manifold_starts<F>(
    ambient_dim: usize,
    x0: Option<&[f64]>,
    ms_opts: &ManifoldMultistartOptions,
    mut sample_fn: F,
) -> Result<Vec<Vec<f64>>, ManifoldError>
where
    F: FnMut(&[f64], &mut [f64]) -> Result<(), ManifoldError>,
{
    let n_total = ms_opts.n_starts.max(1);
    let mut starts: Vec<Vec<f64>> = Vec::with_capacity(n_total);
    if let Some(init) = x0 {
        if init.len() != ambient_dim {
            return Err(ManifoldError::DimensionMismatch {
                expected: ambient_dim,
                got: init.len(),
            });
        }
        starts.push(init.to_vec());
    }
    if let Some(custom) = &ms_opts.custom_starts {
        for c in custom {
            if starts.len() >= n_total {
                break;
            }
            if c.len() != ambient_dim {
                return Err(ManifoldError::DimensionMismatch {
                    expected: ambient_dim,
                    got: c.len(),
                });
            }
            starts.push(c.clone());
        }
    }

    let rem = n_total.saturating_sub(starts.len());
    if rem > 0 {
        let unit_mat = if let Some(ext) = &ms_opts.unit_samples_colmajor {
            if ext.len() < rem * ambient_dim {
                return Err(ManifoldError::DimensionMismatch {
                    expected: rem * ambient_dim,
                    got: ext.len(),
                });
            }
            ext[..rem * ambient_dim].to_vec()
        } else {
            lhs_unit_colmajor(ambient_dim, rem, ms_opts.seed)
        };
        for c in 0..rem {
            let mut pt = vec![0.0; ambient_dim];
            sample_fn(&unit_mat[c * ambient_dim..(c + 1) * ambient_dim], &mut pt)?;
            starts.push(pt);
        }
    }
    Ok(starts)
}

fn to_asym_state(
    x: &[f64],
    p: usize,
    has_asym_ellipsoid_prefix: bool,
) -> Result<AsymEllipsoidState, ManifoldError> {
    if has_asym_ellipsoid_prefix {
        let expected = 3 * p + p * p;
        if x.len() != expected {
            return Err(ManifoldError::DimensionMismatch {
                expected,
                got: x.len(),
            });
        }
        let sigma_left: Vec<f64> = x[p..2 * p].iter().map(|&v| libm::exp(v.clamp(-20.0, 20.0))).collect();
        let sigma_right: Vec<f64> = x[2 * p..3 * p].iter().map(|&v| libm::exp(v.clamp(-20.0, 20.0))).collect();
        let o_colmajor = x[3 * p..].to_vec();
        Ok(AsymEllipsoidState {
            p,
            sigma_left,
            sigma_right,
            o_colmajor,
        })
    } else {
        let expected = p * p;
        if x.len() != expected {
            return Err(ManifoldError::DimensionMismatch {
                expected,
                got: x.len(),
            });
        }
        let sig: Vec<f64> = (1..=p).map(|i| i as f64).collect();
        Ok(AsymEllipsoidState {
            p,
            sigma_left: sig.clone(),
            sigma_right: sig,
            o_colmajor: x.to_vec(),
        })
    }
}

/// Canonicalizes the `B_p^+` factor of `x` in place (`rgrad` is left in its
/// original ordering, while its Riemannian norm `rgrad_norm` is `B_p^+`-invariant).
fn canonicalize_if_bp_plus(x: &mut [f64], quotient: QuotientKind) {
    if let QuotientKind::HyperoctahedralBpPlus {
        p,
        has_asym_ellipsoid_prefix: true,
        ..
    } = quotient
    {
        if let Ok(st) = to_asym_state(x, p, true) {
            if let Ok(can) = canonicalize_b_plus(&st) {
                for i in 0..p {
                    x[p + i] = libm::log(can.sigma_left[i].max(1e-12));
                    x[2 * p + i] = libm::log(can.sigma_right[i].max(1e-12));
                }
                x[3 * p..].copy_from_slice(&can.o_colmajor);
            }
        }
    }
}

fn quotient_dist(a: &[f64], b: &[f64], quotient: QuotientKind) -> f64 {
    if a.len() != b.len() {
        return f64::INFINITY;
    }
    match quotient {
        QuotientKind::None => {
            let diff_sq: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
            let scale = 1.0 + libm::sqrt(frob_sq(a).max(frob_sq(b)));
            libm::sqrt(diff_sq) / scale
        }
        QuotientKind::SignFlip => {
            let d_pos: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y) * (x - y)).sum();
            let d_neg: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x + y) * (x + y)).sum();
            libm::sqrt(d_pos.min(d_neg))
        }
        QuotientKind::GrassmannSubspace { p, k } => Grassmann::new(p, k)
            .and_then(|gr| gr.subspace_distance(a, b))
            .unwrap_or(f64::INFINITY),
        QuotientKind::HyperoctahedralBpPlus {
            p,
            has_asym_ellipsoid_prefix,
            weight_sigma,
        } => {
            let Ok(sa) = to_asym_state(a, p, has_asym_ellipsoid_prefix) else {
                return f64::INFINITY;
            };
            let Ok(sb) = to_asym_state(b, p, has_asym_ellipsoid_prefix) else {
                return f64::INFINITY;
            };
            quotient_distance_b_plus(&sa, &sb, weight_sigma).unwrap_or(f64::INFINITY)
        }
    }
}

fn dedup_reports(
    candidates: Vec<(usize, Vec<f64>, RiemannianSolveReport, usize)>,
    x_tol: f64,
    f_tol: f64,
    quotient: QuotientKind,
) -> Vec<ManifoldBasinReport> {
    let mut sorted = candidates;
    sorted.sort_by(|a, b| {
        let fa = if a.2.f_val.is_finite() { a.2.f_val } else { f64::INFINITY };
        let fb = if b.2.f_val.is_finite() { b.2.f_val } else { f64::INFINITY };
        fa.partial_cmp(&fb).unwrap_or(core::cmp::Ordering::Equal)
    });

    let mut basins: Vec<ManifoldBasinReport> = Vec::new();
    for (idx_s, x_s, rep, mult) in sorted {
        if !rep.f_val.is_finite() {
            continue;
        }
        let mut merged = false;
        for b in &mut basins {
            let df = libm::fabs(b.report.f_val - rep.f_val)
                / (1.0 + libm::fabs(b.report.f_val).max(libm::fabs(rep.f_val)));
            let dx = quotient_dist(&b.report.x, &rep.x, quotient);
            if df <= f_tol && dx <= x_tol {
                b.multiplicity += mult;
                merged = true;
                break;
            }
        }
        if !merged {
            basins.push(ManifoldBasinReport {
                start_index: idx_s,
                x_start: x_s,
                report: rep,
                multiplicity: mult,
            });
        }
    }
    basins
}

/// Core two-stage `xm_multistart` orchestrator accepting any single-start or parallel batch runner.
pub fn xm_multistart_batch<FRun>(
    starts: Vec<Vec<f64>>,
    solver_opts: &RiemannianSolverOptions,
    ms_opts: &ManifoldMultistartOptions,
    n_threads_used: usize,
    mut run_batch: FRun,
) -> ManifoldMultistartReport
where
    FRun: FnMut(&[(usize, &[f64])], &RiemannianSolverOptions) -> Vec<(usize, RiemannianSolveReport)>,
{
    if starts.is_empty() || !solver_opts.validate() {
        return ManifoldMultistartReport {
            best: RiemannianSolveReport::invalid(&[]),
            basins: Vec::new(),
            starts,
            total_f_evals: 0,
            total_g_evals: 0,
            total_hvp_evals: 0,
            n_explored: 0,
            n_polished: 0,
            n_mirror_collapsed: 0,
            collapse_ratio: 0.0,
            n_threads_used,
            status: SolveStatus::InvalidInput,
        };
    }

    let explore_opts = RiemannianSolverOptions {
        max_iters: ms_opts.explore_max_iters,
        max_evals: ms_opts.explore_max_evals,
        grad_tol: ms_opts.explore_grad_tol,
        ..*solver_opts
    };

    let jobs1: Vec<(usize, &[f64])> = starts.iter().enumerate().map(|(i, v)| (i, v.as_slice())).collect();
    let mut s1_res = run_batch(&jobs1, &explore_opts);
    s1_res.sort_by_key(|(idx, _)| *idx);

    let mut total_f_evals = 0usize;
    let mut total_g_evals = 0usize;
    let mut total_hvp_evals = 0usize;
    let n_explored = s1_res.len();

    let mut s1_cands = Vec::with_capacity(n_explored);
    for (idx, rep) in s1_res {
        total_f_evals += rep.f_evals;
        total_g_evals += rep.g_evals;
        total_hvp_evals += rep.hvp_evals;
        s1_cands.push((idx, starts[idx].clone(), rep, 1usize));
    }

    let pre_basins = dedup_reports(
        s1_cands,
        ms_opts.pre_dedup_x_tol,
        ms_opts.pre_dedup_f_tol,
        ms_opts.quotient,
    );
    let top_k = ms_opts.top_k.max(1).min(pre_basins.len());

    let jobs2: Vec<(usize, &[f64])> = pre_basins[..top_k]
        .iter()
        .enumerate()
        .map(|(bi, b)| (bi, b.report.x.as_slice()))
        .collect();
    let mut s2_res = run_batch(&jobs2, solver_opts);
    s2_res.sort_by_key(|(bi, _)| *bi);
    let n_polished = s2_res.len();

    let mut s2_cands = Vec::with_capacity(n_polished);
    for (bi, mut rep) in s2_res {
        total_f_evals += rep.f_evals;
        total_g_evals += rep.g_evals;
        total_hvp_evals += rep.hvp_evals;
        canonicalize_if_bp_plus(&mut rep.x, ms_opts.quotient);
        s2_cands.push((
            pre_basins[bi].start_index,
            pre_basins[bi].x_start.clone(),
            rep,
            pre_basins[bi].multiplicity,
        ));
    }

    let basins = dedup_reports(
        s2_cands,
        ms_opts.post_dedup_x_tol,
        ms_opts.post_dedup_f_tol,
        ms_opts.quotient,
    );
    let n_mirror_collapsed = n_explored
        .saturating_sub(pre_basins.len())
        .saturating_add(n_polished.saturating_sub(basins.len()));
    let collapse_ratio = if n_explored > 0 {
        (n_mirror_collapsed as f64) / (n_explored as f64)
    } else {
        0.0
    };

    let best = basins
        .first()
        .map(|b| b.report.clone())
        .unwrap_or_else(|| RiemannianSolveReport::invalid(&starts[0]));
    let status = best.status;

    ManifoldMultistartReport {
        best,
        basins,
        starts,
        total_f_evals,
        total_g_evals,
        total_hvp_evals,
        n_explored,
        n_polished,
        n_mirror_collapsed,
        collapse_ratio,
        n_threads_used,
        status,
    }
}
