mod abi;
mod abi_selftest;
mod helpers;

use std::cell::RefCell;

use helpers::{
    decode_product, manpg_report_to_sexp, multistart_report_to_sexp, parse_method, parse_quotient,
    parse_rcg_variant, parse_triv_map, solve_report_to_sexp, RCallbackState,
};
use savvy::{
    savvy, savvy_init, FunctionSexp, IntegerSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp,
    RealSexp, Sexp,
};
use xmanifold_core::{
    canonicalize_b_plus, generate_manifold_starts, haar_so_from_unit, haar_stiefel_from_unit,
    minimize_manpg_stiefel, minimize_riemannian, minimize_riemannian_hvp,
    quotient_distance_b_plus, sample_product_from_unit, xm_multistart_batch, AsymEllipsoidState,
    CorrArchakovHansen, CorrPolyHyperbolic, FiniteDiffEhvp, HemisphereProduct, L1Penalty,
    ManPgOptions, Manifold, ManifoldBlock, ManifoldMultistartOptions, MetricKind, RetractionKind,
    RiemannianSolverOptions, SolverMethod, SpdLogCholesky, Stiefel,
};

#[savvy_init]
fn init_xmanifold(_dll_info: *mut savvy::ffi::DllInfo) -> savvy::Result<()> {
    abi::register();
    Ok(())
}

#[savvy]
fn xm_abi_selftest_r(test_mode: i32) -> savvy::Result<Sexp> {
    let vals = abi_selftest::selftest(test_mode)?;
    Ok(OwnedRealSexp::try_from_slice(&vals)?.into())
}

#[savvy]
fn xm_manifold_dims_r(
    kinds: IntegerSexp,
    ps: IntegerSexp,
    ks: IntegerSexp,
    metrics: IntegerSexp,
    retractions: IntegerSexp,
    auxs: RealSexp,
) -> savvy::Result<Sexp> {
    let prod = decode_product(&kinds, &ps, &ks, &metrics, &retractions, &auxs)?;
    let dims = [prod.ambient_dim() as i32, prod.intrinsic_dim() as i32];
    Ok(OwnedIntegerSexp::try_from_slice(dims)?.into())
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xm_geom_op_r(
    op: &str,
    kinds: IntegerSexp,
    ps: IntegerSexp,
    ks: IntegerSexp,
    metrics: IntegerSexp,
    retractions: IntegerSexp,
    auxs: RealSexp,
    x: RealSexp,
    u: RealSexp,
    v: RealSexp,
    w: RealSexp,
) -> savvy::Result<Sexp> {
    let prod = decode_product(&kinds, &ps, &ks, &metrics, &retractions, &auxs)?;
    let n = prod.ambient_dim();
    let xs = x.as_slice();
    let us = u.as_slice();
    let vs = v.as_slice();
    let ws = w.as_slice();
    let mut out = vec![0.0; n];

    match op {
        "base_point" => {
            prod.base_point(&mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "project" => {
            prod.project_point(xs, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "check_point" => {
            let err = prod.check_point(xs, -1.0).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_scalar(err)?.into())
        }
        "proj_tangent" => {
            prod.proj_tangent(xs, us, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "rgrad" => {
            prod.egrad_to_rgrad(xs, us, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "retract" => {
            prod.retract(xs, us, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "rhvp" => {
            prod.weingarten_hvp(xs, us, vs, ws, &mut out)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "transport" => {
            prod.vector_transport(xs, us, vs, ws, &mut out)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "inner" => {
            let val = prod.inner(xs, us, vs).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_scalar(val)?.into())
        }
        _ => Err(savvy::Error::new(format!("Unknown geom op '{op}'"))),
    }
}

#[savvy]
fn xm_chart_op_r(op: &str, d: i32, input: RealSexp) -> savvy::Result<Sexp> {
    if d < 1 {
        return Err(savvy::Error::new("matrix dimension d must be >= 1"));
    }
    let du = d as usize;
    let inp = input.as_slice();
    match op {
        "corr_to_phc" => {
            let ch = CorrPolyHyperbolic::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; ch.intrinsic_dim()];
            ch.from_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "phc_to_corr" => {
            let ch = CorrPolyHyperbolic::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; du * du];
            ch.to_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "corr_to_hemi" => {
            let ch = HemisphereProduct::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; ch.ambient_dim()];
            ch.from_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "hemi_to_corr" => {
            let ch = HemisphereProduct::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; du * du];
            ch.to_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "corr_to_ah" => {
            let ch = CorrArchakovHansen::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; ch.intrinsic_dim()];
            ch.from_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "ah_to_corr" => {
            let ch = CorrArchakovHansen::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; du * du];
            ch.to_corr(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "spd_to_logchol" => {
            let ch = SpdLogCholesky::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; ch.intrinsic_dim()];
            ch.from_spd(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "logchol_to_spd" => {
            let ch = SpdLogCholesky::new(du).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut out = vec![0.0; du * du];
            ch.to_spd(inp, &mut out).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        _ => Err(savvy::Error::new(format!("Unknown chart op '{op}'"))),
    }
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xm_haar_bp_r(
    op: &str,
    kinds: IntegerSexp,
    ps: IntegerSexp,
    ks: IntegerSexp,
    metrics: IntegerSexp,
    retractions: IntegerSexp,
    auxs: RealSexp,
    unit_samples: RealSexp,
    n_samples: i32,
    radius: f64,
    p_bp: i32,
    x_a: RealSexp,
    x_b: RealSexp,
    weight_sigma: f64,
) -> savvy::Result<Sexp> {
    match op {
        "sample_product" => {
            let prod = decode_product(&kinds, &ps, &ks, &metrics, &retractions, &auxs)?;
            let ns = n_samples.max(1) as usize;
            let n_amb = prod.ambient_dim();
            let us = unit_samples.as_slice();
            if us.len() != ns * n_amb {
                return Err(savvy::Error::new("unit_samples length must equal n_samples * ambient_dim"));
            }
            let mut out = Vec::with_capacity(ns * n_amb);
            let mut buf = vec![0.0; n_amb];
            for s in 0..ns {
                sample_product_from_unit(&prod, &us[s * n_amb..(s + 1) * n_amb], radius, &mut buf)
                    .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
                out.extend_from_slice(&buf);
            }
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "haar_so" => {
            let p = p_bp.max(1) as usize;
            let mut out = vec![0.0; p * p];
            haar_so_from_unit(p, unit_samples.as_slice(), &mut out)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "haar_stiefel" => {
            let p = ps.as_slice().first().copied().unwrap_or(1).max(1) as usize;
            let k = ks.as_slice().first().copied().unwrap_or(1).max(1) as usize;
            let mut out = vec![0.0; p * k];
            haar_stiefel_from_unit(p, k, unit_samples.as_slice(), &mut out)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_slice(&out)?.into())
        }
        "canonicalize_bp_plus" => {
            let p = p_bp.max(1) as usize;
            let raw = x_a.as_slice();
            if raw.len() != 2 * p + p * p {
                return Err(savvy::Error::new("x_a length must equal 2 * p + p * p"));
            }
            let st = AsymEllipsoidState::new(
                p,
                raw[2 * p..].to_vec(),
                raw[..p].to_vec(),
                raw[p..2 * p].to_vec(),
            )
            .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let can = canonicalize_b_plus(&st).map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let mut lst = OwnedListSexp::new(3, true)?;
            lst.set_name_and_value(0, "sigma_left", OwnedRealSexp::try_from_slice(&can.sigma_left)?)?;
            lst.set_name_and_value(1, "sigma_right", OwnedRealSexp::try_from_slice(&can.sigma_right)?)?;
            lst.set_name_and_value(2, "o", OwnedRealSexp::try_from_slice(&can.o_colmajor)?)?;
            Ok(lst.into())
        }
        "quotient_dist_bp_plus" => {
            let p = p_bp.max(1) as usize;
            let ra = x_a.as_slice();
            let rb = x_b.as_slice();
            if ra.len() != 2 * p + p * p || rb.len() != 2 * p + p * p {
                return Err(savvy::Error::new("x_a and x_b lengths must equal 2 * p + p * p"));
            }
            let sa = AsymEllipsoidState::new(
                p,
                ra[2 * p..].to_vec(),
                ra[..p].to_vec(),
                ra[p..2 * p].to_vec(),
            )
            .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let sb = AsymEllipsoidState::new(
                p,
                rb[2 * p..].to_vec(),
                rb[..p].to_vec(),
                rb[p..2 * p].to_vec(),
            )
            .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            let d = quotient_distance_b_plus(&sa, &sb, weight_sigma)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            Ok(OwnedRealSexp::try_from_scalar(d)?.into())
        }
        _ => Err(savvy::Error::new(format!("Unknown haar/bp op '{op}'"))),
    }
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xm_minimize_r(
    x0: RealSexp,
    kinds: IntegerSexp,
    ps: IntegerSexp,
    ks: IntegerSexp,
    metrics: IntegerSexp,
    retractions: IntegerSexp,
    auxs: RealSexp,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    ehvp_cb: FunctionSexp,
    has_ehvp: bool,
    method: &str,
    rcg_variant: &str,
    dyntriv_map: &str,
    grad_tol: f64,
    step_tol: f64,
    max_iters: i32,
    max_evals: i32,
    lbfgs_memory: i32,
    max_cg_iters: i32,
    dyntriv_tau: f64,
    landing_lambda: f64,
    landing_eps_max: f64,
    landing_polish: bool,
    fd_step: f64,
) -> savvy::Result<Sexp> {
    let prod = decode_product(&kinds, &ps, &ks, &metrics, &retractions, &auxs)?;
    let x0s = x0.as_slice();
    if x0s.len() != prod.ambient_dim() {
        return Err(savvy::Error::new(format!(
            "x0 length ({}) does not match manifold ambient_dim ({})",
            x0s.len(),
            prod.ambient_dim()
        )));
    }
    let m = parse_method(method)?;
    let opts = RiemannianSolverOptions {
        method: m,
        rcg_variant: parse_rcg_variant(rcg_variant)?,
        dyntriv_map: parse_triv_map(dyntriv_map)?,
        grad_tol,
        step_tol,
        max_iters: max_iters.max(0) as usize,
        max_evals: max_evals.max(0) as usize,
        history_size: lbfgs_memory.max(1) as usize,
        max_cg_iters: max_cg_iters.max(0) as usize,
        dyntriv_tau,
        landing_lambda,
        landing_eps_max,
        landing_polish,
        ..Default::default()
    };

    let mut state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        ehvp_cb: if has_ehvp { Some(ehvp_cb) } else { None },
        dim: prod.ambient_dim(),
        fd_step,
        err: RefCell::new(None),
    };

    let single_block = if prod.num_blocks() == 1 {
        Some(prod.blocks()[0])
    } else {
        None
    };

    let rep = if m == SolverMethod::RTrCg {
        if has_ehvp {
            match single_block {
                Some(ref blk) => minimize_riemannian_hvp(blk, &mut state, x0s, &opts),
                None => minimize_riemannian_hvp(&prod, &mut state, x0s, &opts),
            }
        } else {
            let mut fd_obj = FiniteDiffEhvp::new(&mut state);
            match single_block {
                Some(ref blk) => minimize_riemannian_hvp(blk, &mut fd_obj, x0s, &opts),
                None => minimize_riemannian_hvp(&prod, &mut fd_obj, x0s, &opts),
            }
        }
    } else {
        match single_block {
            Some(ref blk) => minimize_riemannian(blk, &mut state, x0s, &opts),
            None => minimize_riemannian(&prod, &mut state, x0s, &opts),
        }
    };

    if let Some(err) = state.err.borrow_mut().take() {
        return Err(err);
    }
    solve_report_to_sexp(&rep)
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xm_manpg_r(
    x0: RealSexp,
    p: i32,
    k: i32,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    lambda: RealSexp,
    grad_tol: f64,
    _step_tol: f64,
    max_iters: i32,
    max_ssn_iters: i32,
    t_init: f64,
    fd_step: f64,
) -> savvy::Result<Sexp> {
    let pu = p.max(1) as usize;
    let ku = k.max(1) as usize;
    let x0s = x0.as_slice();
    if x0s.len() != pu * ku {
        return Err(savvy::Error::new("x0 length must equal p * k"));
    }
    let lams = lambda.as_slice();
    let penalty = if lams.len() == 1 {
        L1Penalty::Uniform(lams[0])
    } else if lams.len() == pu * ku {
        L1Penalty::Weighted(lams)
    } else {
        return Err(savvy::Error::new("lambda must have length 1 or p * k"));
    };

    let st = Stiefel::new(pu, ku, MetricKind::Euclidean, RetractionKind::QrPosDiag)
        .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
    let mut state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        ehvp_cb: None,
        dim: pu * ku,
        fd_step,
        err: RefCell::new(None),
    };
    let opts = ManPgOptions {
        grad_tol,
        max_iters: max_iters.max(1) as usize,
        max_ssn_iters: max_ssn_iters.max(1) as usize,
        init_t: t_init,
        ..Default::default()
    };
    let rep = minimize_manpg_stiefel(&st, &mut state, penalty, x0s, &opts);
    if let Some(err) = state.err.borrow_mut().take() {
        return Err(err);
    }
    manpg_report_to_sexp(&rep)
}

#[savvy]
#[allow(clippy::too_many_arguments)]
fn xm_multistart_r(
    x0: RealSexp,
    has_x0: bool,
    kinds: IntegerSexp,
    ps: IntegerSexp,
    ks: IntegerSexp,
    metrics: IntegerSexp,
    retractions: IntegerSexp,
    auxs: RealSexp,
    fn_cb: FunctionSexp,
    gr_cb: FunctionSexp,
    has_gr: bool,
    method: &str,
    quotient: &str,
    p_bp: i32,
    weight_sigma: f64,
    n_starts: i32,
    top_k: i32,
    seed: f64,
    unit_samples: RealSexp,
    sample_radius: f64,
    grad_tol: f64,
    step_tol: f64,
    max_iters: i32,
    max_evals: i32,
    explore_max_iters: i32,
    explore_max_evals: i32,
    explore_grad_tol: f64,
    pre_dedup_x_tol: f64,
    pre_dedup_f_tol: f64,
    post_dedup_x_tol: f64,
    post_dedup_f_tol: f64,
    fd_step: f64,
) -> savvy::Result<Sexp> {
    let prod = decode_product(&kinds, &ps, &ks, &metrics, &retractions, &auxs)?;
    let n_amb = prod.ambient_dim();
    let x0_opt = if has_x0 {
        let s = x0.as_slice();
        if s.len() != n_amb {
            return Err(savvy::Error::new("x0 length must match manifold ambient_dim"));
        }
        Some(s)
    } else {
        None
    };

    let (p_gr, k_gr) = match prod.blocks().first() {
        Some(ManifoldBlock::Grassmann(gr)) => (gr.p, gr.k),
        _ => (1, 1),
    };
    let q_kind = parse_quotient(quotient, p_bp, weight_sigma, p_gr, k_gr)?;

    let solver_opts = RiemannianSolverOptions {
        method: parse_method(method)?,
        grad_tol,
        step_tol,
        max_iters: max_iters.max(1) as usize,
        max_evals: max_evals.max(1) as usize,
        ..Default::default()
    };

    let us = unit_samples.as_slice();
    let ms_opts = ManifoldMultistartOptions {
        n_starts: n_starts.max(1) as usize,
        top_k: top_k.max(1) as usize,
        n_threads: 1,
        seed: seed.max(0.0) as u64,
        unit_samples_colmajor: None,
        custom_starts: None,
        sample_radius,
        explore_max_iters: explore_max_iters.max(1) as usize,
        explore_max_evals: explore_max_evals.max(1) as usize,
        explore_grad_tol,
        pre_dedup_x_tol,
        pre_dedup_f_tol,
        post_dedup_x_tol,
        post_dedup_f_tol,
        quotient: q_kind,
    };

    #[allow(clippy::manual_is_multiple_of)]
    let starts = if !us.is_empty() {
        if us.len() % n_amb != 0 {
            return Err(savvy::Error::new("unit_samples length must be a multiple of ambient_dim"));
        }
        let n_u = us.len() / n_amb;
        let mut out = Vec::with_capacity(n_u + usize::from(x0_opt.is_some()));
        if let Some(x_init) = x0_opt {
            let mut proj = vec![0.0; n_amb];
            prod.project_point(x_init, &mut proj)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            out.push(proj);
        }
        for s in 0..n_u {
            let mut buf = vec![0.0; n_amb];
            sample_product_from_unit(&prod, &us[s * n_amb..(s + 1) * n_amb], sample_radius, &mut buf)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?;
            out.push(buf);
        }
        out
    } else {
        generate_manifold_starts(n_amb, x0_opt, &ms_opts, |u, out| {
            sample_product_from_unit(&prod, u, sample_radius, out)
        })
        .map_err(|e| savvy::Error::new(format!("{e:?}")))?
    };

    let mut state = RCallbackState {
        fn_cb,
        gr_cb: if has_gr { Some(gr_cb) } else { None },
        ehvp_cb: None,
        dim: n_amb,
        fd_step,
        err: RefCell::new(None),
    };

    let rep = xm_multistart_batch(starts, &solver_opts, &ms_opts, 1, |jobs, opts| {
        jobs.iter()
            .map(|&(idx, x_init)| (idx, minimize_riemannian(&prod, &mut state, x_init, opts)))
            .collect()
    });
    if let Some(err) = state.err.borrow_mut().take() {
        return Err(err);
    }
    multistart_report_to_sexp(&rep)
}
