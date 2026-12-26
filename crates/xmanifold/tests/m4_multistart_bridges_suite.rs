use core::ffi::c_void;
use core::mem::size_of;
use std::slice;

use xmanifold::abi::XMANIFOLD_EVAL_OK;
use xmanifold::bridges_abi::{
    minimize_dyntriv_xsolver_abi, XGradCAbiAdapter, XSolverAbiV1, XSolverObjectiveV1,
    XSolverOptionsV1, XSolverResultV1, XSOLVER_ABI_VERSION,
};
use xmanifold::multistart_par::{resolve_worker_threads, xm_multistart_block};
use xmanifold::{
    minimize_rtr_cg, vec_to_skew_isometric, EuclideanAdAdapter, EvalError, Grassmann, Manifold,
    ManifoldBlock, ManifoldMultistartOptions, QuotientKind, RiemannianObjective,
    RiemannianSolverOptions, SolverMethod, SpdBuresWasserstein, SpecialOrthogonal,
};

#[derive(Clone)]
struct MultiModalSo4Obj {
    target_a: Vec<f64>,
}

impl RiemannianObjective for MultiModalSo4Obj {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        // Quartic + quadratic with planted mirror wells
        let mut f = 0.0;
        for i in 0..x.len() {
            let d = x[i] - self.target_a[i];
            f += 0.5 * d * d + 0.05 * x[i] * x[i] * x[i] * x[i];
            egrad_out[i] = d + 0.2 * x[i] * x[i] * x[i];
        }
        Ok(f)
    }
}

#[test]
fn gate3_xm_multistart_parallel_determinism_and_core_limit() {
    let so4 = SpecialOrthogonal::new(4).unwrap();
    let mut target = vec![0.0; 16];
    so4.base_point(&mut target).unwrap();
    let blk = ManifoldBlock::SpecialOrthogonal(so4);

    let solver_opts = RiemannianSolverOptions {
        method: SolverMethod::RLbfgs,
        grad_tol: 1e-8,
        max_iters: 200,
        max_evals: 1500,
        ..Default::default()
    };

    let mut reports = Vec::new();
    for &nt in &[1usize, 2, 4] {
        let ms_opts = ManifoldMultistartOptions {
            n_starts: 12,
            top_k: 4,
            seed: 2026,
            quotient: QuotientKind::None,
            n_threads: nt,
            ..Default::default()
        };
        let t_target = target.clone();
        let rep = xm_multistart_block(
            &blk,
            move || MultiModalSo4Obj {
                target_a: t_target.clone(),
            },
            None,
            &solver_opts,
            &ms_opts,
            true,
        );
        assert!(rep.best.status.is_converged() && rep.best.rgrad_norm < 1e-8);
        reports.push(rep);
    }

    for r in &reports[1..] {
        assert_eq!(r.best.f_val.to_bits(), reports[0].best.f_val.to_bits());
        assert_eq!(r.best.x.len(), reports[0].best.x.len());
        for (a, b) in r.best.x.iter().zip(reports[0].best.x.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(r.basins.len(), reports[0].basins.len());
        assert_eq!(r.total_f_evals, reports[0].total_f_evals);
    }

    // Verify _R_CHECK_LIMIT_CORES_ guard
    std::env::set_var("_R_CHECK_LIMIT_CORES_", "true");
    assert!(resolve_worker_threads(8, true) <= 2);
    std::env::remove_var("_R_CHECK_LIMIT_CORES_");
    assert_eq!(resolve_worker_threads(8, false), 1);
}

#[test]
fn test_xgrad_euclidean_ad_and_c_abi_to_rtr_cg() {
    let gr = Grassmann::new(6, 2).unwrap();
    let mut x0 = vec![0.0; 12];
    gr.base_point(&mut x0).unwrap();

    let mut ad = EuclideanAdAdapter {
        eval_fg_fn: |x: &[f64], eg: &mut [f64]| -> Result<f64, EvalError> {
            let mut f = 0.0;
            for (i, &xi) in x.iter().enumerate() {
                let w = 1.0 + 0.3 * (i as f64);
                let t = 0.2;
                f += 0.5 * w * (xi - t) * (xi - t);
                eg[i] = w * (xi - t);
            }
            Ok(f)
        },
        eval_ehvp_fn: |_x: &[f64], v: &[f64], hv: &mut [f64]| -> Result<(), EvalError> {
            for (i, &vi) in v.iter().enumerate() {
                hv[i] = (1.0 + 0.3 * (i as f64)) * vi;
            }
            Ok(())
        },
    };
    let opts = RiemannianSolverOptions {
        method: SolverMethod::RTrCg,
        grad_tol: 1e-10,
        max_iters: 100,
        ..Default::default()
    };
    let rep = minimize_rtr_cg(&gr, &mut ad, &x0, &opts);
    assert!(rep.status.is_converged() && rep.rgrad_norm < 1e-10);

    // Also test XGradCAbiAdapter over SpdBuresWasserstein(3)
    unsafe extern "C" fn c_fg(
        _ud: *mut c_void,
        x: *const f64,
        f_out: *mut f64,
        g_out: *mut f64,
    ) -> i32 {
        let xs = unsafe { slice::from_raw_parts(x, 9) };
        let gs = unsafe { slice::from_raw_parts_mut(g_out, 9) };
        let mut f = 0.0;
        for i in 0..9 {
            let target = if i % 4 == 0 { 2.0 } else { 0.1 };
            let d = xs[i] - target;
            f += 0.5 * d * d;
            gs[i] = d;
        }
        unsafe { *f_out = f };
        XMANIFOLD_EVAL_OK
    }
    unsafe extern "C" fn c_ehvp(
        _ud: *mut c_void,
        _x: *const f64,
        v: *const f64,
        hv_out: *mut f64,
    ) -> i32 {
        let vs = unsafe { slice::from_raw_parts(v, 9) };
        let hs = unsafe { slice::from_raw_parts_mut(hv_out, 9) };
        hs.copy_from_slice(vs);
        XMANIFOLD_EVAL_OK
    }

    let bw = SpdBuresWasserstein::new(3).unwrap();
    let mut x0_bw = vec![0.0; 9];
    bw.base_point(&mut x0_bw).unwrap();
    let mut c_ad = XGradCAbiAdapter {
        dim: 9,
        userdata: core::ptr::null_mut(),
        eval_fg: c_fg,
        eval_ehvp: Some(c_ehvp),
    };
    let rep_bw = minimize_rtr_cg(&bw, &mut c_ad, &x0_bw, &opts);
    assert!(rep_bw.status.is_converged() && rep_bw.rgrad_norm < 1e-10);
}

#[test]
fn test_xsolver_abi_box_dyntriv_conjugate_and_multi_recenter() {
    // Projected L-BFGS-B / Barzilai-Borwein box solver implementing XSolverAbiV1
    unsafe extern "C" fn mock_init_opts(opts: *mut XSolverOptionsV1) -> i32 {
        if opts.is_null() {
            return -1;
        }
        let o = unsafe { &mut *opts };
        o.grad_tol = 1e-8;
        o.max_iter = 200;
        o.max_evals = 2000;
        0
    }

    unsafe extern "C" fn mock_box_minimize(
        obj: *const XSolverObjectiveV1,
        x0: *const f64,
        lower: *const f64,
        upper: *const f64,
        opts: *const XSolverOptionsV1,
        x_out: *mut f64,
        g_out: *mut f64,
        res_out: *mut XSolverResultV1,
    ) -> i32 {
        let obj = unsafe { &*obj };
        let opts = unsafe { &*opts };
        let d = obj.dim;
        let eval_fg = obj.eval_fg.unwrap();
        let lb = unsafe { slice::from_raw_parts(lower, d) };
        let ub = unsafe { slice::from_raw_parts(upper, d) };
        let mut x = unsafe { slice::from_raw_parts(x0, d) }.to_vec();
        let mut g = vec![0.0; d];
        let mut f = 0.0;
        let mut fe = 0usize;
        let mut ge = 0usize;
        if unsafe { eval_fg(obj.userdata, x.as_ptr(), &mut f, g.as_mut_ptr()) } != 0 {
            return -1;
        }
        fe += 1;
        ge += 1;

        let mut alpha = 0.25_f64;
        let mut iters = 0usize;
        let mut prev_x: Option<Vec<f64>> = None;
        let mut prev_g: Option<Vec<f64>> = None;

        for it in 0..opts.max_iter {
            if fe >= opts.max_evals {
                break;
            }
            // Projected gradient norm
            let mut pgn2 = 0.0;
            for i in 0..d {
                let xc = (x[i] - g[i]).clamp(lb[i], ub[i]) - x[i];
                pgn2 += xc * xc;
            }
            if pgn2.sqrt() <= opts.grad_tol {
                break;
            }
            iters = it + 1;
            if let (Some(px), Some(pg)) = (&prev_x, &prev_g) {
                let mut ss = 0.0;
                let mut sy = 0.0;
                for i in 0..d {
                    let dx = x[i] - px[i];
                    let dy = g[i] - pg[i];
                    ss += dx * dx;
                    sy += dx * dy;
                }
                if sy > 1e-20 && ss > 0.0 {
                    alpha = (ss / sy).clamp(1e-6, 4.0);
                }
            }
            let mut x_cand = vec![0.0; d];
            let mut g_cand = vec![0.0; d];
            let mut f_cand = f;
            let mut a = alpha;
            let mut acc = false;
            for _ in 0..16 {
                for i in 0..d {
                    x_cand[i] = (x[i] - a * g[i]).clamp(lb[i], ub[i]);
                }
                if unsafe { eval_fg(obj.userdata, x_cand.as_ptr(), &mut f_cand, g_cand.as_mut_ptr()) }
                    == 0
                {
                    fe += 1;
                    ge += 1;
                    if f_cand <= f + 1e-12 * (1.0 + f.abs()) {
                        acc = true;
                        break;
                    }
                }
                a *= 0.5;
            }
            if !acc {
                break;
            }
            prev_x = Some(x);
            prev_g = Some(g);
            x = x_cand;
            g = g_cand;
            f = f_cand;
            alpha = (a * 1.5).min(2.0);
        }

        unsafe {
            slice::from_raw_parts_mut(x_out, d).copy_from_slice(&x);
            if !g_out.is_null() {
                slice::from_raw_parts_mut(g_out, d).copy_from_slice(&g);
            }
            let r = &mut *res_out;
            r.status = 1;
            r.f = f;
            r.f_evals = fe;
            r.g_evals = ge;
            r.iterations = iters;
        }
        0
    }

    let abi = XSolverAbiV1 {
        abi_version: XSOLVER_ABI_VERSION,
        struct_size: size_of::<XSolverAbiV1>() as u32,
        init_options: mock_init_opts,
        init_multistart_options: core::ptr::null(),
        minimize: mock_box_minimize,
        multistart: core::ptr::null(),
    };

    // SO(3) target 2.2 rad away (requires multiple outer box recenterings with tau = 0.8)
    let so3 = SpecialOrthogonal::new(3).unwrap();
    let mut o_base = vec![0.0; 9];
    so3.base_point(&mut o_base).unwrap();
    let mut s_targ = vec![0.0; 3];
    s_targ[0] = 1.5;
    s_targ[1] = -1.6;
    let mut sk = vec![0.0; 9];
    vec_to_skew_isometric(3, &s_targ, &mut sk).unwrap();
    let mut o_star = vec![0.0; 9];
    xmanifold::pade13_expm_so(3, &sk, &mut o_star).unwrap();

    struct SoDistObj {
        o_star: Vec<f64>,
    }
    impl RiemannianObjective for SoDistObj {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            let mut f = 0.0;
            for i in 0..9 {
                let d = x[i] - self.o_star[i];
                f += 0.5 * d * d;
                egrad_out[i] = d;
            }
            Ok(f)
        }
    }

    let mut obj = SoDistObj { o_star };
    let opts = RiemannianSolverOptions {
        dyntriv_tau: 0.8,
        grad_tol: 1e-8,
        max_iters: 600,
        max_evals: 6000,
        ..Default::default()
    };
    let rep = minimize_dyntriv_xsolver_abi(3, &mut obj, &abi, &o_base, &opts);
    assert!(
        rep.status.is_converged() && rep.rgrad_norm < 1e-8 && rep.recenters >= 2,
        "xsolver ABI DynTriv failed: status={:?} rgrad={} recenters={}",
        rep.status,
        rep.rgrad_norm,
        rep.recenters
    );
}
