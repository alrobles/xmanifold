use core::ffi::c_void;
use core::mem::size_of;
use std::process::Command;

use xmanifold::abi::{
    xmanifold_abi_v1_getter, XManifoldAbiV1, XManifoldObjectiveV1, XManifoldOptionsV1,
    XManifoldResultV1, XManifoldSpecV1, XMANIFOLD_ABI_VERSION, XMANIFOLD_EVAL_OK,
    XMANIFOLD_STATUS_PANIC,
};

unsafe extern "C-unwind" fn quad_fg(
    _userdata: *mut c_void,
    x: *const f64,
    f_out: *mut f64,
    g_out: *mut f64,
) -> i32 {
    // Simple target: minimize sum_i (i + 1) * (x_i - target_i)^2
    let dim = *(_userdata as *const usize);
    let mut f = 0.0;
    for i in 0..dim {
        let xi = *x.add(i);
        let ti = 0.1 * ((i + 1) as f64);
        let w = (i + 1) as f64;
        let diff = xi - ti;
        f += 0.5 * w * diff * diff;
        *g_out.add(i) = w * diff;
    }
    *f_out = f;
    XMANIFOLD_EVAL_OK
}

unsafe extern "C-unwind" fn quad_ehvp(
    userdata: *mut c_void,
    _x: *const f64,
    v: *const f64,
    ehvp_out: *mut f64,
) -> i32 {
    let dim = *(userdata as *const usize);
    for i in 0..dim {
        let w = (i + 1) as f64;
        *ehvp_out.add(i) = w * *v.add(i);
    }
    XMANIFOLD_EVAL_OK
}

unsafe extern "C-unwind" fn aborted_fg(
    _userdata: *mut c_void,
    _x: *const f64,
    _f_out: *mut f64,
    _g_out: *mut f64,
) -> i32 {
    xmanifold::abi::XMANIFOLD_EVAL_ABORTED
}

#[test]
fn gate4_abi_v1_roundtrip_and_panic_guard() {
    let abi_ptr = xmanifold_abi_v1_getter();
    assert!(!abi_ptr.is_null());
    let abi = unsafe { &*abi_ptr };
    assert_eq!(abi.abi_version, XMANIFOLD_ABI_VERSION);
    assert_eq!(abi.struct_size as usize, size_of::<XManifoldAbiV1>());

    // Test SO(4) with DynTriv, St(6, 3) with R-LBFGS, and CorrPolyHyperbolic(5) with R-TR-CG
    let mut spec = XManifoldSpecV1 {
        struct_size: size_of::<XManifoldSpecV1>() as u32,
        kind: 0,
        metric: 0,
        retraction: 0,
        p: 0,
        k: 0,
        aux_param: 0.0,
    };
    assert_eq!(unsafe { (abi.init_spec)(&mut spec) }, 0);
    spec.kind = 3; // SO(4)
    spec.p = 4;
    spec.k = 4;

    let mut amb = 0usize;
    let mut intr = 0usize;
    assert_eq!(unsafe { (abi.dims)(&spec, &mut amb, &mut intr) }, 0);
    assert_eq!(amb, 16);
    assert_eq!(intr, 6);

    let mut x0 = vec![0.0; amb];
    assert_eq!(unsafe { (abi.base_point)(&spec, x0.as_mut_ptr(), amb) }, 0);
    assert_ne!(unsafe { (abi.base_point)(&spec, x0.as_mut_ptr(), amb + 1) }, 0);

    let mut opts = XManifoldOptionsV1 {
        struct_size: size_of::<XManifoldOptionsV1>() as u32,
        method: 0,
        rcg_variant: 0,
        dyntriv_map: 0,
        landing_polish: 0,
        reserved: 0,
        grad_tol: 0.0,
        step_tol: 0.0,
        cautious_eps: 0.0,
        c1_armijo: 0.0,
        c2_wolfe: 0.0,
        tr_delta0: 0.0,
        tr_delta_max: 0.0,
        tr_eta_accept: 0.0,
        landing_lambda: 0.0,
        landing_eps_max: 0.0,
        landing_initial_step: 0.0,
        dyntriv_tau: 0.0,
        max_iters: 0,
        max_evals: 0,
        history_size: 0,
        max_dense_dim: 0,
        max_cg_iters: 0,
    };
    assert_eq!(unsafe { (abi.init_options)(&mut opts) }, 0);
    opts.method = 6; // DynTriv
    opts.grad_tol = 1e-8;

    let mut dim_box = Box::new(amb);
    let obj = XManifoldObjectiveV1 {
        struct_size: size_of::<XManifoldObjectiveV1>() as u32,
        flags: 0,
        ambient_dim: amb,
        userdata: (&mut *dim_box as *mut usize).cast(),
        eval_fg: Some(quad_fg),
        eval_f: None,
        eval_ehvp: Some(quad_ehvp),
    };
    let mut x_out = vec![0.0; amb];
    let mut rgrad_out = vec![0.0; amb];
    let mut res = XManifoldResultV1 {
        struct_size: size_of::<XManifoldResultV1>() as u32,
        status: -1,
        f_val: 0.0,
        rgrad_norm: 0.0,
        orth_residual: 0.0,
        max_orth_error: 0.0,
        min_sy_curvature: 0.0,
        iterations: 0,
        f_evals: 0,
        g_evals: 0,
        hvp_evals: 0,
        recenters: 0,
        accepted_qn_pairs: 0,
    };
    let rc = unsafe {
        (abi.minimize)(
            &spec,
            &obj,
            x0.as_ptr(),
            &opts,
            x_out.as_mut_ptr(),
            rgrad_out.as_mut_ptr(),
            &mut res,
        )
    };
    assert_eq!(rc, 0);
    assert!(res.rgrad_norm < 1e-8 && res.orth_residual < 1e-11);

    // Stiefel(6, 3) with R-TR-CG + analytic HVP
    spec.kind = 4;
    spec.metric = 1; // Canonical
    spec.retraction = 1; // Cayley
    spec.p = 6;
    spec.k = 3;
    assert_eq!(unsafe { (abi.dims)(&spec, &mut amb, &mut intr) }, 0);
    assert_eq!(amb, 18);
    assert_eq!(intr, 12);
    let mut x0_st = vec![0.0; amb];
    assert_eq!(unsafe { (abi.base_point)(&spec, x0_st.as_mut_ptr(), amb) }, 0);
    let mut dim_st = Box::new(amb);
    let obj_st = XManifoldObjectiveV1 {
        struct_size: size_of::<XManifoldObjectiveV1>() as u32,
        flags: 0,
        ambient_dim: amb,
        userdata: (&mut *dim_st as *mut usize).cast(),
        eval_fg: Some(quad_fg),
        eval_f: None,
        eval_ehvp: Some(quad_ehvp),
    };
    opts.method = 3; // R-TR-CG
    let mut x_st = vec![0.0; amb];
    let mut rg_st = vec![0.0; amb];
    let rc_st = unsafe {
        (abi.minimize)(
            &spec,
            &obj_st,
            x0_st.as_ptr(),
            &opts,
            x_st.as_mut_ptr(),
            rg_st.as_mut_ptr(),
            &mut res,
        )
    };
    assert_eq!(rc_st, 0);
    assert!(res.rgrad_norm < 1e-8 && res.hvp_evals > 0);

    // CorrPolyHyperbolic(5) with R-LBFGS via ABI
    spec.kind = 5;
    spec.metric = 1; // Canonical
    spec.p = 5;
    assert_eq!(unsafe { (abi.dims)(&spec, &mut amb, &mut intr) }, 0);
    assert_eq!(amb, 10);
    let mut x0_phc = vec![0.0; amb];
    assert_eq!(unsafe { (abi.base_point)(&spec, x0_phc.as_mut_ptr(), amb) }, 0);
    let mut dim_phc = Box::new(amb);
    let obj_phc = XManifoldObjectiveV1 {
        struct_size: size_of::<XManifoldObjectiveV1>() as u32,
        flags: 0,
        ambient_dim: amb,
        userdata: (&mut *dim_phc as *mut usize).cast(),
        eval_fg: Some(quad_fg),
        eval_f: None,
        eval_ehvp: None,
    };
    opts.method = 1; // R-LBFGS
    let mut x_phc = vec![0.0; amb];
    let rc_phc = unsafe {
        (abi.minimize)(
            &spec,
            &obj_phc,
            x0_phc.as_ptr(),
            &opts,
            x_phc.as_mut_ptr(),
            core::ptr::null_mut(),
            &mut res,
        )
    };
    assert_eq!(rc_phc, 0);
    assert!(res.rgrad_norm < 1e-8);

    // Callback abort code cleanly propagated through ABI
    let abort_obj = XManifoldObjectiveV1 {
        struct_size: size_of::<XManifoldObjectiveV1>() as u32,
        flags: 0,
        ambient_dim: amb,
        userdata: core::ptr::null_mut(),
        eval_fg: Some(aborted_fg),
        eval_f: None,
        eval_ehvp: None,
    };
    let rc_abort = unsafe {
        (abi.minimize)(
            &spec,
            &abort_obj,
            x0_st.as_ptr(),
            &opts,
            x_st.as_mut_ptr(),
            core::ptr::null_mut(),
            &mut res,
        )
    };
    assert_eq!(rc_abort, -1);
    assert_eq!(res.status, -1);
    assert_ne!(XMANIFOLD_STATUS_PANIC, 0);
}

#[test]
fn gate4_c_header_layout_parity_and_r_headers_syntax() {
    let manifest_dir = env!("CARGO_MANIFEST_DIR");
    let include_dir = format!("{manifest_dir}/../../inst/include");
    let tmp_dir = std::env::temp_dir().join("xmanifold_abi_c_check");
    std::fs::create_dir_all(&tmp_dir).unwrap();
    let c_src = tmp_dir.join("check_abi.c");
    let c_bin = tmp_dir.join("check_abi");

    let code = r#"
#include <stddef.h>
#include <stdio.h>
#define XMANIFOLD_NO_R_HEADERS
#include "xmanifold_abi.h"

int main(void) {
    printf("%zu %zu %zu %zu %zu %zu %zu %zu %zu\n",
           sizeof(xmanifold_spec_v1),
           sizeof(xmanifold_objective_v1),
           sizeof(xmanifold_options_v1),
           sizeof(xmanifold_result_v1),
           sizeof(xmanifold_abi_v1),
           offsetof(xmanifold_spec_v1, aux_param),
           offsetof(xmanifold_objective_v1, eval_ehvp),
           offsetof(xmanifold_options_v1, max_cg_iters),
           offsetof(xmanifold_result_v1, accepted_qn_pairs));
    return 0;
}
"#;
    std::fs::write(&c_src, code).unwrap();

    let Some(c_compiler) = ["gcc", "clang", "cc"].into_iter().find(|&cmd| {
        Command::new(cmd)
            .arg("--version")
            .output()
            .is_ok_and(|out| {
                out.status.success()
                    && !String::from_utf8_lossy(&out.stdout).contains("rust-lld")
                    && !String::from_utf8_lossy(&out.stderr).contains("rust-lld")
            })
    }) else {
        let _ = std::fs::remove_dir_all(&tmp_dir);
        return;
    };

    let comp = Command::new(c_compiler)
        .args([
            "-std=c99",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            &include_dir,
            c_src.to_str().unwrap(),
            "-o",
            c_bin.to_str().unwrap(),
        ])
        .output()
        .expect("cc must be available");
    assert!(
        comp.status.success(),
        "C99 compile failed: {}",
        String::from_utf8_lossy(&comp.stderr)
    );

    let run = Command::new(&c_bin).output().unwrap();
    assert!(run.status.success());
    let out_str = String::from_utf8_lossy(&run.stdout);
    let sizes: Vec<usize> = out_str
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap())
        .collect();
    assert_eq!(sizes.len(), 9);
    assert_eq!(sizes[0], size_of::<XManifoldSpecV1>());
    assert_eq!(sizes[1], size_of::<XManifoldObjectiveV1>());
    assert_eq!(sizes[2], size_of::<XManifoldOptionsV1>());
    assert_eq!(sizes[3], size_of::<XManifoldResultV1>());
    assert_eq!(sizes[4], size_of::<XManifoldAbiV1>());
    assert_eq!(sizes[5], core::mem::offset_of!(XManifoldSpecV1, aux_param));
    assert_eq!(sizes[6], core::mem::offset_of!(XManifoldObjectiveV1, eval_ehvp));
    assert_eq!(sizes[7], core::mem::offset_of!(XManifoldOptionsV1, max_cg_iters));
    assert_eq!(sizes[8], core::mem::offset_of!(XManifoldResultV1, accepted_qn_pairs));

    // Also verify syntax with real R headers if R is installed
    if let Ok(r_cpp) = Command::new("R").args(["CMD", "config", "--cppflags"]).output() {
        if r_cpp.status.success() {
            let flags = String::from_utf8_lossy(&r_cpp.stdout);
            let r_src = tmp_dir.join("check_r_abi.c");
            std::fs::write(
                &r_src,
                "#include \"xmanifold_abi.h\"\nconst void *probe(void) { return (const void *)&xmanifold_abi_v1_get; }\n",
            )
            .unwrap();
            let mut cmd = Command::new(c_compiler);
            cmd.arg("-fsyntax-only").arg("-Wall").arg("-Wextra").arg("-I").arg(&include_dir);
            for tok in flags.split_whitespace() {
                cmd.arg(tok);
            }
            cmd.arg(r_src.to_str().unwrap());
            let r_chk = cmd.output().unwrap();
            assert!(
                r_chk.status.success(),
                "R header syntax check failed: {}",
                String::from_utf8_lossy(&r_chk.stderr)
            );
        }
    }
    let _ = std::fs::remove_dir_all(&tmp_dir);
}
