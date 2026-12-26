//! Self-test exercising `R_GetCCallable("xmanifold", "xmanifold_abi_v1")`.

use core::ffi::c_void;
use core::mem::size_of;

use crate::abi::{
    AbiGetter, R_GetCCallable, XManifoldObjectiveV1, XManifoldOptionsV1, XManifoldResultV1,
    XManifoldSpecV1, XMANIFOLD_EVAL_OK,
};

unsafe extern "C-unwind" fn so3_target_fg(
    _ud: *mut c_void,
    x: *const f64,
    f_out: *mut f64,
    egrad_out: *mut f64,
) -> i32 {
    // Minimize ||X - I_3||_F^2 on SO(3)
    let xs = core::slice::from_raw_parts(x, 9);
    let gs = core::slice::from_raw_parts_mut(egrad_out, 9);
    let mut sum = 0.0;
    for col in 0..3 {
        for row in 0..3 {
            let idx = col * 3 + row;
            let target = if row == col { 1.0 } else { 0.0 };
            let diff = xs[idx] - target;
            sum += diff * diff;
            gs[idx] = 2.0 * diff;
        }
    }
    *f_out = sum;
    XMANIFOLD_EVAL_OK
}

unsafe extern "C-unwind" fn panicking_fg(
    _ud: *mut c_void,
    _x: *const f64,
    _f_out: *mut f64,
    _egrad_out: *mut f64,
) -> i32 {
    panic!("intentional xmanifold ABI panic test");
}

pub fn selftest(test_mode: i32) -> savvy::Result<Vec<f64>> {
    let f = unsafe { R_GetCCallable(c"xmanifold".as_ptr(), c"xmanifold_abi_v1".as_ptr()) };
    let f = f.ok_or_else(|| savvy::Error::new("xmanifold_abi_v1 is not registered"))?;
    let getter: AbiGetter =
        unsafe { core::mem::transmute::<unsafe extern "C" fn() -> *mut c_void, AbiGetter>(f) };
    let abi_ptr = getter();
    if abi_ptr.is_null() {
        return Err(savvy::Error::new("xmanifold_abi_v1 getter returned NULL"));
    }
    let abi = unsafe { &*abi_ptr };

    if test_mode == 1 {
        let rc_null = unsafe {
            (abi.minimize)(
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
                core::ptr::null_mut(),
            )
        };
        return Ok(vec![
            abi.abi_version as f64,
            abi.struct_size as f64,
            rc_null as f64,
        ]);
    }

    let mut spec: XManifoldSpecV1 = unsafe { core::mem::zeroed() };
    spec.struct_size = size_of::<XManifoldSpecV1>() as u32;
    if unsafe { (abi.init_spec)(&mut spec) } != 0 {
        return Err(savvy::Error::new("init_spec failed"));
    }
    spec.kind = 3;
    spec.p = 3;
    spec.k = 3;

    let mut opts: XManifoldOptionsV1 = unsafe { core::mem::zeroed() };
    opts.struct_size = size_of::<XManifoldOptionsV1>() as u32;
    if unsafe { (abi.init_options)(&mut opts) } != 0 {
        return Err(savvy::Error::new("init_options failed"));
    }
    opts.method = 1; // R-LBFGS

    if test_mode == 2 {
        let obj = XManifoldObjectiveV1 {
            struct_size: size_of::<XManifoldObjectiveV1>() as u32,
            flags: 0,
            ambient_dim: 9,
            userdata: core::ptr::null_mut(),
            eval_fg: Some(panicking_fg),
            eval_f: None,
            eval_ehvp: None,
        };
        let x0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        let mut x_out = [0.0; 9];
        let mut res: XManifoldResultV1 = unsafe { core::mem::zeroed() };
        res.struct_size = size_of::<XManifoldResultV1>() as u32;
        let rc = unsafe {
            (abi.minimize)(
                &spec,
                &obj,
                x0.as_ptr(),
                &opts,
                x_out.as_mut_ptr(),
                core::ptr::null_mut(),
                &mut res,
            )
        };
        return Ok(vec![
            abi.abi_version as f64,
            abi.struct_size as f64,
            rc as f64,
            res.status as f64,
        ]);
    }

    let obj = XManifoldObjectiveV1 {
        struct_size: size_of::<XManifoldObjectiveV1>() as u32,
        flags: 0,
        ambient_dim: 9,
        userdata: core::ptr::null_mut(),
        eval_fg: Some(so3_target_fg),
        eval_f: None,
        eval_ehvp: None,
    };
    // 120-degree rotation around x-axis: [[1,0,0],[0,-0.5,s],[0,-s,-0.5]]
    let s = 0.866_025_403_784_438_6;
    let x0 = [1.0, 0.0, 0.0, 0.0, -0.5, -s, 0.0, s, -0.5];
    let mut x_out = [0.0; 9];
    let mut rgrad_out = [0.0; 9];
    let mut res: XManifoldResultV1 = unsafe { core::mem::zeroed() };
    res.struct_size = size_of::<XManifoldResultV1>() as u32;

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

    Ok(vec![
        abi.abi_version as f64,
        abi.struct_size as f64,
        rc as f64,
        res.f_val,
        res.rgrad_norm,
        res.orth_residual,
        res.iterations as f64,
    ])
}
