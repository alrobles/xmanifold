//! Versioned C ABI (`xmanifold_abi_v1`) implementation with `catch_unwind -> -99`.

use core::ffi::c_void;
use core::mem::size_of;
use core::slice;
use std::panic::{catch_unwind, AssertUnwindSafe};

use xmanifold_core::{
    minimize_riemannian, minimize_riemannian_hvp, CorrArchakovHansen, CorrPolyHyperbolic,
    Euclidean, EvalError, FisherRaoSimplex, Grassmann, HemisphereProduct, LorentzHyperbolic,
    Manifold, ManifoldBlock, MetricKind, Oblique, RCgVariant, RetractionKind,
    RiemannianHvpObjective, RiemannianObjective, RiemannianSolverOptions, SolveStatus,
    SolverMethod, SpdBuresWasserstein, SpdLogCholesky, SpecialOrthogonal, Sphere, Stiefel,
    TrivializationMap,
};

pub const XMANIFOLD_ABI_VERSION: u32 = 1;
pub const XMANIFOLD_STATUS_PANIC: i32 = -99;

pub const XMANIFOLD_EVAL_OK: i32 = 0;
#[allow(dead_code)]
pub const XMANIFOLD_EVAL_NONFINITE: i32 = 1;
pub const XMANIFOLD_EVAL_DOMAIN: i32 = 2;
pub const XMANIFOLD_EVAL_ABORTED: i32 = -9;

pub type EvalFgFn =
    unsafe extern "C-unwind" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> i32;
pub type EvalFFn = unsafe extern "C-unwind" fn(*mut c_void, *const f64, *mut f64) -> i32;
pub type EvalEhvpFn =
    unsafe extern "C-unwind" fn(*mut c_void, *const f64, *const f64, *mut f64) -> i32;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XManifoldSpecV1 {
    pub struct_size: u32,
    pub kind: i32,
    pub metric: i32,
    pub retraction: i32,
    pub p: usize,
    pub k: usize,
    pub aux_param: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XManifoldObjectiveV1 {
    pub struct_size: u32,
    pub flags: u32,
    pub ambient_dim: usize,
    pub userdata: *mut c_void,
    pub eval_fg: Option<EvalFgFn>,
    pub eval_f: Option<EvalFFn>,
    pub eval_ehvp: Option<EvalEhvpFn>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XManifoldOptionsV1 {
    pub struct_size: u32,
    pub method: i32,
    pub rcg_variant: i32,
    pub dyntriv_map: i32,
    pub landing_polish: i32,
    pub reserved: i32,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub cautious_eps: f64,
    pub c1_armijo: f64,
    pub c2_wolfe: f64,
    pub tr_delta0: f64,
    pub tr_delta_max: f64,
    pub tr_eta_accept: f64,
    pub landing_lambda: f64,
    pub landing_eps_max: f64,
    pub landing_initial_step: f64,
    pub dyntriv_tau: f64,
    pub max_iters: usize,
    pub max_evals: usize,
    pub history_size: usize,
    pub max_dense_dim: usize,
    pub max_cg_iters: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XManifoldResultV1 {
    pub struct_size: u32,
    pub status: i32,
    pub f_val: f64,
    pub rgrad_norm: f64,
    pub orth_residual: f64,
    pub max_orth_error: f64,
    pub min_sy_curvature: f64,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub recenters: usize,
    pub accepted_qn_pairs: usize,
}

#[repr(C)]
pub struct XManifoldAbiV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub init_spec: unsafe extern "C" fn(*mut XManifoldSpecV1) -> i32,
    pub init_options: unsafe extern "C" fn(*mut XManifoldOptionsV1) -> i32,
    pub dims: unsafe extern "C" fn(*const XManifoldSpecV1, *mut usize, *mut usize) -> i32,
    pub base_point: unsafe extern "C" fn(*const XManifoldSpecV1, *mut f64, usize) -> i32,
    pub project_point:
        unsafe extern "C" fn(*const XManifoldSpecV1, *const f64, *mut f64, usize) -> i32,
    pub egrad_to_rgrad: unsafe extern "C" fn(
        *const XManifoldSpecV1,
        *const f64,
        *const f64,
        *mut f64,
        usize,
    ) -> i32,
    pub retract: unsafe extern "C" fn(
        *const XManifoldSpecV1,
        *const f64,
        *const f64,
        *mut f64,
        usize,
    ) -> i32,
    pub weingarten_hvp: unsafe extern "C" fn(
        *const XManifoldSpecV1,
        *const f64,
        *const f64,
        *const f64,
        *const f64,
        *mut f64,
        usize,
    ) -> i32,
    pub minimize: unsafe extern "C" fn(
        *const XManifoldSpecV1,
        *const XManifoldObjectiveV1,
        *const f64,
        *const XManifoldOptionsV1,
        *mut f64,
        *mut f64,
        *mut XManifoldResultV1,
    ) -> i32,
}

fn guard_ffi(f: impl FnOnce() -> i32) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(code) => code,
        Err(_) => XMANIFOLD_STATUS_PANIC,
    }
}

fn decode_metric(m: i32) -> Result<MetricKind, i32> {
    match m {
        0 => Ok(MetricKind::Euclidean),
        1 => Ok(MetricKind::Canonical),
        _ => Err(SolveStatus::InvalidInput.code()),
    }
}

fn decode_retract(r: i32) -> Result<RetractionKind, i32> {
    match r {
        0 => Ok(RetractionKind::Exp),
        1 => Ok(RetractionKind::Cayley),
        2 => Ok(RetractionKind::QrPosDiag),
        3 => Ok(RetractionKind::Polar),
        4 => Ok(RetractionKind::Normalized),
        _ => Err(SolveStatus::InvalidInput.code()),
    }
}

fn build_block(spec: &XManifoldSpecV1) -> Result<ManifoldBlock, i32> {
    if (spec.struct_size as usize) < size_of::<XManifoldSpecV1>() || spec.aux_param.is_nan() {
        return Err(SolveStatus::InvalidInput.code());
    }
    let metric = decode_metric(spec.metric)?;
    let ret = decode_retract(spec.retraction)?;
    let err_map = |_| SolveStatus::InvalidInput.code();
    match spec.kind {
        0 => Ok(ManifoldBlock::Euclidean(Euclidean::new(spec.p).map_err(err_map)?)),
        1 => Ok(ManifoldBlock::Sphere(
            Sphere::with_retraction(spec.p, ret).map_err(err_map)?,
        )),
        2 => Ok(ManifoldBlock::Oblique(
            Oblique::new(spec.p, spec.k).map_err(err_map)?,
        )),
        3 => Ok(ManifoldBlock::SpecialOrthogonal(
            SpecialOrthogonal::with_retraction(spec.p, ret).map_err(err_map)?,
        )),
        4 => Ok(ManifoldBlock::Stiefel(
            Stiefel::new(spec.p, spec.k, metric, ret).map_err(err_map)?,
        )),
        5 => Ok(ManifoldBlock::CorrPolyHyperbolic(
            CorrPolyHyperbolic::with_metric(spec.p, metric).map_err(err_map)?,
        )),
        6 => {
            if spec.aux_param > 0.0 {
                Ok(ManifoldBlock::HemisphereProduct(
                    HemisphereProduct::with_eps_diag(spec.p, ret, spec.aux_param)
                        .map_err(err_map)?,
                ))
            } else {
                Ok(ManifoldBlock::HemisphereProduct(
                    HemisphereProduct::with_retraction(spec.p, ret).map_err(err_map)?,
                ))
            }
        }
        7 => Ok(ManifoldBlock::CorrArchakovHansen(
            CorrArchakovHansen::new(spec.p).map_err(err_map)?,
        )),
        8 => Ok(ManifoldBlock::SpdLogCholesky(
            SpdLogCholesky::new(spec.p).map_err(err_map)?,
        )),
        9 => Ok(ManifoldBlock::Grassmann(
            Grassmann::with_retraction(spec.p, spec.k, ret).map_err(err_map)?,
        )),
        10 => Ok(ManifoldBlock::SpdBuresWasserstein(
            SpdBuresWasserstein::with_retraction(spec.p, ret).map_err(err_map)?,
        )),
        11 => Ok(ManifoldBlock::FisherRaoSimplex(
            if spec.aux_param > 0.0 {
                FisherRaoSimplex::with_options(spec.p, ret, spec.aux_param).map_err(err_map)?
            } else {
                FisherRaoSimplex::new(spec.p).map_err(err_map)?
            },
        )),
        12 => Ok(ManifoldBlock::LorentzHyperbolic(
            if spec.aux_param > 1.0 {
                LorentzHyperbolic::with_options(spec.p, ret, spec.aux_param).map_err(err_map)?
            } else {
                LorentzHyperbolic::new(spec.p).map_err(err_map)?
            },
        )),
        _ => Err(SolveStatus::InvalidInput.code()),
    }
}

fn decode_options(raw: &XManifoldOptionsV1) -> Result<RiemannianSolverOptions, i32> {
    if (raw.struct_size as usize) < size_of::<XManifoldOptionsV1>() {
        return Err(SolveStatus::InvalidInput.code());
    }
    let method = match raw.method {
        0 => SolverMethod::Auto,
        1 => SolverMethod::RLbfgs,
        2 => SolverMethod::RBfgsHz,
        3 => SolverMethod::RTrCg,
        4 => SolverMethod::RCg,
        5 => SolverMethod::Landing,
        6 => SolverMethod::DynTriv,
        7 => SolverMethod::RAdam,
        8 => SolverMethod::RAmsGrad,
        _ => return Err(SolveStatus::InvalidInput.code()),
    };
    let rcg_variant = match raw.rcg_variant {
        0 => RCgVariant::HagerZhang,
        1 => RCgVariant::DaiYuan,
        _ => return Err(SolveStatus::InvalidInput.code()),
    };
    let dyntriv_map = match raw.dyntriv_map {
        0 => TrivializationMap::Exp,
        1 => TrivializationMap::Cayley,
        _ => return Err(SolveStatus::InvalidInput.code()),
    };
    let opts = RiemannianSolverOptions {
        method,
        grad_tol: raw.grad_tol,
        step_tol: raw.step_tol,
        max_iters: raw.max_iters,
        max_evals: raw.max_evals,
        history_size: raw.history_size,
        max_dense_dim: raw.max_dense_dim,
        cautious_eps: raw.cautious_eps,
        c1_armijo: raw.c1_armijo,
        c2_wolfe: raw.c2_wolfe,
        tr_delta0: raw.tr_delta0,
        tr_delta_max: raw.tr_delta_max,
        tr_eta_accept: raw.tr_eta_accept,
        max_cg_iters: raw.max_cg_iters,
        rcg_variant,
        landing_lambda: raw.landing_lambda,
        landing_eps_max: raw.landing_eps_max,
        landing_initial_step: raw.landing_initial_step,
        landing_polish: raw.landing_polish != 0,
        dyntriv_tau: raw.dyntriv_tau,
        dyntriv_map,
        retraction_override: None,
    };
    if opts.validate() {
        Ok(opts)
    } else {
        Err(SolveStatus::InvalidInput.code())
    }
}

struct CObjAdapter {
    dim: usize,
    userdata: *mut c_void,
    eval_fg: EvalFgFn,
    eval_f: Option<EvalFFn>,
    eval_ehvp: Option<EvalEhvpFn>,
}

fn map_eval_code(code: i32) -> EvalError {
    match code {
        XMANIFOLD_EVAL_ABORTED => EvalError::CallbackAborted,
        XMANIFOLD_EVAL_DOMAIN => EvalError::DomainError,
        _ => EvalError::NonFinite,
    }
}

impl RiemannianObjective for CObjAdapter {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        if x.len() != self.dim || egrad_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        let mut f_val = 0.0;
        let code = unsafe { (self.eval_fg)(self.userdata, x.as_ptr(), &mut f_val, egrad_out.as_mut_ptr()) };
        if code == XMANIFOLD_EVAL_OK {
            Ok(f_val)
        } else {
            Err(map_eval_code(code))
        }
    }

    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        if let Some(ef) = self.eval_f {
            if x.len() != self.dim {
                return Err(EvalError::DomainError);
            }
            let mut f_val = 0.0;
            let code = unsafe { ef(self.userdata, x.as_ptr(), &mut f_val) };
            if code == XMANIFOLD_EVAL_OK {
                Ok(f_val)
            } else {
                Err(map_eval_code(code))
            }
        } else {
            let mut tmp = vec![0.0; self.dim];
            self.eval_cost_egrad(x, &mut tmp)
        }
    }
}

impl RiemannianHvpObjective for CObjAdapter {
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let Some(ehvp_fn) = self.eval_ehvp else {
            return Err(EvalError::DomainError);
        };
        if x.len() != self.dim || v.len() != self.dim || ehvp_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        let code = unsafe { ehvp_fn(self.userdata, x.as_ptr(), v.as_ptr(), ehvp_out.as_mut_ptr()) };
        if code == XMANIFOLD_EVAL_OK {
            Ok(())
        } else {
            Err(map_eval_code(code))
        }
    }
}

unsafe extern "C" fn abi_init_spec(spec_out: *mut XManifoldSpecV1) -> i32 {
    guard_ffi(|| {
        if spec_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let s = unsafe { &mut *spec_out };
        if (s.struct_size as usize) < size_of::<XManifoldSpecV1>() {
            return SolveStatus::InvalidInput.code();
        }
        s.kind = 3;
        s.metric = 0;
        s.retraction = 0;
        s.p = 3;
        s.k = 3;
        s.aux_param = 0.0;
        0
    })
}

unsafe extern "C" fn abi_init_options(opts_out: *mut XManifoldOptionsV1) -> i32 {
    guard_ffi(|| {
        if opts_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let o = unsafe { &mut *opts_out };
        if (o.struct_size as usize) < size_of::<XManifoldOptionsV1>() {
            return SolveStatus::InvalidInput.code();
        }
        let def = RiemannianSolverOptions::default();
        o.method = def.method as i32;
        o.rcg_variant = def.rcg_variant as i32;
        o.dyntriv_map = def.dyntriv_map as i32;
        o.landing_polish = i32::from(def.landing_polish);
        o.reserved = 0;
        o.grad_tol = def.grad_tol;
        o.step_tol = def.step_tol;
        o.cautious_eps = def.cautious_eps;
        o.c1_armijo = def.c1_armijo;
        o.c2_wolfe = def.c2_wolfe;
        o.tr_delta0 = def.tr_delta0;
        o.tr_delta_max = def.tr_delta_max;
        o.tr_eta_accept = def.tr_eta_accept;
        o.landing_lambda = def.landing_lambda;
        o.landing_eps_max = def.landing_eps_max;
        o.landing_initial_step = def.landing_initial_step;
        o.dyntriv_tau = def.dyntriv_tau;
        o.max_iters = def.max_iters;
        o.max_evals = def.max_evals;
        o.history_size = def.history_size;
        o.max_dense_dim = def.max_dense_dim;
        o.max_cg_iters = def.max_cg_iters;
        0
    })
}

unsafe extern "C" fn abi_dims(
    spec: *const XManifoldSpecV1,
    ambient_out: *mut usize,
    intrinsic_out: *mut usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        if !ambient_out.is_null() {
            unsafe { *ambient_out = block.ambient_dim() };
        }
        if !intrinsic_out.is_null() {
            unsafe { *intrinsic_out = block.intrinsic_dim() };
        }
        0
    })
}

unsafe extern "C" fn abi_base_point(
    spec: *const XManifoldSpecV1,
    x_out: *mut f64,
    n_amb: usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null() || x_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let n = block.ambient_dim();
        if n_amb != n {
            return SolveStatus::InvalidInput.code();
        }
        let out = unsafe { slice::from_raw_parts_mut(x_out, n) };
        match block.base_point(out) {
            Ok(()) => 0,
            Err(_) => SolveStatus::ManifoldFailed.code(),
        }
    })
}

unsafe extern "C" fn abi_project_point(
    spec: *const XManifoldSpecV1,
    x: *const f64,
    x_out: *mut f64,
    n_amb: usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null() || x.is_null() || x_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let n = block.ambient_dim();
        if n_amb != n {
            return SolveStatus::InvalidInput.code();
        }
        let xs = unsafe { slice::from_raw_parts(x, n) };
        let out = unsafe { slice::from_raw_parts_mut(x_out, n) };
        match block.project_point(xs, out) {
            Ok(()) => 0,
            Err(_) => SolveStatus::ManifoldFailed.code(),
        }
    })
}

unsafe extern "C" fn abi_egrad_to_rgrad(
    spec: *const XManifoldSpecV1,
    x: *const f64,
    egrad: *const f64,
    rgrad_out: *mut f64,
    n_amb: usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null() || x.is_null() || egrad.is_null() || rgrad_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let n = block.ambient_dim();
        if n_amb != n {
            return SolveStatus::InvalidInput.code();
        }
        let xs = unsafe { slice::from_raw_parts(x, n) };
        let eg = unsafe { slice::from_raw_parts(egrad, n) };
        let rg = unsafe { slice::from_raw_parts_mut(rgrad_out, n) };
        match block.egrad_to_rgrad(xs, eg, rg) {
            Ok(()) => 0,
            Err(_) => SolveStatus::ManifoldFailed.code(),
        }
    })
}

unsafe extern "C" fn abi_retract(
    spec: *const XManifoldSpecV1,
    x: *const f64,
    xi: *const f64,
    x_out: *mut f64,
    n_amb: usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null() || x.is_null() || xi.is_null() || x_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let n = block.ambient_dim();
        if n_amb != n {
            return SolveStatus::InvalidInput.code();
        }
        let xs = unsafe { slice::from_raw_parts(x, n) };
        let xis = unsafe { slice::from_raw_parts(xi, n) };
        let out = unsafe { slice::from_raw_parts_mut(x_out, n) };
        match block.retract(xs, xis, out) {
            Ok(()) => 0,
            Err(_) => SolveStatus::ManifoldFailed.code(),
        }
    })
}

unsafe extern "C" fn abi_weingarten_hvp(
    spec: *const XManifoldSpecV1,
    x: *const f64,
    egrad: *const f64,
    ehvp: *const f64,
    xi: *const f64,
    rhvp_out: *mut f64,
    n_amb: usize,
) -> i32 {
    guard_ffi(|| {
        if spec.is_null()
            || x.is_null()
            || egrad.is_null()
            || ehvp.is_null()
            || xi.is_null()
            || rhvp_out.is_null()
        {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let n = block.ambient_dim();
        if n_amb != n {
            return SolveStatus::InvalidInput.code();
        }
        let xs = unsafe { slice::from_raw_parts(x, n) };
        let eg = unsafe { slice::from_raw_parts(egrad, n) };
        let eh = unsafe { slice::from_raw_parts(ehvp, n) };
        let xis = unsafe { slice::from_raw_parts(xi, n) };
        let out = unsafe { slice::from_raw_parts_mut(rhvp_out, n) };
        match block.weingarten_hvp(xs, eg, eh, xis, out) {
            Ok(()) => 0,
            Err(_) => SolveStatus::ManifoldFailed.code(),
        }
    })
}

unsafe extern "C" fn abi_minimize(
    spec: *const XManifoldSpecV1,
    obj: *const XManifoldObjectiveV1,
    x0: *const f64,
    opts_raw: *const XManifoldOptionsV1,
    x_out: *mut f64,
    rgrad_out: *mut f64,
    res_out: *mut XManifoldResultV1,
) -> i32 {
    let rc = guard_ffi(|| {
        if spec.is_null() || obj.is_null() || x0.is_null() || x_out.is_null() {
            return SolveStatus::InvalidInput.code();
        }
        let block = match build_block(unsafe { &*spec }) {
            Ok(b) => b,
            Err(c) => return c,
        };
        let obj_ref = unsafe { &*obj };
        if (obj_ref.struct_size as usize) < size_of::<XManifoldObjectiveV1>() {
            return SolveStatus::InvalidInput.code();
        }
        let n = block.ambient_dim();
        if obj_ref.ambient_dim != n {
            return SolveStatus::InvalidInput.code();
        }
        let Some(eval_fg) = obj_ref.eval_fg else {
            return SolveStatus::InvalidInput.code();
        };
        let opts = if opts_raw.is_null() {
            RiemannianSolverOptions::default()
        } else {
            match decode_options(unsafe { &*opts_raw }) {
                Ok(o) => o,
                Err(c) => return c,
            }
        };
        if !res_out.is_null() {
            let r = unsafe { &*res_out };
            if (r.struct_size as usize) < size_of::<XManifoldResultV1>() {
                return SolveStatus::InvalidInput.code();
            }
        }

        let x0_slice = unsafe { slice::from_raw_parts(x0, n) };
        let mut adapter = CObjAdapter {
            dim: n,
            userdata: obj_ref.userdata,
            eval_fg,
            eval_f: obj_ref.eval_f,
            eval_ehvp: obj_ref.eval_ehvp,
        };

        let report = if obj_ref.eval_ehvp.is_some() && opts.method == SolverMethod::RTrCg {
            minimize_riemannian_hvp(&block, &mut adapter, x0_slice, &opts)
        } else {
            minimize_riemannian(&block, &mut adapter, x0_slice, &opts)
        };

        let x_dst = unsafe { slice::from_raw_parts_mut(x_out, n) };
        if report.x.len() == n {
            x_dst.copy_from_slice(&report.x);
        }
        if !rgrad_out.is_null() && report.rgrad.len() == n {
            let rg_dst = unsafe { slice::from_raw_parts_mut(rgrad_out, n) };
            rg_dst.copy_from_slice(&report.rgrad);
        }
        if !res_out.is_null() {
            let r = unsafe { &mut *res_out };
            r.status = report.status.code();
            r.f_val = report.f_val;
            r.rgrad_norm = report.rgrad_norm;
            r.orth_residual = report.orth_residual;
            r.max_orth_error = report.max_orth_error;
            r.min_sy_curvature = report.min_sy_curvature;
            r.iterations = report.iterations;
            r.f_evals = report.f_evals;
            r.g_evals = report.g_evals;
            r.hvp_evals = report.hvp_evals;
            r.recenters = report.recenters;
            r.accepted_qn_pairs = report.accepted_qn_pairs;
        }
        if report.status.is_converged() {
            0
        } else {
            report.status.code()
        }
    });
    if rc == XMANIFOLD_STATUS_PANIC && !res_out.is_null() {
        let r = unsafe { &mut *res_out };
        if (r.struct_size as usize) >= size_of::<XManifoldResultV1>() {
            r.status = XMANIFOLD_STATUS_PANIC;
        }
    }
    rc
}

static XMANIFOLD_ABI_V1_TABLE: XManifoldAbiV1 = XManifoldAbiV1 {
    abi_version: XMANIFOLD_ABI_VERSION,
    struct_size: size_of::<XManifoldAbiV1>() as u32,
    init_spec: abi_init_spec,
    init_options: abi_init_options,
    dims: abi_dims,
    base_point: abi_base_point,
    project_point: abi_project_point,
    egrad_to_rgrad: abi_egrad_to_rgrad,
    retract: abi_retract,
    weingarten_hvp: abi_weingarten_hvp,
    minimize: abi_minimize,
};

extern "C" fn xmanifold_abi_v1_getter() -> *const XManifoldAbiV1 {
    &XMANIFOLD_ABI_V1_TABLE
}

type DlFunc = Option<unsafe extern "C" fn() -> *mut c_void>;
pub(crate) type AbiGetter = extern "C" fn() -> *const XManifoldAbiV1;

extern "C" {
    fn R_RegisterCCallable(
        package: *const core::ffi::c_char,
        name: *const core::ffi::c_char,
        fptr: DlFunc,
    );
    pub(crate) fn R_GetCCallable(
        package: *const core::ffi::c_char,
        name: *const core::ffi::c_char,
    ) -> DlFunc;
}

/// Register `"xmanifold_abi_v1"` in R's C-callable table (called from `#[savvy_init]`).
pub fn register() {
    let getter: AbiGetter = xmanifold_abi_v1_getter;
    let fptr: DlFunc = unsafe { core::mem::transmute::<AbiGetter, DlFunc>(getter) };
    unsafe { R_RegisterCCallable(c"xmanifold".as_ptr(), c"xmanifold_abi_v1".as_ptr(), fptr) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guard_ffi_catches_panic_as_status_panic() {
        let code = guard_ffi(|| -> i32 {
            panic!("deliberate Rust panic inside FFI boundary");
        });
        assert_eq!(code, XMANIFOLD_STATUS_PANIC);
    }
}
