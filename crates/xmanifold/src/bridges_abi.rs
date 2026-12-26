//! Consumer C-ABI bridges for `xsolver_abi_v1` (box-bounded `DynamicTrivialization`)
//! and `xgrad`-style C `(eval_fg, eval_ehvp)` callbacks with zero Cargo coupling (`P9`).

use core::ffi::c_void;
use core::mem::size_of;
use core::slice;

use xmanifold_core::{
    minimize_dyntriv_with_box_solver, BoxEvalFn, BoxSolveOutput, EvalError, ExternalBoxSolver,
    RiemannianHvpObjective, RiemannianObjective, RiemannianSolveReport, RiemannianSolverOptions,
    SolveStatus,
};

pub const XSOLVER_ABI_VERSION: u32 = 1;
pub const XSOLVER_METHOD_LBFGS_B: i32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSolverObjectiveV1 {
    pub struct_size: u32,
    pub flags: u32,
    pub dim: usize,
    pub userdata: *mut c_void,
    pub eval_fg: Option<unsafe extern "C" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> i32>,
    pub eval_f: Option<unsafe extern "C" fn(*mut c_void, *const f64, *mut f64) -> i32>,
    pub eval_hvp:
        Option<unsafe extern "C" fn(*mut c_void, *const f64, *const f64, *mut f64) -> i32>,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSolverOptionsV1 {
    pub struct_size: u32,
    pub method: i32,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub step_max: f64,
    pub wolfe_c1: f64,
    pub wolfe_c2: f64,
    pub approx_wolfe_eps: f64,
    pub cg_tol_exp: f64,
    pub max_iter: usize,
    pub max_evals: usize,
    pub lbfgs_memory: usize,
    pub max_dense_dim: usize,
    pub max_cg_iter: usize,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct XSolverResultV1 {
    pub struct_size: u32,
    pub status: i32,
    pub f: f64,
    pub grad_inf_norm: f64,
    pub grad_l2_norm: f64,
    pub last_step_norm: f64,
    pub cond_est: f64,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub n_active_bounds: usize,
}

#[repr(C)]
pub struct XSolverAbiV1 {
    pub abi_version: u32,
    pub struct_size: u32,
    pub init_options: unsafe extern "C" fn(*mut XSolverOptionsV1) -> i32,
    pub init_multistart_options: *const c_void,
    pub minimize: unsafe extern "C" fn(
        *const XSolverObjectiveV1,
        *const f64,
        *const f64,
        *const f64,
        *const XSolverOptionsV1,
        *mut f64,
        *mut f64,
        *mut XSolverResultV1,
    ) -> i32,
    pub multistart: *const c_void,
}

struct XSolverCallbackState<'a> {
    dim: usize,
    eval_fg: BoxEvalFn<'a>,
}

unsafe extern "C" fn xsolver_cb_fg(
    userdata: *mut c_void,
    x: *const f64,
    f_out: *mut f64,
    g_out: *mut f64,
) -> i32 {
    if userdata.is_null() || x.is_null() || f_out.is_null() || g_out.is_null() {
        return 2;
    }
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let st = unsafe { &mut *(userdata as *mut XSolverCallbackState<'_>) };
        let xs = unsafe { slice::from_raw_parts(x, st.dim) };
        let gs = unsafe { slice::from_raw_parts_mut(g_out, st.dim) };
        match (st.eval_fg)(xs, gs) {
            Ok(fv) => {
                unsafe { *f_out = fv };
                0
            }
            Err(EvalError::CallbackAborted) => -9,
            Err(EvalError::DomainError) => 2,
            Err(_) => 1,
        }
    }));
    res.unwrap_or(-99)
}

impl ExternalBoxSolver for &XSolverAbiV1 {
    fn minimize_box(
        &mut self,
        dim: usize,
        x0: &[f64],
        lower: &[f64],
        upper: &[f64],
        grad_tol: f64,
        max_iters: usize,
        max_evals: usize,
        eval_fg: BoxEvalFn<'_>,
    ) -> Result<BoxSolveOutput, SolveStatus> {
        if self.abi_version != XSOLVER_ABI_VERSION
            || (self.struct_size as usize) < size_of::<XSolverAbiV1>()
        {
            return Err(SolveStatus::InvalidInput);
        }
        let mut xs_opts = XSolverOptionsV1 {
            struct_size: size_of::<XSolverOptionsV1>() as u32,
            method: XSOLVER_METHOD_LBFGS_B,
            grad_tol,
            step_tol: 1e-12,
            step_max: 10.0,
            wolfe_c1: 1e-4,
            wolfe_c2: 0.9,
            approx_wolfe_eps: 1e-6,
            cg_tol_exp: 0.5,
            max_iter: max_iters,
            max_evals,
            lbfgs_memory: 10,
            max_dense_dim: 256,
            max_cg_iter: 100,
        };
        if unsafe { (self.init_options)(&mut xs_opts) } != 0 {
            return Err(SolveStatus::InvalidInput);
        }
        xs_opts.method = XSOLVER_METHOD_LBFGS_B;
        xs_opts.grad_tol = grad_tol;
        xs_opts.max_iter = max_iters;
        xs_opts.max_evals = max_evals;

        let mut cb_state = XSolverCallbackState { dim, eval_fg };
        let obj = XSolverObjectiveV1 {
            struct_size: size_of::<XSolverObjectiveV1>() as u32,
            flags: 0,
            dim,
            userdata: (&mut cb_state as *mut XSolverCallbackState<'_>).cast(),
            eval_fg: Some(xsolver_cb_fg),
            eval_f: None,
            eval_hvp: None,
        };

        let mut x_out = vec![0.0; dim];
        let mut g_out = vec![0.0; dim];
        let mut res = XSolverResultV1 {
            struct_size: size_of::<XSolverResultV1>() as u32,
            status: 0,
            f: 0.0,
            grad_inf_norm: 0.0,
            grad_l2_norm: 0.0,
            last_step_norm: 0.0,
            cond_est: 0.0,
            iterations: 0,
            f_evals: 0,
            g_evals: 0,
            hvp_evals: 0,
            n_active_bounds: 0,
        };

        let rc = unsafe {
            (self.minimize)(
                &obj,
                x0.as_ptr(),
                lower.as_ptr(),
                upper.as_ptr(),
                &xs_opts,
                x_out.as_mut_ptr(),
                g_out.as_mut_ptr(),
                &mut res,
            )
        };
        if rc == -99 || rc == -9 || (rc < 0 && res.status == -9) {
            return Err(SolveStatus::CallbackAborted);
        }
        if rc == -2 || (rc < 0 && res.status == -2) {
            return Err(SolveStatus::InvalidInput);
        }
        if rc < 0 {
            return Err(SolveStatus::EvalFailed);
        }
        Ok(BoxSolveOutput {
            x: x_out,
            f: res.f,
            f_evals: res.f_evals,
            g_evals: res.g_evals,
            iterations: res.iterations,
        })
    }
}

/// Drive outer-restarted `DynamicTrivialization` on `SO(p)` through `xsolver_abi_v1`.
pub fn minimize_dyntriv_xsolver_abi<O: RiemannianObjective>(
    p: usize,
    obj: &mut O,
    mut xsolver_abi: &XSolverAbiV1,
    o_base0: &[f64],
    opts: &RiemannianSolverOptions,
) -> RiemannianSolveReport {
    minimize_dyntriv_with_box_solver(p, obj, &mut xsolver_abi, o_base0, None, opts)
}

/// Wrapper adapting C `(eval_fg, eval_ehvp)` pointers (such as from `xgrad`) into a
/// `RiemannianHvpObjective` for `R-TR-CG` / `R-LBFGS`.
pub struct XGradCAbiAdapter {
    pub dim: usize,
    pub userdata: *mut c_void,
    pub eval_fg: unsafe extern "C" fn(*mut c_void, *const f64, *mut f64, *mut f64) -> i32,
    pub eval_ehvp:
        Option<unsafe extern "C" fn(*mut c_void, *const f64, *const f64, *mut f64) -> i32>,
}

impl RiemannianObjective for XGradCAbiAdapter {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        if x.len() != self.dim || egrad_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        let mut f_val = 0.0;
        let code =
            unsafe { (self.eval_fg)(self.userdata, x.as_ptr(), &mut f_val, egrad_out.as_mut_ptr()) };
        match code {
            0 => Ok(f_val),
            2 => Err(EvalError::DomainError),
            -9 => Err(EvalError::CallbackAborted),
            _ => Err(EvalError::NonFinite),
        }
    }
}

impl RiemannianHvpObjective for XGradCAbiAdapter {
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let Some(f_ehvp) = self.eval_ehvp else {
            return Err(EvalError::DomainError);
        };
        if x.len() != self.dim || v.len() != self.dim || ehvp_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        let code =
            unsafe { f_ehvp(self.userdata, x.as_ptr(), v.as_ptr(), ehvp_out.as_mut_ptr()) };
        match code {
            0 => Ok(()),
            2 => Err(EvalError::DomainError),
            -9 => Err(EvalError::CallbackAborted),
            _ => Err(EvalError::NonFinite),
        }
    }
}
