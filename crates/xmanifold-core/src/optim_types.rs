//! Objective traits, solver options, status codes, and optimization report types.

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, frob_sq};
use crate::traits::Manifold;
use crate::types::{ManifoldError, RetractionKind};

/// Error returned by objective evaluation callbacks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EvalError {
    NonFinite,
    DomainError,
    CallbackAborted,
    Manifold(ManifoldError),
}

impl From<ManifoldError> for EvalError {
    fn from(value: ManifoldError) -> Self {
        Self::Manifold(value)
    }
}

/// Solver termination status.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SolveStatus {
    ConvergedGrad = 0,
    ConvergedStep = 1,
    MaxEvals = 2,
    MaxIter = 3,
    LineSearchStalled = 4,
    CallbackAborted = -1,
    InvalidInput = -2,
    EvalFailed = -3,
    ManifoldFailed = -4,
}

impl SolveStatus {
    #[inline]
    pub fn code(self) -> i32 {
        self as i32
    }

    #[inline]
    pub fn is_converged(self) -> bool {
        matches!(self, Self::ConvergedGrad | Self::ConvergedStep)
    }
}

/// Riemannian optimization method selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SolverMethod {
    Auto = 0,
    RLbfgs = 1,
    RBfgsHz = 2,
    RTrCg = 3,
    RCg = 4,
    Landing = 5,
    DynTriv = 6,
    RAdam = 7,
    RAmsGrad = 8,
}

/// Nonlinear Riemannian conjugate gradient update variant (`Sato 2022`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum RCgVariant {
    HagerZhang = 0,
    DaiYuan = 1,
}

/// Trivialization map selector for `DynamicTrivialization` on `SO(p)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum TrivializationMap {
    Exp = 0,
    Cayley = 1,
}

/// Configuration options for Riemannian and retraction-free solvers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RiemannianSolverOptions {
    pub method: SolverMethod,
    pub grad_tol: f64,
    pub step_tol: f64,
    pub max_iters: usize,
    pub max_evals: usize,
    pub history_size: usize,
    pub max_dense_dim: usize,
    pub cautious_eps: f64,
    pub c1_armijo: f64,
    pub c2_wolfe: f64,
    pub tr_delta0: f64,
    pub tr_delta_max: f64,
    pub tr_eta_accept: f64,
    pub max_cg_iters: usize,
    pub rcg_variant: RCgVariant,
    pub landing_lambda: f64,
    pub landing_eps_max: f64,
    pub landing_initial_step: f64,
    pub landing_polish: bool,
    pub dyntriv_tau: f64,
    pub dyntriv_map: TrivializationMap,
    pub retraction_override: Option<RetractionKind>,
}

impl Default for RiemannianSolverOptions {
    fn default() -> Self {
        Self {
            method: SolverMethod::Auto,
            grad_tol: 1e-8,
            step_tol: 1e-12,
            max_iters: 500,
            max_evals: 5000,
            history_size: 10,
            max_dense_dim: 256,
            cautious_eps: 1e-6,
            c1_armijo: 1e-4,
            c2_wolfe: 0.9,
            tr_delta0: 1.0,
            tr_delta_max: 100.0,
            tr_eta_accept: 0.1,
            max_cg_iters: 200,
            rcg_variant: RCgVariant::HagerZhang,
            landing_lambda: 1.0,
            landing_eps_max: 0.5,
            landing_initial_step: 0.5,
            landing_polish: false,
            dyntriv_tau: 0.9,
            dyntriv_map: TrivializationMap::Exp,
            retraction_override: None,
        }
    }
}

impl RiemannianSolverOptions {
    pub fn validate(&self) -> bool {
        if !self.grad_tol.is_finite() || self.grad_tol < 0.0 {
            return false;
        }
        if !self.step_tol.is_finite() || self.step_tol < 0.0 {
            return false;
        }
        if !self.cautious_eps.is_finite() || self.cautious_eps <= 0.0 {
            return false;
        }
        if !self.c1_armijo.is_finite()
            || !self.c2_wolfe.is_finite()
            || self.c1_armijo <= 0.0
            || self.c2_wolfe <= self.c1_armijo
            || self.c2_wolfe >= 1.0
        {
            return false;
        }
        if !self.tr_delta0.is_finite()
            || !self.tr_delta_max.is_finite()
            || !self.tr_eta_accept.is_finite()
            || self.tr_delta0 <= 0.0
            || self.tr_delta_max < self.tr_delta0
            || self.tr_eta_accept <= 0.0
            || self.tr_eta_accept >= 0.5
        {
            return false;
        }
        if !self.landing_lambda.is_finite()
            || self.landing_lambda <= 0.0
            || !self.landing_eps_max.is_finite()
            || self.landing_eps_max <= 0.0
            || self.landing_eps_max >= 1.0
            || !self.landing_initial_step.is_finite()
            || self.landing_initial_step <= 0.0
        {
            return false;
        }
        if !self.dyntriv_tau.is_finite()
            || self.dyntriv_tau <= 0.0
            || self.dyntriv_tau > 1.0
        {
            return false;
        }
        true
    }
}

/// Summary report returned by all Riemannian solvers.
#[derive(Debug, Clone, PartialEq)]
pub struct RiemannianSolveReport {
    pub x: Vec<f64>,
    pub f_val: f64,
    pub rgrad: Vec<f64>,
    pub rgrad_norm: f64,
    pub orth_residual: f64,
    pub max_orth_error: f64,
    pub status: SolveStatus,
    pub iterations: usize,
    pub f_evals: usize,
    pub g_evals: usize,
    pub hvp_evals: usize,
    pub recenters: usize,
    pub accepted_qn_pairs: usize,
    pub min_sy_curvature: f64,
}

impl RiemannianSolveReport {
    pub fn invalid(x0: &[f64]) -> Self {
        Self {
            x: x0.to_vec(),
            f_val: f64::NAN,
            rgrad: vec![0.0; x0.len()],
            rgrad_norm: f64::NAN,
            orth_residual: f64::NAN,
            max_orth_error: f64::NAN,
            status: SolveStatus::InvalidInput,
            iterations: 0,
            f_evals: 0,
            g_evals: 0,
            hvp_evals: 0,
            recenters: 0,
            accepted_qn_pairs: 0,
            min_sy_curvature: f64::INFINITY,
        }
    }
}

/// First-order objective defined on ambient Euclidean space `R^n`.
pub trait RiemannianObjective {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError>;

    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        let mut tmp = vec![0.0; x.len()];
        self.eval_cost_egrad(x, &mut tmp)
    }
}

/// Second-order objective providing Euclidean Hessian-vector products `nabla^2 f(x)[v]`.
pub trait RiemannianHvpObjective: RiemannianObjective {
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError>;
}

/// Central finite-difference Euclidean HVP adapter for first-order objectives.
pub struct FiniteDiffEhvp<'a, O: RiemannianObjective> {
    pub inner: &'a mut O,
    pub step_h: f64,
}

impl<'a, O: RiemannianObjective> FiniteDiffEhvp<'a, O> {
    pub fn new(inner: &'a mut O) -> Self {
        Self {
            inner,
            step_h: 1e-6,
        }
    }
}

impl<'a, O: RiemannianObjective> RiemannianObjective for FiniteDiffEhvp<'a, O> {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        self.inner.eval_cost_egrad(x, egrad_out)
    }

    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        self.inner.eval_cost(x)
    }
}

impl<'a, O: RiemannianObjective> RiemannianHvpObjective for FiniteDiffEhvp<'a, O> {
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let n = x.len();
        if v.len() != n || ehvp_out.len() != n {
            return Err(EvalError::DomainError);
        }
        let v_norm = libm::sqrt(frob_sq(v));
        if v_norm <= 1e-30 {
            ehvp_out.fill(0.0);
            return Ok(());
        }
        let h_eff = self.step_h / v_norm;
        let mut xp = vec![0.0; n];
        let mut xm = vec![0.0; n];
        let mut gp = vec![0.0; n];
        let mut gm = vec![0.0; n];
        for i in 0..n {
            xp[i] = x[i] + h_eff * v[i];
            xm[i] = x[i] - h_eff * v[i];
        }
        self.inner.eval_cost_egrad(&xp, &mut gp)?;
        self.inner.eval_cost_egrad(&xm, &mut gm)?;
        let inv_2h = 0.5 / h_eff;
        for i in 0..n {
            ehvp_out[i] = (gp[i] - gm[i]) * inv_2h;
        }
        if !all_finite(ehvp_out) {
            return Err(EvalError::NonFinite);
        }
        Ok(())
    }
}

#[inline]
pub(crate) fn map_eval_err(err: EvalError) -> SolveStatus {
    match err {
        EvalError::CallbackAborted => SolveStatus::CallbackAborted,
        EvalError::Manifold(_) => SolveStatus::ManifoldFailed,
        EvalError::NonFinite | EvalError::DomainError => SolveStatus::EvalFailed,
    }
}

#[inline]
pub(crate) fn retract_with_opt<M: Manifold>(
    manifold: &M,
    opts: &RiemannianSolverOptions,
    x: &[f64],
    xi: &[f64],
    out: &mut [f64],
) -> Result<(), crate::types::ManifoldError> {
    match opts.retraction_override {
        Some(kind) => manifold.retract_with(kind, x, xi, out),
        None => manifold.retract(x, xi, out),
    }
}
