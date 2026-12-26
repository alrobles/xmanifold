use std::cell::RefCell;

use savvy::{
    FunctionArgs, FunctionSexp, IntegerSexp, OwnedIntegerSexp, OwnedListSexp, OwnedRealSexp,
    OwnedStringSexp, RealSexp, Sexp,
};
use xmanifold_core::{
    CorrArchakovHansen, CorrPolyHyperbolic, Euclidean, EvalError, FisherRaoSimplex, Grassmann,
    HemisphereProduct, LorentzHyperbolic, ManPgReport, ManifoldBlock, ManifoldMultistartReport,
    MetricKind, Oblique, ProductManifold, QuotientKind, RCgVariant, RetractionKind,
    RiemannianHvpObjective, RiemannianObjective, RiemannianSolveReport, SolverMethod,
    SpdBuresWasserstein, SpdLogCholesky, SpecialOrthogonal, Sphere, Stiefel, TrivializationMap,
};

fn parse_metric(code: i32) -> savvy::Result<MetricKind> {
    match code {
        0 => Ok(MetricKind::Euclidean),
        1 => Ok(MetricKind::Canonical),
        _ => Err(savvy::Error::new(format!("Unknown metric code: {code}"))),
    }
}

fn parse_retraction(code: i32) -> savvy::Result<RetractionKind> {
    match code {
        0 => Ok(RetractionKind::Exp),
        1 => Ok(RetractionKind::Cayley),
        2 => Ok(RetractionKind::QrPosDiag),
        3 => Ok(RetractionKind::Polar),
        4 => Ok(RetractionKind::Normalized),
        _ => Err(savvy::Error::new(format!("Unknown retraction code: {code}"))),
    }
}

pub fn decode_block(
    kind: i32,
    p_i: i32,
    k_i: i32,
    metric_i: i32,
    retraction_i: i32,
    aux: f64,
) -> savvy::Result<ManifoldBlock> {
    if p_i <= 0 || k_i < 0 {
        return Err(savvy::Error::new("Manifold dimensions p > 0 and k >= 0 required"));
    }
    let p = p_i as usize;
    let k = k_i as usize;
    let metric = parse_metric(metric_i)?;
    let retr = parse_retraction(retraction_i)?;
    let block = match kind {
        0 => ManifoldBlock::Euclidean(
            Euclidean::new(p).map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        1 => ManifoldBlock::Sphere(
            Sphere::with_retraction(p, retr).map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        2 => ManifoldBlock::Oblique(
            Oblique::new(p, k).map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        3 => ManifoldBlock::SpecialOrthogonal(
            SpecialOrthogonal::with_retraction(p, retr)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        4 => ManifoldBlock::Stiefel(
            Stiefel::new(p, k, metric, retr)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        5 => ManifoldBlock::CorrPolyHyperbolic(
            CorrPolyHyperbolic::with_metric(p, metric)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        6 => {
            if aux > 0.0 {
                ManifoldBlock::HemisphereProduct(
                    HemisphereProduct::with_eps_diag(p, retr, aux)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            } else {
                ManifoldBlock::HemisphereProduct(
                    HemisphereProduct::with_retraction(p, retr)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            }
        }
        7 => ManifoldBlock::CorrArchakovHansen(
            CorrArchakovHansen::new(p).map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        8 => ManifoldBlock::SpdLogCholesky(
            SpdLogCholesky::new(p).map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        9 => ManifoldBlock::Grassmann(
            Grassmann::with_retraction(p, k, retr)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        10 => ManifoldBlock::SpdBuresWasserstein(
            SpdBuresWasserstein::with_retraction(p, retr)
                .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
        ),
        11 => {
            if aux > 0.0 {
                ManifoldBlock::FisherRaoSimplex(
                    FisherRaoSimplex::with_options(p, retr, aux)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            } else {
                ManifoldBlock::FisherRaoSimplex(
                    FisherRaoSimplex::new(p)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            }
        }
        12 => {
            if aux > 1.0 {
                ManifoldBlock::LorentzHyperbolic(
                    LorentzHyperbolic::with_options(p, retr, aux)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            } else {
                ManifoldBlock::LorentzHyperbolic(
                    LorentzHyperbolic::new(p)
                        .map_err(|e| savvy::Error::new(format!("{e:?}")))?,
                )
            }
        }
        _ => return Err(savvy::Error::new(format!("Unknown manifold kind: {kind}"))),
    };
    Ok(block)
}

pub fn decode_product(
    kinds: &IntegerSexp,
    ps: &IntegerSexp,
    ks: &IntegerSexp,
    metrics: &IntegerSexp,
    retractions: &IntegerSexp,
    auxs: &RealSexp,
) -> savvy::Result<ProductManifold> {
    let ks_v = kinds.as_slice();
    let ps_v = ps.as_slice();
    let k_v = ks.as_slice();
    let ms_v = metrics.as_slice();
    let rs_v = retractions.as_slice();
    let ax_v = auxs.as_slice();
    let n = ks_v.len();
    if n == 0
        || ps_v.len() != n
        || k_v.len() != n
        || ms_v.len() != n
        || rs_v.len() != n
        || ax_v.len() != n
    {
        return Err(savvy::Error::new("Manifold block specification vectors must have equal non-zero length"));
    }
    let mut blocks = Vec::with_capacity(n);
    for i in 0..n {
        blocks.push(decode_block(ks_v[i], ps_v[i], k_v[i], ms_v[i], rs_v[i], ax_v[i])?);
    }
    ProductManifold::new(blocks).map_err(|e| savvy::Error::new(format!("{e:?}")))
}

pub fn parse_method(method: &str) -> savvy::Result<SolverMethod> {
    match method {
        "auto" => Ok(SolverMethod::Auto),
        "rlbfgs" => Ok(SolverMethod::RLbfgs),
        "rbfgs_hz" => Ok(SolverMethod::RBfgsHz),
        "rtr_cg" => Ok(SolverMethod::RTrCg),
        "rcg" => Ok(SolverMethod::RCg),
        "landing" => Ok(SolverMethod::Landing),
        "dyntriv" => Ok(SolverMethod::DynTriv),
        "radam" => Ok(SolverMethod::RAdam),
        "ramsgrad" => Ok(SolverMethod::RAmsGrad),
        _ => Err(savvy::Error::new(format!("Unknown solver method '{method}'"))),
    }
}

pub fn parse_rcg_variant(v: &str) -> savvy::Result<RCgVariant> {
    match v {
        "hager_zhang" => Ok(RCgVariant::HagerZhang),
        "dai_yuan" => Ok(RCgVariant::DaiYuan),
        _ => Err(savvy::Error::new(format!("Unknown R-CG variant '{v}'"))),
    }
}

pub fn parse_triv_map(v: &str) -> savvy::Result<TrivializationMap> {
    match v {
        "exp" => Ok(TrivializationMap::Exp),
        "cayley" => Ok(TrivializationMap::Cayley),
        _ => Err(savvy::Error::new(format!("Unknown trivialization map '{v}'"))),
    }
}

pub fn parse_quotient(
    q: &str,
    p_bp: i32,
    weight_sigma: f64,
    p_gr: usize,
    k_gr: usize,
) -> savvy::Result<QuotientKind> {
    match q {
        "none" => Ok(QuotientKind::None),
        "sign_flip" => Ok(QuotientKind::SignFlip),
        "grassmann" => Ok(QuotientKind::GrassmannSubspace { p: p_gr, k: k_gr }),
        "bp_plus" => Ok(QuotientKind::HyperoctahedralBpPlus {
            p: p_bp.max(1) as usize,
            has_asym_ellipsoid_prefix: false,
            weight_sigma,
        }),
        "bp_plus_ellipsoid" => Ok(QuotientKind::HyperoctahedralBpPlus {
            p: p_bp.max(1) as usize,
            has_asym_ellipsoid_prefix: true,
            weight_sigma,
        }),
        _ => Err(savvy::Error::new(format!("Unknown quotient '{q}'"))),
    }
}

pub struct RCallbackState {
    pub fn_cb: FunctionSexp,
    pub gr_cb: Option<FunctionSexp>,
    pub ehvp_cb: Option<FunctionSexp>,
    pub dim: usize,
    pub fd_step: f64,
    pub err: RefCell<Option<savvy::Error>>,
}

impl RCallbackState {
    fn capture_err(&self, e: savvy::Error) -> EvalError {
        let mut slot = self.err.borrow_mut();
        if slot.is_none() {
            *slot = Some(e);
        }
        EvalError::CallbackAborted
    }

    fn read_numeric_slice(
        &self,
        raw: savvy::ffi::SEXP,
        name: &str,
        out: &mut [f64],
    ) -> Result<(), EvalError> {
        if let Ok(rs) = RealSexp::try_from(Sexp(raw)) {
            let sl = rs.as_slice();
            if sl.len() != out.len() {
                return Err(self.capture_err(savvy::Error::new(format!(
                    "`{name}` must return length {} (got {})",
                    out.len(),
                    sl.len()
                ))));
            }
            if !sl.iter().all(|v| v.is_finite()) {
                return Err(EvalError::NonFinite);
            }
            out.copy_from_slice(sl);
            Ok(())
        } else if let Ok(is) = IntegerSexp::try_from(Sexp(raw)) {
            let sl = is.as_slice();
            if sl.len() != out.len() {
                return Err(self.capture_err(savvy::Error::new(format!(
                    "`{name}` must return length {} (got {})",
                    out.len(),
                    sl.len()
                ))));
            }
            for (dst, &iv) in out.iter_mut().zip(sl.iter()) {
                if iv == i32::MIN {
                    return Err(EvalError::NonFinite);
                }
                *dst = f64::from(iv);
            }
            Ok(())
        } else {
            Err(self.capture_err(savvy::Error::new(format!(
                "`{name}` must return a numeric vector"
            ))))
        }
    }

    fn call_f(&self, x: &[f64]) -> Result<f64, EvalError> {
        if self.err.borrow().is_some() {
            return Err(EvalError::CallbackAborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        let res = self.fn_cb.call(args).map_err(|e| self.capture_err(e))?;
        let mut out = [0.0_f64; 1];
        self.read_numeric_slice(res.inner(), "fn", &mut out)?;
        Ok(out[0])
    }

    fn call_gr(&self, x: &[f64], g: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref gr_cb) = self.gr_cb else {
            return Err(EvalError::CallbackAborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::CallbackAborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        let res = gr_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "gr", g)
    }

    fn call_ehvp(&self, x: &[f64], v: &[f64], hv: &mut [f64]) -> Result<(), EvalError> {
        let Some(ref ehvp_cb) = self.ehvp_cb else {
            return Err(EvalError::CallbackAborted);
        };
        if self.err.borrow().is_some() {
            return Err(EvalError::CallbackAborted);
        }
        let mut args = FunctionArgs::new();
        let x_sexp = OwnedRealSexp::try_from_slice(x).map_err(|e| self.capture_err(e))?;
        let v_sexp = OwnedRealSexp::try_from_slice(v).map_err(|e| self.capture_err(e))?;
        args.add("x", x_sexp).map_err(|e| self.capture_err(e))?;
        args.add("v", v_sexp).map_err(|e| self.capture_err(e))?;
        let res = ehvp_cb.call(args).map_err(|e| self.capture_err(e))?;
        self.read_numeric_slice(res.inner(), "ehvp", hv)
    }
}

impl RiemannianObjective for RCallbackState {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        if x.len() != self.dim || egrad_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        let f = self.call_f(x)?;
        if self.gr_cb.is_some() {
            self.call_gr(x, egrad_out)?;
        } else {
            let mut work = x.to_vec();
            let h_base = if self.fd_step > 0.0 { self.fd_step } else { 1e-6 };
            for i in 0..self.dim {
                let h = h_base * (1.0 + x[i].abs());
                let xi = x[i];
                work[i] = xi + h;
                let fp = self.call_f(&work)?;
                work[i] = xi - h;
                let fm = self.call_f(&work)?;
                work[i] = xi;
                egrad_out[i] = (fp - fm) / (2.0 * h);
            }
        }
        Ok(f)
    }

    fn eval_cost(&mut self, x: &[f64]) -> Result<f64, EvalError> {
        if x.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        self.call_f(x)
    }
}

impl RiemannianHvpObjective for RCallbackState {
    fn eval_ehvp(&mut self, x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        if x.len() != self.dim || v.len() != self.dim || ehvp_out.len() != self.dim {
            return Err(EvalError::DomainError);
        }
        self.call_ehvp(x, v, ehvp_out)
    }
}

pub fn solve_report_to_sexp(rep: &RiemannianSolveReport) -> savvy::Result<Sexp> {
    let mut lst = OwnedListSexp::new(14, true)?;
    lst.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.x)?)?;
    lst.set_name_and_value(1, "value", OwnedRealSexp::try_from_scalar(rep.f_val)?)?;
    lst.set_name_and_value(2, "rgrad", OwnedRealSexp::try_from_slice(&rep.rgrad)?)?;
    lst.set_name_and_value(3, "rgrad_norm", OwnedRealSexp::try_from_scalar(rep.rgrad_norm)?)?;
    lst.set_name_and_value(4, "orth_residual", OwnedRealSexp::try_from_scalar(rep.orth_residual)?)?;
    lst.set_name_and_value(5, "max_orth_error", OwnedRealSexp::try_from_scalar(rep.max_orth_error)?)?;
    lst.set_name_and_value(6, "min_sy_curvature", OwnedRealSexp::try_from_scalar(rep.min_sy_curvature)?)?;
    lst.set_name_and_value(7, "iterations", OwnedIntegerSexp::try_from_scalar(rep.iterations as i32)?)?;
    lst.set_name_and_value(8, "f_evals", OwnedIntegerSexp::try_from_scalar(rep.f_evals as i32)?)?;
    lst.set_name_and_value(9, "g_evals", OwnedIntegerSexp::try_from_scalar(rep.g_evals as i32)?)?;
    lst.set_name_and_value(10, "hvp_evals", OwnedIntegerSexp::try_from_scalar(rep.hvp_evals as i32)?)?;
    lst.set_name_and_value(11, "recenters", OwnedIntegerSexp::try_from_scalar(rep.recenters as i32)?)?;
    lst.set_name_and_value(12, "status", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    lst.set_name_and_value(13, "status_label", OwnedStringSexp::try_from_scalar(format!("{:?}", rep.status))?)?;
    Ok(lst.into())
}

pub fn manpg_report_to_sexp(rep: &ManPgReport) -> savvy::Result<Sexp> {
    let mut lst = OwnedListSexp::new(11, true)?;
    lst.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.x)?)?;
    lst.set_name_and_value(1, "f_smooth", OwnedRealSexp::try_from_scalar(rep.f_smooth)?)?;
    lst.set_name_and_value(2, "h_nonsmooth", OwnedRealSexp::try_from_scalar(rep.h_nonsmooth)?)?;
    lst.set_name_and_value(3, "value", OwnedRealSexp::try_from_scalar(rep.total_cost)?)?;
    lst.set_name_and_value(4, "kkt_residual", OwnedRealSexp::try_from_scalar(rep.kkt_residual)?)?;
    lst.set_name_and_value(5, "orth_residual", OwnedRealSexp::try_from_scalar(rep.orth_residual)?)?;
    lst.set_name_and_value(6, "nnz", OwnedIntegerSexp::try_from_scalar(rep.nnz as i32)?)?;
    lst.set_name_and_value(7, "sparsity_fraction", OwnedRealSexp::try_from_scalar(rep.sparsity_fraction)?)?;
    lst.set_name_and_value(8, "iterations", OwnedIntegerSexp::try_from_scalar(rep.iterations as i32)?)?;
    lst.set_name_and_value(9, "ssn_iters", OwnedIntegerSexp::try_from_scalar(rep.ssn_iters as i32)?)?;
    lst.set_name_and_value(10, "status", OwnedIntegerSexp::try_from_scalar(rep.status.code())?)?;
    Ok(lst.into())
}

pub fn multistart_report_to_sexp(rep: &ManifoldMultistartReport) -> savvy::Result<Sexp> {
    let nb = rep.basins.len();
    let mut basin_vals = Vec::with_capacity(nb);
    let mut basin_mults = Vec::with_capacity(nb);
    let mut basin_rgrads = Vec::with_capacity(nb);
    let mut basin_pars = OwnedListSexp::new(nb, false)?;
    for (i, b) in rep.basins.iter().enumerate() {
        basin_vals.push(b.report.f_val);
        basin_mults.push(b.multiplicity as i32);
        basin_rgrads.push(b.report.rgrad_norm);
        basin_pars.set_value(i, OwnedRealSexp::try_from_slice(&b.report.x)?)?;
    }

    let mut lst = OwnedListSexp::new(13, true)?;
    lst.set_name_and_value(0, "par", OwnedRealSexp::try_from_slice(&rep.best.x)?)?;
    lst.set_name_and_value(1, "value", OwnedRealSexp::try_from_scalar(rep.best.f_val)?)?;
    lst.set_name_and_value(2, "rgrad_norm", OwnedRealSexp::try_from_scalar(rep.best.rgrad_norm)?)?;
    lst.set_name_and_value(3, "n_basins", OwnedIntegerSexp::try_from_scalar(nb as i32)?)?;
    lst.set_name_and_value(4, "n_explored", OwnedIntegerSexp::try_from_scalar(rep.n_explored as i32)?)?;
    lst.set_name_and_value(5, "n_polished", OwnedIntegerSexp::try_from_scalar(rep.n_polished as i32)?)?;
    lst.set_name_and_value(6, "n_mirror_collapsed", OwnedIntegerSexp::try_from_scalar(rep.n_mirror_collapsed as i32)?)?;
    lst.set_name_and_value(7, "collapse_ratio", OwnedRealSexp::try_from_scalar(rep.collapse_ratio)?)?;
    lst.set_name_and_value(8, "total_f_evals", OwnedIntegerSexp::try_from_scalar(rep.total_f_evals as i32)?)?;
    lst.set_name_and_value(9, "basin_values", OwnedRealSexp::try_from_slice(&basin_vals)?)?;
    lst.set_name_and_value(10, "basin_multiplicities", OwnedIntegerSexp::try_from_slice(&basin_mults)?)?;
    lst.set_name_and_value(11, "basin_rgrads", OwnedRealSexp::try_from_slice(&basin_rgrads)?)?;
    lst.set_name_and_value(12, "basin_pars", basin_pars)?;
    Ok(lst.into())
}
