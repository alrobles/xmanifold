//! Deterministic multi-threaded `xm_multistart_parallel` respecting `_R_CHECK_LIMIT_CORES_`
//! and `windows-gnu` R DLL thread-safety constraints.

use xmanifold_core::{
    generate_manifold_starts, minimize_riemannian, sample_block_from_unit,
    sample_product_from_unit, xm_multistart_batch, Manifold, ManifoldBlock,
    ManifoldMultistartOptions, ManifoldMultistartReport, ProductManifold, RiemannianObjective,
    RiemannianSolveReport, RiemannianSolverOptions, SolveStatus,
};

/// Resolve safe worker thread count honoring `thread_safe`, `windows-gnu`, and
/// `_R_CHECK_LIMIT_CORES_`.
pub fn resolve_worker_threads(requested: usize, thread_safe: bool) -> usize {
    if !thread_safe || requested <= 1 || cfg!(all(target_os = "windows", target_env = "gnu")) {
        return 1;
    }
    let avail = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let mut n = requested.min(avail).max(1);
    if let Ok(limit) = std::env::var("_R_CHECK_LIMIT_CORES_") {
        let trimmed = limit.trim();
        if !trimmed.is_empty() && trimmed != "0" && !trimmed.eq_ignore_ascii_case("false") {
            n = n.min(2);
        }
    }
    n
}

fn run_parallel_jobs<M, O, F>(
    manifold: &M,
    make_obj: &F,
    jobs: &[(usize, &[f64])],
    opts: &RiemannianSolverOptions,
    n_threads: usize,
) -> Vec<(usize, RiemannianSolveReport)>
where
    M: Manifold + Sync,
    F: Fn() -> O + Sync,
    O: RiemannianObjective,
{
    if n_threads <= 1 || jobs.len() <= 1 {
        let mut obj = make_obj();
        return jobs
            .iter()
            .map(|&(idx, x_init)| (idx, minimize_riemannian(manifold, &mut obj, x_init, opts)))
            .collect();
    }

    let workers = n_threads.min(jobs.len());
    let mut all_out: Vec<(usize, RiemannianSolveReport)> = Vec::with_capacity(jobs.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            handles.push(scope.spawn(move || {
                let mut obj = make_obj();
                let mut local = Vec::new();
                let mut k = w;
                while k < jobs.len() {
                    let (idx, x_init) = jobs[k];
                    local.push((idx, minimize_riemannian(manifold, &mut obj, x_init, opts)));
                    k += workers;
                }
                local
            }));
        }
        for h in handles {
            match h.join() {
                Ok(mut chunk) => all_out.append(&mut chunk),
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
    });
    all_out.sort_by_key(|(idx, _)| *idx);
    all_out
}

/// Deterministic two-stage multi-start on a `ManifoldBlock`.
pub fn xm_multistart_block<O, F>(
    block: &ManifoldBlock,
    make_obj: F,
    x0: Option<&[f64]>,
    solver_opts: &RiemannianSolverOptions,
    ms_opts: &ManifoldMultistartOptions,
    thread_safe: bool,
) -> ManifoldMultistartReport
where
    F: Fn() -> O + Sync,
    O: RiemannianObjective,
{
    let n_threads = resolve_worker_threads(ms_opts.n_threads, thread_safe);
    let starts = match generate_manifold_starts(block.ambient_dim(), x0, ms_opts, |u, out| {
        sample_block_from_unit(block, u, ms_opts.sample_radius, out)
    }) {
        Ok(s) => s,
        Err(_) => {
            return ManifoldMultistartReport {
                best: RiemannianSolveReport::invalid(x0.unwrap_or(&[])),
                basins: Vec::new(),
                starts: Vec::new(),
                total_f_evals: 0,
                total_g_evals: 0,
                total_hvp_evals: 0,
                n_explored: 0,
                n_polished: 0,
                n_mirror_collapsed: 0,
                collapse_ratio: 0.0,
                n_threads_used: n_threads,
                status: SolveStatus::InvalidInput,
            };
        }
    };
    xm_multistart_batch(starts, solver_opts, ms_opts, n_threads, |jobs, opts| {
        run_parallel_jobs(block, &make_obj, jobs, opts, n_threads)
    })
}

/// Deterministic two-stage multi-start on a `ProductManifold`.
pub fn xm_multistart_product<O, F>(
    product: &ProductManifold,
    make_obj: F,
    x0: Option<&[f64]>,
    solver_opts: &RiemannianSolverOptions,
    ms_opts: &ManifoldMultistartOptions,
    thread_safe: bool,
) -> ManifoldMultistartReport
where
    F: Fn() -> O + Sync,
    O: RiemannianObjective,
{
    let n_threads = resolve_worker_threads(ms_opts.n_threads, thread_safe);
    let starts = match generate_manifold_starts(product.ambient_dim(), x0, ms_opts, |u, out| {
        sample_product_from_unit(product, u, ms_opts.sample_radius, out)
    }) {
        Ok(s) => s,
        Err(_) => {
            return ManifoldMultistartReport {
                best: RiemannianSolveReport::invalid(x0.unwrap_or(&[])),
                basins: Vec::new(),
                starts: Vec::new(),
                total_f_evals: 0,
                total_g_evals: 0,
                total_hvp_evals: 0,
                n_explored: 0,
                n_polished: 0,
                n_mirror_collapsed: 0,
                collapse_ratio: 0.0,
                n_threads_used: n_threads,
                status: SolveStatus::InvalidInput,
            };
        }
    };
    xm_multistart_batch(starts, solver_opts, ms_opts, n_threads, |jobs, opts| {
        run_parallel_jobs(product, &make_obj, jobs, opts, n_threads)
    })
}
