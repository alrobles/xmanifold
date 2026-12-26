#' Control Options for `xm_minimize()`
#'
#' @param grad_tol Riemannian gradient norm stopping tolerance.
#' @param step_tol Step size stopping tolerance.
#' @param max_iters Maximum solver iterations.
#' @param max_evals Maximum function evaluations.
#' @param lbfgs_memory History size for `rlbfgs`.
#' @param max_cg_iters Inner CG iteration cap for `rtr_cg`.
#' @param rcg_variant Conjugate gradient beta formula (`"hager_zhang"` or `"dai_yuan"`).
#' @param dyntriv_map Trivialization map for `dyntriv` (`"exp"` or `"cayley"`).
#' @param dyntriv_tau Recentering radius threshold (`<= 1.0`).
#' @param landing_lambda Orthogonality penalty weight for `landing`.
#' @param landing_eps_max Invariant tube radius `||X^T X - I||_F <= eps_max`.
#' @param landing_polish Whether to apply final manifold projection after `landing`.
#' @param fd_step Finite-difference step size when `gr` or `ehvp` is omitted.
#'
#' @return A named list of class `"xm_control"`.
#' @export
#' @examples
#' ctrl <- xm_control(grad_tol = 1e-8, max_iters = 200L)
#' ctrl$grad_tol
xm_control <- function(grad_tol = 1e-7,
                       step_tol = 1e-10,
                       max_iters = 500L,
                       max_evals = 2000L,
                       lbfgs_memory = 10L,
                       max_cg_iters = 25L,
                       rcg_variant = c("hager_zhang", "dai_yuan"),
                       dyntriv_map = c("exp", "cayley"),
                       dyntriv_tau = 0.75,
                       landing_lambda = 1.0,
                       landing_eps_max = 1e-2,
                       landing_polish = TRUE,
                       fd_step = 1e-6) {
  rcg_variant <- match.arg(rcg_variant)
  dyntriv_map <- match.arg(dyntriv_map)
  structure(
    list(
      grad_tol = as.double(grad_tol),
      step_tol = as.double(step_tol),
      max_iters = as.integer(max_iters),
      max_evals = as.integer(max_evals),
      lbfgs_memory = as.integer(lbfgs_memory),
      max_cg_iters = as.integer(max_cg_iters),
      rcg_variant = rcg_variant,
      dyntriv_map = dyntriv_map,
      dyntriv_tau = as.double(dyntriv_tau),
      landing_lambda = as.double(landing_lambda),
      landing_eps_max = as.double(landing_eps_max),
      landing_polish = isTRUE(landing_polish),
      fd_step = as.double(fd_step)
    ),
    class = "xm_control"
  )
}

.xm_resolve_control <- function(control) {
  if (inherits(control, "xm_control")) return(control)
  if (!is.list(control)) {
    stop("`control` must be an 'xm_control' object or a named list", call. = FALSE)
  }
  defaults <- unclass(xm_control())
  if (length(control)) {
    unknown <- setdiff(names(control), names(defaults))
    if (length(unknown)) {
      stop("Unknown control parameter(s): ", paste(unknown, collapse = ", "), call. = FALSE)
    }
    defaults[names(control)] <- control
  }
  do.call(xm_control, defaults)
}

#' Wrap a Compiled `xgrad` Kernel for Riemannian Optimization
#'
#' Adapts an `"xg_f"` object from `xgrad::xg_compile()` into an
#' `"xm_xgrad_objective"` bundle providing exact `fn`, Euclidean `gr`, and
#' Euclidean Hessian-vector products `ehvp` for `xm_minimize()`, `xm_manpg()`,
#' and `xm_multistart()`. Requires the optional `'xgrad'` package.
#'
#' @param kernel An `"xg_f"` object created by `xgrad::xg_compile()`.
#' @param data Optional numeric vector, matrix, or `data.frame` of covariate rows
#'   matching `kernel$n_vars` (or `NULL` when `kernel$n_vars == 0`).
#'
#' @return An object of class `"xm_xgrad_objective"`.
#' @export
#' @examples
#' if (requireNamespace("xgrad", quietly = TRUE)) {
#'   k <- xgrad::xg_compile(~ (x1 - 0.6)^2 + 3 * (x2 - 0.8)^2 + 5 * x3^2,
#'                          params = c("x1", "x2", "x3"))
#'   res <- xm_minimize(xm_sphere(3L), c(1, 1, 1) / sqrt(3), xm_xgrad(k),
#'                      method = "rtr_cg")
#'   res$rgrad_norm
#' }
xm_xgrad <- function(kernel, data = NULL) {
  if (!inherits(kernel, "xg_f")) {
    stop("`kernel` must be an 'xg_f' object created by xgrad::xg_compile()", call. = FALSE)
  }
  if (!requireNamespace("xgrad", quietly = TRUE)) {
    stop("Package 'xgrad' is required for 'xg_f' kernels.", call. = FALSE)
  }
  if (is.null(data)) {
    x_data <- numeric(0)
    is_single <- TRUE
  } else if (is.data.frame(data) || !is.null(dim(data))) {
    x_data <- as.matrix(data)
    storage.mode(x_data) <- "double"
    is_single <- (nrow(x_data) == 1L)
    if (is_single) x_data <- as.double(x_data[1L, ])
  } else if (kernel$n_vars == 0L || length(data) == kernel$n_vars) {
    x_data <- as.double(data)
    is_single <- TRUE
  } else {
    stop("Multi-row `data` for `xg_f` must be a 2D matrix or data.frame.", call. = FALSE)
  }

  fn_cb <- function(x) sum(xgrad::xg_eval(kernel, x, x_data))
  gr_cb <- if (is_single) {
    function(x) as.double(xgrad::xg_grad(kernel, x, x_data))
  } else {
    function(x) as.double(colSums(xgrad::xg_jacobian(kernel, x, x_data)))
  }
  ehvp_cb <- if (is_single) {
    function(x, v) as.double(xgrad::xg_hvp(kernel, x, x_data, v_theta = v)$hvp_theta)
  } else {
    nr <- nrow(x_data)
    np <- kernel$n_params
    function(x, v) {
      acc <- numeric(np)
      for (i in seq_len(nr)) {
        acc <- acc + as.double(xgrad::xg_hvp(kernel, x, as.double(x_data[i, ]), v_theta = v)$hvp_theta)
      }
      acc
    }
  }
  structure(
    list(
      fn = fn_cb,
      gr = gr_cb,
      ehvp = ehvp_cb,
      n_params = kernel$n_params,
      n_vars = kernel$n_vars
    ),
    class = "xm_xgrad_objective"
  )
}

.xm_resolve_objective <- function(fn, gr = NULL, ehvp = NULL, ...) {
  dots <- list(...)
  if (inherits(fn, "xg_f")) {
    data <- if (length(dots)) dots[[1L]] else NULL
    fn <- xm_xgrad(fn, data = data)
  }
  if (inherits(fn, "xm_xgrad_objective")) {
    fn_cb <- fn$fn
    has_gr <- TRUE
    gr_cb <- if (!is.null(gr)) gr else fn$gr
    has_ehvp <- TRUE
    ehvp_cb <- if (!is.null(ehvp)) ehvp else fn$ehvp
    return(list(fn = fn_cb, gr = gr_cb, has_gr = has_gr, ehvp = ehvp_cb, has_ehvp = has_ehvp))
  }
  if (!is.function(fn)) {
    stop("`fn` must be a function, an 'xm_xgrad_objective', or an 'xg_f' kernel", call. = FALSE)
  }
  fn_cb <- if (length(dots)) function(x) fn(x, ...) else function(x) fn(x)
  has_gr <- !is.null(gr)
  gr_cb <- if (!has_gr) function(x) numeric(0) else if (length(dots)) function(x) gr(x, ...) else function(x) gr(x)
  has_ehvp <- !is.null(ehvp)
  ehvp_cb <- if (!has_ehvp) function(x, v) numeric(0) else if (length(dots)) function(x, v) ehvp(x, v, ...) else function(x, v) ehvp(x, v)
  list(fn = fn_cb, gr = gr_cb, has_gr = has_gr, ehvp = ehvp_cb, has_ehvp = has_ehvp)
}

#' Riemannian Smooth and Adaptive Optimization
#'
#' @param manifold An `"xm_manifold"` object.
#' @param x0 Initial numeric parameter vector of length `manifold$ambient_dim`.
#' @param fn Objective function `function(x, ...)`, an `"xm_xgrad_objective"`
#'   from [xm_xgrad()], or an `"xg_f"` kernel from `xgrad::xg_compile()`.
#' @param gr Optional Euclidean gradient function `function(x, ...)` returning length
#'   `manifold$ambient_dim`. If `NULL`, central finite differences are used
#'   (or `xgrad` analytic gradient when `fn` is an `xgrad` kernel).
#' @param ehvp Optional Euclidean Hessian-vector product `function(x, v, ...)` used by
#'   `method = "rtr_cg"` (automatically wired when `fn` is an `xgrad` kernel).
#' @param method Solver name (`"auto"`, `"rlbfgs"`, `"rbfgs_hz"`, `"rtr_cg"`,
#'   `"rcg"`, `"landing"`, `"dyntriv"`, `"radam"`, or `"ramsgrad"`).
#' @param control Control list from [xm_control()] or named list of overrides.
#' @param ... Additional arguments forwarded to `fn`, `gr`, and `ehvp` (or covariate
#'   `data` when `fn` is an `"xg_f"` kernel).
#'
#' @return An object of class `"xm_result"`.
#' @export
#' @examples
#' m <- xm_sphere(3L)
#' res <- xm_minimize(m, c(1, 1, 1) / sqrt(3), fn = function(x) -x[1])
#' res$value
xm_minimize <- function(manifold,
                        x0,
                        fn,
                        gr = NULL,
                        ehvp = NULL,
                        method = c("auto", "rlbfgs", "rbfgs_hz", "rtr_cg",
                                   "rcg", "landing", "dyntriv", "radam", "ramsgrad"),
                        control = xm_control(),
                        ...) {
  .xm_assert_manifold(manifold)
  method <- match.arg(method)
  con <- .xm_resolve_control(control)
  obj <- .xm_resolve_objective(fn, gr = gr, ehvp = ehvp, ...)
  res <- xm_minimize_r(
    as.double(x0),
    manifold$kinds,
    manifold$ps,
    manifold$ks,
    manifold$metrics,
    manifold$retractions,
    manifold$auxs,
    obj$fn,
    obj$gr,
    obj$has_gr,
    obj$ehvp,
    obj$has_ehvp,
    method,
    con$rcg_variant,
    con$dyntriv_map,
    con$grad_tol,
    con$step_tol,
    con$max_iters,
    con$max_evals,
    con$lbfgs_memory,
    con$max_cg_iters,
    con$dyntriv_tau,
    con$landing_lambda,
    con$landing_eps_max,
    con$landing_polish,
    con$fd_step
  )
  class(res) <- "xm_result"
  res
}

#' Nonsmooth Sparse Optimization on Stiefel via ManPG
#'
#' @param p Integer row dimension.
#' @param k Integer column dimension (`k <= p`).
#' @param x0 Initial orthonormal `p x k` matrix (or vector of length `p * k`).
#' @param fn Smooth objective `function(x)`.
#' @param gr Optional Euclidean gradient `function(x)`.
#' @param lambda Non-negative scalar or `p * k` vector of L1 penalties.
#' @param grad_tol KKT residual tolerance.
#' @param max_iters Maximum outer ManPG iterations.
#' @param max_ssn_iters Maximum inner ASSN semi-smooth Newton iterations.
#' @param t_init Initial proximal step size.
#' @param fd_step Finite-difference step when `gr` is `NULL`.
#' @param ... Additional arguments forwarded to `fn` and `gr` (or covariate
#'   `data` when `fn` is an `"xg_f"` kernel).
#'
#' @return An object of class `"xm_manpg_result"`.
#' @export
#' @examples
#' st <- xm_stiefel(6L, 2L)
#' x0 <- matrix(xm_base_point(st), 6L, 2L)
#' a <- diag(c(4, 3, 1, 1, 0.5, 0.2))
#' res <- xm_manpg(6L, 2L, x0,
#'   fn = function(x) { m <- matrix(x, 6L, 2L); -0.5 * sum(m * (a %*% m)) },
#'   gr = function(x) { m <- matrix(x, 6L, 2L); as.double(-(a %*% m)) },
#'   lambda = 0.2
#' )
#' res$sparsity_fraction
xm_manpg <- function(p,
                     k,
                     x0,
                     fn,
                     gr = NULL,
                     lambda = 0.1,
                     grad_tol = 1e-7,
                     max_iters = 500L,
                     max_ssn_iters = 40L,
                     t_init = 1.0,
                     fd_step = 1e-6,
                     ...) {
  obj <- .xm_resolve_objective(fn, gr = gr, ...)
  res <- xm_manpg_r(
    as.double(x0),
    as.integer(p),
    as.integer(k),
    obj$fn,
    obj$gr,
    obj$has_gr,
    as.double(lambda),
    as.double(grad_tol),
    1e-10,
    as.integer(max_iters),
    as.integer(max_ssn_iters),
    as.double(t_init),
    as.double(fd_step)
  )
  class(res) <- "xm_manpg_result"
  res
}

#' @export
print.xm_result <- function(x, ...) {
  cat(sprintf("<xm_result: value=%.6g | rgrad=%.3e | orth=%.3e | iters=%d | status=%s>\n",
              x$value, x$rgrad_norm, x$orth_residual, x$iterations, x$status_label))
  invisible(x)
}

#' @export
print.xm_manpg_result <- function(x, ...) {
  cat(sprintf("<xm_manpg_result: value=%.6g | kkt=%.3e | sparsity=%.2f | iters=%d>\n",
              x$value, x$kkt_residual, x$sparsity_fraction, x$iterations))
  invisible(x)
}
