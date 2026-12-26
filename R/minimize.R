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

#' Riemannian Smooth and Adaptive Optimization
#'
#' @param manifold An `"xm_manifold"` object.
#' @param x0 Initial numeric parameter vector of length `manifold$ambient_dim`.
#' @param fn Objective function `function(x)` returning a scalar numeric value.
#' @param gr Optional Euclidean gradient function `function(x)` returning length
#'   `manifold$ambient_dim`. If `NULL`, central finite differences are used.
#' @param ehvp Optional Euclidean Hessian-vector product `function(x, v)` used by
#'   `method = "rtr_cg"`.
#' @param method Solver name (`"auto"`, `"rlbfgs"`, `"rbfgs_hz"`, `"rtr_cg"`,
#'   `"rcg"`, `"landing"`, `"dyntriv"`, `"radam"`, or `"ramsgrad"`).
#' @param control Control list from `xm_control()`.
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
                        control = xm_control()) {
  .xm_assert_manifold(manifold)
  method <- match.arg(method)
  if (!is.function(fn)) stop("`fn` must be a function", call. = FALSE)
  has_gr <- !is.null(gr)
  has_ehvp <- !is.null(ehvp)
  gr_fn <- if (has_gr) gr else function(x) numeric(0)
  ehvp_fn <- if (has_ehvp) ehvp else function(x, v) numeric(0)
  res <- xm_minimize_r(
    as.double(x0),
    manifold$kinds,
    manifold$ps,
    manifold$ks,
    manifold$metrics,
    manifold$retractions,
    manifold$auxs,
    fn,
    gr_fn,
    has_gr,
    ehvp_fn,
    has_ehvp,
    method,
    control$rcg_variant,
    control$dyntriv_map,
    control$grad_tol,
    control$step_tol,
    control$max_iters,
    control$max_evals,
    control$lbfgs_memory,
    control$max_cg_iters,
    control$dyntriv_tau,
    control$landing_lambda,
    control$landing_eps_max,
    control$landing_polish,
    control$fd_step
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
                     fd_step = 1e-6) {
  has_gr <- !is.null(gr)
  gr_fn <- if (has_gr) gr else function(x) numeric(0)
  res <- xm_manpg_r(
    as.double(x0),
    as.integer(p),
    as.integer(k),
    fn,
    gr_fn,
    has_gr,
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
