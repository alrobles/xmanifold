#' Two-Stage Haar QMC Manifold Multi-Start Optimization
#'
#' @param manifold An `"xm_manifold"` object.
#' @param fn Objective function `function(x)`.
#' @param gr Optional Euclidean gradient `function(x)`.
#' @param x0 Optional initial point of length `manifold$ambient_dim`.
#' @param n_starts Number of Stage-1 exploration starts.
#' @param top_k Maximum number of distinct Stage-1 basins polished in Stage 2.
#' @param sampling Start sampling method (`"sobol"` via `sobol::sobol_points()` or
#'   `"lhs"` deterministic Latin Hypercube).
#' @param seed Integer RNG seed.
#' @param method Local Riemannian solver (`"rlbfgs"`, `"rbfgs_hz"`, `"rcg"`,
#'   `"landing"`, `"dyntriv"`, `"radam"`, `"ramsgrad"`, or `"auto"`).
#' @param quotient Quotient deduplication (`"none"`, `"sign_flip"`,
#'   `"grassmann"`, `"bp_plus"`, or `"bp_plus_ellipsoid"`).
#' @param p_bp Matrix order `p` for `B_p^+` quotient deduplication.
#' @param weight_sigma Log-singular-value weight for `B_p^+` distance.
#' @param sample_radius Perturbation radius for manifold sampling.
#' @param control Control list from `xm_control()`.
#' @param explore_max_iters Stage-1 iteration cap per start.
#' @param explore_max_evals Stage-1 evaluation cap per start.
#' @param explore_grad_tol Stage-1 gradient tolerance.
#' @param pre_dedup_x_tol Stage-1 quotient distance merge tolerance.
#' @param pre_dedup_f_tol Stage-1 relative objective merge tolerance.
#' @param post_dedup_x_tol Stage-2 quotient distance merge tolerance.
#' @param post_dedup_f_tol Stage-2 relative objective merge tolerance.
#' @param ... Additional arguments forwarded to `fn` and `gr` (or covariate `data`
#'   when `fn` is an `"xg_f"` kernel).
#'
#' @return An object of class `"xm_multistart_result"`.
#' @export
#' @examples
#' m <- xm_sphere(3L)
#' res <- xm_multistart(m, fn = function(x) sum((x - c(1, 0, 0))^2),
#'                      n_starts = 6L, top_k = 2L)
#' res$n_basins
xm_multistart <- function(manifold,
                          fn,
                          gr = NULL,
                          x0 = NULL,
                          n_starts = 12L,
                          top_k = 4L,
                          sampling = c("sobol", "lhs"),
                          seed = 42L,
                          method = c("rlbfgs", "auto", "rbfgs_hz", "rcg",
                                     "landing", "dyntriv", "radam", "ramsgrad"),
                          quotient = c("none", "sign_flip", "grassmann",
                                       "bp_plus", "bp_plus_ellipsoid"),
                          p_bp = 1L,
                          weight_sigma = 1.0,
                          sample_radius = 1.0,
                          control = xm_control(),
                          explore_max_iters = 40L,
                          explore_max_evals = 200L,
                          explore_grad_tol = 1e-3,
                          pre_dedup_x_tol = 1e-2,
                          pre_dedup_f_tol = 1e-2,
                          post_dedup_x_tol = 1e-3,
                          post_dedup_f_tol = 1e-5,
                          ...) {
  .xm_assert_manifold(manifold)
  sampling <- match.arg(sampling)
  method <- match.arg(method)
  quotient <- match.arg(quotient)
  con <- .xm_resolve_control(control)
  obj <- .xm_resolve_objective(fn, gr = gr, ...)
  has_x0 <- !is.null(x0)
  x0_vec <- if (has_x0) as.double(x0) else numeric(0)

  unit_samples <- if (sampling == "sobol") {
    n_u <- if (has_x0) max(0L, as.integer(n_starts) - 1L) else as.integer(n_starts)
    if (n_u > 0L) {
      u <- sobol::sobol_points(
        n = n_u,
        dim = manifold$ambient_dim,
        skip = max(0L, as.integer(seed))
      )
      as.double(t(u))
    } else {
      numeric(0)
    }
  } else {
    numeric(0)
  }

  res <- xm_multistart_r(
    x0_vec,
    has_x0,
    manifold$kinds,
    manifold$ps,
    manifold$ks,
    manifold$metrics,
    manifold$retractions,
    manifold$auxs,
    obj$fn,
    obj$gr,
    obj$has_gr,
    method,
    quotient,
    as.integer(p_bp),
    as.double(weight_sigma),
    as.integer(n_starts),
    as.integer(top_k),
    as.double(seed),
    unit_samples,
    as.double(sample_radius),
    con$grad_tol,
    con$step_tol,
    con$max_iters,
    con$max_evals,
    as.integer(explore_max_iters),
    as.integer(explore_max_evals),
    as.double(explore_grad_tol),
    as.double(pre_dedup_x_tol),
    as.double(pre_dedup_f_tol),
    as.double(post_dedup_x_tol),
    as.double(post_dedup_f_tol),
    con$fd_step
  )
  class(res) <- "xm_multistart_result"
  res
}

#' @export
print.xm_multistart_result <- function(x, ...) {
  cat(sprintf("<xm_multistart_result: value=%.6g | basins=%d | collapse=%.2f | evals=%d>\n",
              x$value, x$n_basins, x$collapse_ratio, x$total_f_evals))
  invisible(x)
}
