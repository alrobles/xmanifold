.xm_assert_manifold <- function(manifold) {
  if (!inherits(manifold, "xm_manifold")) {
    stop("`manifold` must be an 'xm_manifold' object", call. = FALSE)
  }
}

.xm_geom <- function(op, manifold, x = numeric(0), u = numeric(0),
                     v = numeric(0), w = numeric(0)) {
  .xm_assert_manifold(manifold)
  xm_geom_op_r(
    op,
    manifold$kinds,
    manifold$ps,
    manifold$ks,
    manifold$metrics,
    manifold$retractions,
    manifold$auxs,
    as.double(x),
    as.double(u),
    as.double(v),
    as.double(w)
  )
}

#' Manifold Geometric Operators
#'
#' @param manifold An `"xm_manifold"` object.
#' @param x Numeric point on (or near) the manifold of length `manifold$ambient_dim`.
#'
#' @return Numeric vector (or scalar residual for `xm_check_point()`).
#' @export
#' @examples
#' m <- xm_stiefel(4L, 2L)
#' x <- xm_base_point(m)
#' xm_check_point(m, x)
xm_base_point <- function(manifold) {
  .xm_geom("base_point", manifold)
}

#' @rdname xm_base_point
#' @export
xm_project <- function(manifold, x) {
  .xm_geom("project", manifold, x = x)
}

#' @rdname xm_base_point
#' @export
xm_check_point <- function(manifold, x) {
  .xm_geom("check_point", manifold, x = x)
}

#' @rdname xm_base_point
#' @param egrad Euclidean gradient vector of length `manifold$ambient_dim`.
#' @export
xm_rgrad <- function(manifold, x, egrad) {
  .xm_geom("rgrad", manifold, x = x, u = egrad)
}

#' @rdname xm_base_point
#' @param xi Tangent vector of length `manifold$ambient_dim`.
#' @export
xm_retract <- function(manifold, x, xi) {
  .xm_geom("retract", manifold, x = x, u = xi)
}

#' @rdname xm_base_point
#' @param ehvp Euclidean Hessian-vector product `H(x)[xi]`.
#' @export
xm_rhvp <- function(manifold, x, egrad, ehvp, xi) {
  .xm_geom("rhvp", manifold, x = x, u = egrad, v = ehvp, w = xi)
}

#' Correlation & SPD Chart Conversions
#'
#' @param r Numeric correlation (or SPD) matrix of dimension `d x d`.
#' @param chart One of `"phc"`, `"hemisphere"`, or `"ah"` for correlations.
#'
#' @return Unconstrained parameter vector or `d x d` matrix.
#' @export
#' @examples
#' r <- diag(3)
#' r[1, 2] <- r[2, 1] <- 0.5
#' w <- xm_corr_to_params(r, "phc")
#' max(abs(xm_params_to_corr(w, 3L, "phc") - r))
xm_corr_to_params <- function(r, chart = c("phc", "hemisphere", "ah")) {
  chart <- match.arg(chart)
  rmat <- as.matrix(r)
  d <- nrow(rmat)
  op <- switch(chart, phc = "corr_to_phc", hemisphere = "corr_to_hemi", ah = "corr_to_ah")
  xm_chart_op_r(op, as.integer(d), as.double(rmat))
}

#' @rdname xm_corr_to_params
#' @param params Numeric parameter vector.
#' @param d Integer matrix dimension.
#' @export
xm_params_to_corr <- function(params, d, chart = c("phc", "hemisphere", "ah")) {
  chart <- match.arg(chart)
  di <- as.integer(d)
  op <- switch(chart, phc = "phc_to_corr", hemisphere = "hemi_to_corr", ah = "ah_to_corr")
  matrix(xm_chart_op_r(op, di, as.double(params)), nrow = di, ncol = di)
}

#' @rdname xm_corr_to_params
#' @param s Symmetric positive definite `d x d` matrix.
#' @export
xm_spd_to_params <- function(s) {
  smat <- as.matrix(s)
  xm_chart_op_r("spd_to_logchol", as.integer(nrow(smat)), as.double(smat))
}

#' @rdname xm_corr_to_params
#' @export
xm_params_to_spd <- function(params, d) {
  di <- as.integer(d)
  matrix(xm_chart_op_r("logchol_to_spd", di, as.double(params)), nrow = di, ncol = di)
}

#' Haar QMC Manifold Sampling & Hyperoctahedral Quotient Tools
#'
#' @param manifold An `"xm_manifold"` object.
#' @param n Integer number of samples to draw.
#' @param radius Numeric perturbation radius around the base point.
#' @param skip Integer number of initial Sobol points to skip (`sobol::sobol_points()`).
#'
#' @return Numeric matrix of dimension `n x manifold$ambient_dim`.
#' @export
#' @examples
#' pts <- xm_haar_sample(xm_so(3L), n = 4L)
#' dim(pts)
xm_haar_sample <- function(manifold, n = 8L, radius = 1.0, skip = 0L) {
  .xm_assert_manifold(manifold)
  ni <- as.integer(n)
  if (ni < 1L) stop("`n` must be >= 1", call. = FALSE)
  n_amb <- manifold$ambient_dim
  u <- sobol::sobol_points(n = ni, dim = n_amb, skip = as.integer(skip))
  flat <- xm_haar_bp_r(
    "sample_product",
    manifold$kinds,
    manifold$ps,
    manifold$ks,
    manifold$metrics,
    manifold$retractions,
    manifold$auxs,
    as.double(t(u)),
    ni,
    as.double(radius),
    1L,
    numeric(0),
    numeric(0),
    1.0
  )
  matrix(flat, nrow = ni, ncol = n_amb, byrow = TRUE)
}

#' @rdname xm_haar_sample
#' @param p Integer matrix order `p` for `B_p^+` quotient canonicalization.
#' @param x Packed asymmetric ellipsoid vector `(sigma_left, sigma_right, vec(O))`.
#' @export
xm_canonicalize_bp_plus <- function(p, x) {
  xm_haar_bp_r(
    "canonicalize_bp_plus",
    0L, 1L, 1L, 0L, 0L, 0,
    numeric(0), 1L, 1.0, as.integer(p), as.double(x), numeric(0), 1.0
  )
}

#' @rdname xm_haar_sample
#' @param x_a,x_b Packed asymmetric ellipsoid vectors of length `2 * p + p^2`.
#' @param weight_sigma Relative weight on log-singular-value mismatch.
#' @export
xm_quotient_dist_bp_plus <- function(p, x_a, x_b, weight_sigma = 1.0) {
  xm_haar_bp_r(
    "quotient_dist_bp_plus",
    0L, 1L, 1L, 0L, 0L, 0,
    numeric(0), 1L, 1.0, as.integer(p), as.double(x_a), as.double(x_b),
    as.double(weight_sigma)
  )
}
