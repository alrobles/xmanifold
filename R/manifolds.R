.xm_kind_code <- function(kind) {
  switch(kind,
    euclidean = 0L,
    sphere = 1L,
    oblique = 2L,
    so = 3L,
    stiefel = 4L,
    corr_phc = 5L,
    hemisphere = 6L,
    corr_ah = 7L,
    spd_log_chol = 8L,
    grassmann = 9L,
    spd_bures = 10L,
    fisher_rao = 11L,
    lorentz = 12L,
    stop(sprintf("Unknown manifold kind '%s'", kind), call. = FALSE)
  )
}

.xm_metric_code <- function(metric) {
  switch(metric,
    euclidean = 0L,
    canonical = 1L,
    stop(sprintf("Unknown metric '%s'", metric), call. = FALSE)
  )
}

.xm_retraction_code <- function(retraction) {
  switch(retraction,
    exp = 0L,
    cayley = 1L,
    qr = 2L,
    qr_pos_diag = 2L,
    polar = 3L,
    normalized = 4L,
    stop(sprintf("Unknown retraction '%s'", retraction), call. = FALSE)
  )
}

#' Construct a Riemannian Manifold Specification
#'
#' @param kind Character manifold identifier (`"euclidean"`, `"sphere"`,
#'   `"oblique"`, `"so"`, `"stiefel"`, `"grassmann"`, `"corr_phc"`,
#'   `"hemisphere"`, `"corr_ah"`, `"spd_log_chol"`, `"spd_bures"`,
#'   `"fisher_rao"`, or `"lorentz"`).
#' @param p Primary integer dimension (rows or ambient/matrix order).
#' @param k Secondary integer dimension (columns for Stiefel/Grassmann/Oblique).
#' @param metric Metric convention (`"euclidean"` or `"canonical"`).
#' @param retraction Retraction map (`"exp"`, `"cayley"`, `"qr"`, `"polar"`,
#'   or `"normalized"`).
#' @param aux_param Optional positive numeric tuning parameter (e.g., `eps_diag`
#'   for `"hemisphere"`, `eps_min` for `"fisher_rao"`, `max_x0` for `"lorentz"`).
#'
#' @return An object of class `"xm_manifold"`.
#' @export
#' @examples
#' m <- xm_manifold("stiefel", p = 5L, k = 3L)
#' print(m)
xm_manifold <- function(kind,
                        p,
                        k = p,
                        metric = "euclidean",
                        retraction = "exp",
                        aux_param = 0) {
  kc <- .xm_kind_code(kind)
  mc <- .xm_metric_code(metric)
  rc <- .xm_retraction_code(retraction)
  pi <- as.integer(p)
  ki <- as.integer(k)
  ax <- as.double(aux_param)
  dims <- xm_manifold_dims_r(kc, pi, ki, mc, rc, ax)
  structure(
    list(
      blocks = list(list(
        kind = kind,
        kind_code = kc,
        p = pi,
        k = ki,
        metric = metric,
        metric_code = mc,
        retraction = retraction,
        retraction_code = rc,
        aux_param = ax
      )),
      kinds = kc,
      ps = pi,
      ks = ki,
      metrics = mc,
      retractions = rc,
      auxs = ax,
      ambient_dim = dims[[1L]],
      intrinsic_dim = dims[[2L]]
    ),
    class = "xm_manifold"
  )
}

#' @rdname xm_manifold
#' @param n Dimension of Euclidean space or unit sphere (`S^{n-1}`).
#' @export
xm_euclidean <- function(n) xm_manifold("euclidean", p = n, k = n)

#' @rdname xm_manifold
#' @export
xm_sphere <- function(n) xm_manifold("sphere", p = n, k = n, retraction = "exp")

#' @rdname xm_manifold
#' @param d Column dimension of oblique matrix `R^d` unit-norm columns.
#' @param r Number of columns.
#' @export
xm_oblique <- function(d, r) xm_manifold("oblique", p = d, k = r, retraction = "normalized")

#' @rdname xm_manifold
#' @export
xm_so <- function(p, retraction = "exp") {
  xm_manifold("so", p = p, k = p, metric = "canonical", retraction = retraction)
}

#' @rdname xm_manifold
#' @export
xm_stiefel <- function(p, k, metric = "canonical", retraction = "cayley") {
  xm_manifold("stiefel", p = p, k = k, metric = metric, retraction = retraction)
}

#' @rdname xm_manifold
#' @export
xm_grassmann <- function(p, k, retraction = "exp") {
  xm_manifold("grassmann", p = p, k = k, metric = "euclidean", retraction = retraction)
}

#' @rdname xm_manifold
#' @export
xm_corr_phc <- function(d) xm_manifold("corr_phc", p = d, k = d)

#' @rdname xm_manifold
#' @param eps_diag Positive diagonal guard for `xm_hemisphere()`.
#' @export
xm_hemisphere <- function(d, retraction = "exp", eps_diag = 0) {
  xm_manifold("hemisphere", p = d, k = d, retraction = retraction, aux_param = eps_diag)
}

#' @rdname xm_manifold
#' @export
xm_corr_ah <- function(d) xm_manifold("corr_ah", p = d, k = d)

#' @rdname xm_manifold
#' @export
xm_spd_log_chol <- function(d) xm_manifold("spd_log_chol", p = d, k = d)

#' @rdname xm_manifold
#' @export
xm_spd_bures <- function(d, retraction = "exp") {
  xm_manifold("spd_bures", p = d, k = d, retraction = retraction)
}

#' @rdname xm_manifold
#' @param eps_min Positive lower floor for `xm_fisher_rao()`.
#' @export
xm_fisher_rao <- function(k, retraction = "exp", eps_min = 0) {
  xm_manifold("fisher_rao", p = k, k = k, retraction = retraction, aux_param = eps_min)
}

#' @rdname xm_manifold
#' @param max_x0 Positive hyperbolic cap for `xm_lorentz()`.
#' @export
xm_lorentz <- function(d, retraction = "exp", max_x0 = 0) {
  xm_manifold("lorentz", p = d, k = d, retraction = retraction, aux_param = max_x0)
}

#' Construct a Product Manifold
#'
#' @param ... Two or more `"xm_manifold"` objects (or a single list of them).
#'
#' @return A combined `"xm_manifold"` object.
#' @export
#' @examples
#' m <- xm_product(xm_sphere(3L), xm_so(3L))
#' m$ambient_dim
xm_product <- function(...) {
  items <- list(...)
  if (length(items) == 1L && is.list(items[[1L]]) && !inherits(items[[1L]], "xm_manifold")) {
    items <- items[[1L]]
  }
  if (length(items) == 0L || !all(vapply(items, inherits, logical(1L), "xm_manifold"))) {
    stop("xm_product() expects one or more 'xm_manifold' objects", call. = FALSE)
  }
  blocks <- unlist(lapply(items, `[[`, "blocks"), recursive = FALSE)
  kinds <- as.integer(unlist(lapply(items, `[[`, "kinds")))
  ps <- as.integer(unlist(lapply(items, `[[`, "ps")))
  ks <- as.integer(unlist(lapply(items, `[[`, "ks")))
  metrics <- as.integer(unlist(lapply(items, `[[`, "metrics")))
  retractions <- as.integer(unlist(lapply(items, `[[`, "retractions")))
  auxs <- as.double(unlist(lapply(items, `[[`, "auxs")))
  dims <- xm_manifold_dims_r(kinds, ps, ks, metrics, retractions, auxs)
  structure(
    list(
      blocks = blocks,
      kinds = kinds,
      ps = ps,
      ks = ks,
      metrics = metrics,
      retractions = retractions,
      auxs = auxs,
      ambient_dim = dims[[1L]],
      intrinsic_dim = dims[[2L]]
    ),
    class = "xm_manifold"
  )
}

#' @export
print.xm_manifold <- function(x, ...) {
  desc <- vapply(x$blocks, function(b) {
    sprintf("%s(p=%d, k=%d)", b$kind, b$p, b$k)
  }, character(1L))
  cat(sprintf("<xm_manifold: %s | amb=%d, intr=%d>\n",
              paste(desc, collapse = " x "), x$ambient_dim, x$intrinsic_dim))
  invisible(x)
}
