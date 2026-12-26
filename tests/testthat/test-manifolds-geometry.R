test_that("all 13 atomic manifolds and product manifold support base/project/retract", {
  manifolds <- list(
    xm_euclidean(4L),
    xm_sphere(4L),
    xm_oblique(3L, 2L),
    xm_so(3L),
    xm_stiefel(5L, 3L),
    xm_grassmann(5L, 2L),
    xm_corr_phc(3L),
    xm_hemisphere(3L),
    xm_corr_ah(3L),
    xm_spd_log_chol(3L),
    xm_spd_bures(3L),
    xm_fisher_rao(4L),
    xm_lorentz(3L)
  )
  for (m in manifolds) {
    x <- xm_base_point(m)
    expect_length(x, m$ambient_dim)
    expect_lt(xm_check_point(m, x), 1e-10)
    xp <- xm_project(m, x)
    expect_lt(xm_check_point(m, xp), 1e-10)
    g <- seq_len(m$ambient_dim) * 0.01
    rg <- xm_rgrad(m, x, g)
    xr <- xm_retract(m, x, -0.05 * rg)
    expect_lt(xm_check_point(m, xr), 1e-8)
  }

  mp <- xm_product(xm_sphere(3L), xm_so(3L), xm_spd_bures(2L))
  expect_equal(mp$ambient_dim, 3L + 9L + 4L)
  xp <- xm_base_point(mp)
  expect_lt(xm_check_point(mp, xp), 1e-10)
})

test_that("correlation and SPD charts round-trip to < 1e-11", {
  r <- matrix(c(1, 0.9, -0.3, 0.9, 1, -0.2, -0.3, -0.2, 1), 3L, 3L)
  for (ch in c("phc", "hemisphere", "ah")) {
    w <- xm_corr_to_params(r, chart = ch)
    r_back <- xm_params_to_corr(w, 3L, chart = ch)
    expect_lt(max(abs(r_back - r)), 1e-11)
  }

  s <- crossprod(matrix(c(2, 0.5, -0.3, 0.5, 1.5, 0.4, -0.3, 0.4, 1.8), 3L, 3L))
  ls <- xm_spd_to_params(s)
  s_back <- xm_params_to_spd(ls, 3L)
  expect_lt(max(abs(s_back - s)), 1e-11)
})

test_that("Haar QMC sampling produces valid SO(3) frames with det = +1", {
  pts <- xm_haar_sample(xm_so(3L), n = 6L, skip = 11L)
  expect_equal(dim(pts), c(6L, 9L))
  for (i in seq_len(6L)) {
    o <- matrix(pts[i, ], 3L, 3L)
    expect_lt(max(abs(crossprod(o) - diag(3L))), 1e-11)
    expect_lt(abs(det(o) - 1), 1e-11)
  }
})
