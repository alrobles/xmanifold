test_that("xm_xgrad integrates single-row xgrad kernels with Weingarten rtr_cg", {
  skip_if_not_installed("xgrad")
  k <- xgrad::xg_compile(
    ~ (x1 - 0.6)^2 + 3 * (x2 - 0.8)^2 + 5 * x3^2,
    params = c("x1", "x2", "x3")
  )
  m <- xm_sphere(3L)
  x0 <- c(1, 1, 1) / sqrt(3)

  r_wrapped <- xm_minimize(m, x0, xm_xgrad(k), method = "rtr_cg", control = list(grad_tol = 1e-10))
  r_direct <- xm_minimize(m, x0, k, method = "rtr_cg", control = list(grad_tol = 1e-10))

  expect_gt(r_wrapped$hvp_evals, 0L)
  expect_lt(r_wrapped$rgrad_norm, 1e-9)
  expect_lt(r_wrapped$orth_residual, 1e-12)
  expect_equal(r_wrapped$value, r_direct$value, tolerance = 1e-12)
  expect_equal(r_wrapped$par, r_direct$par, tolerance = 1e-12)
})

test_that("xm_xgrad handles multi-row batch data on ProductManifold with rtr_cg and multistart", {
  skip_if_not_installed("xgrad")
  set.seed(123L)
  th <- 0.8
  o_true <- matrix(c(cos(th), sin(th), -sin(th), cos(th)), 2L, 2L)
  n_occ <- 40L
  z <- cbind(rnorm(n_occ, 0, 1.4), rnorm(n_occ, 0, 0.7))
  env_occ <- sweep(z %*% t(o_true), 2L, c(1.0, -0.5), "+")
  colnames(env_occ) <- c("x1", "x2")

  k_niche <- xgrad::xg_compile(
    ~ log(0.5 * (exp(lsl1) + exp(lsr1))) +
      0.5 * ((o11 * (x1 - mu1) + o21 * (x2 - mu2))^2) /
      ((0.5 * (exp(lsr1) + exp(lsl1)) + 0.5 * (exp(lsr1) - exp(lsl1)) *
        (o11 * (x1 - mu1) + o21 * (x2 - mu2)) /
        sqrt((o11 * (x1 - mu1) + o21 * (x2 - mu2))^2 + 1e-4))^2) +
      log(0.5 * (exp(lsl2) + exp(lsr2))) +
      0.5 * ((o12 * (x1 - mu1) + o22 * (x2 - mu2))^2) /
      ((0.5 * (exp(lsr2) + exp(lsl2)) + 0.5 * (exp(lsr2) - exp(lsl2)) *
        (o12 * (x1 - mu1) + o22 * (x2 - mu2)) /
        sqrt((o12 * (x1 - mu1) + o22 * (x2 - mu2))^2 + 1e-4))^2),
    params = c("mu1", "mu2", "lsl1", "lsl2", "lsr1", "lsr2", "o11", "o21", "o12", "o22"),
    vars = c("x1", "x2")
  )

  mp <- xm_product(xm_euclidean(2L), xm_euclidean(2L), xm_euclidean(2L), xm_so(2L))
  x0 <- c(colMeans(env_occ), log(c(1, 1)), log(c(1, 1)), as.double(diag(2L)))
  res <- xm_minimize(
    mp, x0, xm_xgrad(k_niche, env_occ),
    method = "rtr_cg",
    control = list(grad_tol = 1e-7, max_iters = 150L)
  )
  expect_gt(res$hvp_evals, 0L)
  expect_lt(res$rgrad_norm, 1e-7)
  expect_lt(res$orth_residual, 1e-11)

  ms <- xm_multistart(
    mp, xm_xgrad(k_niche, env_occ),
    x0 = x0, n_starts = 6L, top_k = 2L,
    quotient = "bp_plus_ellipsoid", p_bp = 2L,
    control = list(grad_tol = 1e-6, max_iters = 120L)
  )
  expect_lte(ms$value, res$value + 1e-6)
})
