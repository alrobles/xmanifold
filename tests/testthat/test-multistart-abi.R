test_that("xm_multistart collapses B_p^+ mirrors and is deterministic", {
  p <- 3L
  mp <- xm_product(xm_euclidean(p), xm_euclidean(p), xm_euclidean(p), xm_so(p))
  mu_star <- c(0.4, -0.3, 0.2)
  log_sl_star <- log(c(2.4, 1.3, 0.7))
  log_sr_star <- log(c(1.9, 1.1, 0.6))
  v_asym <- c(0.25, -0.15, 0.10)
  q_true <- diag(p)

  fn_bp <- function(x) {
    mu <- x[1L:p]
    lsl <- x[(p + 1L):(2L * p)]
    lsr <- x[(2L * p + 1L):(3L * p)]
    o <- matrix(x[(3L * p + 1L):length(x)], p, p)
    asym <- as.double(crossprod(v_asym, o))
    diff_o <- o - q_true
    mu_term <- sum((mu - mu_star)^2)
    s_term <- 0
    for (j in seq_len(p)) {
      tj <- log_sl_star[j] + asym[j]
      uj <- log_sr_star[j] - asym[j]
      s_term <- s_term + (lsl[j] - tj)^2 + (lsr[j] - uj)^2
    }
    0.5 * (mu_term + s_term + sum(diff_o^2))
  }

  r1 <- xm_multistart(
    mp, fn = fn_bp, n_starts = 12L, top_k = 4L, sampling = "sobol", seed = 7L,
    quotient = "bp_plus_ellipsoid", p_bp = p,
    control = xm_control(grad_tol = 1e-7, max_iters = 200L)
  )
  r2 <- xm_multistart(
    mp, fn = fn_bp, n_starts = 12L, top_k = 4L, sampling = "sobol", seed = 7L,
    quotient = "bp_plus_ellipsoid", p_bp = p,
    control = xm_control(grad_tol = 1e-7, max_iters = 200L)
  )
  expect_identical(r1$value, r2$value)
  expect_identical(r1$par, r2$par)
  expect_lt(r1$value, 1e-8)
  expect_gte(r1$collapse_ratio, 0.9)
})

test_that("xmanifold_abi_v1 selftest verifies version, convergence, null guard, and panic safety", {
  s0 <- xmanifold:::xm_abi_selftest_r(0L)
  expect_equal(s0[[1L]], 1)
  expect_equal(s0[[3L]], 0)
  expect_lt(s0[[4L]], 1e-10)
  expect_lt(s0[[5L]], 1e-6)
  expect_lt(s0[[6L]], 1e-11)

  s1 <- xmanifold:::xm_abi_selftest_r(1L)
  expect_equal(s1[[3L]], -2)

  if (.Platform$OS.type != "windows") {
    s2 <- xmanifold:::xm_abi_selftest_r(2L)
    expect_equal(s2[[3L]], -99)
    expect_equal(s2[[4L]], -99)
  }
})
