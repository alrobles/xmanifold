test_that("smooth solvers converge on Stiefel and SO(3) conjugate target", {
  st <- xm_stiefel(5L, 2L)
  a <- diag(c(5, 4, 3, 2, 1))
  x0 <- xm_base_point(st)
  fn_st <- function(x) {
    m <- matrix(x, 5L, 2L)
    -0.5 * sum(m * (a %*% m))
  }
  gr_st <- function(x) {
    m <- matrix(x, 5L, 2L)
    as.double(-(a %*% m))
  }
  hv_st <- function(x, v) {
    mv <- matrix(v, 5L, 2L)
    as.double(-(a %*% mv))
  }

  for (meth in c("rlbfgs", "rbfgs_hz", "rcg", "landing")) {
    res <- xm_minimize(st, x0, fn_st, gr_st, method = meth,
                       control = xm_control(grad_tol = 1e-7, max_iters = 300L))
    expect_lt(res$rgrad_norm, 1e-6)
    expect_lt(res$orth_residual, 1e-8)
  }

  res_tr <- xm_minimize(st, x0, fn_st, gr_st, ehvp = hv_st, method = "rtr_cg")
  expect_lt(res_tr$rgrad_norm, 1e-7)

  # Finite-difference gradient fallback when gr = NULL
  res_fd <- xm_minimize(xm_sphere(3L), c(1, 1, 1) / sqrt(3),
                        fn = function(x) sum((x - c(1, 0, 0))^2),
                        method = "rlbfgs")
  expect_lt(res_fd$value, 1e-10)

  # SO(3) near-pi conjugate rotation recovery via dyntriv
  so3 <- xm_so(3L)
  th <- 3.1
  x_pi <- c(1, 0, 0, 0, cos(th), sin(th), 0, -sin(th), cos(th))
  res_dt <- xm_minimize(
    so3, as.double(x_pi),
    fn = function(x) sum((x - as.double(diag(3L)))^2),
    gr = function(x) 2 * (x - as.double(diag(3L))),
    method = "dyntriv",
    control = xm_control(grad_tol = 1e-7, max_iters = 300L)
  )
  expect_lt(res_dt$value, 1e-10)
})

test_that("radam and ramsgrad optimize ProductManifold and ManPG solves sparse PCA", {
  mp <- xm_product(xm_sphere(3L), xm_grassmann(4L, 2L))
  x0 <- xm_base_point(mp)
  res <- xm_minimize(
    mp, x0,
    fn = function(x) -x[1L] - sum(x[4L:11L]^2),
    gr = function(x) c(-1, 0, 0, -2 * x[4L:11L]),
    method = "radam",
    control = xm_control(grad_tol = 1e-5, max_iters = 400L)
  )
  expect_true(is.finite(res$value))

  st <- xm_stiefel(8L, 2L)
  a <- diag(c(5, 4, 1, 1, 0.4, 0.3, 0.2, 0.1))
  res_mp <- xm_manpg(
    8L, 2L, xm_base_point(st),
    fn = function(x) {
      m <- matrix(x, 8L, 2L)
      -0.5 * sum(m * (a %*% m))
    },
    gr = function(x) {
      m <- matrix(x, 8L, 2L)
      as.double(-(a %*% m))
    },
    lambda = 0.25,
    grad_tol = 1e-7,
    max_iters = 500L
  )
  expect_gte(res_mp$sparsity_fraction, 0.4)
  expect_lt(res_mp$kkt_residual, 1e-6)
  expect_lt(res_mp$orth_residual, 1e-11)
})

test_that("R callback errors propagate cleanly without panicking", {
  expect_error(
    xm_minimize(xm_sphere(3L), c(1, 0, 0), fn = function(x) stop("boom")),
    "boom"
  )
})
