/*
 * xmanifold_abi.h -- versioned C ABI of the 'xmanifold' R package.
 *
 * Sibling packages use it via `LinkingTo: xmanifold` (and `Imports: xmanifold`
 * so the shared library is loaded). The vtable is published by xmanifold's
 * R_init routine through:
 *
 *     R_RegisterCCallable("xmanifold", "xmanifold_abi_v1", (DL_FUNC) getter);
 *
 * Compatibility rules:
 *   - `abi_version` is bumped only on breaking layout changes (a new symbol
 *     name "xmanifold_abi_v<N>" is registered alongside older ones).
 *   - New members are only ever APPENDED; check `struct_size` before using a
 *     member added after the header version you compiled against.
 *
 * MIT License, Copyright (c) 2026 Angel Luis Robles Fernandez.
 */
#ifndef XMANIFOLD_ABI_H
#define XMANIFOLD_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifndef XMANIFOLD_NO_R_HEADERS
#include <R_ext/Rdynload.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define XMANIFOLD_ABI_VERSION 1u
#define XMANIFOLD_STATUS_PANIC (-99)

/* Termination status codes (matches SolveStatus::code()) */
#define XMANIFOLD_STATUS_CONVERGED_GRAD 0
#define XMANIFOLD_STATUS_CONVERGED_STEP 1
#define XMANIFOLD_STATUS_MAX_EVALS 2
#define XMANIFOLD_STATUS_MAX_ITER 3
#define XMANIFOLD_STATUS_LINESEARCH_STALLED 4
#define XMANIFOLD_STATUS_CALLBACK_ABORTED (-1)
#define XMANIFOLD_STATUS_INVALID_INPUT (-2)
#define XMANIFOLD_STATUS_EVAL_FAILED (-3)
#define XMANIFOLD_STATUS_MANIFOLD_FAILED (-4)

/* Manifold kinds */
#define XMANIFOLD_KIND_EUCLIDEAN 0
#define XMANIFOLD_KIND_SPHERE 1
#define XMANIFOLD_KIND_OBLIQUE 2
#define XMANIFOLD_KIND_SO 3
#define XMANIFOLD_KIND_STIEFEL 4
#define XMANIFOLD_KIND_CORR_PHC 5
#define XMANIFOLD_KIND_HEMISPHERE 6
#define XMANIFOLD_KIND_CORR_AH 7
#define XMANIFOLD_KIND_SPD_LOG_CHOL 8
#define XMANIFOLD_KIND_GRASSMANN 9
#define XMANIFOLD_KIND_SPD_BURES 10
#define XMANIFOLD_KIND_FISHER_RAO 11
#define XMANIFOLD_KIND_LORENTZ 12

/* Metric conventions */
#define XMANIFOLD_METRIC_EUCLIDEAN 0
#define XMANIFOLD_METRIC_CANONICAL 1

/* Retraction maps */
#define XMANIFOLD_RETRACT_EXP 0
#define XMANIFOLD_RETRACT_CAYLEY 1
#define XMANIFOLD_RETRACT_QR_POS_DIAG 2
#define XMANIFOLD_RETRACT_POLAR 3
#define XMANIFOLD_RETRACT_NORMALIZED 4

/* Smooth & infeasible solver identifiers */
#define XMANIFOLD_METHOD_AUTO 0
#define XMANIFOLD_METHOD_R_LBFGS 1
#define XMANIFOLD_METHOD_R_BFGS_HZ 2
#define XMANIFOLD_METHOD_R_TR_CG 3
#define XMANIFOLD_METHOD_R_CG 4
#define XMANIFOLD_METHOD_LANDING 5
#define XMANIFOLD_METHOD_DYN_TRIV 6
#define XMANIFOLD_METHOD_R_ADAM 7
#define XMANIFOLD_METHOD_R_AMSGRAD 8

/* R-CG variants */
#define XMANIFOLD_RCG_HAGER_ZHANG 0
#define XMANIFOLD_RCG_DAI_YUAN 1

/* DynamicTrivialization maps */
#define XMANIFOLD_TRIV_EXP 0
#define XMANIFOLD_TRIV_CAYLEY 1

/* Objective capability flags */
#define XMANIFOLD_OBJ_DEFAULT 0u
#define XMANIFOLD_OBJ_THREAD_SAFE 1u

/* Callback return codes */
#define XMANIFOLD_EVAL_OK 0
#define XMANIFOLD_EVAL_NONFINITE 1
#define XMANIFOLD_EVAL_DOMAIN 2
#define XMANIFOLD_EVAL_ABORTED (-9)

typedef struct xmanifold_spec_v1 {
  uint32_t struct_size;
  int32_t kind;
  int32_t metric;
  int32_t retraction;
  size_t p;          /* row/ambient dim (for OBLIQUE(d, r): p = d cols, k = r rows) */
  size_t k;
  double aux_param;  /* HEMISPHERE eps_diag, FISHER_RAO eps_min, LORENTZ max_x0; <= 0 uses default; NaN invalid */
} xmanifold_spec_v1;

typedef struct xmanifold_objective_v1 {
  uint32_t struct_size;
  uint32_t flags;
  size_t ambient_dim;
  void *userdata;
  int (*eval_fg)(void *userdata, const double *x, double *f_out, double *egrad_out);
  int (*eval_f)(void *userdata, const double *x, double *f_out); /* nullable */
  int (*eval_ehvp)(void *userdata, const double *x, const double *v, double *ehvp_out); /* nullable */
} xmanifold_objective_v1;

typedef struct xmanifold_options_v1 {
  uint32_t struct_size;
  int32_t method;
  int32_t rcg_variant;
  int32_t dyntriv_map;
  int32_t landing_polish;
  int32_t reserved;
  double grad_tol;
  double step_tol;
  double cautious_eps;
  double c1_armijo;
  double c2_wolfe;
  double tr_delta0;
  double tr_delta_max;
  double tr_eta_accept;
  double landing_lambda;
  double landing_eps_max;
  double landing_initial_step;
  double dyntriv_tau;
  size_t max_iters;
  size_t max_evals;
  size_t history_size;
  size_t max_dense_dim;
  size_t max_cg_iters;
} xmanifold_options_v1;

typedef struct xmanifold_result_v1 {
  uint32_t struct_size;
  int32_t status;
  double f_val;
  double rgrad_norm;
  double orth_residual;
  double max_orth_error;
  double min_sy_curvature;
  size_t iterations;
  size_t f_evals;
  size_t g_evals;
  size_t hvp_evals;
  size_t recenters;
  size_t accepted_qn_pairs;
} xmanifold_result_v1;

typedef struct xmanifold_abi_v1 {
  uint32_t abi_version;
  uint32_t struct_size;

  /* Callers MUST pre-set struct_size = sizeof(xmanifold_spec_v1 / options_v1). */
  int (*init_spec)(xmanifold_spec_v1 *spec_out);
  int (*init_options)(xmanifold_options_v1 *opts_out);

  int (*dims)(
      const xmanifold_spec_v1 *spec,
      size_t *ambient_dim_out,
      size_t *intrinsic_dim_out);

  /* All geometry helpers require non-aliasing input/output buffers of length n_amb. */
  int (*base_point)(
      const xmanifold_spec_v1 *spec,
      double *x_out,
      size_t n_amb);

  int (*project_point)(
      const xmanifold_spec_v1 *spec,
      const double *x,
      double *x_out,
      size_t n_amb);

  int (*egrad_to_rgrad)(
      const xmanifold_spec_v1 *spec,
      const double *x,
      const double *egrad,
      double *rgrad_out,
      size_t n_amb);

  int (*retract)(
      const xmanifold_spec_v1 *spec,
      const double *x,
      const double *xi,
      double *x_out,
      size_t n_amb);

  int (*weingarten_hvp)(
      const xmanifold_spec_v1 *spec,
      const double *x,
      const double *egrad,
      const double *ehvp,
      const double *xi,
      double *rhvp_out,
      size_t n_amb);

  /*
   * Single-start Riemannian minimization (`x0` has length `obj->ambient_dim`).
   * Callers passing `res_out != NULL` MUST set
   * `res_out->struct_size = sizeof(xmanifold_result_v1)`.
   * Returns 0 on convergence (`res_out->status` holds 0 = ConvergedGrad or
   * 1 = ConvergedStep), -99 on panic, or negative/positive non-converged status.
   */
  int (*minimize)(
      const xmanifold_spec_v1 *spec,
      const xmanifold_objective_v1 *obj,
      const double *x0,
      const xmanifold_options_v1 *opts,
      double *x_out,
      double *rgrad_out,
      xmanifold_result_v1 *res_out);
} xmanifold_abi_v1;

typedef const xmanifold_abi_v1 *(*xmanifold_abi_v1_getter_fn)(void);

#ifndef XMANIFOLD_NO_R_HEADERS
static inline const xmanifold_abi_v1 *xmanifold_abi_v1_get(void) {
  xmanifold_abi_v1_getter_fn getter =
      (xmanifold_abi_v1_getter_fn) R_GetCCallable("xmanifold", "xmanifold_abi_v1");
  const xmanifold_abi_v1 *abi;
  if (getter == NULL) return NULL;
  abi = getter();
  if (abi == NULL || abi->abi_version != XMANIFOLD_ABI_VERSION ||
      abi->struct_size < (uint32_t) sizeof(xmanifold_abi_v1)) {
    return NULL;
  }
  return abi;
}
#endif

#ifdef __cplusplus
}
#endif

#endif /* XMANIFOLD_ABI_H */
