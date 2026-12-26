#include <R.h>
#include <Rinternals.h>
#include <R_ext/Rdynload.h>

#include "xmanifold_abi.h"

static int so3_target_fg(void *ud, const double *x, double *f_out, double *egrad_out) {
  (void)ud;
  double sum = 0.0;
  for (int col = 0; col < 3; ++col) {
    for (int row = 0; row < 3; ++row) {
      int idx = col * 3 + row;
      double target = (row == col) ? 1.0 : 0.0;
      double diff = x[idx] - target;
      sum += diff * diff;
      egrad_out[idx] = 2.0 * diff;
    }
  }
  *f_out = sum;
  return XMANIFOLD_EVAL_OK;
}

SEXP abi_so3_demo_impl(void) {
  const xmanifold_abi_v1 *abi = xmanifold_abi_v1_get();
  if (abi == NULL) {
    error("xmanifold ABI v1 is not available (is xmanifold loaded?)");
  }
  xmanifold_spec_v1 spec = {0};
  xmanifold_options_v1 opts = {0};
  spec.struct_size = (uint32_t)sizeof(xmanifold_spec_v1);
  opts.struct_size = (uint32_t)sizeof(xmanifold_options_v1);
  if (abi->init_spec(&spec) != 0 || abi->init_options(&opts) != 0) {
    error("xmanifold ABI initialization failed");
  }
  spec.kind = XMANIFOLD_KIND_SO;
  spec.p = 3;
  spec.k = 3;
  opts.method = XMANIFOLD_METHOD_R_LBFGS;

  xmanifold_objective_v1 obj = {
    (uint32_t)sizeof(xmanifold_objective_v1),
    XMANIFOLD_OBJ_DEFAULT,
    9,
    NULL,
    so3_target_fg,
    NULL,
    NULL
  };

  const double s = 0.8660254037844386;
  double x0[9] = {1.0, 0.0, 0.0, 0.0, -0.5, s, 0.0, -s, -0.5};
  double x_out[9] = {0};
  xmanifold_result_v1 res = {0};
  res.struct_size = (uint32_t)sizeof(xmanifold_result_v1);

  int rc = abi->minimize(&spec, &obj, x0, &opts, x_out, NULL, &res);

  SEXP ans = PROTECT(allocVector(REALSXP, 7));
  REAL(ans)[0] = (double)abi->abi_version;
  REAL(ans)[1] = (double)abi->struct_size;
  REAL(ans)[2] = (double)rc;
  REAL(ans)[3] = res.f_val;
  REAL(ans)[4] = res.rgrad_norm;
  REAL(ans)[5] = res.orth_residual;
  REAL(ans)[6] = (double)res.iterations;
  UNPROTECT(1);
  return ans;
}

static const R_CallMethodDef CallEntries[] = {
  {"abi_so3_demo_impl", (DL_FUNC)&abi_so3_demo_impl, 0},
  {NULL, NULL, 0}
};

void R_init_xmanifoldabidummy(DllInfo *dll) {
  R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
  R_useDynamicSymbols(dll, FALSE);
}
