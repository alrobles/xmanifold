
// clang-format sorts includes unless SortIncludes: Never. However, the ordering
// does matter here. So, we need to disable clang-format for safety.

// clang-format off
#include <stdint.h>
#include <Rinternals.h>
#include <R_ext/Parse.h>
// clang-format on

#include "rust/api.h"

static uintptr_t TAGGED_POINTER_MASK = (uintptr_t)1;

SEXP handle_result(SEXP res_) {
    uintptr_t res = (uintptr_t)res_;

    // An error is indicated by tag.
    if ((res & TAGGED_POINTER_MASK) == 1) {
        // Remove tag
        SEXP res_aligned = (SEXP)(res & ~TAGGED_POINTER_MASK);

        // Currently, there are two types of error cases:
        //
        //   1. Error from Rust code
        //   2. Error from R's C API, which is caught by R_UnwindProtect()
        //
        if (TYPEOF(res_aligned) == CHARSXP) {
            // In case 1, the result is an error message that can be passed to
            // Rf_errorcall() directly.
            Rf_errorcall(R_NilValue, "%s", CHAR(res_aligned));
        } else {
            // In case 2, the result is the token to restart the
            // cleanup process on R's side.
            R_ContinueUnwind(res_aligned);
        }
    }

    return (SEXP)res;
}

SEXP savvy_init_xmanifold__impl(DllInfo* c_arg___dll_info) {
    SEXP res = savvy_init_xmanifold__ffi(c_arg___dll_info);
    return handle_result(res);
}

SEXP savvy_xm_abi_selftest_r__impl(SEXP c_arg__test_mode) {
    SEXP res = savvy_xm_abi_selftest_r__ffi(c_arg__test_mode);
    return handle_result(res);
}

SEXP savvy_xm_chart_op_r__impl(SEXP c_arg__op, SEXP c_arg__d, SEXP c_arg__input) {
    SEXP res = savvy_xm_chart_op_r__ffi(c_arg__op, c_arg__d, c_arg__input);
    return handle_result(res);
}

SEXP savvy_xm_geom_op_r__impl(SEXP c_arg__op, SEXP c_arg__kinds, SEXP c_arg__ps, SEXP c_arg__ks, SEXP c_arg__metrics, SEXP c_arg__retractions, SEXP c_arg__auxs, SEXP c_arg__x, SEXP c_arg__u, SEXP c_arg__v, SEXP c_arg__w) {
    SEXP res = savvy_xm_geom_op_r__ffi(c_arg__op, c_arg__kinds, c_arg__ps, c_arg__ks, c_arg__metrics, c_arg__retractions, c_arg__auxs, c_arg__x, c_arg__u, c_arg__v, c_arg__w);
    return handle_result(res);
}

SEXP savvy_xm_haar_bp_r__impl(SEXP c_arg__op, SEXP c_arg__kinds, SEXP c_arg__ps, SEXP c_arg__ks, SEXP c_arg__metrics, SEXP c_arg__retractions, SEXP c_arg__auxs, SEXP c_arg__unit_samples, SEXP c_arg__n_samples, SEXP c_arg__radius, SEXP c_arg__p_bp, SEXP c_arg__x_a, SEXP c_arg__x_b, SEXP c_arg__weight_sigma) {
    SEXP res = savvy_xm_haar_bp_r__ffi(c_arg__op, c_arg__kinds, c_arg__ps, c_arg__ks, c_arg__metrics, c_arg__retractions, c_arg__auxs, c_arg__unit_samples, c_arg__n_samples, c_arg__radius, c_arg__p_bp, c_arg__x_a, c_arg__x_b, c_arg__weight_sigma);
    return handle_result(res);
}

SEXP savvy_xm_manifold_dims_r__impl(SEXP c_arg__kinds, SEXP c_arg__ps, SEXP c_arg__ks, SEXP c_arg__metrics, SEXP c_arg__retractions, SEXP c_arg__auxs) {
    SEXP res = savvy_xm_manifold_dims_r__ffi(c_arg__kinds, c_arg__ps, c_arg__ks, c_arg__metrics, c_arg__retractions, c_arg__auxs);
    return handle_result(res);
}

SEXP savvy_xm_manpg_r__impl(SEXP c_arg__x0, SEXP c_arg__p, SEXP c_arg__k, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__lambda, SEXP c_arg__grad_tol, SEXP c_arg___step_tol, SEXP c_arg__max_iters, SEXP c_arg__max_ssn_iters, SEXP c_arg__t_init, SEXP c_arg__fd_step) {
    SEXP res = savvy_xm_manpg_r__ffi(c_arg__x0, c_arg__p, c_arg__k, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__lambda, c_arg__grad_tol, c_arg___step_tol, c_arg__max_iters, c_arg__max_ssn_iters, c_arg__t_init, c_arg__fd_step);
    return handle_result(res);
}

SEXP savvy_xm_minimize_r__impl(SEXP c_arg__x0, SEXP c_arg__kinds, SEXP c_arg__ps, SEXP c_arg__ks, SEXP c_arg__metrics, SEXP c_arg__retractions, SEXP c_arg__auxs, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__ehvp_cb, SEXP c_arg__has_ehvp, SEXP c_arg__method, SEXP c_arg__rcg_variant, SEXP c_arg__dyntriv_map, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__max_iters, SEXP c_arg__max_evals, SEXP c_arg__lbfgs_memory, SEXP c_arg__max_cg_iters, SEXP c_arg__dyntriv_tau, SEXP c_arg__landing_lambda, SEXP c_arg__landing_eps_max, SEXP c_arg__landing_polish, SEXP c_arg__fd_step) {
    SEXP res = savvy_xm_minimize_r__ffi(c_arg__x0, c_arg__kinds, c_arg__ps, c_arg__ks, c_arg__metrics, c_arg__retractions, c_arg__auxs, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__ehvp_cb, c_arg__has_ehvp, c_arg__method, c_arg__rcg_variant, c_arg__dyntriv_map, c_arg__grad_tol, c_arg__step_tol, c_arg__max_iters, c_arg__max_evals, c_arg__lbfgs_memory, c_arg__max_cg_iters, c_arg__dyntriv_tau, c_arg__landing_lambda, c_arg__landing_eps_max, c_arg__landing_polish, c_arg__fd_step);
    return handle_result(res);
}

SEXP savvy_xm_multistart_r__impl(SEXP c_arg__x0, SEXP c_arg__has_x0, SEXP c_arg__kinds, SEXP c_arg__ps, SEXP c_arg__ks, SEXP c_arg__metrics, SEXP c_arg__retractions, SEXP c_arg__auxs, SEXP c_arg__fn_cb, SEXP c_arg__gr_cb, SEXP c_arg__has_gr, SEXP c_arg__method, SEXP c_arg__quotient, SEXP c_arg__p_bp, SEXP c_arg__weight_sigma, SEXP c_arg__n_starts, SEXP c_arg__top_k, SEXP c_arg__seed, SEXP c_arg__unit_samples, SEXP c_arg__sample_radius, SEXP c_arg__grad_tol, SEXP c_arg__step_tol, SEXP c_arg__max_iters, SEXP c_arg__max_evals, SEXP c_arg__explore_max_iters, SEXP c_arg__explore_max_evals, SEXP c_arg__explore_grad_tol, SEXP c_arg__pre_dedup_x_tol, SEXP c_arg__pre_dedup_f_tol, SEXP c_arg__post_dedup_x_tol, SEXP c_arg__post_dedup_f_tol, SEXP c_arg__fd_step) {
    SEXP res = savvy_xm_multistart_r__ffi(c_arg__x0, c_arg__has_x0, c_arg__kinds, c_arg__ps, c_arg__ks, c_arg__metrics, c_arg__retractions, c_arg__auxs, c_arg__fn_cb, c_arg__gr_cb, c_arg__has_gr, c_arg__method, c_arg__quotient, c_arg__p_bp, c_arg__weight_sigma, c_arg__n_starts, c_arg__top_k, c_arg__seed, c_arg__unit_samples, c_arg__sample_radius, c_arg__grad_tol, c_arg__step_tol, c_arg__max_iters, c_arg__max_evals, c_arg__explore_max_iters, c_arg__explore_max_evals, c_arg__explore_grad_tol, c_arg__pre_dedup_x_tol, c_arg__pre_dedup_f_tol, c_arg__post_dedup_x_tol, c_arg__post_dedup_f_tol, c_arg__fd_step);
    return handle_result(res);
}


static const R_CallMethodDef CallEntries[] = {
    {"savvy_xm_abi_selftest_r__impl", (DL_FUNC) &savvy_xm_abi_selftest_r__impl, 1},
    {"savvy_xm_chart_op_r__impl", (DL_FUNC) &savvy_xm_chart_op_r__impl, 3},
    {"savvy_xm_geom_op_r__impl", (DL_FUNC) &savvy_xm_geom_op_r__impl, 11},
    {"savvy_xm_haar_bp_r__impl", (DL_FUNC) &savvy_xm_haar_bp_r__impl, 14},
    {"savvy_xm_manifold_dims_r__impl", (DL_FUNC) &savvy_xm_manifold_dims_r__impl, 6},
    {"savvy_xm_manpg_r__impl", (DL_FUNC) &savvy_xm_manpg_r__impl, 13},
    {"savvy_xm_minimize_r__impl", (DL_FUNC) &savvy_xm_minimize_r__impl, 26},
    {"savvy_xm_multistart_r__impl", (DL_FUNC) &savvy_xm_multistart_r__impl, 32},
    {NULL, NULL, 0}
};

void R_init_xmanifold(DllInfo *dll) {
    R_registerRoutines(dll, NULL, CallEntries, NULL, NULL);
    R_useDynamicSymbols(dll, FALSE);

    // Functions for initialization, if any.
    savvy_init_xmanifold__impl(dll);
}
