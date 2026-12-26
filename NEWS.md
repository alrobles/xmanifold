# xmanifold 0.1.0

* Initial CRAN release of `xmanifold`: clean-room MIT Riemannian geometry and manifold optimization suite in `#![no_std]` Rust with `savvy` R bindings and versioned C ABI (`xmanifold_abi_v1`).
* Manifolds: `xm_euclidean()`, `xm_sphere()`, `xm_oblique()`, `xm_so()`, `xm_stiefel()`, `xm_grassmann()`, `xm_corr_phc()`, `xm_hemisphere()`, `xm_corr_ah()`, `xm_spd_log_chol()`, `xm_spd_bures()`, `xm_fisher_rao()`, `xm_lorentz()`, and heterogeneous `xm_product()` compositions.
* Solvers: `rlbfgs`, `rbfgs_hz`, `rtr_cg`, `rcg`, `landing`, `dyntriv`, `radam`, `ramsgrad`, and `xm_manpg()` (ASSN dual proximal gradient on Stiefel).
* Global optimization: `xm_multistart()` consuming `sobol::sobol_points()` with Mezzadri Haar-uniform projection and hyperoctahedral quotient deduplication (`xm_canonicalize_bp_plus()`, `xm_quotient_dist_bp_plus()`).
