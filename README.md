# xmanifold

Clean-room MIT Riemannian geometry and manifold optimization suite in `#![no_std]` Rust with `savvy` R bindings and a versioned C ABI (`inst/include/xmanifold_abi.h`).

## Features

- **Matrix & Geometric Manifolds:** Euclidean, Sphere, Oblique, Special Orthogonal `SO(p)`, Stiefel `St(p, k)`, Grassmann `Gr(p, k)`, Symmetric Positive Definite (Log-Cholesky & Bures-Wasserstein), Fisher-Rao Simplex, Lorentz Hyperbolic, Correlation Elliptope (`CorrPolyHyperbolic`, `HemisphereProduct`, `CorrArchakovHansen`), and `ProductManifold`.
- **Intrinsic & Nonsmooth Solvers:** `rlbfgs`, `rbfgs_hz`, `rtr_cg` (Steihaug-Toint with Weingarten Hessians), `rcg`, `landing`, `dyntriv`, `radam`, `ramsgrad`, and `xm_manpg()` (sparse $\ell_1$ Stiefel optimization).
- **Haar QMC Multi-Start:** `xm_multistart()` consuming `sobol::sobol_points()` with Mezzadri Haar-uniform projection and hyperoctahedral $B_p^+$ quotient basin deduplication.
- **Versioned C ABI (`xmanifold_abi_v1`):** Exposed via `R_GetCCallable("xmanifold", "xmanifold_abi_v1")` for `LinkingTo: xmanifold` packages.
