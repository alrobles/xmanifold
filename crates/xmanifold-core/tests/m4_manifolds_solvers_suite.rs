use xmanifold_core::{
    canonicalize_b_plus, haar_so_from_unit, minimize_manpg_stiefel, minimize_radam_with_opts,
    minimize_riemannian, minimize_rtr_cg, quotient_distance_b_plus, sample_product_from_unit,
    xm_multistart_batch, AsymEllipsoidState, Euclidean, EvalError, FisherRaoSimplex, Grassmann,
    L1Penalty, LorentzHyperbolic, ManPgOptions, Manifold, ManifoldBlock, ManifoldMultistartOptions,
    MetricKind, ProductManifold, QuotientKind, RAdamOptions, RetractionKind,
    RiemannianHvpObjective, RiemannianObjective, RiemannianSolverOptions, SolverMethod,
    SpdBuresWasserstein, SpecialOrthogonal, Sphere, SplitMix64, Stiefel,
};

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn make_spd(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut m = vec![0.0; n * n];
    for v in &mut m {
        *v = rng.next_unit_open() * 2.0 - 1.0;
    }
    let mut spd = vec![0.0; n * n];
    for j in 0..n {
        for i in 0..n {
            let mut s = 0.0;
            for l in 0..n {
                s += m[i * n + l] * m[j * n + l];
            }
            spd[j * n + i] = s;
        }
    }
    for i in 0..n {
        spd[i * n + i] += 0.5;
    }
    spd
}

struct QuadHvpObj {
    h: Vec<f64>,
    b: Vec<f64>,
}

impl RiemannianObjective for QuadHvpObj {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        let n = x.len();
        let mut hx = vec![0.0; n];
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += self.h[j * n + i] * x[j];
            }
            hx[i] = s;
        }
        let f = 0.5 * dot(x, &hx) - dot(&self.b, x);
        for i in 0..n {
            egrad_out[i] = hx[i] - self.b[i];
        }
        Ok(f)
    }
}

impl RiemannianHvpObjective for QuadHvpObj {
    fn eval_ehvp(&mut self, _x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let n = v.len();
        for i in 0..n {
            let mut s = 0.0;
            for j in 0..n {
                s += self.h[j * n + i] * v[j];
            }
            ehvp_out[i] = s;
        }
        Ok(())
    }
}

fn verify_manifold_diff_geom<M: Manifold>(m: &M, seed: u64) {
    let n = m.ambient_dim();
    let mut rng = SplitMix64::new(seed);
    let mut base = vec![0.0; n];
    m.base_point(&mut base).unwrap();
    let mut raw = vec![0.0; n];
    for i in 0..n {
        raw[i] = base[i] + (rng.next_unit_open() - 0.5) * 0.25;
    }
    let mut x = vec![0.0; n];
    m.project_point(&raw, &mut x).unwrap();
    assert!(m.check_point(&x, 1e-10).is_ok(), "{}", m.name());

    let mut u = vec![0.0; n];
    let mut v = vec![0.0; n];
    for i in 0..n {
        u[i] = (rng.next_unit_open() - 0.5) * 0.2;
        v[i] = (rng.next_unit_open() - 0.5) * 0.2;
    }
    let mut xi = vec![0.0; n];
    let mut eta = vec![0.0; n];
    m.proj_tangent(&x, &u, &mut xi).unwrap();
    m.proj_tangent(&x, &v, &mut eta).unwrap();
    assert!(m.check_tangent(&x, &xi, 1e-10).is_ok(), "{}", m.name());

    // Central-FD directional derivative vs egrad_to_rgrad + Weingarten HVP symmetry
    let h_spd = make_spd(n, seed + 1);
    let mut b_vec = vec![0.0; n];
    // Anchor quadratic minimum strictly inside the manifold near base_point (crucial for SPD cones)
    for i in 0..n {
        let mut s = 0.0;
        for j in 0..n {
            s += h_spd[j * n + i] * base[j];
        }
        b_vec[i] = s + 0.05 * ((i % 3) as f64 - 1.0);
    }
    let mut obj = QuadHvpObj { h: h_spd, b: b_vec };
    let mut eg = vec![0.0; n];
    let mut rg = vec![0.0; n];
    obj.eval_cost_egrad(&x, &mut eg).unwrap();
    m.egrad_to_rgrad(&x, &eg, &mut rg).unwrap();
    let inner_val = m.inner(&x, &rg, &xi).unwrap();
    let eps = 1e-6;
    let mut xp = vec![0.0; n];
    let mut xm = vec![0.0; n];
    let mut xi_p = vec![0.0; n];
    let mut xi_m = vec![0.0; n];
    for i in 0..n {
        xi_p[i] = eps * xi[i];
        xi_m[i] = -eps * xi[i];
    }
    m.retract(&x, &xi_p, &mut xp).unwrap();
    m.retract(&x, &xi_m, &mut xm).unwrap();
    let mut eg_p = vec![0.0; n];
    let mut eg_m = vec![0.0; n];
    let fp = obj.eval_cost_egrad(&xp, &mut eg_p).unwrap();
    let fm = obj.eval_cost_egrad(&xm, &mut eg_m).unwrap();
    let fd = (fp - fm) / (2.0 * eps);
    assert!(
        (inner_val - fd).abs() < 1e-7 * (1.0 + fd.abs()),
        "{} grad mismatch: rgrad={} fd={}",
        m.name(),
        inner_val,
        fd
    );

    // Weingarten HVP symmetry <Hess[xi], eta>_x == <xi, Hess[eta]>_x
    let mut h_xi = vec![0.0; n];
    let mut h_eta = vec![0.0; n];
    let mut rh_xi = vec![0.0; n];
    let mut rh_eta = vec![0.0; n];
    obj.eval_ehvp(&x, &xi, &mut h_xi).unwrap();
    obj.eval_ehvp(&x, &eta, &mut h_eta).unwrap();
    m.weingarten_hvp(&x, &eg, &h_xi, &xi, &mut rh_xi).unwrap();
    m.weingarten_hvp(&x, &eg, &h_eta, &eta, &mut rh_eta).unwrap();
    let lhs = m.inner(&x, &rh_xi, &eta).unwrap();
    let rhs = m.inner(&x, &xi, &rh_eta).unwrap();
    assert!(
        (lhs - rhs).abs() < 1e-9 * (1.0 + lhs.abs()),
        "{} Weingarten HVP asymmetry: lhs={lhs} rhs={rhs}",
        m.name()
    );

    // Solve with R-TR-CG
    let opts = RiemannianSolverOptions {
        method: SolverMethod::RTrCg,
        grad_tol: 1e-8,
        max_iters: 200,
        ..Default::default()
    };
    let rep = minimize_rtr_cg(m, &mut obj, &x, &opts);
    assert!(
        rep.status.is_converged() && rep.rgrad_norm < 1e-8,
        "{} R-TR-CG failed: status={:?} rgrad={}",
        m.name(),
        rep.status,
        rep.rgrad_norm
    );
}

#[test]
fn test_extended_manifolds_diff_geom_and_r_tr_cg() {
    let gr = Grassmann::new(7, 3).unwrap();
    verify_manifold_diff_geom(&gr, 101);

    let bw = SpdBuresWasserstein::new(4).unwrap();
    let mut sig0 = vec![0.0; 16];
    bw.base_point(&mut sig0).unwrap();
    for i in 0..4 {
        sig0[i * 4 + i] = 1.5 + 0.3 * (i as f64);
    }
    let bw_norm = SpdBuresWasserstein::with_retraction(4, RetractionKind::Normalized).unwrap();
    verify_manifold_diff_geom(&bw, 202);
    verify_manifold_diff_geom(&bw_norm, 203);

    let fr = FisherRaoSimplex::new(6).unwrap();
    verify_manifold_diff_geom(&fr, 303);

    let lh = LorentzHyperbolic::new(5).unwrap();
    verify_manifold_diff_geom(&lh, 404);
}

#[test]
fn test_radam_and_ramsgrad_product_adaptivity() {
    let prod = ProductManifold::new(vec![
        ManifoldBlock::LorentzHyperbolic(LorentzHyperbolic::new(4).unwrap()),
        ManifoldBlock::Sphere(Sphere::new(5).unwrap()),
        ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(3).unwrap()),
    ])
    .unwrap();
    let n = prod.ambient_dim();
    let mut x0 = vec![0.0; n];
    prod.base_point(&mut x0).unwrap();

    // 100x anisotropic scaling across blocks
    struct AnisoProdObj;
    impl RiemannianObjective for AnisoProdObj {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            let mut f = 0.0;
            for i in 0..5 {
                let target = if i == 0 { 1.0 } else { 0.2 };
                let d = x[i] - target;
                f += 0.5 * d * d;
                egrad_out[i] = d;
            }
            for i in 5..10 {
                let target = if i == 5 { 0.6 } else { 0.2 };
                let d = x[i] - target;
                f += 5.0 * d * d;
                egrad_out[i] = 10.0 * d;
            }
            for i in 10..19 {
                let target = if i % 4 == 2 { 1.0 } else { 0.1 };
                let d = x[i] - target;
                f += 50.0 * d * d;
                egrad_out[i] = 100.0 * d;
            }
            Ok(f)
        }
    }

    let mut obj = AnisoProdObj;
    let base = RiemannianSolverOptions::default();
    let ro_adam = RAdamOptions {
        lr: 0.05,
        amsgrad: false,
        grad_tol: 1e-6,
        max_iters: 2500,
        max_evals: 6000,
        ..Default::default()
    };
    let rep_adam = minimize_radam_with_opts(&prod, &mut obj, &x0, &ro_adam, &base);
    assert!(
        rep_adam.status.is_converged() && rep_adam.rgrad_norm < 1e-6,
        "R-Adam failed: status={:?} rgrad={}",
        rep_adam.status,
        rep_adam.rgrad_norm
    );

    let ro_ams = RAdamOptions {
        amsgrad: true,
        ..ro_adam
    };
    let rep_ams = minimize_radam_with_opts(&prod, &mut obj, &x0, &ro_ams, &base);
    assert!(
        rep_ams.status.is_converged() && rep_ams.rgrad_norm < 1e-6,
        "R-AMSGrad failed: status={:?} rgrad={}",
        rep_ams.status,
        rep_ams.rgrad_norm
    );
}

#[test]
fn gate1_xsdm_skewed_ellipsoid_multistart_bp_plus_collapse() {
    // Synthetic xsdm asymmetric niche ellipsoid on R^p x R^p x R^p x SO(p) for p in {2, 3, 5, 10}
    struct XsdmEllipsoidObj {
        p: usize,
        q_inv_left: Vec<f64>,
        mu_star: Vec<f64>,
        v_asym: Vec<f64>,
    }

    impl RiemannianObjective for XsdmEllipsoidObj {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            let p = self.p;
            let mut f = 0.0;
            for i in 0..p {
                let d_mu = x[i] - self.mu_star[i];
                f += 0.5 * d_mu * d_mu;
                egrad_out[i] = d_mu;
            }
            let o = &x[3 * p..];
            let mut qo = vec![0.0; p * p];
            let mut otqo = vec![0.0; p * p];
            for j in 0..p {
                for i in 0..p {
                    let mut s = 0.0;
                    for l in 0..p {
                        s += self.q_inv_left[l * p + i] * o[j * p + l];
                    }
                    qo[j * p + i] = s;
                }
            }
            for j in 0..p {
                for i in 0..p {
                    let mut s = 0.0;
                    for l in 0..p {
                        s += o[i * p + l] * qo[j * p + l];
                    }
                    otqo[j * p + i] = s;
                }
            }
            let mut grad_o = vec![0.0; p * p];
            let mut off_mat = vec![0.0; p * p];
            for j in 0..p {
                for i in 0..p {
                    if i != j {
                        let v = otqo[j * p + i];
                        f += 0.5 * v * v;
                        off_mat[j * p + i] = v;
                    }
                }
            }
            // Coupled B_p^+-invariant asymmetry: flipping o_j -> -o_j flips vo_j and swaps (log_sl_j, log_sr_j)
            let mut vo = vec![0.0; p];
            let mut d_vo = vec![0.0; p];
            for j in 0..p {
                let ray = otqo[j * p + j];
                let voj = dot(&self.v_asym, &o[j * p..(j + 1) * p]);
                vo[j] = voj;
                let dl = x[p + j] - (0.25 * ray + 0.2 * voj);
                let dr = x[2 * p + j] - (0.25 * ray - 0.2 * voj);
                f += 0.5 * (dl * dl + dr * dr);
                egrad_out[p + j] = dl;
                egrad_out[2 * p + j] = dr;
                off_mat[j * p + j] = -0.25 * (dl + dr);
                d_vo[j] = -0.2 * (dl - dr);
            }
            // grad_O = 2 * Q * O * off_mat + v_asym * d_vo^T
            for j in 0..p {
                for i in 0..p {
                    let mut s = 0.0;
                    for l in 0..p {
                        s += qo[l * p + i] * off_mat[j * p + l];
                    }
                    grad_o[j * p + i] = 2.0 * s + self.v_asym[i] * d_vo[j];
                }
            }
            egrad_out[3 * p..].copy_from_slice(&grad_o);
            Ok(f)
        }
    }

    for &p in &[2usize, 3, 5, 10] {
        let mut rng = SplitMix64::new(500 + p as u64);
        let u_o: Vec<f64> = (0..p * p).map(|_| rng.next_unit_open()).collect();
        let mut o_star = vec![0.0; p * p];
        haar_so_from_unit(p, &u_o, &mut o_star).unwrap();

        // Build Q = O^* diag(lam) O^{*T} with distinct positive eigenvalues
        let mut q = vec![0.0; p * p];
        for r in 0..p {
            for c in 0..p {
                let mut s = 0.0;
                for k in 0..p {
                    let lam = 1.0 + 0.5 * (k as f64);
                    s += o_star[k * p + r] * lam * o_star[k * p + c];
                }
                q[c * p + r] = s;
            }
        }
        let v_asym: Vec<f64> = (0..p).map(|i| 0.5 + 0.1 * (i as f64)).collect();
        let mu_star: Vec<f64> = (0..p).map(|i| 0.2 * (i as f64) - 0.3).collect();
        let log_sl_star: Vec<f64> = (0..p)
            .map(|k| {
                let ray = 1.0 + 0.5 * (k as f64);
                let vo = dot(&v_asym, &o_star[k * p..(k + 1) * p]);
                0.25 * ray + 0.2 * vo
            })
            .collect();
        let log_sr_star: Vec<f64> = (0..p)
            .map(|k| {
                let ray = 1.0 + 0.5 * (k as f64);
                let vo = dot(&v_asym, &o_star[k * p..(k + 1) * p]);
                0.25 * ray - 0.2 * vo
            })
            .collect();

        let prod = ProductManifold::new(vec![
            ManifoldBlock::Euclidean(Euclidean::new(3 * p).unwrap()),
            ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(p).unwrap()),
        ])
        .unwrap();

        let n_starts = 24usize;
        let ms_opts = ManifoldMultistartOptions {
            n_starts,
            top_k: 20,
            seed: 700 + p as u64,
            explore_max_iters: 80,
            explore_max_evals: 400,
            explore_grad_tol: 1e-4,
            pre_dedup_x_tol: 0.25,
            pre_dedup_f_tol: 1e-2,
            post_dedup_x_tol: 0.1,
            post_dedup_f_tol: 1e-4,
            quotient: QuotientKind::HyperoctahedralBpPlus {
                p,
                has_asym_ellipsoid_prefix: true,
                weight_sigma: 1.0,
            },
            ..Default::default()
        };
        let solver_opts = RiemannianSolverOptions {
            method: SolverMethod::RLbfgs,
            grad_tol: 1e-7,
            max_iters: 400,
            max_evals: 2000,
            ..Default::default()
        };

        let mut starts = Vec::with_capacity(n_starts);
        for s_idx in 0..n_starts {
            let u: Vec<f64> = (0..prod.ambient_dim())
                .map(|j| {
                    let mut r = SplitMix64::new((s_idx as u64) * 1009 + (j as u64) + 17);
                    r.next_unit_open()
                })
                .collect();
            let mut st = vec![0.0; prod.ambient_dim()];
            sample_product_from_unit(&prod, &u, 0.5, &mut st).unwrap();
            starts.push(st);
        }

        let rep = xm_multistart_batch(starts, &solver_opts, &ms_opts, 1, |jobs, sopts| {
            let mut obj = XsdmEllipsoidObj {
                p,
                q_inv_left: q.clone(),
                mu_star: mu_star.clone(),
                v_asym: v_asym.clone(),
            };
            jobs.iter()
                .map(|&(idx, x_init)| (idx, minimize_riemannian(&prod, &mut obj, x_init, sopts)))
                .collect()
        });

        assert!(
            rep.best.status.is_converged() && rep.best.rgrad_norm < 1e-7 && rep.best.f_val < 1e-10,
            "xsdm p={p} failed: status={:?} f={} rgrad={}",
            rep.best.status,
            rep.best.f_val,
            rep.best.rgrad_norm
        );
        assert!(
            rep.collapse_ratio >= 0.95,
            "xsdm p={p} collapse_ratio={} < 0.95 (basins={}, explored={})",
            rep.collapse_ratio,
            rep.basins.len(),
            rep.n_explored
        );

        let planted = canonicalize_b_plus(&AsymEllipsoidState {
            p,
            sigma_left: log_sl_star.iter().map(|&v| libm::exp(v)).collect(),
            sigma_right: log_sr_star.iter().map(|&v| libm::exp(v)).collect(),
            o_colmajor: o_star,
        })
        .unwrap();
        let recovered = AsymEllipsoidState {
            p,
            sigma_left: rep.best.x[p..2 * p].iter().map(|&v| libm::exp(v)).collect(),
            sigma_right: rep.best.x[2 * p..3 * p].iter().map(|&v| libm::exp(v)).collect(),
            o_colmajor: rep.best.x[3 * p..].to_vec(),
        };
        let qd = quotient_distance_b_plus(&planted, &recovered, 1.0).unwrap();
        assert!(qd < 1e-4, "xsdm p={p} quotient distance {qd} >= 1e-4");
    }
}

#[test]
fn gate2_manpg_sparse_pca_stiefel_20_4() {
    // Planted sparse PCA on St(20, 4): min_{X in St(20,4)} -0.5 tr(X^T Sigma X) + mu ||X||_1
    let (p, k) = (20usize, 4usize);
    let mut sigma = vec![0.0; p * p];
    // 4 disjoint sparse blocks of size 5 with strong covariance inside each block
    for b in 0..k {
        let off = b * 5;
        let eig = 6.0 - 0.8 * (b as f64);
        for j in 0..3 {
            for i in 0..3 {
                sigma[(off + j) * p + (off + i)] = eig / 3.0;
            }
        }
    }
    for i in 0..p {
        sigma[i * p + i] += 0.05;
    }

    struct SparsePcaObj {
        p: usize,
        k: usize,
        sigma: Vec<f64>,
    }
    impl RiemannianObjective for SparsePcaObj {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            let mut sx = vec![0.0; self.p * self.k];
            for j in 0..self.k {
                for i in 0..self.p {
                    let mut sum = 0.0;
                    for l in 0..self.p {
                        sum += self.sigma[l * self.p + i] * x[j * self.p + l];
                    }
                    sx[j * self.p + i] = sum;
                }
            }
            let f = -0.5 * dot(x, &sx);
            for i in 0..(self.p * self.k) {
                egrad_out[i] = -sx[i];
            }
            Ok(f)
        }
    }

    let st = Stiefel::new(p, k, MetricKind::Euclidean, RetractionKind::QrPosDiag).unwrap();
    let mut x0 = vec![0.0; p * k];
    st.base_point(&mut x0).unwrap();

    let mut obj = SparsePcaObj { p, k, sigma };
    let opts = ManPgOptions {
        grad_tol: 1e-7,
        max_iters: 800,
        max_evals: 6000,
        init_t: 0.5,
        ..Default::default()
    };
    let rep = minimize_manpg_stiefel(&st, &mut obj, L1Penalty::Uniform(0.25), &x0, &opts);
    assert!(
        rep.status.is_converged() && rep.kkt_residual < 1e-7,
        "ManPG failed: status={:?} kkt={} iters={}",
        rep.status,
        rep.kkt_residual,
        rep.iterations
    );
    assert!(rep.orth_residual < 1e-11, "orth_residual={}", rep.orth_residual);
    assert!(
        rep.sparsity_fraction >= 0.4,
        "expected >= 40% exact zeros, got {} (nnz={})",
        rep.sparsity_fraction,
        rep.nnz
    );
}
