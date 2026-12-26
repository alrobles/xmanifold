use xmanifold_core::{
    d_cayley_skew_vjp, d_expm_skew_vjp, haar_so_from_unit, haar_stiefel_from_unit,
    minimize_dynamic_triv_so, minimize_landing_so, minimize_landing_stiefel, minimize_rbfgs_hz,
    minimize_rcg, minimize_rlbfgs, minimize_rtr_cg, minimize_rtr_cg_fd, minimize_static_triv_so,
    skew_to_vec_isometric, vec_to_skew_isometric, CorrPolyHyperbolic, EvalError, Manifold,
    MetricKind, Oblique, Product2, RCgVariant, RetractionKind, RiemannianHvpObjective,
    RiemannianObjective, RiemannianSolverOptions, SpdLogCholesky, SpecialOrthogonal, Sphere,
    SplitMix64, Stiefel, TrivializationMap,
};

#[inline]
fn idx(r: usize, c: usize, nrows: usize) -> usize {
    c * nrows + r
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn frob_sq(a: &[f64]) -> f64 {
    dot(a, a)
}

fn gemm_nn(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    c.fill(0.0);
    for j in 0..n {
        for l in 0..k {
            let blj = b[j * k + l];
            for i in 0..m {
                c[j * m + i] += a[l * m + i] * blj;
            }
        }
    }
}

fn gemm_tn(m: usize, k: usize, n: usize, a: &[f64], b: &[f64], c: &mut [f64]) {
    for j in 0..n {
        for i in 0..k {
            let mut s = 0.0;
            for l in 0..m {
                s += a[i * m + l] * b[j * m + l];
            }
            c[j * k + i] = s;
        }
    }
}

struct BrockettObj {
    p: usize,
    k: usize,
    a_sym: Vec<f64>,
    d_diag: Vec<f64>,
}

impl BrockettObj {
    fn new(p: usize, k: usize, a_sym: Vec<f64>, d_diag: Vec<f64>) -> Self {
        Self { p, k, a_sym, d_diag }
    }
}

impl RiemannianObjective for BrockettObj {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        let mut ax = vec![0.0; self.p * self.k];
        for j in 0..self.k {
            for i in 0..self.p {
                let mut sum = 0.0;
                for l in 0..self.p {
                    sum += self.a_sym[l * self.p + i] * x[j * self.p + l];
                }
                ax[j * self.p + i] = sum;
            }
        }
        let mut f = 0.0;
        for j in 0..self.k {
            let dj = self.d_diag[j];
            for i in 0..self.p {
                let ax_ij = ax[j * self.p + i];
                f += dj * x[j * self.p + i] * ax_ij;
                egrad_out[j * self.p + i] = 2.0 * dj * ax_ij;
            }
        }
        Ok(f)
    }
}

impl RiemannianHvpObjective for BrockettObj {
    fn eval_ehvp(&mut self, _x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        for j in 0..self.k {
            let dj = self.d_diag[j];
            for i in 0..self.p {
                let mut sum = 0.0;
                for l in 0..self.p {
                    sum += self.a_sym[l * self.p + i] * v[j * self.p + l];
                }
                ehvp_out[j * self.p + i] = 2.0 * dj * sum;
            }
        }
        Ok(())
    }
}

struct ProcrustesObj {
    p: usize,
    k: usize,
    a: Vec<f64>,
    b: Vec<f64>,
}

impl RiemannianObjective for ProcrustesObj {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        let mut xa = vec![0.0; self.p * self.k];
        // X (p x k) * A (k x k) - B (p x k)
        gemm_nn(self.p, self.k, self.k, x, &self.a, &mut xa);
        let mut res = vec![0.0; self.p * self.k];
        for i in 0..res.len() {
            res[i] = xa[i] - self.b[i];
        }
        let f = 0.5 * frob_sq(&res);
        // grad = (X A - B) * A^T
        for j in 0..self.k {
            for i in 0..self.p {
                let mut sum = 0.0;
                for l in 0..self.k {
                    sum += res[l * self.p + i] * self.a[l * self.k + j];
                }
                egrad_out[j * self.p + i] = sum;
            }
        }
        Ok(f)
    }
}

impl RiemannianHvpObjective for ProcrustesObj {
    fn eval_ehvp(&mut self, _x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let mut va = vec![0.0; self.p * self.k];
        gemm_nn(self.p, self.k, self.k, v, &self.a, &mut va);
        for j in 0..self.k {
            for i in 0..self.p {
                let mut sum = 0.0;
                for l in 0..self.k {
                    sum += va[l * self.p + i] * self.a[l * self.k + j];
                }
                ehvp_out[j * self.p + i] = sum;
            }
        }
        Ok(())
    }
}

struct QuadraticObj {
    h: Vec<f64>,
    b: Vec<f64>,
}

impl RiemannianObjective for QuadraticObj {
    fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
        let n = x.len();
        let mut hx = vec![0.0; n];
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += self.h[j * n + i] * x[j];
            }
            hx[i] = sum;
        }
        let mut f = 0.5 * dot(x, &hx) - dot(&self.b, x);
        if !f.is_finite() {
            f = f64::NAN;
        }
        for i in 0..n {
            egrad_out[i] = hx[i] - self.b[i];
        }
        Ok(f)
    }
}

impl RiemannianHvpObjective for QuadraticObj {
    fn eval_ehvp(&mut self, _x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
        let n = v.len();
        for i in 0..n {
            let mut sum = 0.0;
            for j in 0..n {
                sum += self.h[j * n + i] * v[j];
            }
            ehvp_out[i] = sum;
        }
        Ok(())
    }
}

fn make_sym_matrix(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut a = vec![0.0; n * n];
    for j in 0..n {
        for i in j..n {
            let v = rng.next_unit_open() * 2.0 - 1.0;
            a[idx(i, j, n)] = v;
            a[idx(j, i, n)] = v;
        }
    }
    a
}

fn make_spd_matrix(n: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64::new(seed);
    let mut m = vec![0.0; n * n];
    for v in &mut m {
        *v = rng.next_unit_open() * 2.0 - 1.0;
    }
    let mut spd = vec![0.0; n * n];
    gemm_tn(n, n, n, &m, &m, &mut spd);
    for i in 0..n {
        spd[idx(i, i, n)] += 0.5;
    }
    spd
}

#[test]
fn test_expm_and_cayley_vjp_against_central_fd() {
    let mut rng = SplitMix64::new(42);
    for &p in &[2usize, 3, 4, 6] {
        let m = p * (p - 1) / 2;
        for &target_norm in &[1e-6_f64, 0.5, core::f64::consts::PI, 2.0 * core::f64::consts::PI] {
            let mut s_vec = vec![0.0; m];
            for v in &mut s_vec {
                *v = rng.next_unit_open() - 0.5;
            }
            let cur_n = dot(&s_vec, &s_vec).sqrt().max(1e-12);
            for v in &mut s_vec {
                *v *= target_norm / cur_n;
            }
            let mut s_skew = vec![0.0; p * p];
            vec_to_skew_isometric(p, &s_vec, &mut s_skew).unwrap();

            let mut cot = vec![0.0; p * p];
            for v in &mut cot {
                *v = rng.next_unit_open() - 0.5;
            }

            let mut exp_out = vec![0.0; p * p];
            let mut grad_skew = vec![0.0; p * p];
            d_expm_skew_vjp(p, &s_skew, &cot, &mut exp_out, &mut grad_skew).unwrap();
            let mut grad_v = vec![0.0; m];
            skew_to_vec_isometric(p, &grad_skew, &mut grad_v).unwrap();

            let h = 1e-6;
            for k in 0..m {
                let mut sp = s_vec.clone();
                let mut sm = s_vec.clone();
                sp[k] += h;
                sm[k] -= h;
                let mut skp = vec![0.0; p * p];
                let mut skm = vec![0.0; p * p];
                vec_to_skew_isometric(p, &sp, &mut skp).unwrap();
                vec_to_skew_isometric(p, &sm, &mut skm).unwrap();
                let mut ep = vec![0.0; p * p];
                let mut em = vec![0.0; p * p];
                let mut d = vec![0.0; p * p];
                let z = vec![0.0; p * p];
                d_expm_skew_vjp(p, &skp, &z, &mut ep, &mut d).unwrap();
                d_expm_skew_vjp(p, &skm, &z, &mut em, &mut d).unwrap();
                let fd = (dot(&cot, &ep) - dot(&cot, &em)) / (2.0 * h);
                assert!(
                    (grad_v[k] - fd).abs() < 1e-8 * (1.0 + fd.abs()),
                    "expm VJP mismatch p={p} norm={target_norm} k={k}: vjp={} fd={fd}",
                    grad_v[k]
                );
            }

            if target_norm < 2.0 {
                let mut cay_out = vec![0.0; p * p];
                d_cayley_skew_vjp(p, &s_skew, &cot, &mut cay_out, &mut grad_skew).unwrap();
                skew_to_vec_isometric(p, &grad_skew, &mut grad_v).unwrap();
                for k in 0..m {
                    let mut sp = s_vec.clone();
                    let mut sm = s_vec.clone();
                    sp[k] += h;
                    sm[k] -= h;
                    let mut skp = vec![0.0; p * p];
                    let mut skm = vec![0.0; p * p];
                    vec_to_skew_isometric(p, &sp, &mut skp).unwrap();
                    vec_to_skew_isometric(p, &sm, &mut skm).unwrap();
                    let mut cp = vec![0.0; p * p];
                    let mut cm = vec![0.0; p * p];
                    let mut d = vec![0.0; p * p];
                    let z = vec![0.0; p * p];
                    d_cayley_skew_vjp(p, &skp, &z, &mut cp, &mut d).unwrap();
                    d_cayley_skew_vjp(p, &skm, &z, &mut cm, &mut d).unwrap();
                    let fd = (dot(&cot, &cp) - dot(&cot, &cm)) / (2.0 * h);
                    assert!(
                        (grad_v[k] - fd).abs() < 1e-8 * (1.0 + fd.abs()),
                        "cayley VJP mismatch p={p} k={k}: vjp={} fd={fd}",
                        grad_v[k]
                    );
                }
            }
        }
    }
}

#[test]
fn gate1_dynamic_trivialization_conjugate_points_pi_and_2pi() {
    // 1) SO(3) at theta = 2*pi conjugate point: S_0 = (2*pi / sqrt(2)) * sqrt(2) on e_01
    let mut o_base3 = vec![0.0; 9];
    SpecialOrthogonal::new(3).unwrap().base_point(&mut o_base3).unwrap();
    // Target rotation around orthogonal axis (1, 2) by pi/3
    let mut target_s = vec![0.0; 3];
    target_s[2] = (core::f64::consts::PI / 3.0) * libm::sqrt(2.0);
    let mut target_skew = vec![0.0; 9];
    vec_to_skew_isometric(3, &target_s, &mut target_skew).unwrap();
    let mut o_target3 = vec![0.0; 9];
    xmanifold_core::pade13_expm_so(3, &target_skew, &mut o_target3).unwrap();

    let mut obj3 = ProcrustesObj {
        p: 3,
        k: 3,
        a: vec![1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0],
        b: {
            let mut b = vec![0.0; 9];
            let a = [1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0];
            gemm_nn(3, 3, 3, &o_target3, &a, &mut b);
            b
        },
    };
    let s0_2pi = vec![2.0 * core::f64::consts::PI * libm::sqrt(2.0), 0.0, 0.0];
    let opts = RiemannianSolverOptions {
        dyntriv_tau: 0.9,
        grad_tol: 1e-8,
        max_iters: 400,
        ..Default::default()
    };

    let rep_static = minimize_static_triv_so(3, &mut obj3, &o_base3, Some(&s0_2pi), &opts);
    assert!(
        rep_static.rgrad_norm > 1.0,
        "expected static expm(S) to stall at theta=2*pi conjugate point, got status={:?} rgrad={}",
        rep_static.status,
        rep_static.rgrad_norm
    );

    let rep_dyn = minimize_dynamic_triv_so(3, &mut obj3, &o_base3, Some(&s0_2pi), &opts);
    assert!(
        rep_dyn.status.is_converged() && rep_dyn.rgrad_norm < 1e-8,
        "DynamicTrivialization failed at theta=2*pi: status={:?} rgrad={}",
        rep_dyn.status,
        rep_dyn.rgrad_norm
    );
    assert!(rep_dyn.recenters >= 1);

    // 2) SO(4) at theta = pi conjugate point: S_0 = pi * (E_10 + E_32) => exp(S_0) = -I_4
    let mut o_base4 = vec![0.0; 16];
    SpecialOrthogonal::new(4).unwrap().base_point(&mut o_base4).unwrap();
    let mut s0_pi = vec![0.0; 6];
    // Pairs (i>j) in col-major lower triangle: (1,0)->0, (2,0)->1, (3,0)->2, (2,1)->3, (3,1)->4, (3,2)->5
    s0_pi[0] = core::f64::consts::PI * libm::sqrt(2.0);
    s0_pi[5] = core::f64::consts::PI * libm::sqrt(2.0);

    // Off-block target rotation in (2,0) and (3,1) planes
    let mut ts4 = vec![0.0; 6];
    ts4[1] = 0.7;
    ts4[4] = -0.5;
    let mut tsk4 = vec![0.0; 16];
    vec_to_skew_isometric(4, &ts4, &mut tsk4).unwrap();
    let mut o_target4 = vec![0.0; 16];
    xmanifold_core::pade13_expm_so(4, &tsk4, &mut o_target4).unwrap();
    let a4 = vec![
        1.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 4.0,
    ];
    let mut b4 = vec![0.0; 16];
    gemm_nn(4, 4, 4, &o_target4, &a4, &mut b4);
    let mut obj4 = ProcrustesObj { p: 4, k: 4, a: a4, b: b4 };

    let rep_static4 = minimize_static_triv_so(4, &mut obj4, &o_base4, Some(&s0_pi), &opts);
    assert!(
        rep_static4.rgrad_norm > 0.5,
        "expected static expm(S) to stall at SO(4) theta=pi conjugate point, got status={:?} rgrad={}",
        rep_static4.status,
        rep_static4.rgrad_norm
    );

    let rep_dyn4 = minimize_dynamic_triv_so(4, &mut obj4, &o_base4, Some(&s0_pi), &opts);
    assert!(
        rep_dyn4.status.is_converged() && rep_dyn4.rgrad_norm < 1e-8,
        "DynamicTrivialization failed at SO(4) theta=pi: status={:?} rgrad={}",
        rep_dyn4.status,
        rep_dyn4.rgrad_norm
    );
    assert!(rep_dyn4.recenters >= 1);

    // 3) 12-seed multi-recentering stress test (Exp & Cayley) across SO(4) & SO(6)
    let mut rng = SplitMix64::new(777);
    for seed in 0..12 {
        let p = if seed % 2 == 0 { 4 } else { 6 };
        let mut u_q = vec![0.0; p * p];
        for v in &mut u_q {
            *v = rng.next_unit_open();
        }
        let mut o0 = vec![0.0; p * p];
        haar_so_from_unit(p, &u_q, &mut o0).unwrap();
        let a_sym = make_sym_matrix(p, 100 + seed as u64);
        let d_diag: Vec<f64> = (1..=p).map(|i| i as f64).collect();
        let mut brockett = BrockettObj::new(p, p, a_sym, d_diag);

        let mut o_dyn = opts;
        o_dyn.dyntriv_map = if seed % 3 == 0 {
            TrivializationMap::Cayley
        } else {
            TrivializationMap::Exp
        };
        o_dyn.max_iters = 800;
        let rep = minimize_dynamic_triv_so(p, &mut brockett, &o0, None, &o_dyn);
        assert!(
            rep.status.is_converged() && rep.rgrad_norm < 1e-8,
            "seed={seed} p={p} failed: status={:?} rgrad={}",
            rep.status,
            rep.rgrad_norm
        );
        assert!(rep.orth_residual < 1e-11);
    }
}

#[test]
fn gate2_rtr_cg_quadratic_convergence_and_strict_sy_positivity() {
    let opts = RiemannianSolverOptions {
        grad_tol: 1e-11,
        max_iters: 300,
        ..Default::default()
    };

    // 1) R-TR-CG on Brockett SO(5) and St(8, 3) (Euclidean & Canonical)
    let so5 = SpecialOrthogonal::new(5).unwrap();
    let mut x0_so5 = vec![0.0; 25];
    let mut rng = SplitMix64::new(2026);
    let u5: Vec<f64> = (0..25).map(|_| rng.next_unit_open()).collect();
    haar_so_from_unit(5, &u5, &mut x0_so5).unwrap();
    let mut brock5 = BrockettObj::new(5, 5, make_sym_matrix(5, 11), (1..=5).map(|i| i as f64).collect());
    let rep_tr_so5 = minimize_rtr_cg(&so5, &mut brock5, &x0_so5, &opts);
    assert!(
        rep_tr_so5.status.is_converged() && rep_tr_so5.rgrad_norm < 1e-11,
        "R-TR-CG SO(5) failed: {:?}",
        rep_tr_so5.status
    );
    assert!(rep_tr_so5.iterations <= 35, "expected fast quadratic convergence, got {} iters", rep_tr_so5.iterations);

    for &metric in &[MetricKind::Euclidean, MetricKind::Canonical] {
        let st = Stiefel::new(8, 3, metric, RetractionKind::Cayley).unwrap();
        let u83: Vec<f64> = (0..24).map(|_| rng.next_unit_open()).collect();
        let mut x0_st = vec![0.0; 24];
        haar_stiefel_from_unit(8, 3, &u83, &mut x0_st).unwrap();
        let mut brock_st = BrockettObj::new(8, 3, make_sym_matrix(8, 22), vec![1.0, 2.5, 4.0]);
        let rep_tr = minimize_rtr_cg(&st, &mut brock_st, &x0_st, &opts);
        assert!(
            rep_tr.status.is_converged() && rep_tr.rgrad_norm < 1e-11,
            "R-TR-CG St(8,3) {:?} failed: {:?}",
            metric,
            rep_tr.status
        );
        assert!(rep_tr.iterations <= 40);

        // Strict <s, y> > 0 in R-LBFGS & R-BFGS-HZ
        let mut opts_qn = opts;
        opts_qn.grad_tol = 1e-8;
        let rep_lbfgs = minimize_rlbfgs(&st, &mut brock_st, &x0_st, &opts_qn);
        assert!(rep_lbfgs.status.is_converged() && rep_lbfgs.rgrad_norm < 1e-8);
        assert!(rep_lbfgs.accepted_qn_pairs > 0 && rep_lbfgs.min_sy_curvature > 0.0);

        let rep_bfgs = minimize_rbfgs_hz(&st, &mut brock_st, &x0_st, &opts_qn);
        assert!(rep_bfgs.status.is_converged() && rep_bfgs.rgrad_norm < 1e-8);
        assert!(rep_bfgs.accepted_qn_pairs > 0 && rep_bfgs.min_sy_curvature > 0.0);
    }

    // 2) R-TR-CG (exact + FD) and R-LBFGS on CorrPolyHyperbolic(5) & SpdLogCholesky(5)
    let phc = CorrPolyHyperbolic::new(5).unwrap();
    let mut x0_phc = vec![0.0; phc.ambient_dim()];
    phc.base_point(&mut x0_phc).unwrap();
    let mut q_phc = QuadraticObj {
        h: make_spd_matrix(phc.ambient_dim(), 33),
        b: (0..phc.ambient_dim()).map(|i| 0.1 * (i as f64 + 1.0)).collect(),
    };
    let rep_phc_tr = minimize_rtr_cg(&phc, &mut q_phc, &x0_phc, &opts);
    assert!(rep_phc_tr.status.is_converged() && rep_phc_tr.rgrad_norm < 1e-11);

    let spd = SpdLogCholesky::new(4).unwrap();
    let mut x0_spd = vec![0.0; spd.ambient_dim()];
    spd.base_point(&mut x0_spd).unwrap();
    let mut q_spd = QuadraticObj {
        h: make_spd_matrix(spd.ambient_dim(), 44),
        b: (0..spd.ambient_dim()).map(|i| -0.05 * (i as f64)).collect(),
    };
    let mut opts_fd = opts;
    opts_fd.grad_tol = 1e-8;
    let rep_spd_fd = minimize_rtr_cg_fd(&spd, &mut q_spd, &x0_spd, &opts_fd);
    assert!(rep_spd_fd.status.is_converged() && rep_spd_fd.rgrad_norm < 1e-8);

    // 3) R-CG (Hager-Zhang & Dai-Yuan) on Sphere(20), Oblique(6, 4), and Product2
    let sph = Sphere::new(20).unwrap();
    let mut x0_sph = vec![0.0; 20];
    sph.base_point(&mut x0_sph).unwrap();
    let mut q_sph = QuadraticObj {
        h: make_spd_matrix(20, 55),
        b: vec![0.2; 20],
    };
    for &variant in &[RCgVariant::HagerZhang, RCgVariant::DaiYuan] {
        let mut o_cg = opts_fd;
        o_cg.rcg_variant = variant;
        o_cg.max_iters = 800;
        let rep_cg = minimize_rcg(&sph, &mut q_sph, &x0_sph, &o_cg);
        assert!(rep_cg.status.is_converged() && rep_cg.rgrad_norm < 1e-8);
    }

    let obl = Oblique::new(6, 4).unwrap();
    let mut x0_obl = vec![0.0; 24];
    obl.base_point(&mut x0_obl).unwrap();
    let mut q_obl = QuadraticObj {
        h: make_spd_matrix(24, 66),
        b: vec![0.1; 24],
    };
    let rep_obl = minimize_rlbfgs(&obl, &mut q_obl, &x0_obl, &opts_fd);
    assert!(rep_obl.status.is_converged() && rep_obl.rgrad_norm < 1e-8);
    assert!(rep_obl.min_sy_curvature > 0.0);

    let prod = Product2 {
        first: Sphere::new(4).unwrap(),
        second: SpecialOrthogonal::new(3).unwrap(),
    };
    let mut x0_prod = vec![0.0; prod.ambient_dim()];
    prod.base_point(&mut x0_prod).unwrap();
    let mut q_prod = QuadraticObj {
        h: make_spd_matrix(prod.ambient_dim(), 77),
        b: vec![0.15; prod.ambient_dim()],
    };
    let rep_prod = minimize_rbfgs_hz(&prod, &mut q_prod, &x0_prod, &opts_fd);
    assert!(rep_prod.status.is_converged() && rep_prod.rgrad_norm < 1e-8);
    assert!(rep_prod.min_sy_curvature > 0.0);
}

#[test]
fn gate3_landing_flow_invariant_tube_under_degenerate_singular_values() {
    let mut rng = SplitMix64::new(999);
    let opts = RiemannianSolverOptions {
        grad_tol: 1e-8,
        max_iters: 1200,
        max_evals: 12000,
        landing_lambda: 2.0,
        landing_eps_max: 0.25,
        landing_polish: false,
        ..Default::default()
    };

    // 1) SO(6) Procrustes with clustered/degenerate singular values sigma = [2, 2, 2, 1+1e-10, 1, 1]
    let p = 6;
    let u_a = {
        let raw: Vec<f64> = (0..p * p).map(|_| rng.next_unit_open()).collect();
        let mut q = vec![0.0; p * p];
        haar_so_from_unit(p, &raw, &mut q).unwrap();
        q
    };
    let v_a = {
        let raw: Vec<f64> = (0..p * p).map(|_| rng.next_unit_open()).collect();
        let mut q = vec![0.0; p * p];
        haar_so_from_unit(p, &raw, &mut q).unwrap();
        q
    };
    let sigmas = [2.0, 2.0, 2.0, 1.0 + 1e-10, 1.0, 1.0];
    let mut u_sig = vec![0.0; p * p];
    for j in 0..p {
        for i in 0..p {
            u_sig[idx(i, j, p)] = u_a[idx(i, j, p)] * sigmas[j];
        }
    }
    let mut a_deg = vec![0.0; p * p];
    gemm_nn(p, p, p, &u_sig, &v_a, &mut a_deg);
    let o_star = {
        let raw: Vec<f64> = (0..p * p).map(|_| rng.next_unit_open()).collect();
        let mut q = vec![0.0; p * p];
        haar_so_from_unit(p, &raw, &mut q).unwrap();
        q
    };
    let mut b_deg = vec![0.0; p * p];
    gemm_nn(p, p, p, &o_star, &a_deg, &mut b_deg);
    let mut x0_so = vec![0.0; p * p];
    let raw0: Vec<f64> = (0..p * p).map(|_| rng.next_unit_open()).collect();
    haar_so_from_unit(p, &raw0, &mut x0_so).unwrap();

    let so6 = SpecialOrthogonal::new(6).unwrap();
    let mut proc_so = ProcrustesObj { p: 6, k: 6, a: a_deg, b: b_deg };
    let rep_so = minimize_landing_so(&so6, &mut proc_so, &x0_so, &opts);
    assert!(
        rep_so.max_orth_error <= opts.landing_eps_max,
        "Landing SO(6) violated invariant tube: max_orth_error={}",
        rep_so.max_orth_error
    );
    assert!(
        rep_so.status.is_converged() && rep_so.rgrad_norm < 1e-8 && rep_so.orth_residual < 1e-8,
        "Landing SO(6) failed: status={:?} rgrad={} orth={}",
        rep_so.status,
        rep_so.rgrad_norm,
        rep_so.orth_residual
    );
    assert!(so6.check_point(&rep_so.x, 1e-7).is_ok());

    // 2) Stiefel(10, 4) with degenerate eigenvalues in Brockett + degenerate Procrustes
    let st = Stiefel::new(10, 4, MetricKind::Canonical, RetractionKind::Cayley).unwrap();
    let raw_st: Vec<f64> = (0..40).map(|_| rng.next_unit_open()).collect();
    let mut x0_st = vec![0.0; 40];
    haar_stiefel_from_unit(10, 4, &raw_st, &mut x0_st).unwrap();
    let mut brock_deg = BrockettObj::new(
        10,
        4,
        make_sym_matrix(10, 88),
        vec![1.0, 1.0 + 1e-12, 2.0, 2.0 + 1e-14],
    );
    let rep_st = minimize_landing_stiefel(&st, &mut brock_deg, &x0_st, &opts);
    assert!(
        rep_st.max_orth_error <= opts.landing_eps_max,
        "Landing St(10,4) violated invariant tube: max_orth_error={}",
        rep_st.max_orth_error
    );
    assert!(
        rep_st.status.is_converged() && rep_st.rgrad_norm < 1e-8 && rep_st.orth_residual < 1e-8,
        "Landing St(10,4) failed: status={:?} rgrad={} orth={}",
        rep_st.status,
        rep_st.rgrad_norm,
        rep_st.orth_residual
    );
}

#[test]
fn gate5_m3_round1_audit_regressions() {
    struct NanOrStiffObj {
        mode: u8, // 0 = NaN grad, 1 = stiff 1e12 grad, 2 = abort on 2nd eval
        calls: usize,
    }
    impl RiemannianObjective for NanOrStiffObj {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            self.calls += 1;
            match self.mode {
                0 => {
                    egrad_out.fill(f64::NAN);
                    Ok(1.0)
                }
                1 => {
                    for (i, g) in egrad_out.iter_mut().enumerate() {
                        *g = 1e12 * (x[i] - 0.1);
                    }
                    Ok(0.5 * 1e12 * frob_sq(x))
                }
                _ => {
                    if self.calls >= 2 {
                        Err(EvalError::CallbackAborted)
                    } else {
                        for (i, g) in egrad_out.iter_mut().enumerate() {
                            *g = 100.0 * ((i as f64) + 1.0);
                        }
                        Ok(50.0 * frob_sq(x))
                    }
                }
            }
        }
    }
    impl RiemannianHvpObjective for NanOrStiffObj {
        fn eval_ehvp(&mut self, _x: &[f64], v: &[f64], ehvp_out: &mut [f64]) -> Result<(), EvalError> {
            ehvp_out.copy_from_slice(v);
            Ok(())
        }
    }

    let so3 = SpecialOrthogonal::new(3).unwrap();
    let mut x0 = vec![0.0; 9];
    so3.base_point(&mut x0).unwrap();
    let opts = RiemannianSolverOptions::default();

    // 1) NaN initial gradient must return EvalFailed across all solvers
    let mut nan_obj = NanOrStiffObj { mode: 0, calls: 0 };
    assert_eq!(minimize_rlbfgs(&so3, &mut nan_obj, &x0, &opts).status, xmanifold_core::SolveStatus::EvalFailed);
    assert_eq!(minimize_rbfgs_hz(&so3, &mut nan_obj, &x0, &opts).status, xmanifold_core::SolveStatus::EvalFailed);
    assert_eq!(minimize_rtr_cg(&so3, &mut nan_obj, &x0, &opts).status, xmanifold_core::SolveStatus::EvalFailed);
    assert_eq!(minimize_rcg(&so3, &mut nan_obj, &x0, &opts).status, xmanifold_core::SolveStatus::EvalFailed);
    assert_eq!(minimize_landing_so(&so3, &mut nan_obj, &x0, &opts).status, xmanifold_core::SolveStatus::EvalFailed);
    assert_eq!(minimize_dynamic_triv_so(3, &mut nan_obj, &x0, None, &opts).status, xmanifold_core::SolveStatus::EvalFailed);

    // 2) Stiff 1e12 gradient in LandingFlow must not panic in clamp()
    let mut stiff = NanOrStiffObj { mode: 1, calls: 0 };
    let stiff_opts = RiemannianSolverOptions {
        max_iters: 10,
        landing_eps_max: 0.25,
        ..Default::default()
    };
    let rep_stiff = minimize_landing_so(&so3, &mut stiff, &x0, &stiff_opts);
    assert!(rep_stiff.max_orth_error <= stiff_opts.landing_eps_max);

    // 3) CallbackAborted during line search must propagate cleanly
    let mut abort_l = NanOrStiffObj { mode: 2, calls: 0 };
    assert_eq!(
        minimize_rlbfgs(&so3, &mut abort_l, &x0, &opts).status,
        xmanifold_core::SolveStatus::CallbackAborted
    );
    let mut abort_d = NanOrStiffObj { mode: 2, calls: 0 };
    assert_eq!(
        minimize_dynamic_triv_so(3, &mut abort_d, &x0, None, &opts).status,
        xmanifold_core::SolveStatus::CallbackAborted
    );
}

#[test]
fn test_rlbfgs_so3_collinear_geodesic_convergence() {
    struct TargetId;
    impl RiemannianObjective for TargetId {
        fn eval_cost_egrad(&mut self, x: &[f64], egrad_out: &mut [f64]) -> Result<f64, EvalError> {
            let eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            let mut f = 0.0;
            for i in 0..9 {
                let d = x[i] - eye[i];
                f += d * d;
                egrad_out[i] = 2.0 * d;
            }
            Ok(f)
        }
    }
    let so3 = SpecialOrthogonal::new(3).unwrap();
    let s = 0.866_025_403_784_438_6;
    let x0 = [1.0, 0.0, 0.0, 0.0, -0.5, -s, 0.0, s, -0.5];
    let opts = RiemannianSolverOptions::default();
    let mut obj = TargetId;
    let rep = minimize_rlbfgs(&so3, &mut obj, &x0, &opts);
    assert!(rep.status.is_converged(), "status={:?}", rep.status);
    assert!(rep.f_val < 1e-16, "f_val={}", rep.f_val);
    assert!(rep.rgrad_norm < 1e-8, "rgrad={}", rep.rgrad_norm);
}
