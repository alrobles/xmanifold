use std::time::Instant;

use xmanifold_core::{
    dedup_b_plus_solutions, haar_so_from_unit, haar_stiefel_from_unit, pade13_expm_so,
    quotient_distance_b_plus, rodrigues_expm_so3, AsymEllipsoidState, Euclidean, Manifold,
    ManifoldBlock, MetricKind, Oblique, Product2, ProductManifold, RetractionKind,
    SpecialOrthogonal, Sphere, SplitMix64, Stiefel,
};

fn l2_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| {
            let d = x - y;
            d * d
        })
        .sum::<f64>()
        .sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn random_point_and_tangent<M: Manifold>(
    m: &M,
    rng: &mut SplitMix64,
    scale: f64,
) -> (Vec<f64>, Vec<f64>) {
    let d = m.ambient_dim();
    let mut raw = vec![0.0; d];
    for v in &mut raw {
        *v = rng.next_unit_open() * 2.0 - 1.0;
    }
    let mut x = vec![0.0; d];
    m.project_point(&raw, &mut x).expect("project_point");

    let mut u = vec![0.0; d];
    for v in &mut u {
        *v = rng.next_unit_open() * 2.0 - 1.0;
    }
    let mut xi = vec![0.0; d];
    m.proj_tangent(&x, &u, &mut xi).expect("proj_tangent");
    let nrm = m.norm(&x, &xi).expect("norm");
    if nrm > 1e-12 {
        for v in &mut xi {
            *v *= scale / nrm;
        }
    }
    (x, xi)
}

fn check_retraction_slope<M: Manifold>(m: &M, kind: RetractionKind, rng: &mut SplitMix64) {
    let (x, xi) = random_point_and_tangent(m, rng, 1.0);
    let d = m.ambient_dim();
    let t1 = 1e-3;
    let t2 = 1e-5;

    let mut x_t1 = vec![0.0; d];
    let mut x_t2 = vec![0.0; d];
    let xi1: Vec<f64> = xi.iter().map(|v| v * t1).collect();
    let xi2: Vec<f64> = xi.iter().map(|v| v * t2).collect();

    m.retract_with(kind, &x, &xi1, &mut x_t1).expect("retract t1");
    m.retract_with(kind, &x, &xi2, &mut x_t2).expect("retract t2");
    assert!(m.check_point(&x_t1, 1e-12).is_ok());
    assert!(m.check_point(&x_t2, 1e-12).is_ok());

    let lin1: Vec<f64> = x.iter().zip(xi1.iter()).map(|(a, b)| a + b).collect();
    let lin2: Vec<f64> = x.iter().zip(xi2.iter()).map(|(a, b)| a + b).collect();
    let e1 = l2_diff(&x_t1, &lin1);
    let e2 = l2_diff(&x_t2, &lin2);
    if e1 > 1e-14 && e2 > 1e-15 {
        let slope = (e1.log10() - e2.log10()) / (t1.log10() - t2.log10());
        assert!(
            slope >= 1.95,
            "{} {:?} 1st-order slope {} < 1.95 (e1={e1}, e2={e2})",
            m.name(),
            kind,
            slope
        );
    }
}

/// Smooth non-linear objective f(x) = 0.5 * x^T A x + b^T x + 0.25 * ||C x||^4
struct SmoothObjective {
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    d: usize,
}

impl SmoothObjective {
    fn new(d: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let mut raw_a = vec![0.0; d * d];
        for v in &mut raw_a {
            *v = (rng.next_unit_open() - 0.5) * 0.6;
        }
        let mut a = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[j * d + i] = 0.5 * (raw_a[j * d + i] + raw_a[i * d + j]);
            }
        }
        let b: Vec<f64> = (0..d).map(|_| (rng.next_unit_open() - 0.5) * 0.7).collect();
        let c: Vec<f64> = (0..d).map(|_| (rng.next_unit_open() - 0.5) * 0.5).collect();
        Self { a, b, c, d }
    }

    fn eval_grad_hvp(&self, x: &[f64], xi: &[f64]) -> (f64, Vec<f64>, Vec<f64>) {
        let mut ax = vec![0.0; self.d];
        let mut axi = vec![0.0; self.d];
        for i in 0..self.d {
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            for j in 0..self.d {
                let aij = self.a[j * self.d + i];
                s1 += aij * x[j];
                s2 += aij * xi[j];
            }
            ax[i] = s1;
            axi[i] = s2;
        }
        let cx = dot(&self.c, x);
        let cxi = dot(&self.c, xi);
        let val = 0.5 * dot(x, &ax) + dot(&self.b, x) + 0.25 * cx.powi(4);
        let mut grad = vec![0.0; self.d];
        let mut hvp = vec![0.0; self.d];
        for i in 0..self.d {
            grad[i] = ax[i] + self.b[i] + cx.powi(3) * self.c[i];
            hvp[i] = axi[i] + 3.0 * cx.powi(2) * cxi * self.c[i];
        }
        (val, grad, hvp)
    }
}

fn check_grad_and_weingarten<M: Manifold>(m: &M, seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let (x, xi) = random_point_and_tangent(m, &mut rng, 0.7);
    let d = m.ambient_dim();
    let u_eta: Vec<f64> = (0..d).map(|_| rng.next_unit_open() * 2.0 - 1.0).collect();
    let mut eta = vec![0.0; d];
    m.proj_tangent(&x, &u_eta, &mut eta).expect("proj_tangent eta");
    let eta_nrm = m.norm(&x, &eta).expect("norm eta");
    if eta_nrm > 1e-12 {
        for v in &mut eta {
            *v *= 0.7 / eta_nrm;
        }
    }

    assert!(m.check_point(&x, 1e-12).is_ok());
    assert!(m.check_tangent(&x, &xi, 1e-12).is_ok());

    let obj = SmoothObjective::new(d, seed ^ 0xA5A5_5A5A);
    let (_, egrad, ehvp_xi) = obj.eval_grad_hvp(&x, &xi);
    let (_, _, ehvp_eta) = obj.eval_grad_hvp(&x, &eta);

    let mut rgrad = vec![0.0; d];
    m.egrad_to_rgrad(&x, &egrad, &mut rgrad).expect("rgrad");
    assert!(m.check_tangent(&x, &rgrad, 1e-12).is_ok());

    // Central FD directional derivative along Exp retraction
    let h = 1e-6;
    let xi_p: Vec<f64> = xi.iter().map(|v| h * v).collect();
    let xi_m: Vec<f64> = xi.iter().map(|v| -h * v).collect();
    let mut xp = vec![0.0; d];
    let mut xm = vec![0.0; d];
    m.retract_with(RetractionKind::Exp, &x, &xi_p, &mut xp).expect("exp +h");
    m.retract_with(RetractionKind::Exp, &x, &xi_m, &mut xm).expect("exp -h");
    let (fp, _, _) = obj.eval_grad_hvp(&xp, &xi);
    let (fm, _, _) = obj.eval_grad_hvp(&xm, &xi);
    let (f0, _, _) = obj.eval_grad_hvp(&x, &xi);

    let fd_grad = (fp - fm) / (2.0 * h);
    let rgrad_dir = m.inner(&x, &rgrad, &xi).expect("inner grad");
    assert!(
        (fd_grad - rgrad_dir).abs() < 1e-9,
        "{} grad mismatch: fd={fd_grad}, rgrad={rgrad_dir}",
        m.name()
    );

    let mut rhvp_xi = vec![0.0; d];
    let mut rhvp_eta = vec![0.0; d];
    m.weingarten_hvp(&x, &egrad, &ehvp_xi, &xi, &mut rhvp_xi)
        .expect("weingarten xi");
    m.weingarten_hvp(&x, &egrad, &ehvp_eta, &eta, &mut rhvp_eta)
        .expect("weingarten eta");
    assert!(m.check_tangent(&x, &rhvp_xi, 1e-12).is_ok());

    // Self-adjointness of Weingarten Hessian
    let lhs = m.inner(&x, &rhvp_xi, &eta).expect("lhs");
    let rhs = m.inner(&x, &xi, &rhvp_eta).expect("rhs");
    assert!(
        (lhs - rhs).abs() < 1e-11,
        "{} Hessian not self-adjoint: lhs={lhs}, rhs={rhs}",
        m.name()
    );

    // Geodesic / 2nd-order retraction second-order directional derivative
    // Note: Stiefel(Exp) is the Canonical geodesic, whereas Stiefel(Polar) is 2nd-order
    // for the Euclidean metric.
    let second_order_kind = if m.name() == "Stiefel" && m.metric_kind() == MetricKind::Euclidean {
        RetractionKind::Polar
    } else {
        RetractionKind::Exp
    };
    let h2 = 1e-4;
    let xi2_p: Vec<f64> = xi.iter().map(|v| h2 * v).collect();
    let xi2_m: Vec<f64> = xi.iter().map(|v| -h2 * v).collect();
    m.retract_with(second_order_kind, &x, &xi2_p, &mut xp).expect("retract +h2");
    m.retract_with(second_order_kind, &x, &xi2_m, &mut xm).expect("retract -h2");
    let (fp2, _, _) = obj.eval_grad_hvp(&xp, &xi);
    let (fm2, _, _) = obj.eval_grad_hvp(&xm, &xi);
    let fd_hess = (fp2 - 2.0 * f0 + fm2) / (h2 * h2);
    let h_quad = m.inner(&x, &rhvp_xi, &xi).expect("hess quad");
    assert!(
        (fd_hess - h_quad).abs() < 1e-6,
        "{} geodesic 2nd deriv mismatch: fd={fd_hess}, hess={h_quad}",
        m.name()
    );
}

#[test]
fn gate1_retraction_taylor_slopes_and_geodesic_agreement() {
    let mut rng = SplitMix64::new(42);
    check_retraction_slope(&Euclidean::new(5).unwrap(), RetractionKind::Exp, &mut rng);
    check_retraction_slope(&Sphere::new(6).unwrap(), RetractionKind::Exp, &mut rng);
    check_retraction_slope(&Sphere::new(6).unwrap(), RetractionKind::Normalized, &mut rng);
    check_retraction_slope(&Oblique::new(4, 3).unwrap(), RetractionKind::Exp, &mut rng);

    for &p in &[2usize, 3, 5] {
        let so = SpecialOrthogonal::new(p).unwrap();
        check_retraction_slope(&so, RetractionKind::Exp, &mut rng);
        check_retraction_slope(&so, RetractionKind::Cayley, &mut rng);
        check_retraction_slope(&so, RetractionKind::QrPosDiag, &mut rng);
    }

    let st = Stiefel::new(7, 3, MetricKind::Canonical, RetractionKind::Cayley).unwrap();
    check_retraction_slope(&st, RetractionKind::Cayley, &mut rng);
    check_retraction_slope(&st, RetractionKind::QrPosDiag, &mut rng);
    check_retraction_slope(&st, RetractionKind::Polar, &mut rng);
    check_retraction_slope(&st, RetractionKind::Exp, &mut rng);

    // 2nd-order agreement between Cayley and Exp (slope >= 2.95)
    for (m, name) in [
        (
            ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(5).unwrap()),
            "SO(5)",
        ),
        (
            ManifoldBlock::Stiefel(
                Stiefel::new(7, 3, MetricKind::Canonical, RetractionKind::Cayley).unwrap(),
            ),
            "St(7,3)",
        ),
    ] {
        let (x, xi) = random_point_and_tangent(&m, &mut rng, 1.0);
        let d = m.ambient_dim();
        let (t1, t2) = (1e-2, 1e-3);
        let mut r_c1 = vec![0.0; d];
        let mut r_e1 = vec![0.0; d];
        let mut r_c2 = vec![0.0; d];
        let mut r_e2 = vec![0.0; d];
        let xi1: Vec<f64> = xi.iter().map(|v| v * t1).collect();
        let xi2: Vec<f64> = xi.iter().map(|v| v * t2).collect();
        m.retract_with(RetractionKind::Cayley, &x, &xi1, &mut r_c1).unwrap();
        m.retract_with(RetractionKind::Exp, &x, &xi1, &mut r_e1).unwrap();
        m.retract_with(RetractionKind::Cayley, &x, &xi2, &mut r_c2).unwrap();
        m.retract_with(RetractionKind::Exp, &x, &xi2, &mut r_e2).unwrap();
        let d1 = l2_diff(&r_c1, &r_e1);
        let d2 = l2_diff(&r_c2, &r_e2);
        let slope = (d1.log10() - d2.log10()) / (t1.log10() - t2.log10());
        assert!(slope >= 2.95, "{name} Cayley-Exp 2nd-order slope {slope} < 2.95");
    }

    let prod = ProductManifold::new(vec![
        ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(3).unwrap()),
        ManifoldBlock::Sphere(Sphere::new(4).unwrap()),
        ManifoldBlock::Euclidean(Euclidean::new(3).unwrap()),
    ])
    .unwrap();
    check_retraction_slope(&prod, RetractionKind::Exp, &mut rng);
}

#[test]
fn gate2_grad_weingarten_hessian_and_transport_all_manifolds() {
    check_grad_and_weingarten(&Euclidean::new(5).unwrap(), 101);
    check_grad_and_weingarten(&Sphere::new(6).unwrap(), 102);
    check_grad_and_weingarten(&Oblique::new(4, 3).unwrap(), 103);
    check_grad_and_weingarten(&SpecialOrthogonal::new(2).unwrap(), 104);
    check_grad_and_weingarten(&SpecialOrthogonal::new(3).unwrap(), 105);
    check_grad_and_weingarten(&SpecialOrthogonal::new(5).unwrap(), 106);
    check_grad_and_weingarten(
        &Stiefel::new(7, 3, MetricKind::Euclidean, RetractionKind::Cayley).unwrap(),
        107,
    );
    check_grad_and_weingarten(
        &Stiefel::new(7, 3, MetricKind::Canonical, RetractionKind::Cayley).unwrap(),
        108,
    );
    check_grad_and_weingarten(
        &Product2 {
            first: SpecialOrthogonal::new(3).unwrap(),
            second: Euclidean::new(4).unwrap(),
        },
        109,
    );

    // Isometric transport preservation on Sphere and SO(5)
    let mut rng = SplitMix64::new(777);
    let sp = Sphere::new(6).unwrap();
    let (x, xi) = random_point_and_tangent(&sp, &mut rng, 0.4);
    let u_eta: Vec<f64> = (0..6).map(|_| rng.next_unit_open() * 2.0 - 1.0).collect();
    let mut eta = vec![0.0; 6];
    sp.proj_tangent(&x, &u_eta, &mut eta).unwrap();
    let mut x_new = vec![0.0; 6];
    let mut eta_t = vec![0.0; 6];
    sp.retract(&x, &xi, &mut x_new).unwrap();
    sp.vector_transport(&x, &xi, &eta, &x_new, &mut eta_t).unwrap();
    assert!((sp.norm(&x, &eta).unwrap() - sp.norm(&x_new, &eta_t).unwrap()).abs() < 1e-13);

    let so5 = SpecialOrthogonal::new(5).unwrap();
    let (ox, oxi) = random_point_and_tangent(&so5, &mut rng, 0.4);
    let u_oeta: Vec<f64> = (0..25).map(|_| rng.next_unit_open() * 2.0 - 1.0).collect();
    let mut oeta = vec![0.0; 25];
    so5.proj_tangent(&ox, &u_oeta, &mut oeta).unwrap();
    let mut ox_new = vec![0.0; 25];
    let mut oeta_t = vec![0.0; 25];
    so5.retract(&ox, &oxi, &mut ox_new).unwrap();
    so5.vector_transport(&ox, &oxi, &oeta, &ox_new, &mut oeta_t).unwrap();
    assert!((so5.norm(&ox, &oeta).unwrap() - so5.norm(&ox_new, &oeta_t).unwrap()).abs() < 1e-13);
}

#[test]
fn gate3_10k_chained_retraction_drift() {
    let mut rng = SplitMix64::new(2026);
    for (m, kind) in [
        (
            ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(3).unwrap()),
            RetractionKind::Exp,
        ),
        (
            ManifoldBlock::SpecialOrthogonal(SpecialOrthogonal::new(5).unwrap()),
            RetractionKind::Cayley,
        ),
        (
            ManifoldBlock::Stiefel(
                Stiefel::new(8, 3, MetricKind::Canonical, RetractionKind::Cayley).unwrap(),
            ),
            RetractionKind::Cayley,
        ),
        (
            ManifoldBlock::Stiefel(
                Stiefel::new(8, 3, MetricKind::Euclidean, RetractionKind::Polar).unwrap(),
            ),
            RetractionKind::Polar,
        ),
        (
            ManifoldBlock::Sphere(Sphere::new(6).unwrap()),
            RetractionKind::Exp,
        ),
    ] {
        let d = m.ambient_dim();
        let mut x = vec![0.0; d];
        m.base_point(&mut x).unwrap();
        let mut next = vec![0.0; d];
        let mut u = vec![0.0; d];
        let mut xi = vec![0.0; d];
        for _ in 0..10_000 {
            for val in &mut u {
                *val = (rng.next_unit_open() - 0.5) * 0.2;
            }
            m.proj_tangent(&x, &u, &mut xi).unwrap();
            m.retract_with(kind, &x, &xi, &mut next).unwrap();
            x.copy_from_slice(&next);
        }
        let res = m.check_point(&x, -1.0).unwrap();
        assert!(res < 1e-11, "{} {:?} 10k drift too large: {res}", m.name(), kind);
    }
}

#[test]
fn gate4_rodrigues_parity_and_speed_vs_pade13() {
    let mut rng = SplitMix64::new(303);
    let mut r_rod = [0.0; 9];
    let mut r_pad = [0.0; 9];

    for &theta in &[0.0, 1e-12, 1e-6, 1e-4, 0.5, core::f64::consts::PI - 1e-3, core::f64::consts::PI] {
        let mut ax = [0.3, -0.5, 0.8];
        let n = l2_norm(&ax);
        for v in &mut ax {
            *v *= theta / n;
        }
        let omega = [
            0.0, ax[2], -ax[1],
            -ax[2], 0.0, ax[0],
            ax[1], -ax[0], 0.0,
        ];
        rodrigues_expm_so3(&omega, &mut r_rod).unwrap();
        pade13_expm_so(3, &omega, &mut r_pad).unwrap();
        let err = l2_diff(&r_rod, &r_pad);
        assert!(err < 1e-13, "Rodrigues vs Pade13 mismatch at theta={theta}: {err}");
    }

    let n_iters = 20_000usize;
    let mut omegas = Vec::with_capacity(n_iters);
    for _ in 0..n_iters {
        let wx = (rng.next_unit_open() - 0.5) * 3.0;
        let wy = (rng.next_unit_open() - 0.5) * 3.0;
        let wz = (rng.next_unit_open() - 0.5) * 3.0;
        omegas.push([0.0, wz, -wy, -wz, 0.0, wx, wy, -wx, 0.0]);
    }

    let t0 = Instant::now();
    let mut acc_rod = 0.0;
    for om in &omegas {
        rodrigues_expm_so3(om, &mut r_rod).unwrap();
        acc_rod += r_rod[0];
    }
    let dt_rod = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut acc_pad = 0.0;
    for om in &omegas {
        pade13_expm_so(3, om, &mut r_pad).unwrap();
        acc_pad += r_pad[0];
    }
    let dt_pad = t1.elapsed().as_secs_f64();

    assert!((acc_rod - acc_pad).abs() < 1e-8);
    let speedup = dt_pad / dt_rod.max(1e-9);
    assert!(
        speedup >= 3.0,
        "p=3 Rodrigues speedup {speedup:.2}x < 3.0x (rod={dt_rod:.4}s, pade={dt_pad:.4}s)"
    );
}

#[test]
fn gate4_mezzadri_haar_and_bp_plus_quotient_collapse() {
    let mut rng = SplitMix64::new(909);

    // Boundary unit cube clamping (0.0 and 1.0 must stay finite and orthogonal)
    let mut out3 = [0.0; 9];
    haar_so_from_unit(3, &[0.0, 1.0, 0.5, 0.0, 1.0, 0.2, 0.8, 0.0, 1.0], &mut out3).unwrap();
    let so3 = SpecialOrthogonal::new(3).unwrap();
    assert!(so3.check_point(&out3, 1e-12).is_ok());

    // Haar moment unbiasedness on SO(4)
    let so4 = SpecialOrthogonal::new(4).unwrap();
    let mut mean_entry = [0.0; 16];
    let mut mean_sq = [0.0; 16];
    let n_draws = 1500usize;
    let mut u_buf = vec![0.0; 16];
    let mut o_buf = vec![0.0; 16];
    for _ in 0..n_draws {
        for v in &mut u_buf {
            *v = rng.next_unit_open();
        }
        haar_so_from_unit(4, &u_buf, &mut o_buf).unwrap();
        assert!(so4.check_point(&o_buf, 1e-12).is_ok());
        for i in 0..16 {
            mean_entry[i] += o_buf[i];
            mean_sq[i] += o_buf[i] * o_buf[i];
        }
    }
    for i in 0..16 {
        assert!((mean_entry[i] / (n_draws as f64)).abs() < 0.06);
        assert!(((mean_sq[i] / (n_draws as f64)) - 0.25).abs() < 0.05);
    }

    // Haar Stiefel(7, 3)
    let st73 = Stiefel::new(7, 3, MetricKind::Canonical, RetractionKind::Cayley).unwrap();
    let u_st: Vec<f64> = (0..21).map(|_| rng.next_unit_open()).collect();
    let mut x_st = vec![0.0; 21];
    haar_stiefel_from_unit(7, 3, &u_st, &mut x_st).unwrap();
    assert!(st73.check_point(&x_st, 1e-12).is_ok());

    // Plant 5 distinct asymmetric niche optima on SO(5) x R_+^{10}, generate 20 B_p^+ mirror
    // copies per basin (100 total), and verify 100% collapse down to the exact 5 basins.
    let p = 5usize;
    let so5 = SpecialOrthogonal::new(p).unwrap();
    let mut bases = Vec::new();
    for b in 0..5 {
        let u: Vec<f64> = (0..(p * p)).map(|_| rng.next_unit_open()).collect();
        let mut o = vec![0.0; p * p];
        haar_so_from_unit(p, &u, &mut o).unwrap();
        assert!(so5.check_point(&o, 1e-12).is_ok());
        let sl: Vec<f64> = (0..p).map(|j| 0.5 + (b as f64) * 0.7 + (j as f64) * 0.3).collect();
        let sr: Vec<f64> = (0..p).map(|j| 1.2 + (b as f64) * 0.4 + (j as f64) * 0.6).collect();
        bases.push(AsymEllipsoidState::new(p, o, sl, sr).unwrap());
    }

    let mut all_copies = Vec::with_capacity(100);
    for base in &bases {
        for _ in 0..20 {
            let mut perm: Vec<usize> = (0..p).collect();
            for i in (1..p).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                perm.swap(i, j);
            }
            let mut signs: Vec<i8> = (0..p)
                .map(|_| if (rng.next_u64() & 1) == 0 { 1 } else { -1 })
                .collect();
            // Compute parity and enforce det = +1
            let copy = base.apply_signed_perm(&perm, &signs).unwrap();
            let det = so5.check_point(&copy.o_colmajor, -1.0).unwrap();
            let fixed = if det > 1e-6 {
                signs[0] = -signs[0];
                base.apply_signed_perm(&perm, &signs).unwrap()
            } else {
                copy
            };
            assert!(so5.check_point(&fixed.o_colmajor, 1e-12).is_ok());
            let qd = quotient_distance_b_plus(base, &fixed, 1.0).unwrap();
            assert!(qd < 1e-12, "B_p^+ mirror distance {qd} >= 1e-12");
            all_copies.push(fixed);
        }
    }

    let reps = dedup_b_plus_solutions(&all_copies, 1e-6, 1.0).unwrap();
    assert_eq!(reps.len(), 5, "expected 5 unique basins, got {}", reps.len());
}

#[test]
fn gate5_round1_audit_edge_cases() {
    let mut rng = SplitMix64::new(1337);

    // 1. Sphere::with_retraction(0, ...) must error cleanly instead of panicking
    assert!(Sphere::with_retraction(0, RetractionKind::Exp).is_err());

    // 2. Sphere::log_map antipodal cut locus returns Err instead of silent zero
    let s3 = Sphere::new(3).unwrap();
    let x = [1.0, 0.0, 0.0];
    let neg_x = [-1.0, 0.0, 0.0];
    let mut log_out = [0.0; 3];
    assert!(s3.log_map(&x, &neg_x, &mut log_out).is_err());
    assert!(s3.log_map(&x, &[f64::NAN, 0.0, 0.0], &mut log_out).is_err());
    assert!(s3.retract(&x, &[f64::NAN, 0.0, 0.0], &mut log_out).is_err());

    // 3. p=1 / k=1 / k=p edge cases
    let s1 = Sphere::new(1).unwrap();
    let mut p1 = [0.0];
    s1.base_point(&mut p1).unwrap();
    assert!(s1.check_point(&p1, 1e-13).is_ok());

    let so1 = SpecialOrthogonal::new(1).unwrap();
    so1.base_point(&mut p1).unwrap();
    assert!(so1.check_point(&p1, 1e-13).is_ok());
    let mut p1_out = [0.0];
    assert!(so1.retract_with(RetractionKind::Normalized, &p1, &[0.0], &mut p1_out).is_err());

    // 4. Stiefel(3, 2) Exp with p < 2k and rank(K) < k (and St(5, 5), St(6, 1))
    for (p, k) in [(3usize, 2usize), (5, 5), (6, 1)] {
        let st = Stiefel::new(p, k, MetricKind::Canonical, RetractionKind::Exp).unwrap();
        check_retraction_slope(&st, RetractionKind::Exp, &mut rng);
        check_grad_and_weingarten(&st, 2000 + (p as u64) * 10 + (k as u64));
    }

    // 5. Small-scale (1e-12) Stiefel::project_point & Sphere::project_point
    let st63 = Stiefel::new(6, 3, MetricKind::Euclidean, RetractionKind::Polar).unwrap();
    let raw_small: Vec<f64> = (0..18)
        .map(|i| 1e-12 * (((i * i + 1) as f64) * 0.73).sin())
        .collect();
    let mut proj_small = vec![0.0; 18];
    st63.project_point(&raw_small, &mut proj_small).unwrap();
    assert!(st63.check_point(&proj_small, 1e-12).is_ok());

    // 6. SO(1) in align_b_plus_quotient preserves det = +1
    let a1 = AsymEllipsoidState::new(1, vec![1.0], vec![1.0], vec![2.0]).unwrap();
    let b1 = AsymEllipsoidState::new(1, vec![1.0], vec![2.0], vec![1.0]).unwrap();
    let (aligned1, _) =
        xmanifold_core::align_b_plus_quotient(&a1, &b1, 100.0, true).unwrap();
    assert_eq!(aligned1.o_colmajor[0], 1.0);

    // 7. ProductManifold mixed metric reporting
    let prod_mixed = ProductManifold::new(vec![
        ManifoldBlock::Euclidean(Euclidean::new(2).unwrap()),
        ManifoldBlock::Stiefel(
            Stiefel::new(4, 2, MetricKind::Canonical, RetractionKind::Cayley).unwrap(),
        ),
    ])
    .unwrap();
    assert_eq!(prod_mixed.metric_kind(), MetricKind::Mixed);
}
