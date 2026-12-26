use xmanifold_core::{
    sym_expm, CorrArchakovHansen, CorrPolyHyperbolic, Euclidean, HemisphereProduct, Manifold,
    ManifoldBlock, ProductManifold, RetractionKind, SpdLogCholesky, SplitMix64, TransportKind,
};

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

fn make_random_corr(d: usize, rng: &mut SplitMix64, scale: f64) -> Vec<f64> {
    let mut g = vec![0.0; d * d];
    for v in &mut g {
        *v = (rng.next_unit_open() - 0.5) * 2.0 * scale;
    }
    let mut s = vec![0.0; d * d];
    for i in 0..d {
        for j in 0..d {
            let mut sum = if i == j { 0.05 } else { 0.0 };
            for k in 0..d {
                sum += g[k * d + i] * g[k * d + j];
            }
            s[j * d + i] = sum;
        }
    }
    let inv_std: Vec<f64> = (0..d).map(|i| 1.0 / s[i * d + i].sqrt()).collect();
    let mut r = vec![0.0; d * d];
    for j in 0..d {
        for i in 0..d {
            r[j * d + i] = if i == j {
                1.0
            } else {
                s[j * d + i] * inv_std[i] * inv_std[j]
            };
        }
    }
    r
}

fn make_extreme_corr(d: usize, lambda_min: f64) -> Vec<f64> {
    let rho = 1.0 - lambda_min;
    let mut r = vec![0.0; d * d];
    for j in 0..d {
        for i in 0..d {
            r[j * d + i] = if i == j { 1.0 } else { rho };
        }
    }
    r
}

#[test]
fn gate4_m2_round1_audit_edge_cases_and_vjp() {
    let mut rng = SplitMix64::new(5555);

    assert!(CorrPolyHyperbolic::new(1).is_err());
    assert!(HemisphereProduct::new(1).is_err());
    assert!(CorrArchakovHansen::new(1).is_err());
    let spd1 = SpdLogCholesky::new(1).unwrap();
    let mut p1 = [0.0];
    spd1.base_point(&mut p1).unwrap();
    assert_eq!(p1[0], 1.0);
    assert!((spd1.geodesic_distance(&[2.0], &[8.0]).unwrap().exp() - 4.0).abs() < 1e-14);

    assert!(HemisphereProduct::with_eps_diag(3, RetractionKind::Exp, 1.0).is_err());
    assert!(HemisphereProduct::with_eps_diag(3, RetractionKind::Exp, 0.0).is_err());
    let hemi3 = HemisphereProduct::with_eps_diag(3, RetractionKind::Exp, 1e-3).unwrap();
    let mut xh = vec![0.0; hemi3.ambient_dim()];
    hemi3.base_point(&mut xh).unwrap();
    let xi_big = vec![10.0; hemi3.ambient_dim()];
    let mut xh_out = vec![0.0; hemi3.ambient_dim()];
    hemi3.retract(&xh, &xi_big, &mut xh_out).unwrap();
    assert!(hemi3.check_point(&xh_out, 1e-12).is_ok());

    let d = 5usize;
    let r_target = make_random_corr(d, &mut rng, 0.7);
    let r_init = make_random_corr(d, &mut rng, 0.6);
    let frob_obj = |mat: &[f64]| -> (f64, Vec<f64>) {
        let mut f = 0.0;
        let mut g = vec![0.0; d * d];
        for i in 0..(d * d) {
            let diff = mat[i] - r_target[i];
            f += 0.5 * diff * diff;
            g[i] = diff;
        }
        (f, g)
    };
    let eps = 1e-6;

    let phc = CorrPolyHyperbolic::new(d).unwrap();
    let mut w = vec![0.0; phc.ambient_dim()];
    phc.from_corr(&r_init, &mut w).unwrap();
    let mut rw = vec![0.0; d * d];
    phc.to_corr(&w, &mut rw).unwrap();
    let mut gw = vec![0.0; phc.ambient_dim()];
    phc.pullback_corr_grad(&w, &frob_obj(&rw).1, &mut gw).unwrap();
    for k in 0..phc.ambient_dim() {
        let mut wp = w.clone();
        let mut wm = w.clone();
        wp[k] += eps;
        wm[k] -= eps;
        let mut rp = vec![0.0; d * d];
        let mut rm = vec![0.0; d * d];
        phc.to_corr(&wp, &mut rp).unwrap();
        phc.to_corr(&wm, &mut rm).unwrap();
        let fd = (frob_obj(&rp).0 - frob_obj(&rm).0) / (2.0 * eps);
        assert!((fd - gw[k]).abs() < 1e-8, "PHC VJP k={k}: {fd} vs {}", gw[k]);
    }

    let hemi = HemisphereProduct::new(d).unwrap();
    let mut hx = vec![0.0; hemi.ambient_dim()];
    hemi.from_corr(&r_init, &mut hx).unwrap();
    let mut rh = vec![0.0; d * d];
    hemi.to_corr(&hx, &mut rh).unwrap();
    let mut gh = vec![0.0; hemi.ambient_dim()];
    hemi.pullback_corr_grad(&hx, &frob_obj(&rh).1, &mut gh).unwrap();
    for k in 0..hemi.ambient_dim() {
        let mut hp = hx.clone();
        let mut hm = hx.clone();
        hp[k] += eps;
        hm[k] -= eps;
        let mut rp = vec![0.0; d * d];
        let mut rm = vec![0.0; d * d];
        hemi.to_corr(&hp, &mut rp).unwrap();
        hemi.to_corr(&hm, &mut rm).unwrap();
        let fd = (frob_obj(&rp).0 - frob_obj(&rm).0) / (2.0 * eps);
        assert!((fd - gh[k]).abs() < 1e-8, "Hemi VJP k={k}: {fd} vs {}", gh[k]);
    }

    let spd = SpdLogCholesky::new(d).unwrap();
    let mut lp = vec![0.0; spd.ambient_dim()];
    spd.from_spd(&r_init, &mut lp).unwrap();
    let mut rs = vec![0.0; d * d];
    spd.to_spd(&lp, &mut rs).unwrap();
    let mut gs = vec![0.0; spd.ambient_dim()];
    spd.pullback_spd_grad(&lp, &frob_obj(&rs).1, &mut gs).unwrap();
    for k in 0..spd.ambient_dim() {
        let mut lpp = lp.clone();
        let mut lpm = lp.clone();
        lpp[k] += eps;
        lpm[k] -= eps;
        let mut rp = vec![0.0; d * d];
        let mut rm = vec![0.0; d * d];
        spd.to_spd(&lpp, &mut rp).unwrap();
        spd.to_spd(&lpm, &mut rm).unwrap();
        let fd = (frob_obj(&rp).0 - frob_obj(&rm).0) / (2.0 * eps);
        assert!((fd - gs[k]).abs() < 1e-8, "SPD VJP k={k}: {fd} vs {}", gs[k]);
    }

    let mut lp2 = vec![0.0; spd.ambient_dim()];
    spd.from_spd(&r_target, &mut lp2).unwrap();
    let mut mean = vec![0.0; spd.ambient_dim()];
    spd.frechet_mean(&[&lp, &lp2], &mut mean).unwrap();
    assert!(
        (spd.geodesic_distance(&lp, &mean).unwrap() - spd.geodesic_distance(&lp2, &mean).unwrap())
            .abs()
            < 1e-12
    );
    let mut bad = lp.clone();
    bad[1] = f64::NAN;
    assert!(spd.geodesic_distance(&bad, &lp2).is_err());
    assert!(spd.inner(&bad, &lp2, &lp2).is_err());

    let ah12 = CorrArchakovHansen::new(12).unwrap();
    let r_ext12 = make_extreme_corr(12, 1e-8);
    let mut g12 = vec![0.0; ah12.ambient_dim()];
    let mut r_ext12_back = vec![0.0; 144];
    ah12.from_corr(&r_ext12, &mut g12).unwrap();
    ah12.to_corr(&g12, &mut r_ext12_back).unwrap();
    assert!(l2_diff(&r_ext12, &r_ext12_back) < 1e-10);
    let mut out2 = [0.0; 4];
    assert!(sym_expm(2, &[800.0, 0.0, 0.0, 800.0], &mut out2).is_err());

    let prod_par = ProductManifold::new(vec![
        ManifoldBlock::Euclidean(Euclidean::new(2).unwrap()),
        ManifoldBlock::CorrPolyHyperbolic(phc),
        ManifoldBlock::SpdLogCholesky(spd),
    ])
    .unwrap();
    assert_eq!(prod_par.transport_kind(), TransportKind::Parallel);
}
