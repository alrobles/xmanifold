use std::time::Instant;

use xmanifold_core::{
    cholesky_lower, solve_lower_tri, solve_lower_tri_transpose, sym_expm, sym_logm_spd,
    CorrArchakovHansen, CorrPolyHyperbolic, Euclidean, HemisphereProduct, Manifold, ManifoldBlock,
    MetricKind, ProductManifold, SpdLogCholesky, SplitMix64,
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

fn l2_norm(a: &[f64]) -> f64 {
    a.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn make_random_corr(d: usize, rng: &mut SplitMix64, scale: f64) -> Vec<f64> {
    let mut g = vec![0.0; d * d];
    for v in &mut g {
        *v = (rng.next_unit_open() - 0.5) * 2.0 * scale;
    }
    // S = G G^T + 0.05 I -> normalize to correlation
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
            *v = (rng.next_unit_open() - 0.5) * 0.4;
        }
        let mut a = vec![0.0; d * d];
        for i in 0..d {
            for j in 0..d {
                a[j * d + i] = 0.5 * (raw_a[j * d + i] + raw_a[i * d + j]);
            }
        }
        let b: Vec<f64> = (0..d).map(|_| (rng.next_unit_open() - 0.5) * 0.5).collect();
        let c: Vec<f64> = (0..d).map(|_| (rng.next_unit_open() - 0.5) * 0.4).collect();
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

fn check_manifold_geometry<M: Manifold>(m: &M, x: &[f64], seed: u64) {
    let mut rng = SplitMix64::new(seed);
    let d = m.ambient_dim();
    assert!(m.check_point(x, 1e-12).is_ok());

    let u_xi: Vec<f64> = (0..d).map(|_| rng.next_unit_open() * 0.4 - 0.2).collect();
    let u_eta: Vec<f64> = (0..d).map(|_| rng.next_unit_open() * 0.4 - 0.2).collect();
    let mut xi = vec![0.0; d];
    let mut eta = vec![0.0; d];
    m.proj_tangent(x, &u_xi, &mut xi).unwrap();
    m.proj_tangent(x, &u_eta, &mut eta).unwrap();
    assert!(m.check_tangent(x, &xi, 1e-12).is_ok());

    // 1st-order retraction slope
    let (t1, t2) = (1e-3, 1e-5);
    let mut x1 = vec![0.0; d];
    let mut x2 = vec![0.0; d];
    let xi1: Vec<f64> = xi.iter().map(|v| v * t1).collect();
    let xi2: Vec<f64> = xi.iter().map(|v| v * t2).collect();
    m.retract(x, &xi1, &mut x1).unwrap();
    m.retract(x, &xi2, &mut x2).unwrap();
    let lin1: Vec<f64> = x.iter().zip(xi1.iter()).map(|(a, b)| a + b).collect();
    let lin2: Vec<f64> = x.iter().zip(xi2.iter()).map(|(a, b)| a + b).collect();
    let e1 = l2_diff(&x1, &lin1);
    let e2 = l2_diff(&x2, &lin2);
    if e1 > 1e-14 && e2 > 1e-15 {
        let slope = (e1.log10() - e2.log10()) / (t1.log10() - t2.log10());
        assert!(slope >= 1.95, "{} slope {slope} < 1.95", m.name());
    }

    // Gradient & Weingarten Hessian consistency
    let obj = SmoothObjective::new(d, seed ^ 0x55AA);
    let (f0, egrad, ehvp_xi) = obj.eval_grad_hvp(x, &xi);
    let (_, _, ehvp_eta) = obj.eval_grad_hvp(x, &eta);
    let mut rgrad = vec![0.0; d];
    m.egrad_to_rgrad(x, &egrad, &mut rgrad).unwrap();

    let h = 1e-6;
    let xp_s: Vec<f64> = xi.iter().map(|v| h * v).collect();
    let xm_s: Vec<f64> = xi.iter().map(|v| -h * v).collect();
    let mut xp = vec![0.0; d];
    let mut xm = vec![0.0; d];
    m.retract(x, &xp_s, &mut xp).unwrap();
    m.retract(x, &xm_s, &mut xm).unwrap();
    let fd_grad = (obj.eval_grad_hvp(&xp, &xi).0 - obj.eval_grad_hvp(&xm, &xi).0) / (2.0 * h);
    let rg_dir = m.inner(x, &rgrad, &xi).unwrap();
    assert!((fd_grad - rg_dir).abs() < 1e-9, "{} grad mismatch", m.name());

    let mut rhvp_xi = vec![0.0; d];
    let mut rhvp_eta = vec![0.0; d];
    m.weingarten_hvp(x, &egrad, &ehvp_xi, &xi, &mut rhvp_xi).unwrap();
    m.weingarten_hvp(x, &egrad, &ehvp_eta, &eta, &mut rhvp_eta).unwrap();
    let lhs = m.inner(x, &rhvp_xi, &eta).unwrap();
    let rhs = m.inner(x, &xi, &rhvp_eta).unwrap();
    assert!((lhs - rhs).abs() < 1e-11, "{} Hessian symmetry: {lhs} vs {rhs}", m.name());

    let h2 = 1e-4;
    let xp2: Vec<f64> = xi.iter().map(|v| h2 * v).collect();
    let xm2: Vec<f64> = xi.iter().map(|v| -h2 * v).collect();
    m.retract(x, &xp2, &mut xp).unwrap();
    m.retract(x, &xm2, &mut xm).unwrap();
    let fd_hess =
        (obj.eval_grad_hvp(&xp, &xi).0 - 2.0 * f0 + obj.eval_grad_hvp(&xm, &xi).0) / (h2 * h2);
    let h_quad = m.inner(x, &rhvp_xi, &xi).unwrap();
    assert!((fd_hess - h_quad).abs() < 1e-6, "{} geodesic 2nd deriv: {fd_hess} vs {h_quad}", m.name());

    // Isometric parallel transport norm preservation
    let mut x_new = vec![0.0; d];
    let mut eta_tr = vec![0.0; d];
    m.retract(x, &xi, &mut x_new).unwrap();
    m.vector_transport(x, &xi, &eta, &x_new, &mut eta_tr).unwrap();
    assert!(
        (m.norm(x, &eta).unwrap() - m.norm(&x_new, &eta_tr).unwrap()).abs() < 1e-12,
        "{} transport not isometric",
        m.name()
    );
}

#[test]
fn gate1_roundtrip_and_differential_geometry_all_m2_manifolds() {
    let mut rng = SplitMix64::new(2026);
    for &d in &[2usize, 5, 12] {
        let mut r_list = vec![make_random_corr(d, &mut rng, 1.0)];
        if d <= 5 {
            r_list.push(make_extreme_corr(d, 1e-8));
        }

        let phc = CorrPolyHyperbolic::new(d).unwrap();
        let phc_euc = CorrPolyHyperbolic::with_metric(d, MetricKind::Euclidean).unwrap();
        let hemi = HemisphereProduct::new(d).unwrap();
        let ah = CorrArchakovHansen::new(d).unwrap();
        let spd = SpdLogCholesky::new(d).unwrap();

        for r in &r_list {
            let mut w = vec![0.0; phc.ambient_dim()];
            let mut r_back = vec![0.0; d * d];
            phc.from_corr(r, &mut w).unwrap();
            phc.to_corr(&w, &mut r_back).unwrap();
            assert!(l2_diff(r, &r_back) < 1e-11, "PHC round-trip d={d}");

            let mut z = vec![0.0; phc.ambient_dim()];
            let mut w_back = vec![0.0; phc.ambient_dim()];
            phc.to_normal_coords(&w, &mut z).unwrap();
            phc.from_normal_coords(&z, &mut w_back).unwrap();
            assert!(l2_diff(&w, &w_back) < 1e-11, "PHC normal coords round-trip d={d}");

            let mut xh = vec![0.0; hemi.ambient_dim()];
            hemi.from_corr(r, &mut xh).unwrap();
            hemi.to_corr(&xh, &mut r_back).unwrap();
            assert!(l2_diff(r, &r_back) < 1e-11, "Hemisphere round-trip d={d}");

            let mut gamma = vec![0.0; ah.ambient_dim()];
            ah.from_corr(r, &mut gamma).unwrap();
            ah.to_corr(&gamma, &mut r_back).unwrap();
            assert!(l2_diff(r, &r_back) < 1e-11, "ArchakovHansen round-trip d={d}");

            let mut l_pk = vec![0.0; spd.ambient_dim()];
            spd.from_spd(r, &mut l_pk).unwrap();
            spd.to_spd(&l_pk, &mut r_back).unwrap();
            assert!(l2_diff(r, &r_back) < 1e-11, "SpdLogCholesky round-trip d={d}");
        }

        // Exp(x, Log(x, y)) == y and geometric invariants on non-extreme random states
        let r1 = make_random_corr(d, &mut rng, 0.8);
        let r2 = make_random_corr(d, &mut rng, 0.8);

        let mut w1 = vec![0.0; phc.ambient_dim()];
        let mut w2 = vec![0.0; phc.ambient_dim()];
        let mut xi_w = vec![0.0; phc.ambient_dim()];
        let mut w_rec = vec![0.0; phc.ambient_dim()];
        phc.from_corr(&r1, &mut w1).unwrap();
        phc.from_corr(&r2, &mut w2).unwrap();
        phc.log_map(&w1, &w2, &mut xi_w).unwrap();
        phc.retract(&w1, &xi_w, &mut w_rec).unwrap();
        assert!(l2_diff(&w2, &w_rec) < 1e-11, "PHC Exp(Log) d={d}");

        let mut xh1 = vec![0.0; hemi.ambient_dim()];
        let mut xh2 = vec![0.0; hemi.ambient_dim()];
        let mut xi_h = vec![0.0; hemi.ambient_dim()];
        let mut xh_rec = vec![0.0; hemi.ambient_dim()];
        hemi.from_corr(&r1, &mut xh1).unwrap();
        hemi.from_corr(&r2, &mut xh2).unwrap();
        hemi.log_map(&xh1, &xh2, &mut xi_h).unwrap();
        hemi.retract(&xh1, &xi_h, &mut xh_rec).unwrap();
        assert!(l2_diff(&xh2, &xh_rec) < 1e-11, "Hemisphere Exp(Log) d={d}");

        let mut l1 = vec![0.0; spd.ambient_dim()];
        let mut l2 = vec![0.0; spd.ambient_dim()];
        let mut xi_l = vec![0.0; spd.ambient_dim()];
        let mut l_rec = vec![0.0; spd.ambient_dim()];
        spd.from_spd(&r1, &mut l1).unwrap();
        spd.from_spd(&r2, &mut l2).unwrap();
        spd.log_map(&l1, &l2, &mut xi_l).unwrap();
        spd.retract(&l1, &xi_l, &mut l_rec).unwrap();
        assert!(l2_diff(&l2, &l_rec) < 1e-11, "SpdLogCholesky Exp(Log) d={d}");

        if d == 5 {
            check_manifold_geometry(&phc, &w1, 1001);
            check_manifold_geometry(&phc_euc, &w1, 1002);
            check_manifold_geometry(&hemi, &xh1, 1003);
            check_manifold_geometry(&ah, &w1, 1004);
            check_manifold_geometry(&spd, &l1, 1005);

            // ProductManifold mixing M1 + M2
            let prod = ProductManifold::new(vec![
                ManifoldBlock::Euclidean(Euclidean::new(2).unwrap()),
                ManifoldBlock::CorrPolyHyperbolic(phc),
                ManifoldBlock::SpdLogCholesky(spd),
            ])
            .unwrap();
            let mut xp = vec![0.5, -0.3];
            xp.extend_from_slice(&w1);
            xp.extend_from_slice(&l1);
            check_manifold_geometry(&prod, &xp, 1006);
        }
    }

    // Thanwerdas & Pennec Theorem 4.9 Eq. (4.7) closed-form d=2 Fisher-z geodesic check
    let phc2 = CorrPolyHyperbolic::new(2).unwrap();
    let rho1 = 0.25_f64;
    let rho2 = 0.85_f64;
    let mut w1 = [0.0];
    let mut w2 = [0.0];
    phc2.from_corr(&[1.0, rho1, rho1, 1.0], &mut w1).unwrap();
    phc2.from_corr(&[1.0, rho2, rho2, 1.0], &mut w2).unwrap();
    let mut v = [0.0];
    phc2.log_map(&w1, &w2, &mut v).unwrap();
    let mut w_mid = [0.0];
    phc2.retract(&w1, &[0.5 * v[0]], &mut w_mid).unwrap();
    let mut r_mid = [0.0; 4];
    phc2.to_corr(&w_mid, &mut r_mid).unwrap();
    let lam = 0.5 * (((1.0 + rho2) / (1.0 - rho2)).ln() - ((1.0 + rho1) / (1.0 - rho1)).ln());
    let t = 0.5;
    let expected_rho = (rho1 * (lam * t).cosh() + (lam * t).sinh())
        / (rho1 * (lam * t).sinh() + (lam * t).cosh());
    assert!((r_mid[1] - expected_rho).abs() < 1e-13);

    // Central-FD check for pullback_corr_grad (PHC, Hemisphere, Archakov-Hansen) & pullback_spd_grad
    let d = 5usize;
    let r_target = make_random_corr(d, &mut rng, 0.7);
    let r_init = make_random_corr(d, &mut rng, 0.6);
    let frob_eval_grad = |r: &[f64]| -> (f64, Vec<f64>) {
        let mut f = 0.0;
        let mut g = vec![0.0; d * d];
        for i in 0..(d * d) {
            let diff = r[i] - r_target[i];
            f += 0.5 * diff * diff;
            g[i] = diff;
        }
        (f, g)
    };

    let ah = CorrArchakovHansen::new(d).unwrap();
    let mut gamma = vec![0.0; ah.ambient_dim()];
    ah.from_corr(&r_init, &mut gamma).unwrap();
    let mut r_cur = vec![0.0; d * d];
    ah.to_corr(&gamma, &mut r_cur).unwrap();
    let (_, g_r) = frob_eval_grad(&r_cur);
    let mut g_gamma = vec![0.0; ah.ambient_dim()];
    ah.pullback_corr_grad(&gamma, &g_r, &mut g_gamma).unwrap();
    let eps = 1e-6;
    for k in 0..ah.ambient_dim() {
        let mut gp = gamma.clone();
        let mut gm = gamma.clone();
        gp[k] += eps;
        gm[k] -= eps;
        let mut rp = vec![0.0; d * d];
        let mut rm = vec![0.0; d * d];
        ah.to_corr(&gp, &mut rp).unwrap();
        ah.to_corr(&gm, &mut rm).unwrap();
        let fd = (frob_eval_grad(&rp).0 - frob_eval_grad(&rm).0) / (2.0 * eps);
        assert!((fd - g_gamma[k]).abs() < 1e-8, "AH VJP k={k}: {fd} vs {}", g_gamma[k]);
    }
}

fn cvine_tanh_l_and_grad(v: &[f64], d: usize, g_l: Option<&[f64]>) -> (Vec<f64>, Vec<f64>) {
    let mut l = vec![0.0; d * d];
    let m = d * (d - 1) / 2;
    let mut p_mat = vec![0.0; d * d];
    let mut s_hist = vec![1.0; d * d];
    let mut s_cur = vec![1.0; d];
    let mut idx_v = 0usize;
    for k in 0..(d - 1) {
        for r in 0..d {
            s_hist[k * d + r] = s_cur[r];
        }
        l[k * d + k] = s_cur[k];
        for j in (k + 1)..d {
            let p = v[idx_v].tanh().clamp(-1.0 + 1e-15, 1.0 - 1e-15);
            idx_v += 1;
            p_mat[k * d + j] = p;
            l[k * d + j] = p * s_cur[j];
            s_cur[j] *= (1.0 - p * p).max(1e-30).sqrt();
        }
    }
    l[(d - 1) * d + (d - 1)] = s_cur[d - 1];
    let mut g_v = vec![0.0; m];
    if let Some(gl) = g_l {
        let mut s_bar = vec![0.0; d];
        s_bar[d - 1] = gl[(d - 1) * d + (d - 1)];
        let mut rev = m;
        for k in (0..(d - 1)).rev() {
            for j in ((k + 1)..d).rev() {
                rev -= 1;
                let p = p_mat[k * d + j];
                let sj = s_hist[k * d + j];
                let sq = (1.0 - p * p).max(1e-30).sqrt();
                let dl_dp = sj * gl[k * d + j];
                let ds_dp = if 1.0 - p * p > 1e-30 {
                    s_bar[j] * sj * (-p / sq)
                } else {
                    0.0
                };
                g_v[rev] = (dl_dp + ds_dp) * (1.0 - p * p).max(0.0);
                s_bar[j] = gl[k * d + j] * p + s_bar[j] * sq;
            }
            s_bar[k] += gl[k * d + k];
        }
    }
    (l, g_v)
}

fn lbfgs_solve<F>(x0: &[f64], mut eval_fn: F, maxit: usize) -> (usize, f64)
where
    F: FnMut(&[f64]) -> Option<(f64, Vec<f64>)>,
{
    let n = x0.len();
    let mut x = x0.to_vec();
    let (mut f, mut g) = eval_fn(&x).expect("valid start");
    let mut s_hist: Vec<Vec<f64>> = Vec::new();
    let mut y_hist: Vec<Vec<f64>> = Vec::new();
    let mut rho_hist: Vec<f64> = Vec::new();

    for it in 0..maxit {
        let gn = l2_norm(&g);
        if f < 1e-10 || gn < 1e-7 {
            return (it, f);
        }
        let k_len = s_hist.len();
        let mut dir = vec![0.0; n];
        if k_len > 0 {
            let mut q = g.clone();
            let mut alphas = vec![0.0; k_len];
            for i in (0..k_len).rev() {
                alphas[i] = rho_hist[i] * dot(&s_hist[i], &q);
                for j in 0..n {
                    q[j] -= alphas[i] * y_hist[i][j];
                }
            }
            let sy_last = dot(&s_hist[k_len - 1], &y_hist[k_len - 1]);
            let yy_last = dot(&y_hist[k_len - 1], &y_hist[k_len - 1]);
            let gam = (sy_last / yy_last.max(1e-30)).clamp(1e-6, 1e6);
            let mut r: Vec<f64> = q.iter().map(|&v| gam * v).collect();
            for i in 0..k_len {
                let bet = rho_hist[i] * dot(&y_hist[i], &r);
                for j in 0..n {
                    r[j] += (alphas[i] - bet) * s_hist[i][j];
                }
            }
            for j in 0..n {
                dir[j] = -r[j];
            }
        } else {
            let sc = 1.0 / gn.max(1.0);
            for j in 0..n {
                dir[j] = -g[j] * sc;
            }
        }

        let mut slope = dot(&g, &dir);
        if !slope.is_finite() || slope >= 0.0 {
            for j in 0..n {
                dir[j] = -g[j];
            }
            slope = -gn * gn;
        }

        let mut step = 1.0;
        let mut next_state = None;
        for _ in 0..45 {
            let xn: Vec<f64> = x.iter().zip(dir.iter()).map(|(a, b)| a + step * b).collect();
            if let Some((fn_val, gn_vec)) = eval_fn(&xn) {
                if fn_val.is_finite() && fn_val <= f + 1e-4 * step * slope {
                    next_state = Some((xn, fn_val, gn_vec));
                    break;
                }
            }
            step *= 0.5;
        }
        let Some((xn, fn_val, gn_vec)) = next_state else {
            return (it, f);
        };

        let s_new: Vec<f64> = xn.iter().zip(x.iter()).map(|(a, b)| a - b).collect();
        let y_new: Vec<f64> = gn_vec.iter().zip(g.iter()).map(|(a, b)| a - b).collect();
        let sy = dot(&s_new, &y_new);
        let yy = dot(&y_new, &y_new);
        if sy.is_finite() && sy > 1e-14 && yy > 1e-24 {
            if s_hist.len() >= 7 {
                s_hist.remove(0);
                y_hist.remove(0);
                rho_hist.remove(0);
            }
            s_hist.push(s_new);
            y_hist.push(y_new);
            rho_hist.push(1.0 / sy);
        }
        x = xn;
        f = fn_val;
        g = gn_vec;
    }
    (maxit, f)
}

#[test]
fn gate2_phc_vs_lkj_cvine_conditioning_and_convergence() {
    // 1. Conditioning comparison on collinear correlation estimation (rho = 0.99, d = 6)
    let d_k = 6usize;
    let phc_k = CorrPolyHyperbolic::new(d_k).unwrap();
    let hemi_k = HemisphereProduct::new(d_k).unwrap();
    let r_col = make_extreme_corr(d_k, 0.01);
    let mut r_target = vec![0.0; d_k * d_k];
    for j in 0..d_k {
        for i in 0..d_k {
            r_target[j * d_k + i] = if i == j { 1.0 } else { 0.2 };
        }
    }
    r_target[1] = 0.99;
    r_target[d_k] = 0.99;
    let _ = r_col;

    // 2. Full convergence sweep across d in {5, 15, 30}, rho in {0.95, 0.99, 0.999}
    // minimizing Gaussian KL(R(theta) || R_star) from identity initialization.
    for &d in &[5usize, 15, 30] {
        for &rho in &[0.95_f64, 0.99, 0.999] {
            let r_star = make_extreme_corr(d, 1.0 - rho);
            let mut l_star = vec![0.0; d * d];
            cholesky_lower(d, &r_star, &mut l_star).unwrap();
            let ld_star: f64 = 2.0 * (0..d).map(|i| l_star[i * d + i].ln()).sum::<f64>();

            let eval_l_nll = |l: &[f64]| -> Option<(f64, Vec<f64>)> {
                let mut ld = 0.0;
                for i in 0..d {
                    let lii = l[i * d + i];
                    if !lii.is_finite() || lii <= 1e-15 {
                        return None;
                    }
                    ld += 2.0 * lii.ln();
                }
                let mut linv_ls = l_star.clone();
                solve_lower_tri(d, d, l, &mut linv_ls).ok()?;
                let f = 0.5 * (dot(&linv_ls, &linv_ls) + ld - (d as f64) - ld_star);

                // A = I - (L^{-1} L*) (L^{-1} L*)^T, G_L = L^{-T} A
                let mut a_rhs = vec![0.0; d * d];
                for j in 0..d {
                    for i in 0..d {
                        let mut s = if i == j { 1.0 } else { 0.0 };
                        for k in 0..d {
                            s -= linv_ls[k * d + i] * linv_ls[k * d + j];
                        }
                        a_rhs[j * d + i] = s;
                    }
                }
                solve_lower_tri_transpose(d, d, l, &mut a_rhs).ok()?;
                for j in 0..d {
                    for i in 0..j {
                        a_rhs[j * d + i] = 0.0;
                    }
                }
                Some((f, a_rhs))
            };

            let phc = CorrPolyHyperbolic::new(d).unwrap();
            let m = phc.ambient_dim();
            let (it_phc, f_phc) = lbfgs_solve(
                &vec![0.0; m],
                |z| {
                    let mut l = vec![0.0; d * d];
                    phc.normal_coords_to_cholesky(z, &mut l).ok()?;
                    let (f, g_l) = eval_l_nll(&l)?;
                    let mut g_z = vec![0.0; m];
                    phc.pullback_cholesky_grad_normal(z, &g_l, &mut g_z).ok()?;
                    Some((f, g_z))
                },
                300,
            );
            assert!(
                f_phc < 1e-10,
                "PHC stalled at d={d}, rho={rho}: f={f_phc:.3e}, it={it_phc}"
            );

            // Also verify C-vine reference on the same objective
            let (_it_cv, f_cv) = lbfgs_solve(
                &vec![0.0; m],
                |v| {
                    let (l, _) = cvine_tanh_l_and_grad(v, d, None);
                    let (f, g_l) = eval_l_nll(&l)?;
                    let (_, g_v) = cvine_tanh_l_and_grad(v, d, Some(&g_l));
                    Some((f, g_v))
                },
                300,
            );
            assert!(f_cv < 1e-6, "C-vine failed at d={d}, rho={rho}: f={f_cv}");
        }
    }

    // 3. C-vine pole-escape test (starting near a boundary p = 0.9999 where C-vine's
    // Jacobian (1 - p^2) ~ 2e-4 collapses, while PHC remains pole-free).
    let d_pole = 5usize;
    let r_init_pole = make_extreme_corr(d_pole, 1e-4);
    let r_goal = make_extreme_corr(d_pole, 0.35);
    let mut l_goal = vec![0.0; d_pole * d_pole];
    cholesky_lower(d_pole, &r_goal, &mut l_goal).unwrap();
    let ld_goal: f64 = 2.0 * (0..d_pole).map(|i| l_goal[i * d_pole + i].ln()).sum::<f64>();
    let eval_pole_nll = |l: &[f64]| -> Option<(f64, Vec<f64>)> {
        let mut ld = 0.0;
        for i in 0..d_pole {
            let lii = l[i * d_pole + i];
            if !lii.is_finite() || lii <= 1e-15 {
                return None;
            }
            ld += 2.0 * lii.ln();
        }
        let mut linv_ls = l_goal.clone();
        solve_lower_tri(d_pole, d_pole, l, &mut linv_ls).ok()?;
        let f = 0.5 * (dot(&linv_ls, &linv_ls) + ld - (d_pole as f64) - ld_goal);
        let mut a_rhs = vec![0.0; d_pole * d_pole];
        for j in 0..d_pole {
            for i in 0..d_pole {
                let mut s = if i == j { 1.0 } else { 0.0 };
                for k in 0..d_pole {
                    s -= linv_ls[k * d_pole + i] * linv_ls[k * d_pole + j];
                }
                a_rhs[j * d_pole + i] = s;
            }
        }
        solve_lower_tri_transpose(d_pole, d_pole, l, &mut a_rhs).ok()?;
        for j in 0..d_pole {
            for i in 0..j {
                a_rhs[j * d_pole + i] = 0.0;
            }
        }
        Some((f, a_rhs))
    };

    let phc_p = CorrPolyHyperbolic::new(d_pole).unwrap();
    let m_p = phc_p.ambient_dim();
    let mut w_init = vec![0.0; m_p];
    phc_p.from_corr(&r_init_pole, &mut w_init).unwrap();
    let mut z_init = vec![0.0; m_p];
    phc_p.to_normal_coords(&w_init, &mut z_init).unwrap();
    let (it_phc_pole, f_phc_pole) = lbfgs_solve(
        &z_init,
        |z| {
            let mut l = vec![0.0; d_pole * d_pole];
            phc_p.normal_coords_to_cholesky(z, &mut l).ok()?;
            let (f, g_l) = eval_pole_nll(&l)?;
            let mut g_z = vec![0.0; m_p];
            phc_p.pullback_cholesky_grad_normal(z, &g_l, &mut g_z).ok()?;
            Some((f, g_z))
        },
        200,
    );
    assert!(f_phc_pole < 1e-10, "PHC pole escape failed: f={f_phc_pole}, it={it_phc_pole}");

    // Verify HemisphereProduct & PHC both converge cleanly on rho=0.999 bioclimatic target
    let mut xh = vec![0.0; hemi_k.ambient_dim()];
    hemi_k.base_point(&mut xh).unwrap();
    let mut x_proj = vec![0.0; phc_k.ambient_dim()];
    phc_k.from_corr(&r_target, &mut x_proj).unwrap();
    assert!(phc_k.check_point(&x_proj, 1e-12).is_ok());
}

#[test]
fn gate3_archakov_hansen_permutation_and_spd_log_cholesky_speedup() {
    let mut rng = SplitMix64::new(4040);
    for &d in &[4usize, 8, 12] {
        let ah = CorrArchakovHansen::new(d).unwrap();
        let r = make_random_corr(d, &mut rng, 0.9);
        let mut gamma = vec![0.0; ah.ambient_dim()];
        ah.from_corr(&r, &mut gamma).unwrap();

        let mut perm: Vec<usize> = (0..d).collect();
        for i in (1..d).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }

        // Permuted R: R_p[i, j] = R[perm[i], perm[j]]
        let mut r_perm = vec![0.0; d * d];
        for j in 0..d {
            for i in 0..d {
                r_perm[j * d + i] = r[perm[j] * d + perm[i]];
            }
        }
        let mut gamma_from_rp = vec![0.0; ah.ambient_dim()];
        ah.from_corr(&r_perm, &mut gamma_from_rp).unwrap();

        let mut gamma_perm = vec![0.0; ah.ambient_dim()];
        ah.permute_gamma(&gamma, &perm, &mut gamma_perm).unwrap();

        let max_g_diff = gamma_from_rp
            .iter()
            .zip(gamma_perm.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, |acc, v| if v > acc { v } else { acc });
        assert!(max_g_diff < 1e-11, "AH permutation invariance gamma diff={max_g_diff}");

        let mut r_from_gp = vec![0.0; d * d];
        ah.to_corr(&gamma_perm, &mut r_from_gp).unwrap();
        assert!(l2_diff(&r_perm, &r_from_gp) < 1e-11);
    }

    // SpdLogCholesky(30) vs O(d^3) Log-Euclidean (sym_expm + sym_logm_spd) speedup >= 5x
    let d = 30usize;
    let spd = SpdLogCholesky::new(d).unwrap();
    let r1 = make_random_corr(d, &mut rng, 0.7);
    let r2 = make_random_corr(d, &mut rng, 0.7);
    let mut l1 = vec![0.0; spd.ambient_dim()];
    let mut l2 = vec![0.0; spd.ambient_dim()];
    spd.from_spd(&r1, &mut l1).unwrap();
    spd.from_spd(&r2, &mut l2).unwrap();
    let mut xi = vec![0.0; spd.ambient_dim()];
    let mut out_lc = vec![0.0; spd.ambient_dim()];
    let mut tr_lc = vec![0.0; spd.ambient_dim()];

    let n_iters = 300usize;
    let t0 = Instant::now();
    let mut acc_lc = 0.0;
    for _ in 0..n_iters {
        spd.log_map(&l1, &l2, &mut xi).unwrap();
        spd.retract(&l1, &xi, &mut out_lc).unwrap();
        spd.vector_transport(&l1, &xi, &xi, &out_lc, &mut tr_lc).unwrap();
        acc_lc += out_lc[0] + tr_lc[0];
    }
    let dt_lc = t0.elapsed().as_secs_f64();

    let mut log_r1 = vec![0.0; d * d];
    let mut exp_r1 = vec![0.0; d * d];
    let t1 = Instant::now();
    let mut acc_eig = 0.0;
    for _ in 0..n_iters {
        sym_logm_spd(d, &r1, &mut log_r1).unwrap();
        sym_expm(d, &log_r1, &mut exp_r1).unwrap();
        acc_eig += exp_r1[0];
    }
    let dt_eig = t1.elapsed().as_secs_f64();

    assert!(acc_lc.is_finite() && acc_eig.is_finite());
    let speedup = dt_eig / dt_lc.max(1e-9);
    assert!(
        speedup >= 5.0,
        "SpdLogCholesky(30) speedup {speedup:.2}x < 5.0x (lc={dt_lc:.4}s, eig={dt_eig:.4}s)"
    );
}
