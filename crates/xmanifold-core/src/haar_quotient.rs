//! Mezzadri (2007) Haar-uniform orthogonal/Stiefel projection from unit-hypercube draws
//! (`sobol::sobol_points` / `SplitMix64`) and `O(p^3)` Hungarian LSAP `B_p^+` quotient
//! alignment & deduplication for asymmetric niche ellipsoids (`xsdm`).

use alloc::vec;
use alloc::vec::Vec;

use crate::linalg::{all_finite, idx, qr_pos_diag_thin};
use crate::types::{check_len, ManifoldError};

/// Deterministic SplitMix64 PRNG for `#![no_std]` internal sampling.
#[derive(Debug, Clone)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Open-interval `(0, 1)` uniform double using 52 mantissa bits.
    #[inline]
    pub fn next_unit_open(&mut self) -> f64 {
        let bits = self.next_u64() >> 12;
        ((bits as f64) + 0.5) * (1.0 / ((1u64 << 52) as f64))
    }
}

/// Acklam rational approximation of the standard normal inverse CDF `Phi^{-1}(u)`.
/// Inputs are clamped to `[1e-15, 1 - 1e-15]` so boundary Sobol points `[0, 1]` stay finite.
pub fn normal_icdf(u_raw: f64) -> f64 {
    if !u_raw.is_finite() {
        return 0.0;
    }
    let u = u_raw.clamp(1e-15, 1.0 - 1e-15);

    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383_577_518_672_69e2,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];

    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    if u < P_LOW {
        let q = libm::sqrt(-2.0 * libm::log(u));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if u <= P_HIGH {
        let q = u - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = libm::sqrt(-2.0 * libm::log(1.0 - u));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    }
}

/// Mezzadri (2007) Haar-uniform projection from `u_colmajor (p x k)` in `[0, 1]^{p*k}`
/// onto `St(p, k)`.
pub fn haar_stiefel_from_unit(
    p: usize,
    k: usize,
    u_colmajor: &[f64],
    out: &mut [f64],
) -> Result<(), ManifoldError> {
    if k == 0 || p < k {
        return Err(ManifoldError::InvalidParameter("Stiefel requires p >= k >= 1"));
    }
    check_len(u_colmajor.len(), p * k)?;
    check_len(out.len(), p * k)?;
    let z: Vec<f64> = u_colmajor.iter().map(|&u| normal_icdf(u)).collect();
    let mut r = vec![0.0; k * k];
    qr_pos_diag_thin(p, k, &z, out, &mut r)?;
    Ok(())
}

/// Mezzadri (2007) Haar-uniform projection from `u_colmajor (p x p)` in `[0, 1]^{p*p}`
/// onto `SO(p)` (`det(O) = +1` guaranteed).
pub fn haar_so_from_unit(
    p: usize,
    u_colmajor: &[f64],
    out: &mut [f64],
) -> Result<(), ManifoldError> {
    if p == 0 {
        return Err(ManifoldError::InvalidParameter("SO(p) requires p >= 1"));
    }
    check_len(u_colmajor.len(), p * p)?;
    check_len(out.len(), p * p)?;
    if p == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    let z: Vec<f64> = u_colmajor.iter().map(|&u| normal_icdf(u)).collect();
    let mut r = vec![0.0; p * p];
    let det_sign = qr_pos_diag_thin(p, p, &z, out, &mut r)?;
    if det_sign < 0 {
        for i in 0..p {
            out[idx(i, 0, p)] = -out[idx(i, 0, p)];
        }
    }
    Ok(())
}

/// `O(n^3)` Hungarian / Jonker-Volgenant shortest-augmenting-path LSAP solver.
/// `cost_rowmajor` has length `n * n`. Returns `(row_to_col, total_cost)`.
pub fn hungarian_lsap(n: usize, cost_rowmajor: &[f64]) -> Result<(Vec<usize>, f64), ManifoldError> {
    check_len(cost_rowmajor.len(), n * n)?;
    if n == 0 {
        return Ok((Vec::new(), 0.0));
    }
    for &c in cost_rowmajor {
        if !c.is_finite() {
            return Err(ManifoldError::NumericalFailure("non-finite LSAP cost"));
        }
    }

    let mut u = vec![0.0; n + 1];
    let mut v = vec![0.0; n + 1];
    let mut p_assign = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p_assign[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p_assign[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost_rowmajor[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if j1 == 0 {
                return Err(ManifoldError::NumericalFailure("LSAP cost overflow"));
            }
            for j in 0..=n {
                if used[j] {
                    u[p_assign[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p_assign[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p_assign[j0] = p_assign[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    for (j, &row_idx) in p_assign.iter().enumerate().take(n + 1).skip(1) {
        let r = row_idx - 1;
        row_to_col[r] = j - 1;
    }
    let total: f64 = row_to_col
        .iter()
        .enumerate()
        .map(|(r, &c)| cost_rowmajor[r * n + c])
        .sum();
    Ok((row_to_col, total))
}

/// Asymmetric niche ellipsoid state `(O, sigma_L, sigma_R)` in `SO(p) x R_+^{2p}` (`xsdm`).
#[derive(Debug, Clone, PartialEq)]
pub struct AsymEllipsoidState {
    pub p: usize,
    pub o_colmajor: Vec<f64>,
    pub sigma_left: Vec<f64>,
    pub sigma_right: Vec<f64>,
}

impl AsymEllipsoidState {
    pub fn new(
        p: usize,
        o_colmajor: Vec<f64>,
        sigma_left: Vec<f64>,
        sigma_right: Vec<f64>,
    ) -> Result<Self, ManifoldError> {
        if p == 0 {
            return Err(ManifoldError::InvalidParameter("p must be >= 1"));
        }
        check_len(o_colmajor.len(), p * p)?;
        check_len(sigma_left.len(), p)?;
        check_len(sigma_right.len(), p)?;
        if !all_finite(&o_colmajor) || !all_finite(&sigma_left) || !all_finite(&sigma_right) {
            return Err(ManifoldError::NumericalFailure(
                "non-finite entry in AsymEllipsoidState",
            ));
        }
        Ok(Self {
            p,
            o_colmajor,
            sigma_left,
            sigma_right,
        })
    }

    /// Apply signed column permutation `row_to_col` with `signs[i] in {+1, -1}`.
    /// When `signs[i] == -1`, `sigma_left` and `sigma_right` are swapped for axis `i`.
    pub fn apply_signed_perm(
        &self,
        row_to_col: &[usize],
        signs: &[i8],
    ) -> Result<Self, ManifoldError> {
        let p = self.p;
        check_len(row_to_col.len(), p)?;
        check_len(signs.len(), p)?;
        let mut o_new = vec![0.0; p * p];
        let mut sl_new = vec![0.0; p];
        let mut sr_new = vec![0.0; p];
        for i in 0..p {
            let j = row_to_col[i];
            if j >= p {
                return Err(ManifoldError::InvalidParameter("permutation index out of bounds"));
            }
            let s = if signs[i] < 0 { -1.0 } else { 1.0 };
            for r in 0..p {
                o_new[idx(r, i, p)] = s * self.o_colmajor[idx(r, j, p)];
            }
            if signs[i] < 0 {
                sl_new[i] = self.sigma_right[j];
                sr_new[i] = self.sigma_left[j];
            } else {
                sl_new[i] = self.sigma_left[j];
                sr_new[i] = self.sigma_right[j];
            }
        }
        Ok(Self {
            p,
            o_colmajor: o_new,
            sigma_left: sl_new,
            sigma_right: sr_new,
        })
    }
}

fn permutation_sign(perm: &[usize]) -> i32 {
    let n = perm.len();
    let mut visited = vec![false; n];
    let mut sign = 1i32;
    for i in 0..n {
        if !visited[i] {
            let mut cyc = 0usize;
            let mut cur = i;
            while !visited[cur] {
                visited[cur] = true;
                cur = perm[cur];
                cyc += 1;
            }
            if (cyc & 1) == 0 {
                sign = -sign;
            }
        }
    }
    sign
}

fn eval_signed_perm_cost(
    perm: &[usize],
    signs: &[i8],
    n: usize,
    c_pos: &[f64],
    c_neg: &[f64],
) -> f64 {
    let mut sum = 0.0;
    for (i, &j) in perm.iter().enumerate() {
        sum += if signs[i] >= 0 {
            c_pos[i * n + j]
        } else {
            c_neg[i * n + j]
        };
    }
    sum
}

fn best_so_flip_for_perm(
    perm: &[usize],
    base_signs: &[i8],
    n: usize,
    c_pos: &[f64],
    c_neg: &[f64],
) -> (Vec<i8>, f64) {
    let mut prod_s = 1i32;
    for &s in base_signs {
        prod_s *= if s < 0 { -1 } else { 1 };
    }
    let parity = permutation_sign(perm) * prod_s;
    if parity > 0 || n < 2 {
        let cost = eval_signed_perm_cost(perm, base_signs, n, c_pos, c_neg);
        return (base_signs.to_vec(), cost);
    }
    let mut best_idx = 0usize;
    let mut best_cost = f64::INFINITY;
    let base_cost = eval_signed_perm_cost(perm, base_signs, n, c_pos, c_neg);
    for i in 0..n {
        let j = perm[i];
        let delta = if base_signs[i] >= 0 {
            c_neg[i * n + j] - c_pos[i * n + j]
        } else {
            c_pos[i * n + j] - c_neg[i * n + j]
        };
        let cand_cost = base_cost + delta;
        if cand_cost < best_cost {
            best_cost = cand_cost;
            best_idx = i;
        }
    }
    let mut fixed = base_signs.to_vec();
    fixed[best_idx] = -fixed[best_idx];
    (fixed, best_cost)
}

/// Align `candidate` to `reference` over the hyperoctahedral quotient `B_p^+`
/// (`det = +1` signed column permutations when `enforce_so_det == true`) in `O(p^3)`
/// via Hungarian LSAP. Returns `(aligned_candidate, squared_distance)`.
pub fn align_b_plus_quotient(
    reference: &AsymEllipsoidState,
    candidate: &AsymEllipsoidState,
    weight_sigma: f64,
    enforce_so_det: bool,
) -> Result<(AsymEllipsoidState, f64), ManifoldError> {
    let p = reference.p;
    if candidate.p != p {
        return Err(ManifoldError::DimensionMismatch {
            expected: p,
            got: candidate.p,
        });
    }
    if !weight_sigma.is_finite() || weight_sigma < 0.0 {
        return Err(ManifoldError::InvalidParameter(
            "weight_sigma must be finite and >= 0",
        ));
    }
    if enforce_so_det && p == 1 {
        let d = reference.o_colmajor[0] - candidate.o_colmajor[0];
        let dsl = reference.sigma_left[0] - candidate.sigma_left[0];
        let dsr = reference.sigma_right[0] - candidate.sigma_right[0];
        let c = d * d + weight_sigma * (dsl * dsl + dsr * dsr);
        let aligned = candidate.apply_signed_perm(&[0], &[1])?;
        return Ok((aligned, if c > 0.0 { c } else { 0.0 }));
    }
    let n2 = p * p;
    let mut c_pos = vec![0.0; n2];
    let mut c_neg = vec![0.0; n2];
    let mut m_cost = vec![0.0; n2];
    let mut m_sign = vec![1i8; n2];
    let mut max_c = 0.0;

    for i in 0..p {
        for j in 0..p {
            let mut d_pos = 0.0;
            let mut d_neg = 0.0;
            for r in 0..p {
                let a = reference.o_colmajor[idx(r, i, p)];
                let b = candidate.o_colmajor[idx(r, j, p)];
                let dp = a - b;
                let dn = a + b;
                d_pos += dp * dp;
                d_neg += dn * dn;
            }
            let dsl_p = reference.sigma_left[i] - candidate.sigma_left[j];
            let dsr_p = reference.sigma_right[i] - candidate.sigma_right[j];
            let dsl_n = reference.sigma_left[i] - candidate.sigma_right[j];
            let dsr_n = reference.sigma_right[i] - candidate.sigma_left[j];
            let cp = d_pos + weight_sigma * (dsl_p * dsl_p + dsr_p * dsr_p);
            let cn = d_neg + weight_sigma * (dsl_n * dsl_n + dsr_n * dsr_n);
            c_pos[i * p + j] = cp;
            c_neg[i * p + j] = cn;
            if cp > max_c {
                max_c = cp;
            }
            if cn > max_c {
                max_c = cn;
            }
            if cp <= cn {
                m_cost[i * p + j] = cp;
                m_sign[i * p + j] = 1;
            } else {
                m_cost[i * p + j] = cn;
                m_sign[i * p + j] = -1;
            }
        }
    }

    let (perm0, _) = hungarian_lsap(p, &m_cost)?;
    let signs0: Vec<i8> = perm0
        .iter()
        .enumerate()
        .map(|(i, &j)| m_sign[i * p + j])
        .collect();

    let mut prod_s0 = 1i32;
    for &s in &signs0 {
        prod_s0 *= if s < 0 { -1 } else { 1 };
    }
    let parity0 = permutation_sign(&perm0) * prod_s0;

    let (best_perm, best_signs, best_cost) = if !enforce_so_det || parity0 > 0 || p < 2 {
        let c = eval_signed_perm_cost(&perm0, &signs0, p, &c_pos, &c_neg);
        (perm0, signs0, c)
    } else {
        let (mut best_s, mut best_c) = best_so_flip_for_perm(&perm0, &signs0, p, &c_pos, &c_neg);
        let mut best_p = perm0.clone();
        let big = (max_c + 1.0) * (p as f64) * 16.0;
        for forbid_i in 0..p {
            let mut m_sub = m_cost.clone();
            m_sub[forbid_i * p + perm0[forbid_i]] = big;
            let (perm_k, _) = hungarian_lsap(p, &m_sub)?;
            let signs_k: Vec<i8> = perm_k
                .iter()
                .enumerate()
                .map(|(i, &j)| m_sign[i * p + j])
                .collect();
            let (s_k, c_k) = best_so_flip_for_perm(&perm_k, &signs_k, p, &c_pos, &c_neg);
            if c_k < best_c {
                best_c = c_k;
                best_p = perm_k;
                best_s = s_k;
            }
        }
        (best_p, best_s, best_c)
    };

    let aligned = candidate.apply_signed_perm(&best_perm, &best_signs)?;
    Ok((aligned, if best_cost > 0.0 { best_cost } else { 0.0 }))
}

/// Quotient distance `d_{B_p^+}(a, b)` over `det = +1` signed column permutations.
pub fn quotient_distance_b_plus(
    a: &AsymEllipsoidState,
    b: &AsymEllipsoidState,
    weight_sigma: f64,
) -> Result<f64, ManifoldError> {
    let (_, sq) = align_b_plus_quotient(a, b, weight_sigma, true)?;
    Ok(libm::sqrt(sq))
}

/// Canonicalize an asymmetric ellipsoid state so `sigma_left[i] + sigma_right[i]` is sorted
/// descending and the dominant-magnitude entry of each column of `O` is positive (keeping `det = +1`).
pub fn canonicalize_b_plus(state: &AsymEllipsoidState) -> Result<AsymEllipsoidState, ManifoldError> {
    let p = state.p;
    let mut order: Vec<usize> = (0..p).collect();
    order.sort_by(|&a, &b| {
        let ka = state.sigma_left[a] + state.sigma_right[a];
        let kb = state.sigma_left[b] + state.sigma_right[b];
        kb.partial_cmp(&ka).unwrap_or(core::cmp::Ordering::Equal)
    });
    let mut signs = vec![1i8; p];
    for (i, &j) in order.iter().enumerate() {
        let mut max_abs = -1.0;
        let mut max_val = 1.0;
        for r in 0..p {
            let v = state.o_colmajor[idx(r, j, p)];
            if libm::fabs(v) > max_abs {
                max_abs = libm::fabs(v);
                max_val = v;
            }
        }
        if max_val < 0.0 {
            signs[i] = -1;
        }
    }
    let mut prod_s = 1i32;
    for &s in &signs {
        prod_s *= if s < 0 { -1 } else { 1 };
    }
    if p >= 2 && permutation_sign(&order) * prod_s < 0 {
        signs[p - 1] = -signs[p - 1];
    }
    state.apply_signed_perm(&order, &signs)
}

/// Deduplicate a slice of candidate states under `B_p^+` quotient distance `<= tol`.
/// Returns indices of unique cluster representatives in input order.
pub fn dedup_b_plus_solutions(
    states: &[AsymEllipsoidState],
    tol: f64,
    weight_sigma: f64,
) -> Result<Vec<usize>, ManifoldError> {
    let mut reps: Vec<usize> = Vec::new();
    for (idx_cand, cand) in states.iter().enumerate() {
        let mut matched = false;
        for &rep_idx in &reps {
            let dist = quotient_distance_b_plus(&states[rep_idx], cand, weight_sigma)?;
            if dist <= tol {
                matched = true;
                break;
            }
        }
        if !matched {
            reps.push(idx_cand);
        }
    }
    Ok(reps)
}
