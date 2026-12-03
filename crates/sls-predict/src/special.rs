//! The standard normal distribution: density, tail, quantile and the inverse
//! Mills ratio used by the Tobit E-step.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// From this standardized bound on, the inverse Mills ratio uses its
/// asymptotic series (the tail underflows near 38). The reference model uses
/// the same switch.
pub const MILLS_ASYMPTOTIC_FROM: f64 = 35.0;

/// The density of N(0, 1).
pub fn pdf(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// 1 − Φ(x), accurate in the upper tail.
pub fn sf(x: f64) -> f64 {
    0.5 * libm::erfc(x * FRAC_1_SQRT_2)
}

/// Φ(x).
pub fn cdf(x: f64) -> f64 {
    0.5 * libm::erfc(-x * FRAC_1_SQRT_2)
}

/// φ(a) / (1 − Φ(a)): E[Z | Z > a] for Z ~ N(0, 1).
pub fn inverse_mills(a: f64) -> f64 {
    if a < MILLS_ASYMPTOTIC_FROM {
        pdf(a) / sf(a)
    } else {
        let a2 = a * a;
        a * (1.0 + 1.0 / a2 - 2.0 / (a2 * a2) + 10.0 / (a2 * a2 * a2))
    }
}

/// Var[Z | Z > a] for Z ~ N(0, 1): 1 + aλ − λ² with λ the inverse Mills
/// ratio (1/a² in the far tail), never negative.
pub fn truncated_variance(a: f64) -> f64 {
    if a < MILLS_ASYMPTOTIC_FROM {
        let l = inverse_mills(a);
        (1.0 + a * l - l * l).max(0.0)
    } else {
        1.0 / (a * a)
    }
}

/// Φ⁻¹(p) for 0 < p < 1: Acklam's rational approximation refined by one
/// Halley step (relative error about 1e-15).
pub fn quantile(p: f64) -> f64 {
    assert!(p > 0.0 && p < 1.0, "quantile of {p} (must be in (0, 1))");
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const LOW: f64 = 0.02425;
    let x = if p < LOW {
        let q = (-2.0 * p.ln()).sqrt();
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= 1.0 - LOW {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = (-2.0 * (1.0 - p).ln()).sqrt();
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };
    // One Halley step on Φ(x) − p.
    let e = cdf(x) - p;
    let u = e * (2.0 * PI).sqrt() * (0.5 * x * x).exp();
    x - u / (1.0 + 0.5 * x * u)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantile_matches_known_values() {
        // Values from scipy.stats.norm.ppf.
        for (p, z) in [
            (0.5, 0.0),
            (0.8, 0.841_621_233_572_914_3),
            (0.9, 1.281_551_565_544_600_5),
            (0.99, 2.326_347_874_040_841),
            (0.999, 3.090_232_306_167_813_5),
            (0.01, -2.326_347_874_040_841),
            (1e-10, -6.361_340_902_404_056),
        ] {
            let got = quantile(p);
            assert!(
                (got - z).abs() <= 1e-13 * z.abs().max(1.0),
                "{p}: {got} vs {z}"
            );
        }
    }

    #[test]
    fn quantile_inverts_cdf() {
        for i in 1..1000 {
            let p = f64::from(i) / 1000.0;
            assert!((cdf(quantile(p)) - p).abs() < 1e-14);
        }
    }

    #[test]
    fn inverse_mills_is_continuous_and_above_its_argument() {
        let below = inverse_mills(MILLS_ASYMPTOTIC_FROM - 1e-9);
        let above = inverse_mills(MILLS_ASYMPTOTIC_FROM);
        assert!((below - above).abs() / above < 1e-9);
        for a in [-40.0, -5.0, -1.0, 0.0, 1.0, 5.0, 20.0, 40.0, 1e6] {
            let m = inverse_mills(a);
            assert!(m.is_finite() && m >= a.max(0.0) && m > a, "{a}: {m}");
        }
        assert!((inverse_mills(0.0) - (2.0 / PI).sqrt()).abs() < 1e-15);
    }
}
