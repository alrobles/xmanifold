//! Core enumerations and error types for `xmanifold-core`.

use core::fmt;

/// Riemannian metric convention bound to a manifold instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MetricKind {
    /// Induced Euclidean Frobenius / l2 metric `<U, V> = tr(U^T V)`.
    Euclidean,
    /// Canonical quotient metric (e.g. `<U, V>_c = tr(U^T (I - 0.5 X X^T) V)` on Stiefel).
    Canonical,
    /// Heterogeneous product of blocks with different metric conventions.
    Mixed,
}

/// Retraction map selector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetractionKind {
    /// Geodesic exponential map (closed-form on Sphere/SO(2)/SO(3), Padé-13 on SO(p>=4)/Stiefel).
    Exp,
    /// Cayley transform retraction (exact on SO(p), O(p k^2) Sherman-Morrison on Stiefel).
    Cayley,
    /// Thin Householder QR retraction with positive diagonal stabilization (`R_ii > 0`).
    QrPosDiag,
    /// Polar decomposition retraction `(X + xi) (I + xi^T xi)^{-1/2}`.
    Polar,
    /// Normalized ambient step `(x + xi) / ||x + xi||` (Euclidean / Sphere / Oblique).
    Normalized,
}

/// Vector transport strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransportKind {
    /// Tangent space projection `P_{x_new}(eta)`.
    Projection,
    /// Isometric vector transport (left-translation on SO(p), Householder parallel on Sphere).
    Isometric,
    /// Exact parallel transport along geodesics.
    Parallel,
}

/// Errors returned by manifold and linear algebra operations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ManifoldError {
    /// Slice length does not match expected ambient or parameter dimension.
    DimensionMismatch { expected: usize, got: usize },
    /// Invalid manifold constructor parameter or unsupported option.
    InvalidParameter(&'static str),
    /// Point violates the manifold constraint beyond tolerance.
    NotOnManifold { residual: f64 },
    /// Vector violates the tangent space constraint beyond tolerance.
    NotInTangentSpace { residual: f64 },
    /// Matrix solve encountered an exact or near singularity.
    SingularMatrix,
    /// Iterative or numerical failure (e.g. non-finite input).
    NumericalFailure(&'static str),
    /// Point lies on the Riemannian cut locus (e.g. antipodal point in `Sphere::log_map`).
    CutLocus,
}

impl fmt::Display for ManifoldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch { expected, got } => {
                write!(f, "dimension mismatch: expected {expected}, got {got}")
            }
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NotOnManifold { residual } => {
                write!(f, "point not on manifold (residual={residual:.3e})")
            }
            Self::NotInTangentSpace { residual } => {
                write!(f, "vector not in tangent space (residual={residual:.3e})")
            }
            Self::SingularMatrix => write!(f, "singular matrix in linear solve"),
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
            Self::CutLocus => write!(f, "point lies on Riemannian cut locus"),
        }
    }
}

#[inline]
pub(crate) fn check_len(actual: usize, expected: usize) -> Result<(), ManifoldError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ManifoldError::DimensionMismatch {
            expected,
            got: actual,
        })
    }
}
