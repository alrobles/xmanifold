//! Clean-room MIT Riemannian geometry and manifold optimization facade.

#[cfg(feature = "std")]
pub mod abi;
#[cfg(feature = "std")]
pub mod bridges_abi;
#[cfg(feature = "std")]
pub mod multistart_par;

pub use xmanifold_core::*;
