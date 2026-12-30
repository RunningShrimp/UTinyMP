//! Pure-stdlib core library for the FTFlow M4-B desktop shell (`REQ-XPLAT-002`).
//!
//! Zero external crates keeps offline builds deterministic and minimizes the
//! security audit surface for loopback validation, session tokens, workspace
//! resolution, and R1-safe sidecar lifecycle management.

pub mod config;
pub mod port;
pub mod sidecar;
mod sidecar_http;
mod sidecar_json;
pub mod token;
pub mod workspace;

pub use sidecar::{evaluate_quit_plan, QuitPlan};
