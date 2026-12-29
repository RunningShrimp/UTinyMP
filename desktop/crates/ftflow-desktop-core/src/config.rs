//! Configuration model for the FTFlow desktop sidecar shell.

use std::path::PathBuf;

pub const DEFAULT_LOOPBACK_HOST: &str = "127.0.0.1";
pub const DEFAULT_HEALTH_TIMEOUT_MS: u64 = 15_000;
pub const DEFAULT_SHUTDOWN_GRACE_MS: u64 = 5_000;

/// Runtime configuration passed to [`crate::sidecar::BackendManager::start`].
#[derive(Debug, Clone)]
pub struct DesktopConfig {
    pub host: String,
    pub port: u16,
    pub workspace_dir: PathBuf,
    pub static_dir: PathBuf,
    pub python_bin: Option<PathBuf>,
    pub health_timeout_ms: u64,
    pub shutdown_grace_ms: u64,
    pub close_to_tray: bool,
}

impl DesktopConfig {
    /// Creates a loopback-only configuration with auto-allocated port (`0`).
    pub fn new(workspace_dir: PathBuf, static_dir: PathBuf) -> Self {
        Self {
            host: DEFAULT_LOOPBACK_HOST.to_string(),
            port: 0,
            workspace_dir,
            static_dir,
            python_bin: None,
            health_timeout_ms: DEFAULT_HEALTH_TIMEOUT_MS,
            shutdown_grace_ms: DEFAULT_SHUTDOWN_GRACE_MS,
            close_to_tray: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_uses_safe_loopback_values() {
        let cfg = DesktopConfig::new(PathBuf::from("/tmp/ws"), PathBuf::from("/tmp/static"));
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 0);
        assert_eq!(cfg.python_bin, None);
        assert_eq!(cfg.health_timeout_ms, 15_000);
        assert_eq!(cfg.shutdown_grace_ms, 5_000);
        assert!(cfg.close_to_tray);
    }
}
