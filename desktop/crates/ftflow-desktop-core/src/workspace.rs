//! Safe workspace path resolution and idempotent initialization via Python CLI.

use std::env;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const WORKSPACE_FILE: &str = "ftflow.yaml";
const DEFAULT_WORKSPACE_NAME: &str = "ftflow-workspace";
const MAX_ERROR_SNIPPET_CHARS: usize = 512;

/// Resolves the desktop workspace directory: `override_dir` > `FTFLOW_WORKSPACE` > `~/ftflow-workspace`.
///
/// Rejects relative paths, `..` traversal components, control characters/NUL, and
/// symlink traversal in existing prefix components.
pub fn resolve_workspace_dir(override_dir: Option<&Path>) -> Result<PathBuf, String> {
    let env_ws = env::var("FTFLOW_WORKSPACE").ok();
    let home = current_home_dir();
    resolve_workspace_dir_with(override_dir, env_ws.as_deref(), home.as_deref())
}

/// Validates an absolute workspace path against traversal, control chars, and symlinks.
pub(crate) fn validate_workspace_path(path: &Path) -> Result<PathBuf, String> {
    let raw = path.to_string_lossy();
    if raw.is_empty() {
        return Err("workspace path must not be empty".to_string());
    }
    if raw.chars().any(|ch| (ch as u32) < 0x20 || ch == '\x7f') {
        return Err("workspace path must not contain control characters or NUL".to_string());
    }
    if !path.is_absolute() {
        return Err(format!("workspace path must be absolute: {raw}"));
    }
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(format!("workspace path must not contain '..': {raw}"));
        }
    }
    check_no_symlink_prefix(path)?;
    Ok(path.to_path_buf())
}

/// Ensures `workspace` exists and contains `ftflow.yaml`, initializing via `python_bin` if missing.
pub fn ensure_workspace_initialized(workspace: &Path, python_bin: &Path) -> Result<(), String> {
    let validated = validate_workspace_path(workspace)?;
    if validated.exists() && !validated.is_dir() {
        return Err(format!(
            "workspace path exists and is not a directory: {}",
            validated.display()
        ));
    }
    fs::create_dir_all(&validated)
        .map_err(|err| format!("failed to create workspace directory: {err}"))?;
    let meta = fs::symlink_metadata(&validated)
        .map_err(|err| format!("failed to inspect workspace directory: {err}"))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err("workspace directory must not be a symlink".to_string());
    }
    let manifest = validated.join(WORKSPACE_FILE);
    match fs::symlink_metadata(&manifest) {
        Ok(file_meta) => {
            if file_meta.file_type().is_symlink() {
                return Err(format!("{WORKSPACE_FILE} must not be a symlink"));
            }
            if file_meta.is_file() {
                return Ok(());
            }
            return Err(format!("{WORKSPACE_FILE} exists and is not a regular file"));
        }
        Err(err) if err.kind() == io::ErrorKind::NotFound => {}
        Err(err) => return Err(format!("failed to inspect {WORKSPACE_FILE}: {err}")),
    }
    run_python_init(&validated, python_bin)
}

fn resolve_workspace_dir_with(
    override_dir: Option<&Path>,
    env_workspace: Option<&str>,
    home_dir: Option<&Path>,
) -> Result<PathBuf, String> {
    let candidate = if let Some(dir) = override_dir {
        dir.to_path_buf()
    } else if let Some(val) = env_workspace.filter(|s| !s.is_empty()) {
        PathBuf::from(val)
    } else if let Some(home) = home_dir {
        home.join(DEFAULT_WORKSPACE_NAME)
    } else {
        return Err("unable to resolve default home directory for workspace".to_string());
    };
    validate_workspace_path(&candidate)
}

fn current_home_dir() -> Option<PathBuf> {
    #[cfg(windows)]
    let keys = ["USERPROFILE", "HOME"];
    #[cfg(not(windows))]
    let keys = ["HOME"];
    for key in keys {
        if let Some(val) = env::var_os(key) {
            if !val.is_empty() {
                return Some(PathBuf::from(val));
            }
        }
    }
    None
}

fn is_macos_system_alias(path: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        return matches!(
            path.to_str(),
            Some("/var") | Some("/tmp") | Some("/etc")
        );
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = path;
        false
    }
}

fn check_no_symlink_prefix(path: &Path) -> Result<(), String> {
    let mut accumulated = PathBuf::new();
    for component in path.components() {
        accumulated.push(component.as_os_str());
        if matches!(component, Component::RootDir | Component::Prefix(_)) {
            continue;
        }
        match fs::symlink_metadata(&accumulated) {
            Ok(meta) => {
                if meta.file_type().is_symlink() && !is_macos_system_alias(&accumulated) {
                    return Err(format!(
                        "workspace path contains symlink component: {}",
                        accumulated.display()
                    ));
                }
            }
            Err(err) if err.kind() == io::ErrorKind::NotFound => break,
            Err(err) => {
                return Err(format!(
                    "failed to inspect workspace path component {}: {err}",
                    accumulated.display()
                ));
            }
        }
    }
    Ok(())
}

fn run_python_init(workspace: &Path, python_bin: &Path) -> Result<(), String> {
    let mut cmd = Command::new(python_bin);
    cmd.args(["-m", "ftflow.cli.main", "init"])
        .current_dir(workspace)
        .stdin(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let output = cmd
        .output()
        .map_err(|err| format!("failed to invoke python init: {err}"))?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let snippet: String = stderr.trim().chars().take(MAX_ERROR_SNIPPET_CHARS).collect();
        return Err(format!(
            "ftflow init failed (exit {:?}): {snippet}",
            output.status.code()
        ));
    }
    if !workspace.join(WORKSPACE_FILE).is_file() {
        return Err(format!("ftflow init succeeded but {WORKSPACE_FILE} was not created"));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = env::temp_dir().join(format!("ftflow-core-ws-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn resolve_prefers_override_then_env_then_home_default() {
        let base = unique_temp_dir("precedence");
        let ov = base.join("override");
        let en = base.join("env");
        let hm = base.join("home");

        assert_eq!(
            resolve_workspace_dir_with(Some(&ov), Some(en.to_str().unwrap()), Some(&hm)).unwrap(),
            ov
        );
        assert_eq!(
            resolve_workspace_dir_with(None, Some(en.to_str().unwrap()), Some(&hm)).unwrap(),
            en
        );
        assert_eq!(
            resolve_workspace_dir_with(None, Some(""), Some(&hm)).unwrap(),
            hm.join("ftflow-workspace")
        );
        assert_eq!(
            resolve_workspace_dir_with(None, None, Some(&hm)).unwrap(),
            hm.join("ftflow-workspace")
        );
        assert!(resolve_workspace_dir_with(None, None, None).is_err());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn validate_rejects_relative_parent_control_chars_and_symlinks() {
        assert!(validate_workspace_path(Path::new("relative/ws")).is_err());
        assert!(validate_workspace_path(Path::new("/tmp/a/../b")).is_err());
        assert!(validate_workspace_path(Path::new("/tmp/bad\0name")).is_err());
        assert!(validate_workspace_path(Path::new("/tmp/bad\nname")).is_err());
        assert!(validate_workspace_path(Path::new("")).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let base = unique_temp_dir("sym");
            let real = base.join("real");
            let link = base.join("link");
            fs::create_dir_all(&real).expect("mkdir");
            symlink(&real, &link).expect("symlink");
            assert!(validate_workspace_path(&link).is_err());
            assert!(validate_workspace_path(&link.join("nested")).is_err());
            let _ = fs::remove_dir_all(&base);
        }
    }

    #[test]
    fn ensure_workspace_initialized_accepts_existing_manifest() {
        let base = unique_temp_dir("existing");
        let ws = base.join("ws");
        fs::create_dir_all(&ws).expect("mkdir");
        fs::write(ws.join("ftflow.yaml"), "name: demo\n").expect("write");
        ensure_workspace_initialized(&ws, Path::new("nonexistent-python")).expect("no-op");
        let _ = fs::remove_dir_all(&base);
    }
}
