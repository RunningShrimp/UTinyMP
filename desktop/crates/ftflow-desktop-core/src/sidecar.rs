//! Sidecar backend lifecycle, init script, and R1-safe quit evaluation.

use std::env;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::config::DesktopConfig;
use crate::port::{allocate_loopback_port, format_loopback_base_url, normalize_loopback_host};
use crate::sidecar_http::http_get_loopback;
use crate::sidecar_json::parse_desktop_status;
use crate::token::SessionToken;
use crate::workspace::validate_workspace_path;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const MAX_PORT_RETRIES: usize = 3;
const HEALTH_POLL_INTERVAL_MS: u64 = 100;
const SHUTDOWN_POLL_INTERVAL_MS: u64 = 25;
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_R1_NOTICE: &str =
    "退出桌面窗口仅关闭本地 Web 控制面，后台正在运行的训练/评测任务不受影响（R1）。";

/// Structured status returned by `GET /api/desktop/status`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DesktopStatus {
    pub ok: bool,
    pub active_jobs_count: usize,
    pub r1_safe_quit: bool,
    pub r1_notice: String,
}

/// Pre-quit evaluation plan derived from `DesktopStatus` (R1-safe isolation).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuitPlan {
    pub requires_confirmation: bool,
    pub active_jobs_count: usize,
    pub r1_safe_quit: bool,
    pub r1_notice: String,
    pub summary: String,
}

/// Evaluates whether quitting the desktop shell requires operator confirmation.
///
/// Always preserves R1 semantics: quitting only stops the local Web control plane.
pub fn evaluate_quit_plan(status: &DesktopStatus) -> QuitPlan {
    let trimmed_notice = status.r1_notice.trim();
    let r1_notice = if trimmed_notice.is_empty() {
        DEFAULT_R1_NOTICE.to_string()
    } else {
        trimmed_notice.to_string()
    };
    let requires_confirmation = status.active_jobs_count > 0;
    let summary = if requires_confirmation {
        format!(
            "当前有 {} 个后台任务正在运行；退出仅关闭桌面 Web 控制面，训练/评测任务不会中断（R1）。",
            status.active_jobs_count
        )
    } else {
        "当前无在跑后台任务；退出仅关闭桌面 Web 控制面（R1）。".to_string()
    };
    QuitPlan {
        requires_confirmation,
        active_jobs_count: status.active_jobs_count,
        r1_safe_quit: status.r1_safe_quit,
        r1_notice,
        summary,
    }
}

/// Owns the single `ftflow web` child process (NEVER kills daemon or training jobs).
pub struct BackendManager {
    child: Child,
    host: String,
    port: u16,
    pid: u32,
    workspace_dir: PathBuf,
    token: SessionToken,
    shutdown_grace_ms: u64,
    stopped: bool,
}

impl BackendManager {
    /// Spawns the loopback `ftflow web` sidecar and waits for `GET /api/health` readiness.
    ///
    /// Passes the bearer token solely via `FTFLOW_WEB_TOKEN` (never in argv).
    /// On readiness failure or early exit, shuts down the spawned child before returning `Err`.
    pub fn start(config: DesktopConfig) -> Result<Self, String> {
        let host = normalize_loopback_host(&config.host)?;
        let workspace_dir = validate_workspace_path(&config.workspace_dir)?;
        let python_bin = config
            .python_bin
            .clone()
            .or_else(|| discover_python_binary(None))
            .ok_or_else(|| "unable to locate Python binary for desktop sidecar".to_string())?;
        let token = SessionToken::generate()
            .map_err(|err| format!("failed to generate desktop session token: {err}"))?;
        let attempts = if config.port == 0 { MAX_PORT_RETRIES } else { 1 };
        let mut last_err = String::from("sidecar failed to start");

        for _ in 0..attempts {
            let port = if config.port == 0 {
                allocate_loopback_port()
                    .map_err(|err| format!("failed to allocate loopback port: {err}"))?
            } else {
                config.port
            };
            format_loopback_base_url(&host, port)?;
            let mut manager = spawn_sidecar(&python_bin, &config, &host, port, &workspace_dir, &token)?;
            match manager.wait_for_health(config.health_timeout_ms) {
                Ok(()) => return Ok(manager),
                Err(err) => {
                    let exited_early = matches!(manager.child.try_wait(), Ok(Some(_)));
                    manager.shutdown_gracefully();
                    last_err = err;
                    if !(config.port == 0 && exited_early) {
                        return Err(last_err);
                    }
                }
            }
        }
        Err(last_err)
    }

    pub fn base_url(&self) -> String {
        if self.host == "::1" {
            format!("http://[::1]:{}", self.port)
        } else {
            format!("http://{}:{}", self.host, self.port)
        }
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    pub fn pid(&self) -> u32 {
        self.pid
    }

    pub fn workspace_dir(&self) -> &Path {
        &self.workspace_dir
    }

    pub fn token(&self) -> &SessionToken {
        &self.token
    }

    /// Fetches authenticated desktop status (`GET /api/desktop/status`).
    pub fn query_status(&self) -> Result<DesktopStatus, String> {
        let resp = http_get_loopback(&self.host, self.port, "/api/desktop/status", Some(self.token.expose()), HTTP_IO_TIMEOUT)?;
        if !(200..300).contains(&resp.status) {
            return Err(format!("desktop status endpoint returned HTTP {}", resp.status));
        }
        let body = std::str::from_utf8(&resp.body)
            .map_err(|_| "desktop status response is not valid UTF-8".to_string())?;
        parse_desktop_status(body)
    }

    /// R1-safe idempotent shutdown: signals ONLY `self.child.id()`, never a process group.
    pub fn shutdown_gracefully(&mut self) {
        if self.stopped {
            return;
        }
        self.stopped = true;
        if matches!(self.child.try_wait(), Ok(Some(_))) {
            return;
        }
        #[cfg(unix)]
        {
            send_sigterm_single_pid(self.pid);
            let deadline = Instant::now() + Duration::from_millis(self.shutdown_grace_ms);
            loop {
                if matches!(self.child.try_wait(), Ok(Some(_))) {
                    return;
                }
                if Instant::now() >= deadline {
                    break;
                }
                std::thread::sleep(Duration::from_millis(SHUTDOWN_POLL_INTERVAL_MS));
            }
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }

    fn wait_for_health(&mut self, timeout_ms: u64) -> Result<(), String> {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        loop {
            if let Ok(Some(status)) = self.child.try_wait() {
                return Err(format!("sidecar exited before becoming ready (status: {status})"));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!("sidecar health check timed out after {timeout_ms} ms"));
            }
            let req_timeout = remaining.min(HTTP_IO_TIMEOUT);
            if let Ok(resp) = http_get_loopback(&self.host, self.port, "/api/health", None, req_timeout) {
                if (200..300).contains(&resp.status) {
                    return Ok(());
                }
            }
            let sleep_dur = remaining.min(Duration::from_millis(HEALTH_POLL_INTERVAL_MS));
            if !sleep_dur.is_zero() {
                std::thread::sleep(sleep_dur);
            }
        }
    }
}

impl Drop for BackendManager {
    fn drop(&mut self) {
        self.shutdown_gracefully();
    }
}

/// Builds a frozen, one-shot-token webview init script with strict JS/HTML escaping.
pub fn build_init_script(version: &str, workspace_dir: &Path, token: &SessionToken) -> String {
    let esc_ver = escape_js_string(version);
    let esc_ws = escape_js_string(&workspace_dir.to_string_lossy());
    let esc_tok = escape_js_string(token.expose());
    format!(
        "(function(){{var _t=\"{esc_tok}\";var _m=Object.freeze({{version:\"{esc_ver}\",workspaceDir:\"{esc_ws}\",apiBase:\"\",consumeToken:function(){{if(!_t){{return null;}}var _v=_t;_t=\"\";return _v;}}}});Object.defineProperty(window,\"__FTFLOW_DESKTOP__\",{{value:_m,writable:false,configurable:false,enumerable:false}});}})();"
    )
}

/// Discovers a Python interpreter: bundled `python-runtime` > `FTFLOW_DESKTOP_PYTHON` > `PATH`.
pub fn discover_python_binary(resource_dir: Option<&Path>) -> Option<PathBuf> {
    let env_py = env::var_os("FTFLOW_DESKTOP_PYTHON").map(PathBuf::from);
    let path_env = env::var_os("PATH");
    discover_python_binary_with(resource_dir, env_py.as_deref(), path_env.as_deref())
}

fn discover_python_binary_with(
    resource_dir: Option<&Path>,
    env_python: Option<&Path>,
    path_env: Option<&std::ffi::OsStr>,
) -> Option<PathBuf> {
    if let Some(res) = resource_dir {
        for runtime in [
            res.join("resources").join("python-runtime"),
            res.join("python-runtime"),
        ] {
            for rel in [
                "venv/bin/python",
                "bin/python3",
                "venv/Scripts/python.exe",
                "python.exe",
            ] {
                let candidate = runtime.join(rel);
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    if let Some(custom) = env_python {
        if !custom.as_os_str().is_empty() && custom.is_file() {
            return Some(custom.to_path_buf());
        }
    }
    let path_os = path_env?;
    #[cfg(windows)]
    let names = ["python3.exe", "python.exe", "python3", "python"];
    #[cfg(not(windows))]
    let names = ["python3", "python"];
    for dir in env::split_paths(path_os) {
        for name in names {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

fn spawn_sidecar(
    python_bin: &Path,
    config: &DesktopConfig,
    host: &str,
    port: u16,
    workspace_dir: &Path,
    token: &SessionToken,
) -> Result<BackendManager, String> {
    let port_str = port.to_string();
    let mut cmd = Command::new(python_bin);
    cmd.args([
        "-m",
        "ftflow.cli.main",
        "web",
        "--host",
        host,
        "--port",
        &port_str,
        "--static",
    ])
    .arg(&config.static_dir)
    .env("FTFLOW_WEB_TOKEN", token.expose())
    .current_dir(workspace_dir)
    .stdin(Stdio::null())
    .stdout(Stdio::null())
    .stderr(Stdio::null());
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    let child = cmd
        .spawn()
        .map_err(|err| format!("failed to spawn sidecar process: {err}"))?;
    let pid = child.id();
    Ok(BackendManager {
        child,
        host: host.to_string(),
        port,
        pid,
        workspace_dir: workspace_dir.to_path_buf(),
        token: token.clone(),
        shutdown_grace_ms: config.shutdown_grace_ms,
        stopped: false,
    })
}

#[cfg(unix)]
fn send_sigterm_single_pid(pid: u32) {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGTERM: i32 = 15;
    // Guard strictly positive i32 PID so we can never signal 0 (group) or -1 (all).
    if pid > 0 && pid <= i32::MAX as u32 {
        // SAFETY: `pid` is strictly positive; only sends SIGTERM to that single process.
        unsafe {
            let _ = kill(pid as i32, SIGTERM);
        }
    }
}

fn escape_js_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '/' => out.push_str("\\/"),
            '\r' => out.push_str("\\r"),
            '\n' => out.push_str("\\n"),
            '\t' => out.push_str("\\t"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000c}' => out.push_str("\\f"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let dir = env::temp_dir().join(format!("ftflow-core-sidecar-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).expect("mkdir");
        dir
    }

    #[test]
    fn build_init_script_escapes_dangerous_chars_and_hides_token() {
        let token = SessionToken::from_hex_for_test("ab".repeat(32)).expect("token");
        let nasty_version = "0.1\"</script><img src=x>\\\n\r\t\u{2028}\u{2029}\x01";
        let script = build_init_script(nasty_version, Path::new("/tmp/ws\"</script>"), &token);

        assert!(!script.contains("</script>"));
        assert!(!script.contains('\n'));
        assert!(!script.contains('\r'));
        assert!(!script.contains('\u{2028}'));
        assert!(!script.contains('\u{2029}'));
        assert!(script.contains("\\u003c\\/script\\u003e"));
        assert!(script.contains("\\u2028"));
        assert!(script.contains("\\u2029"));
        assert!(script.contains("\\u0001"));
        assert!(script.contains("Object.freeze"));
        assert!(script.contains("writable:false,configurable:false"));
        assert!(script.contains("consumeToken:function(){if(!_t){return null;}var _v=_t;_t=\"\";return _v;}"));
    }

    #[test]
    fn discover_python_binary_prefers_bundled_then_env_then_path() {
        let base = unique_temp_dir("discover");
        let bundled = base.join("res/python-runtime/venv/bin/python");
        let custom = base.join("custom-py");
        let path_dir = base.join("bin");
        let path_py = path_dir.join("python3");
        fs::create_dir_all(bundled.parent().unwrap()).expect("mkdir");
        fs::create_dir_all(&path_dir).expect("mkdir");
        fs::write(&bundled, "").expect("write");
        fs::write(&custom, "").expect("write");
        fs::write(&path_py, "").expect("write");

        let res_dir = base.join("res");
        assert_eq!(
            discover_python_binary_with(Some(&res_dir), Some(&custom), Some(path_dir.as_os_str())),
            Some(bundled.clone())
        );
        let nested = base.join("res/resources/python-runtime/venv/bin/python");
        fs::create_dir_all(nested.parent().unwrap()).expect("mkdir nested");
        fs::write(&nested, "").expect("write nested");
        assert_eq!(
            discover_python_binary_with(Some(&res_dir), Some(&custom), Some(path_dir.as_os_str())),
            Some(nested)
        );
        assert_eq!(
            discover_python_binary_with(None, Some(&custom), Some(path_dir.as_os_str())),
            Some(custom)
        );
        assert_eq!(
            discover_python_binary_with(None, None, Some(path_dir.as_os_str())),
            Some(path_py)
        );
        let _ = fs::remove_dir_all(&base);
    }

    #[cfg(unix)]
    #[test]
    fn sidecar_start_status_and_r1_safe_shutdown_keep_sibling_alive() {
        let base = unique_temp_dir("r1-live");
        let ws = base.join("ws");
        let static_dir = base.join("static");
        fs::create_dir_all(&ws).expect("mkdir ws");
        fs::create_dir_all(&static_dir).expect("mkdir static");

        // Fake `ftflow.cli.main` package loaded by `python3 -m ftflow.cli.main web ...`
        let pkg = ws.join("ftflow/cli");
        fs::create_dir_all(&pkg).expect("mkdir pkg");
        fs::write(ws.join("ftflow/__init__.py"), "").expect("init");
        fs::write(pkg.join("__init__.py"), "").expect("cli init");
        let mock_server = r#"
import http.server, json, os, signal, sys

argv = sys.argv[1:]
assert argv[0] == "web"
host = argv[argv.index("--host") + 1]
port = int(argv[argv.index("--port") + 1])
token = os.environ.get("FTFLOW_WEB_TOKEN", "")
assert token and token not in argv

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass
    def do_GET(self):
        if self.path == "/api/health":
            payload = b'{"ok":true}'
            self.send_response(200)
        elif self.path == "/api/desktop/status":
            if self.headers.get("Authorization") != f"Bearer {token}":
                self.send_response(403)
                self.end_headers()
                return
            payload = json.dumps({
                "ok": True,
                "active_jobs_count": 3,
                "r1_safe_quit": True,
                "r1_notice": "background jobs untouched"
            }).encode("utf-8")
            self.send_response(200)
        else:
            self.send_response(404)
            self.end_headers()
            return
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

srv = http.server.HTTPServer((host, port), Handler)
signal.signal(signal.SIGTERM, lambda s, f: sys.exit(0))
srv.serve_forever()
"#;
        fs::write(pkg.join("main.py"), mock_server).expect("write mock main");

        let mut sibling = Command::new("sleep")
            .arg("30")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn sibling");

        let mut cfg = DesktopConfig::new(ws.clone(), static_dir);
        cfg.python_bin = discover_python_binary(None);
        cfg.health_timeout_ms = 5_000;
        cfg.shutdown_grace_ms = 2_000;

        let mut manager = BackendManager::start(cfg).expect("sidecar should start and pass health");
        assert!(manager.port() > 0);
        assert!(manager.pid() > 0);
        assert_eq!(manager.workspace_dir(), ws.as_path());
        assert_eq!(manager.base_url(), format!("http://127.0.0.1:{}", manager.port()));

        let status = manager.query_status().expect("status should parse");
        assert_eq!(
            status,
            DesktopStatus {
                ok: true,
                active_jobs_count: 3,
                r1_safe_quit: true,
                r1_notice: "background jobs untouched".to_string(),
            }
        );

        manager.shutdown_gracefully();
        // Idempotent second call must not panic or signal anything.
        manager.shutdown_gracefully();

        assert!(
            matches!(sibling.try_wait(), Ok(None)),
            "unrelated sibling process must remain alive after sidecar shutdown (R1)"
        );
        let _ = sibling.kill();
        let _ = sibling.wait();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn evaluate_quit_plan_no_active_jobs() {
        let status = DesktopStatus {
            ok: true,
            active_jobs_count: 0,
            r1_safe_quit: true,
            r1_notice: "  custom R1 notice  ".to_string(),
        };
        let plan = evaluate_quit_plan(&status);
        assert!(!plan.requires_confirmation);
        assert_eq!(plan.active_jobs_count, 0);
        assert!(plan.r1_safe_quit);
        assert_eq!(plan.r1_notice, "custom R1 notice");
        assert!(plan.summary.contains("无在跑后台任务"));
        assert!(plan.summary.contains("R1"));
    }

    #[test]
    fn evaluate_quit_plan_with_active_jobs() {
        let status = DesktopStatus {
            ok: true,
            active_jobs_count: 2,
            r1_safe_quit: true,
            r1_notice: "jobs keep running".to_string(),
        };
        let plan = evaluate_quit_plan(&status);
        assert!(plan.requires_confirmation);
        assert_eq!(plan.active_jobs_count, 2);
        assert!(plan.r1_safe_quit);
        assert_eq!(plan.r1_notice, "jobs keep running");
        assert!(plan.summary.contains("2"));
        assert!(plan.summary.contains("R1"));
    }

    #[test]
    fn evaluate_quit_plan_empty_notice_falls_back() {
        for raw in ["", "   \t\n  "] {
            let status = DesktopStatus {
                ok: true,
                active_jobs_count: 1,
                r1_safe_quit: true,
                r1_notice: raw.to_string(),
            };
            let plan = evaluate_quit_plan(&status);
            assert_eq!(plan.r1_notice, DEFAULT_R1_NOTICE);
            assert!(plan.requires_confirmation);
        }
    }
}
