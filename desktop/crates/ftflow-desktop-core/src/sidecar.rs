//! Sidecar backend lifecycle, pure-stdlib HTTP/1.1 client, JSON status parser, and init script.

use std::env;
use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use crate::config::DesktopConfig;
use crate::port::{allocate_loopback_port, format_loopback_base_url, normalize_loopback_host};
use crate::token::SessionToken;
use crate::workspace::validate_workspace_path;

#[cfg(windows)]
const CREATE_NO_WINDOW: u32 = 0x0800_0000;
const MAX_PORT_RETRIES: usize = 3;
const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024;
const HEALTH_POLL_INTERVAL_MS: u64 = 100;
const SHUTDOWN_POLL_INTERVAL_MS: u64 = 25;
const HTTP_IO_TIMEOUT: Duration = Duration::from_secs(2);
const MAX_JSON_DEPTH: usize = 16;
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

// --- Pure-stdlib bounded HTTP/1.1 GET client ---

struct HttpResponse {
    status: u16,
    body: Vec<u8>,
}

fn resolve_loopback_addr(host: &str, port: u16) -> Result<SocketAddr, String> {
    if host == "127.0.0.1" {
        return Ok(SocketAddr::from(([127, 0, 0, 1], port)));
    }
    if host == "::1" {
        return Ok(SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], port)));
    }
    if host == "localhost" {
        let addrs = ("localhost", port)
            .to_socket_addrs()
            .map_err(|err| format!("failed to resolve localhost: {err}"))?;
        for addr in addrs {
            if addr.ip().is_loopback() {
                return Ok(addr);
            }
        }
        return Err("localhost did not resolve to a loopback address".to_string());
    }
    Err("refusing HTTP connection to non-loopback host".to_string())
}

fn http_get_loopback(
    host: &str,
    port: u16,
    path: &str,
    bearer_token: Option<&str>,
    timeout: Duration,
) -> Result<HttpResponse, String> {
    if !path.starts_with('/')
        || path.chars().any(|ch| (ch as u32) < 0x20 || ch == '\x7f' || ch.is_whitespace())
    {
        return Err("invalid HTTP request path".to_string());
    }
    let addr = resolve_loopback_addr(host, port)?;
    let mut stream = TcpStream::connect_timeout(&addr, timeout)
        .map_err(|err| format!("loopback connect failed: {err}"))?;
    let _ = stream.set_read_timeout(Some(timeout));
    let _ = stream.set_write_timeout(Some(timeout));

    let host_hdr = if host == "::1" { "[::1]" } else { host };
    let mut req = format!("GET {path} HTTP/1.1\r\nHost: {host_hdr}:{port}\r\nConnection: close\r\n");
    if let Some(tok) = bearer_token {
        req.push_str("Authorization: Bearer ");
        req.push_str(tok);
        req.push_str("\r\n");
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|err| format!("HTTP write failed: {err}"))?;

    let raw = read_bounded_http(&mut stream)?;
    parse_http_response(&raw)
}

fn read_bounded_http(stream: &mut TcpStream) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let mut header_end: Option<usize> = None;
    let mut content_len: Option<usize> = None;
    let mut is_chunked = false;

    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if buf.len() + n > MAX_HTTP_RESPONSE_BYTES {
                    return Err("HTTP response exceeded 64 KiB limit".to_string());
                }
                buf.extend_from_slice(&chunk[..n]);
                if header_end.is_none() {
                    if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                        let end = pos + 4;
                        let meta = parse_http_headers(&buf[..pos])?;
                        header_end = Some(end);
                        content_len = meta.content_length;
                        is_chunked = meta.chunked;
                    }
                }
                if let Some(end) = header_end {
                    let body = &buf[end..];
                    if is_chunked {
                        if decode_chunked(body).is_ok() {
                            break;
                        }
                    } else if let Some(expected) = content_len {
                        if body.len() >= expected {
                            break;
                        }
                    }
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(err) => return Err(format!("HTTP read failed: {err}")),
        }
    }
    Ok(buf)
}

struct HeaderMeta {
    status: u16,
    content_length: Option<usize>,
    chunked: bool,
}

fn parse_http_headers(header_bytes: &[u8]) -> Result<HeaderMeta, String> {
    let text = std::str::from_utf8(header_bytes)
        .map_err(|_| "HTTP headers are not valid UTF-8".to_string())?;
    let mut lines = text.split("\r\n");
    let status_line = lines.next().ok_or_else(|| "missing HTTP status line".to_string())?;
    let mut parts = status_line.split(' ');
    let version = parts.next().unwrap_or("");
    if version != "HTTP/1.1" && version != "HTTP/1.0" {
        return Err("unsupported HTTP response version".to_string());
    }
    let code_str = parts.next().ok_or_else(|| "missing HTTP status code".to_string())?;
    if code_str.len() != 3 || !code_str.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid HTTP status code".to_string());
    }
    let status = code_str.parse::<u16>().map_err(|_| "invalid HTTP status code".to_string())?;
    let mut content_length: Option<usize> = None;
    let mut has_transfer_encoding = false;
    for line in lines {
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| "malformed HTTP header line".to_string())?;
        let lower_name = name.trim().to_ascii_lowercase();
        let trimmed = value.trim();
        if lower_name == "content-length" {
            if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
                return Err("invalid Content-Length header".to_string());
            }
            let parsed = trimmed
                .parse::<usize>()
                .map_err(|_| "invalid Content-Length header".to_string())?;
            if parsed > MAX_HTTP_RESPONSE_BYTES {
                return Err("Content-Length exceeded 64 KiB limit".to_string());
            }
            if let Some(prev) = content_length {
                if prev != parsed {
                    return Err("conflicting Content-Length headers".to_string());
                }
            }
            content_length = Some(parsed);
        } else if lower_name == "transfer-encoding" {
            if trimmed.is_empty() {
                return Err("empty Transfer-Encoding header".to_string());
            }
            for tok in trimmed.split(',') {
                let coding = tok.trim().to_ascii_lowercase();
                if coding.is_empty() || coding != "chunked" {
                    return Err("unsupported Transfer-Encoding header".to_string());
                }
            }
            has_transfer_encoding = true;
        }
    }
    if content_length.is_some() && has_transfer_encoding {
        return Err("conflicting Content-Length and Transfer-Encoding headers".to_string());
    }
    Ok(HeaderMeta {
        status,
        content_length,
        chunked: has_transfer_encoding,
    })
}

fn parse_http_response(raw: &[u8]) -> Result<HttpResponse, String> {
    let pos = find_subslice(raw, b"\r\n\r\n")
        .ok_or_else(|| "malformed HTTP response: missing header terminator".to_string())?;
    let meta = parse_http_headers(&raw[..pos])?;
    let body_raw = &raw[pos + 4..];
    let body = if meta.chunked {
        decode_chunked(body_raw)?
    } else if let Some(expected) = meta.content_length {
        if body_raw.len() < expected {
            return Err("truncated HTTP response body".to_string());
        }
        body_raw[..expected].to_vec()
    } else {
        body_raw.to_vec()
    };
    if body.len() > MAX_HTTP_RESPONSE_BYTES {
        return Err("decoded HTTP body exceeded 64 KiB limit".to_string());
    }
    Ok(HttpResponse {
        status: meta.status,
        body,
    })
}

fn decode_chunked(input: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    let mut cursor = 0usize;
    loop {
        let line_rel = find_subslice(&input[cursor..], b"\r\n")
            .ok_or_else(|| "incomplete chunk size line".to_string())?;
        let line = &input[cursor..cursor + line_rel];
        let size_part = line.split(|&b| b == b';').next().unwrap_or(&[]);
        let size_str = std::str::from_utf8(size_part)
            .map_err(|_| "invalid chunk size encoding".to_string())?
            .trim();
        if size_str.is_empty() || !size_str.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid chunk size".to_string());
        }
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| "chunk size overflow".to_string())?;
        cursor += line_rel + 2;
        if size == 0 {
            if input[cursor..].starts_with(b"\r\n") {
                return Ok(out);
            }
            return Err("incomplete chunk terminator".to_string());
        }
        if out.len().saturating_add(size) > MAX_HTTP_RESPONSE_BYTES {
            return Err("chunked body exceeded 64 KiB limit".to_string());
        }
        let end = cursor.checked_add(size).ok_or_else(|| "chunk offset overflow".to_string())?;
        if end + 2 > input.len() || &input[end..end + 2] != b"\r\n" {
            return Err("incomplete chunk payload".to_string());
        }
        out.extend_from_slice(&input[cursor..end]);
        cursor = end + 2;
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

// --- Hand-written strict JSON parser for DesktopStatus ---

fn parse_desktop_status(input: &str) -> Result<DesktopStatus, String> {
    let mut parser = JsonParser::new(input);
    parser.skip_ws();
    parser.expect_byte(b'{')?;
    parser.skip_ws();

    let mut ok: Option<bool> = None;
    let mut active_jobs_count: Option<usize> = None;
    let mut r1_safe_quit: Option<bool> = None;
    let mut r1_notice: Option<String> = None;

    if parser.peek_byte() != Some(b'}') {
        loop {
            parser.skip_ws();
            let key = parser.parse_string()?;
            parser.skip_ws();
            parser.expect_byte(b':')?;
            parser.skip_ws();
            match key.as_str() {
                "ok" => {
                    if ok.is_some() {
                        return Err("duplicate field 'ok' in desktop status".to_string());
                    }
                    ok = Some(parser.parse_bool()?);
                }
                "active_jobs_count" => {
                    if active_jobs_count.is_some() {
                        return Err("duplicate field 'active_jobs_count'".to_string());
                    }
                    active_jobs_count = Some(parser.parse_usize()?);
                }
                "r1_safe_quit" => {
                    if r1_safe_quit.is_some() {
                        return Err("duplicate field 'r1_safe_quit'".to_string());
                    }
                    r1_safe_quit = Some(parser.parse_bool()?);
                }
                "r1_notice" => {
                    if r1_notice.is_some() {
                        return Err("duplicate field 'r1_notice'".to_string());
                    }
                    r1_notice = Some(parser.parse_string()?);
                }
                _ => parser.skip_value(0)?,
            }
            parser.skip_ws();
            match parser.peek_byte() {
                Some(b',') => parser.pos += 1,
                Some(b'}') => break,
                _ => return Err("expected ',' or '}' in desktop status JSON".to_string()),
            }
        }
    }
    parser.expect_byte(b'}')?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err("trailing characters after desktop status JSON".to_string());
    }
    Ok(DesktopStatus {
        ok: ok.ok_or_else(|| "missing field 'ok' in desktop status".to_string())?,
        active_jobs_count: active_jobs_count
            .ok_or_else(|| "missing field 'active_jobs_count'".to_string())?,
        r1_safe_quit: r1_safe_quit
            .ok_or_else(|| "missing field 'r1_safe_quit'".to_string())?,
        r1_notice: r1_notice.ok_or_else(|| "missing field 'r1_notice'".to_string())?,
    })
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn peek_byte(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Result<u8, String> {
        let byte = self.peek_byte().ok_or_else(|| "unexpected end of JSON".to_string())?;
        self.pos += 1;
        Ok(byte)
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), String> {
        let got = self.next_byte()?;
        if got != expected {
            return Err(format!("expected '{}' in JSON", expected as char));
        }
        Ok(())
    }

    fn skip_ws(&mut self) {
        while matches!(self.peek_byte(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn parse_bool(&mut self) -> Result<bool, String> {
        if self.bytes[self.pos..].starts_with(b"true") {
            self.pos += 4;
            return Ok(true);
        }
        if self.bytes[self.pos..].starts_with(b"false") {
            self.pos += 5;
            return Ok(false);
        }
        Err("expected JSON boolean".to_string())
    }

    fn parse_usize(&mut self) -> Result<usize, String> {
        let start = self.pos;
        while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        let slice = &self.bytes[start..self.pos];
        if slice.is_empty() || (slice.len() > 1 && slice[0] == b'0') {
            return Err("expected non-negative JSON integer".to_string());
        }
        if matches!(self.peek_byte(), Some(b'.' | b'e' | b'E')) {
            return Err("expected integer, got floating-point number".to_string());
        }
        let text = std::str::from_utf8(slice).map_err(|_| "invalid integer".to_string())?;
        text.parse::<usize>()
            .map_err(|_| "integer out of range for usize".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("incomplete unicode escape".to_string());
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        self.pos += 4;
        let text = std::str::from_utf8(slice).map_err(|_| "invalid unicode escape".to_string())?;
        u16::from_str_radix(text, 16).map_err(|_| "invalid unicode escape".to_string())
    }

    fn parse_unicode_escape(&mut self, out: &mut String) -> Result<(), String> {
        let code = self.parse_hex4()?;
        if (0xD800..=0xDBFF).contains(&code) {
            if !self.bytes[self.pos..].starts_with(b"\\u") {
                return Err("missing low surrogate in JSON string".to_string());
            }
            self.pos += 2;
            let low = self.parse_hex4()?;
            if !(0xDC00..=0xDFFF).contains(&low) {
                return Err("invalid low surrogate in JSON string".to_string());
            }
            let combined = 0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
            let ch = char::from_u32(combined).ok_or_else(|| "invalid unicode scalar".to_string())?;
            out.push(ch);
            return Ok(());
        }
        if (0xDC00..=0xDFFF).contains(&code) {
            return Err("unexpected low surrogate in JSON string".to_string());
        }
        let ch = char::from_u32(code as u32).ok_or_else(|| "invalid unicode scalar".to_string())?;
        out.push(ch);
        Ok(())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_byte(b'"')?;
        let mut out = String::new();
        loop {
            let start = self.pos;
            while let Some(b) = self.peek_byte() {
                if b == b'"' || b == b'\\' || b < 0x20 {
                    break;
                }
                self.pos += 1;
            }
            if self.pos > start {
                let chunk = std::str::from_utf8(&self.bytes[start..self.pos])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                out.push_str(chunk);
            }
            match self.next_byte()? {
                b'"' => return Ok(out),
                b'\\' => match self.next_byte()? {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000c}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => self.parse_unicode_escape(&mut out)?,
                    _ => return Err("invalid escape sequence in JSON string".to_string()),
                },
                _ => return Err("unescaped control character in JSON string".to_string()),
            }
        }
    }

    fn skip_value(&mut self, depth: usize) -> Result<(), String> {
        if depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        match self.peek_byte() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => self.skip_object(depth + 1),
            Some(b'[') => self.skip_array(depth + 1),
            Some(b't') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'f') => {
                let _ = self.parse_bool()?;
                Ok(())
            }
            Some(b'n') => {
                if self.bytes[self.pos..].starts_with(b"null") {
                    self.pos += 4;
                    Ok(())
                } else {
                    Err("invalid JSON literal".to_string())
                }
            }
            Some(b'-' | b'0'..=b'9') => self.skip_number(),
            _ => Err("unexpected token in JSON value".to_string()),
        }
    }

    fn skip_object(&mut self, depth: usize) -> Result<(), String> {
        self.expect_byte(b'{')?;
        self.skip_ws();
        if self.peek_byte() == Some(b'}') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            let _ = self.parse_string()?;
            self.skip_ws();
            self.expect_byte(b':')?;
            self.skip_ws();
            self.skip_value(depth)?;
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b'}' => return Ok(()),
                _ => return Err("expected ',' or '}' while skipping JSON object".to_string()),
            }
        }
    }

    fn skip_array(&mut self, depth: usize) -> Result<(), String> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        if self.peek_byte() == Some(b']') {
            self.pos += 1;
            return Ok(());
        }
        loop {
            self.skip_ws();
            self.skip_value(depth)?;
            self.skip_ws();
            match self.next_byte()? {
                b',' => continue,
                b']' => return Ok(()),
                _ => return Err("expected ',' or ']' while skipping JSON array".to_string()),
            }
        }
    }

    fn skip_number(&mut self) -> Result<(), String> {
        if self.peek_byte() == Some(b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
            self.pos += 1;
        }
        if self.pos == int_start {
            return Err("invalid JSON number".to_string());
        }
        if self.peek_byte() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err("invalid JSON fraction".to_string());
            }
        }
        if matches!(self.peek_byte(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek_byte(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek_byte(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err("invalid JSON exponent".to_string());
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;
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

    #[test]
    fn parse_http_headers_rejects_smuggling_and_malformed_lengths() {
        for bad in [
            "HTTP/1.1 200 OK\r\nContent-Length: 5\r\nTransfer-Encoding: chunked",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nContent-Length: 5",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: gzip",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, gzip",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: ",
            "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked, ",
            "HTTP/1.1 200 OK\r\nContent-Length: +10",
            "HTTP/1.1 200 OK\r\nContent-Length: ",
        ] {
            assert!(
                parse_http_headers(bad.as_bytes()).is_err(),
                "must reject malformed headers: {bad:?}"
            );
        }
        let ok = parse_http_headers(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: Chunked")
            .expect("chunked should pass");
        assert!(ok.chunked);
        assert_eq!(ok.content_length, None);
    }

    #[test]
    fn http_client_handles_content_length_chunked_bearer_and_limits() {
        let listener = TcpListener::bind(("127.0.0.1", 0)).expect("bind");
        let port = listener.local_addr().expect("addr").port();
        let captured = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_srv = Arc::clone(&captured);

        let handle = thread::spawn(move || {
            for idx in 0..4 {
                let (mut sock, _) = listener.accept().expect("accept");
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).expect("read");
                captured_srv
                    .lock()
                    .unwrap()
                    .push(String::from_utf8_lossy(&buf[..n]).into_owned());
                let resp = match idx {
                    0 => {
                        let body = "{\"ok\":true}";
                        format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}", body.len())
                    }
                    1 => {
                        let body = "{\"ok\":true,\"active_jobs_count\":2,\"r1_safe_quit\":true,\"r1_notice\":\"ok\\u0021\",\"extra\":[1,{\"a\":null}]}";
                        format!("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n", body.len())
                    }
                    2 => {
                        let big = "a".repeat(MAX_HTTP_RESPONSE_BYTES + 128);
                        format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{big}", big.len())
                    }
                    _ => "HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n{bad json!".to_string(),
                };
                let _ = sock.write_all(resp.as_bytes());
            }
        });

        let health = http_get_loopback("127.0.0.1", port, "/api/health", None, HTTP_IO_TIMEOUT)
            .expect("health response");
        assert_eq!(health.status, 200);

        let tok = SessionToken::from_hex_for_test("cd".repeat(32)).expect("tok");
        let status_resp = http_get_loopback(
            "127.0.0.1",
            port,
            "/api/desktop/status",
            Some(tok.expose()),
            HTTP_IO_TIMEOUT,
        )
        .expect("chunked status response");
        let parsed = parse_desktop_status(std::str::from_utf8(&status_resp.body).unwrap())
            .expect("parse desktop status");
        assert_eq!(
            parsed,
            DesktopStatus {
                ok: true,
                active_jobs_count: 2,
                r1_safe_quit: true,
                r1_notice: "ok!".to_string(),
            }
        );

        let big_err = http_get_loopback("127.0.0.1", port, "/api/health", None, HTTP_IO_TIMEOUT);
        assert!(big_err.is_err(), "oversized HTTP body must be rejected");

        let bad_resp = http_get_loopback("127.0.0.1", port, "/api/desktop/status", None, HTTP_IO_TIMEOUT)
            .expect("bad json http ok");
        assert!(parse_desktop_status(std::str::from_utf8(&bad_resp.body).unwrap()).is_err());

        handle.join().expect("server thread");
        let reqs = captured.lock().unwrap();
        assert!(reqs[1].contains(&format!("Authorization: Bearer {}", tok.expose())));
    }

    #[test]
    fn parse_desktop_status_rejects_malformed_or_missing_fields() {
        for bad in [
            "{}",
            "{\"ok\":true}",
            "{\"ok\":true,\"active_jobs_count\":-1,\"r1_safe_quit\":true,\"r1_notice\":\"x\"}",
            "{\"ok\":true,\"active_jobs_count\":1.5,\"r1_safe_quit\":true,\"r1_notice\":\"x\"}",
            "{\"ok\":true,\"active_jobs_count\":0,\"r1_safe_quit\":true,\"r1_notice\":\"x\"} trailing",
            "{\"ok\":true,\"ok\":false,\"active_jobs_count\":0,\"r1_safe_quit\":true,\"r1_notice\":\"x\"}",
            "{\"ok\":true,\"active_jobs_count\":0,\"r1_safe_quit\":true,\"r1_notice\":\"bad\\x\"}",
        ] {
            assert!(parse_desktop_status(bad).is_err(), "must reject {bad}");
        }
        let emoji = parse_desktop_status(
            "{\"ok\":true,\"active_jobs_count\":0,\"r1_safe_quit\":true,\"r1_notice\":\"hi \\uD83D\\uDE00\"}",
        )
        .expect("surrogate pair");
        assert_eq!(emoji.r1_notice, "hi 😀");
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
