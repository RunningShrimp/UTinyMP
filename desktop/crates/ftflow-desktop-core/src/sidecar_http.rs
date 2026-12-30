//! Pure-stdlib bounded HTTP/1.1 loopback client for sidecar health and status probes.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpStream, ToSocketAddrs};
use std::time::Duration;

pub(crate) const MAX_HTTP_RESPONSE_BYTES: usize = 64 * 1024;

pub(crate) struct HttpResponse {
    pub(crate) status: u16,
    pub(crate) body: Vec<u8>,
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

pub(crate) fn http_get_loopback(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sidecar::DesktopStatus;
    use crate::sidecar_json::parse_desktop_status;
    use crate::token::SessionToken;
    use std::net::TcpListener;
    use std::sync::{Arc, Mutex};
    use std::thread;

    const TEST_HTTP_TIMEOUT: Duration = Duration::from_secs(2);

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

        let health = http_get_loopback("127.0.0.1", port, "/api/health", None, TEST_HTTP_TIMEOUT)
            .expect("health response");
        assert_eq!(health.status, 200);

        let tok = SessionToken::from_hex_for_test("cd".repeat(32)).expect("tok");
        let status_resp = http_get_loopback(
            "127.0.0.1",
            port,
            "/api/desktop/status",
            Some(tok.expose()),
            TEST_HTTP_TIMEOUT,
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

        let big_err = http_get_loopback("127.0.0.1", port, "/api/health", None, TEST_HTTP_TIMEOUT);
        assert!(big_err.is_err(), "oversized HTTP body must be rejected");

        let bad_resp =
            http_get_loopback("127.0.0.1", port, "/api/desktop/status", None, TEST_HTTP_TIMEOUT)
                .expect("bad json http ok");
        assert!(parse_desktop_status(std::str::from_utf8(&bad_resp.body).unwrap()).is_err());

        handle.join().expect("server thread");
        let reqs = captured.lock().unwrap();
        assert!(reqs[1].contains(&format!("Authorization: Bearer {}", tok.expose())));
    }
}
