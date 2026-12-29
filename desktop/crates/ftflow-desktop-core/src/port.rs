//! Loopback port allocation and strict local HTTP URL validation.

use std::io;
use std::net::TcpListener;

/// Binds an ephemeral loopback socket (`127.0.0.1:0`) and returns its assigned port.
pub fn allocate_loopback_port() -> io::Result<u16> {
    let listener = TcpListener::bind(("127.0.0.1", 0))?;
    Ok(listener.local_addr()?.port())
}

/// Validates that `url` is strictly `http://` targeting a loopback host with port `1..=65535`.
///
/// Rejects `userinfo@`, control characters, whitespace, non-HTTP schemes, port `0`,
/// missing ports, and trailing garbage in the authority component.
pub fn validate_loopback_http_url(url: &str) -> Result<(), String> {
    if url.is_empty() {
        return Err("URL must not be empty".to_string());
    }
    if url.chars().any(|ch| (ch as u32) < 0x20 || ch == '\x7f' || ch.is_whitespace()) {
        return Err("URL must not contain control characters or whitespace".to_string());
    }
    if url.contains('\\') {
        return Err("URL must not contain backslashes".to_string());
    }
    let Some(rest) = url.strip_prefix("http://") else {
        return Err("only http:// loopback URLs are allowed".to_string());
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = &rest[..authority_end];
    if authority.is_empty() {
        return Err("URL authority is empty".to_string());
    }
    if authority.contains('@') {
        return Err("URL must not contain userinfo".to_string());
    }
    let port_str = parse_loopback_authority(authority)?;
    parse_strict_port(port_str)?;
    Ok(())
}

/// Normalizes a loopback host string for `--host` CLI args (strips brackets on `::1`).
pub(crate) fn normalize_loopback_host(host: &str) -> Result<String, String> {
    match host {
        "127.0.0.1" => Ok("127.0.0.1".to_string()),
        "localhost" => Ok("localhost".to_string()),
        "::1" | "[::1]" => Ok("::1".to_string()),
        _ => Err(format!("non-loopback host rejected: {host:?}")),
    }
}

/// Formats a normalized loopback host and port as a validated HTTP base URL.
pub(crate) fn format_loopback_base_url(host: &str, port: u16) -> Result<String, String> {
    let normalized = normalize_loopback_host(host)?;
    let url = if normalized == "::1" {
        format!("http://[::1]:{port}")
    } else {
        format!("http://{normalized}:{port}")
    };
    validate_loopback_http_url(&url)?;
    Ok(url)
}

fn parse_loopback_authority(authority: &str) -> Result<&str, String> {
    if let Some(after_open) = authority.strip_prefix('[') {
        let Some((host, after_close)) = after_open.split_once(']') else {
            return Err("unclosed IPv6 literal in URL".to_string());
        };
        if host != "::1" {
            return Err("only [::1] IPv6 loopback host is allowed".to_string());
        }
        return after_close
            .strip_prefix(':')
            .ok_or_else(|| "URL must specify an explicit port".to_string());
    }
    let Some((host, port_str)) = authority.split_once(':') else {
        return Err("URL must specify an explicit port".to_string());
    };
    if host != "127.0.0.1" && host != "localhost" {
        return Err("only 127.0.0.1, localhost, or [::1] hosts are allowed".to_string());
    }
    Ok(port_str)
}

fn parse_strict_port(port_str: &str) -> Result<u16, String> {
    if port_str.is_empty()
        || port_str.starts_with('0')
        || !port_str.bytes().all(|b| b.is_ascii_digit())
    {
        return Err("URL port must be a decimal integer in 1..=65535".to_string());
    }
    let port = port_str
        .parse::<u16>()
        .map_err(|_| "URL port must be in 1..=65535".to_string())?;
    if port == 0 {
        return Err("URL port must be in 1..=65535".to_string());
    }
    Ok(port)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocate_loopback_port_returns_nonzero_port() {
        let port = allocate_loopback_port().expect("ephemeral bind should succeed");
        assert!(port > 0);
    }

    #[test]
    fn validate_loopback_http_url_accepts_strict_loopback_forms() {
        for url in [
            "http://127.0.0.1:8080",
            "http://127.0.0.1:1/",
            "http://127.0.0.1:65535/api/health",
            "http://localhost:3000?a=1",
            "http://[::1]:9090/desktop#top",
        ] {
            assert_eq!(validate_loopback_http_url(url), Ok(()), "should allow {url}");
        }
    }

    #[test]
    fn validate_loopback_http_url_rejects_unsafe_or_malformed_urls() {
        for url in [
            "",
            "https://127.0.0.1:8080",
            "file:///etc/passwd",
            "http://127.0.0.1",
            "http://127.0.0.1:0",
            "http://127.0.0.1:08080",
            "http://127.0.0.1:65536",
            "http://127.0.0.1:+8080",
            "http://127.0.0.1:8080:9090",
            "http://127.0.0.1:8080abc",
            "http://user@127.0.0.1:8080",
            "http://127.0.0.1:8080@evil.example",
            "http://evil.example:8080",
            "http://0.0.0.0:8080",
            "http://127.0.0.1.evil.example:8080",
            "http://[::2]:8080",
            "http://[::1]:8080foo",
            "http://[::1]",
            "http://127.0.0.1:8080\r\nX-Injected: 1",
            "http://127.0.0.1:8080/ bad",
            "http://127.0.0.1:8080/a\\b",
            "http://127.0.0.1:8080/?q=\\x",
            "http://127.0.0.1:8080\\@evil.example",
            "http://localhost:8080\0",
        ] {
            assert!(
                validate_loopback_http_url(url).is_err(),
                "must reject unsafe URL {url:?}"
            );
        }
    }
}
