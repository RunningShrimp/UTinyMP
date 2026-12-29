//! CSPRNG session token with redacted `Debug` output to prevent secret leakage.

use std::fmt;
use std::io;

const TOKEN_BYTES: usize = 32;
const TOKEN_HEX_LEN: usize = TOKEN_BYTES * 2;

/// Bearer token shared with the local sidecar via `FTFLOW_WEB_TOKEN`.
#[derive(Clone)]
pub struct SessionToken {
    value: String,
}

impl SessionToken {
    /// Generates 32 CSPRNG bytes formatted as 64 lowercase hexadecimal chars.
    pub fn generate() -> io::Result<Self> {
        let mut bytes = [0u8; TOKEN_BYTES];
        fill_random_bytes(&mut bytes)?;
        Ok(Self {
            value: encode_hex_lower(&bytes),
        })
    }

    /// Parses and lowercases a 64-character hex string for unit/integration tests.
    pub fn from_hex_for_test(hex: String) -> Result<Self, String> {
        if hex.len() != TOKEN_HEX_LEN {
            return Err("session token must be exactly 64 hex characters".to_string());
        }
        if !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err("session token must contain only ASCII hex digits".to_string());
        }
        Ok(Self {
            value: hex.to_ascii_lowercase(),
        })
    }

    /// Exposes the raw token string for header/env injection only.
    pub fn expose(&self) -> &str {
        &self.value
    }
}

impl fmt::Debug for SessionToken {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("SessionToken([REDACTED])")
    }
}

impl Drop for SessionToken {
    fn drop(&mut self) {
        // SAFETY: replacing bytes with 0x00 keeps the buffer valid UTF-8.
        let bytes = unsafe { self.value.as_bytes_mut() };
        for byte in bytes {
            // SAFETY: exclusive mutable reference; volatile write prevents dead-store removal.
            unsafe { std::ptr::write_volatile(byte, 0) };
        }
        std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &byte in bytes {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

#[cfg(unix)]
fn fill_random_bytes(buf: &mut [u8]) -> io::Result<()> {
    use std::fs::File;
    use std::io::Read;

    let mut file = File::open("/dev/urandom")?;
    file.read_exact(buf)
}

#[cfg(windows)]
fn fill_random_bytes(buf: &mut [u8]) -> io::Result<()> {
    #[link(name = "bcrypt")]
    extern "system" {
        fn BCryptGenRandom(
            h_algorithm: *mut std::ffi::c_void,
            pb_buffer: *mut u8,
            cb_buffer: u32,
            dw_flags: u32,
        ) -> i32;
    }

    const BCRYPT_USE_SYSTEM_PREFERRED_RNG: u32 = 0x0000_0002;
    let len = u32::try_from(buf.len())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "random buffer too large"))?;
    // SAFETY: `buf` is valid for writes of `len` bytes and NULL algorithm selects OS RNG.
    let status = unsafe {
        BCryptGenRandom(
            std::ptr::null_mut(),
            buf.as_mut_ptr(),
            len,
            BCRYPT_USE_SYSTEM_PREFERRED_RNG,
        )
    };
    if status != 0 {
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("BCryptGenRandom failed with NTSTATUS 0x{:08x}", status as u32),
        ));
    }
    Ok(())
}

#[cfg(not(any(unix, windows)))]
fn fill_random_bytes(_buf: &mut [u8]) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "OS CSPRNG is not supported on this platform",
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_produces_unique_64_char_lowercase_hex_and_redacts_debug() {
        let first = SessionToken::generate().expect("token generation should succeed");
        let second = SessionToken::generate().expect("token generation should succeed");
        assert_eq!(first.expose().len(), 64);
        assert!(first
            .expose()
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)));
        assert_ne!(first.expose(), second.expose());

        let dbg = format!("{first:?}");
        assert_eq!(dbg, "SessionToken([REDACTED])");
        assert!(!dbg.contains(first.expose()));
    }

    #[test]
    fn from_hex_for_test_normalizes_case_and_rejects_invalid_inputs() {
        let upper = "A1B2".repeat(16);
        let parsed = SessionToken::from_hex_for_test(upper).expect("valid hex");
        assert_eq!(parsed.expose(), "a1b2".repeat(16));

        for bad in [
            String::new(),
            "ab".repeat(31),
            "ab".repeat(33),
            format!("{}z", "a".repeat(63)),
        ] {
            let err = SessionToken::from_hex_for_test(bad.clone()).expect_err("must reject");
            if !bad.is_empty() {
                assert!(!err.contains(&bad), "error must not leak token candidate");
            }
        }
    }
}
