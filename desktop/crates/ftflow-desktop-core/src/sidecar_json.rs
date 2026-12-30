//! Hand-written strict JSON parser for `DesktopStatus`.

use crate::sidecar::DesktopStatus;

const MAX_JSON_DEPTH: usize = 16;

pub(crate) fn parse_desktop_status(input: &str) -> Result<DesktopStatus, String> {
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
}
