//! Zero-allocation-friendly parser for `ecCodes` concept `.def` and `.table` files.

use thiserror::Error;

/// Condition value on the right-hand side of `key = rhs;` inside an `ecCodes` concept block.
#[derive(Debug, Clone, PartialEq)]
pub enum CondValue {
    Int(i64),
    Float(f64),
    Str(String),
    Missing,
    IntArray(Vec<i64>),
    OneOfInt { target: String, values: Vec<i64> },
    OneOfStr { target: String, values: Vec<String> },
}

/// A single declarative rule `<value> = { <key> = <rhs>; ... }` from a `.def` concept file.
#[derive(Debug, Clone, PartialEq)]
pub struct ConceptRule {
    pub value: String,
    pub conditions: Vec<(String, CondValue)>,
}

/// A single row from an `ecCodes` `.table` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodeTableEntry {
    pub code: i64,
    pub abbrev: String,
    pub title: String,
    pub units: Option<String>,
}

#[derive(Debug, Error)]
pub enum ParseError {
    #[error("parse error at line {line}, col {col}: {msg}")]
    Syntax {
        line: usize,
        col: usize,
        msg: String,
    },
}

struct Cursor<'a> {
    bytes: &'a [u8],
    src: &'a str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Cursor<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            bytes: src.as_bytes(),
            src,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn err(&self, msg: impl Into<String>) -> ParseError {
        ParseError::Syntax {
            line: self.line,
            col: self.col,
            msg: msg.into(),
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn advance_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        if b == b'\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(b)
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            while let Some(b) = self.peek() {
                if b.is_ascii_whitespace() {
                    self.advance_byte();
                } else {
                    break;
                }
            }
            if self.peek() == Some(b'#') {
                while let Some(b) = self.advance_byte() {
                    if b == b'\n' {
                        break;
                    }
                }
                continue;
            }
            break;
        }
    }

    fn parse_quoted(&mut self, quote: u8) -> Result<String, ParseError> {
        // Consume opening quote.
        self.advance_byte();
        let mut out = String::new();
        while let Some(b) = self.peek() {
            if b == quote {
                self.advance_byte();
                return Ok(out);
            }
            if b == b'\\' {
                self.advance_byte();
                let esc = self.src[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| self.err("unterminated escape in string"))?;
                for _ in 0..esc.len_utf8() {
                    self.advance_byte();
                }
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '\\' => out.push('\\'),
                    '\'' => out.push('\''),
                    '"' => out.push('"'),
                    other => {
                        out.push('\\');
                        out.push(other);
                    }
                }
                continue;
            }
            // Advance full UTF-8 char.
            let ch = self.src[self.pos..]
                .chars()
                .next()
                .ok_or_else(|| self.err("invalid UTF-8"))?;
            for _ in 0..ch.len_utf8() {
                self.advance_byte();
            }
            out.push(ch);
        }
        Err(self.err("unterminated quoted string"))
    }

    fn parse_bare_token(&mut self) -> Result<String, ParseError> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'+' | b'.' | b'/') {
                self.advance_byte();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.err(format!(
                "expected identifier or number, found {:?}",
                self.peek().map(|c| c as char)
            )));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_value_or_ident(&mut self) -> Result<String, ParseError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(q @ b'\'') | Some(q @ b'"') => self.parse_quoted(q),
            Some(_) => self.parse_bare_token(),
            None => Err(self.err("unexpected EOF")),
        }
    }

    fn expect_char(&mut self, expected: u8) -> Result<(), ParseError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(b) if b == expected => {
                self.advance_byte();
                Ok(())
            }
            other => Err(self.err(format!(
                "expected '{}', found {:?}",
                expected as char,
                other.map(|c| c as char)
            ))),
        }
    }

    fn parse_int_array(&mut self) -> Result<Vec<i64>, ParseError> {
        self.expect_char(b'[')?;
        let mut items = Vec::new();
        loop {
            self.skip_ws_and_comments();
            if self.peek() == Some(b']') {
                self.advance_byte();
                return Ok(items);
            }
            let tok = self.parse_bare_token()?;
            let val = tok
                .parse::<i64>()
                .map_err(|_| self.err(format!("invalid integer in array: {tok}")))?;
            items.push(val);
            self.skip_ws_and_comments();
            match self.peek() {
                Some(b',') => {
                    self.advance_byte();
                }
                Some(b']') => {}
                other => {
                    return Err(self.err(format!(
                        "expected ',' or ']' in array, found {:?}",
                        other.map(|c| c as char)
                    )))
                }
            }
        }
    }

    fn parse_rhs(&mut self) -> Result<CondValue, ParseError> {
        self.skip_ws_and_comments();
        match self.peek() {
            Some(q @ b'\'') | Some(q @ b'"') => Ok(CondValue::Str(self.parse_quoted(q)?)),
            Some(b'[') => Ok(CondValue::IntArray(self.parse_int_array()?)),
            Some(_) => {
                let tok = self.parse_bare_token()?;
                self.skip_ws_and_comments();
                if tok == "missing" && self.peek() == Some(b'(') {
                    self.advance_byte();
                    self.skip_ws_and_comments();
                    self.expect_char(b')')?;
                    return Ok(CondValue::Missing);
                }
                if tok == "is_one_of" && self.peek() == Some(b'(') {
                    self.advance_byte();
                    let target = self.parse_value_or_ident()?;
                    let mut ints = Vec::new();
                    let mut strs = Vec::new();
                    let mut is_str = false;
                    loop {
                        self.skip_ws_and_comments();
                        match self.peek() {
                            Some(b',') => {
                                self.advance_byte();
                                self.skip_ws_and_comments();
                                match self.peek() {
                                    Some(q @ b'\'') | Some(q @ b'"') => {
                                        is_str = true;
                                        strs.push(self.parse_quoted(q)?);
                                    }
                                    Some(_) => {
                                        let item = self.parse_bare_token()?;
                                        if let Ok(iv) = item.parse::<i64>() {
                                            ints.push(iv);
                                            strs.push(item);
                                        } else {
                                            is_str = true;
                                            strs.push(item);
                                        }
                                    }
                                    None => return Err(self.err("unexpected EOF in is_one_of")),
                                }
                            }
                            Some(b')') => {
                                self.advance_byte();
                                break;
                            }
                            other => {
                                return Err(self.err(format!(
                                    "expected ',' or ')' in is_one_of, found {:?}",
                                    other.map(|c| c as char)
                                )))
                            }
                        }
                    }
                    if is_str {
                        return Ok(CondValue::OneOfStr {
                            target,
                            values: strs,
                        });
                    } else {
                        return Ok(CondValue::OneOfInt {
                            target,
                            values: ints,
                        });
                    }
                }
                if let Ok(v) = tok.parse::<i64>() {
                    return Ok(CondValue::Int(v));
                }
                if let Ok(v) = tok.parse::<f64>() {
                    return Ok(CondValue::Float(v));
                }
                Ok(CondValue::Str(tok))
            }
            None => Err(self.err("unexpected EOF while parsing RHS")),
        }
    }
}

/// Parse an `ecCodes` declarative `.def` concept file into ordered `ConceptRule` entries.
pub fn parse_concept_def(src: &str) -> Result<Vec<ConceptRule>, ParseError> {
    let mut cur = Cursor::new(src);
    let mut rules = Vec::new();

    loop {
        cur.skip_ws_and_comments();
        if cur.peek().is_none() {
            break;
        }
        let value = cur.parse_value_or_ident()?;
        cur.expect_char(b'=')?;
        cur.expect_char(b'{')?;

        let mut conditions = Vec::new();
        loop {
            cur.skip_ws_and_comments();
            if cur.peek() == Some(b'}') {
                cur.advance_byte();
                break;
            }
            let key = cur.parse_bare_token()?;
            cur.expect_char(b'=')?;
            let rhs = cur.parse_rhs()?;
            conditions.push((key, rhs));

            cur.skip_ws_and_comments();
            match cur.peek() {
                Some(b';') => {
                    cur.advance_byte();
                }
                Some(b'}') => {}
                other => {
                    return Err(cur.err(format!(
                        "expected ';' or '}}' after condition, found {:?}",
                        other.map(|c| c as char)
                    )))
                }
            }
        }
        rules.push(ConceptRule { value, conditions });
    }

    Ok(rules)
}

/// Parse an `ecCodes` `.table` file (`<code> <abbrev> <title...>`).
///
/// When `extract_units` is true (e.g. GRIB1 parameter tables `2.<centre>.<ver>.table`),
/// a trailing parenthesized group like `(m**2 s**-1)` or `((0 - 1))` is split into `units`.
pub fn parse_code_table_with_units(
    src: &str,
    extract_units: bool,
) -> Result<Vec<CodeTableEntry>, ParseError> {
    let mut entries = Vec::new();
    for (idx, raw_line) in src.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let code_str = line
            .split_whitespace()
            .next()
            .ok_or_else(|| ParseError::Syntax {
                line: idx + 1,
                col: 1,
                msg: "missing code".into(),
            })?;
        let code = code_str.parse::<i64>().map_err(|_| ParseError::Syntax {
            line: idx + 1,
            col: 1,
            msg: format!("invalid table code: {code_str}"),
        })?;
        let after_code = line[code_str.len()..].trim_start();
        let (abbrev, title_raw) = match after_code.find(char::is_whitespace) {
            Some(ws) => (&after_code[..ws], after_code[ws..].trim()),
            None => (after_code, ""),
        };
        if abbrev.is_empty() {
            continue;
        }
        let title_str = if title_raw.is_empty() {
            abbrev
        } else {
            title_raw
        };
        let (title, units) = if extract_units {
            split_trailing_units(title_str)
        } else {
            (title_str, None)
        };
        entries.push(CodeTableEntry {
            code,
            abbrev: abbrev.to_string(),
            title: title.to_string(),
            units: units.map(str::to_string),
        });
    }
    Ok(entries)
}

/// Parse an `ecCodes` `.table` file matching `Codetable.cc:435-458`:
/// splits any trailing parenthesized group `(...)` into `units` while trimming `title`.
pub fn parse_code_table(src: &str) -> Result<Vec<CodeTableEntry>, ParseError> {
    parse_code_table_with_units(src, true)
}

fn split_trailing_units(s: &str) -> (&str, Option<&str>) {
    let trimmed = s.trim();
    if !trimmed.ends_with(')') {
        return (trimmed, None);
    }
    let bytes = trimmed.as_bytes();
    let mut depth = 0i32;
    let mut open_idx = None;
    for (i, &b) in bytes.iter().enumerate().rev() {
        match b {
            b')' => depth += 1,
            b'(' => {
                depth -= 1;
                if depth == 0 {
                    open_idx = Some(i);
                    break;
                }
            }
            _ => {}
        }
    }
    if let Some(idx) = open_idx {
        let prefix = trimmed[..idx].trim_end();
        if !prefix.is_empty() {
            let units = &trimmed[idx + 1..trimmed.len() - 1];
            return (prefix, Some(units));
        }
    }
    (trimmed, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_concept_def_variants() {
        let src = r#"
        # Comment line
        '131060' = {
            discipline = 0 ;
            parameterCategory = 1 ;
            scaledValueOfLowerLimit = 1 ;
        }
        "avgd" = { MTG2Switch = 0; typeOfStatisticalProcessing = 0; typeOfTimeIncrement = 1; }
        'surface' = {
            typeOfFirstFixedSurface = 1;
            scaleFactorOfFirstFixedSurface = missing();
            typeOfStatisticalProcessing = [102, 2];
        }
        -1 = { dummy = 0; }
        "#;
        let rules = parse_concept_def(src).unwrap();
        assert_eq!(rules.len(), 4);
        assert_eq!(rules[0].value, "131060");
        assert_eq!(rules[0].conditions.len(), 3);
        assert_eq!(rules[1].value, "avgd");
        assert_eq!(
            rules[2].conditions[1],
            ("scaleFactorOfFirstFixedSurface".into(), CondValue::Missing)
        );
        assert_eq!(
            rules[2].conditions[2],
            (
                "typeOfStatisticalProcessing".into(),
                CondValue::IntArray(vec![102, 2])
            )
        );
        assert_eq!(rules[3].value, "-1");
    }

    #[test]
    fn test_parse_code_table() {
        let src = r#"
        # Comment
        98 ecmf European Centre for Medium-Range Weather Forecasts
        7 kwbc US National Weather Service - NCEP (WMC)
        1 strf Stream function (m**2 s**-1)
        6 ssfr Soil sand fraction ((0 - 1))
        "#;
        let entries = parse_code_table(src).unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].code, 98);
        assert_eq!(entries[0].abbrev, "ecmf");
        assert_eq!(entries[1].title, "US National Weather Service - NCEP");
        assert_eq!(entries[1].units.as_deref(), Some("WMC"));
        assert_eq!(entries[2].title, "Stream function");
        assert_eq!(entries[2].units.as_deref(), Some("m**2 s**-1"));
        assert_eq!(entries[3].title, "Soil sand fraction");
        assert_eq!(entries[3].units.as_deref(), Some("(0 - 1)"));
    }

    #[test]
    fn test_parse_quoted_escaped_multibyte_utf8() {
        let src = "a = { k = \"\\é\\中\\\u{FFFD}\"; }";
        let rules = parse_concept_def(src).unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(
            rules[0].conditions[0],
            ("k".into(), CondValue::Str("\\é\\中\\\u{FFFD}".into()))
        );
    }
}
