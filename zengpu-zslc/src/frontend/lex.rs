//! ZSL lexer: turns native ZSL source (`&str`) into tokens.
//!
//! Dependency-free: no `syn`, `quote` or `proc-macro2`. The proc-macro shell stringifies its input
//! and passes it here.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum Tok {
    Ident(String),
    Int(u64),
    /// Integer literal with the `u64` suffix.
    U64(u64),
    /// Float literal value (narrowed to `f32` later).
    Float(f64),
    /// Float literal with the `f64` suffix.
    F64(f64),

    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Lt,
    Le,
    Gt,
    Ge,
    EqEq,
    Ne,
    Eq,
    AndAnd,
    OrOr,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    Shr,
    Arrow,
    DotDot,

    Dot,
    Comma,
    Colon,
    Semi,
    At,

    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub tok: Tok,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LexError {
    pub msg: String,
    pub at: usize,
}

fn radix_prefix(bytes: &[u8], i: usize) -> Option<u32> {
    if bytes.get(i) != Some(&b'0') {
        return None;
    }
    match bytes.get(i + 1)? {
        b'x' | b'X' => Some(16),
        b'b' | b'B' => Some(2),
        b'o' | b'O' => Some(8),
        _ => None,
    }
}

/// `_` may separate digits in numeric literals.
///
/// Only the `u...` and `i...` suffixes apply. Hex digits include `b`, `e` and `f`, so `0x1f32` is
/// one number.
/// Returns the value, its end, and whether it has the `u64` suffix.
fn lex_radix_int(src: &str, start: usize, radix: u32) -> Result<(u64, usize, bool), LexError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = start + 2;
    while i < n && (bytes[i] == b'_' || (bytes[i] as char).is_digit(radix)) {
        i += 1;
    }
    let digits: String = src[start + 2..i].chars().filter(|&c| c != '_').collect();
    if digits.is_empty() {
        return Err(LexError {
            msg: "integer literal has no digits".into(),
            at: start,
        });
    }
    let mut wide = false;
    if i < n && (bytes[i] == b'u' || bytes[i] == b'i') {
        let suffix_start = i;
        i += 1;
        while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
            i += 1;
        }
        wide = &src[suffix_start..i] == "u64";
    }
    if i < n && bytes[i].is_ascii_alphanumeric() {
        return Err(LexError {
            msg: format!("invalid digit in base-{radix} integer literal"),
            at: i,
        });
    }
    let v = u64::from_str_radix(&digits, radix).map_err(|_| LexError {
        msg: format!(
            "integer literal `{}` does not fit in {}",
            &src[start..i],
            if wide { "64 bits" } else { "32 bits" }
        ),
        at: start,
    })?;
    Ok((checked_width(v, wide, start)?, i, wide))
}

/// Values are 32-bit unless suffixed `u64`. Wider literals truncate silently.
fn checked_width(v: u64, wide: bool, at: usize) -> Result<u64, LexError> {
    if !wide && v > u64::from(u32::MAX) {
        return Err(LexError {
            msg: format!("integer literal {v} does not fit in 32 bits"),
            at,
        });
    }
    Ok(v)
}

pub fn lex(src: &str) -> Result<Vec<Token>, LexError> {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();

    while i < n {
        let c = bytes[i];

        if c == b' ' || c == b'\t' || c == b'\r' || c == b'\n' {
            i += 1;
            continue;
        }

        if c == b'/' && i + 1 < n && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'/' && i + 1 < n && bytes[i + 1] == b'*' {
            let start = i;
            i += 2;
            let mut closed = false;
            while i + 1 < n {
                if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    i += 2;
                    closed = true;
                    break;
                }
                i += 1;
            }
            if !closed {
                return Err(LexError {
                    msg: "unterminated block comment".into(),
                    at: start,
                });
            }
            continue;
        }

        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            i += 1;
            while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let text = src[start..i].to_string();
            out.push(Token {
                tok: Tok::Ident(text),
                span: Span { start, end: i },
            });
            continue;
        }

        if c.is_ascii_digit() {
            if let Some(radix) = radix_prefix(bytes, i) {
                let (v, end, wide) = lex_radix_int(src, i, radix)?;
                out.push(Token {
                    tok: if wide { Tok::U64(v) } else { Tok::Int(v) },
                    span: Span { start: i, end },
                });
                i = end;
                continue;
            }
            let start = i;
            i += 1;
            while i < n && bytes[i].is_ascii_digit() {
                i += 1;
            }
            let mut is_float = false;
            if i + 1 < n && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                is_float = true;
                i += 1;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < n && (bytes[i] == b'e' || bytes[i] == b'E') {
                let exponent_start = i;
                i += 1;
                if i < n && (bytes[i] == b'+' || bytes[i] == b'-') {
                    i += 1;
                }
                let digits_start = i;
                while i < n && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                if i == digits_start {
                    return Err(LexError {
                        msg: "float exponent requires digits".into(),
                        at: exponent_start,
                    });
                }
                is_float = true;
            }
            let num_end = i;
            let mut wide = false;
            let mut double = false;
            if i < n && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                let suffix_start = i;
                i += 1;
                while i < n && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if src[suffix_start..i].starts_with('f') {
                    is_float = true;
                }
                wide = &src[suffix_start..i] == "u64";
                double = &src[suffix_start..i] == "f64";
            }
            let text = &src[start..num_end];
            let tok = if is_float {
                let v = text.parse::<f64>().map_err(|_| LexError {
                    msg: format!("invalid float literal `{text}`"),
                    at: start,
                })?;
                if double { Tok::F64(v) } else { Tok::Float(v) }
            } else {
                let v = text.parse::<u64>().map_err(|_| LexError {
                    msg: format!("invalid integer literal `{text}`"),
                    at: start,
                })?;
                let v = checked_width(v, wide, start)?;
                if wide { Tok::U64(v) } else { Tok::Int(v) }
            };
            out.push(Token {
                tok,
                span: Span { start, end: i },
            });
            continue;
        }

        let two = if i + 1 < n {
            Some((c, bytes[i + 1]))
        } else {
            None
        };
        let (tok, len) = match (c, two) {
            (b'<', Some((_, b'='))) => (Tok::Le, 2),
            (b'>', Some((_, b'='))) => (Tok::Ge, 2),
            (b'=', Some((_, b'='))) => (Tok::EqEq, 2),
            (b'!', Some((_, b'='))) => (Tok::Ne, 2),
            (b'&', Some((_, b'&'))) => (Tok::AndAnd, 2),
            (b'|', Some((_, b'|'))) => (Tok::OrOr, 2),
            (b'<', Some((_, b'<'))) => (Tok::Shl, 2),
            (b'>', Some((_, b'>'))) => (Tok::Shr, 2),
            (b'-', Some((_, b'>'))) => (Tok::Arrow, 2),
            (b'.', Some((_, b'.'))) => (Tok::DotDot, 2),
            (b'+', _) => (Tok::Plus, 1),
            (b'-', _) => (Tok::Minus, 1),
            (b'*', _) => (Tok::Star, 1),
            (b'/', _) => (Tok::Slash, 1),
            (b'%', _) => (Tok::Percent, 1),
            (b'<', _) => (Tok::Lt, 1),
            (b'>', _) => (Tok::Gt, 1),
            (b'&', _) => (Tok::Amp, 1),
            (b'|', _) => (Tok::Pipe, 1),
            (b'^', _) => (Tok::Caret, 1),
            (b'~', _) => (Tok::Tilde, 1),
            (b'=', _) => (Tok::Eq, 1),
            (b'.', _) => (Tok::Dot, 1),
            (b',', _) => (Tok::Comma, 1),
            (b':', _) => (Tok::Colon, 1),
            (b';', _) => (Tok::Semi, 1),
            (b'@', _) => (Tok::At, 1),
            (b'(', _) => (Tok::LParen, 1),
            (b')', _) => (Tok::RParen, 1),
            (b'{', _) => (Tok::LBrace, 1),
            (b'}', _) => (Tok::RBrace, 1),
            (b'[', _) => (Tok::LBracket, 1),
            (b']', _) => (Tok::RBracket, 1),
            _ => {
                return Err(LexError {
                    msg: format!("unexpected character `{}`", c as char),
                    at: i,
                });
            }
        };
        out.push(Token {
            tok,
            span: Span {
                start: i,
                end: i + len,
            },
        });
        i += len;
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<Tok> {
        lex(src).unwrap().into_iter().map(|t| t.tok).collect()
    }

    #[test]
    fn numeric_literals_and_suffixes() {
        assert_eq!(kinds("256"), vec![Tok::Int(256)]);
        assert_eq!(kinds("1.0"), vec![Tok::Float(1.0)]);
        assert_eq!(kinds("0.5"), vec![Tok::Float(0.5)]);
        assert_eq!(kinds("1e-12"), vec![Tok::Float(1e-12)]);
        assert_eq!(kinds("3.4E+38"), vec![Tok::Float(3.4e38)]);
        assert_eq!(kinds("256u32"), vec![Tok::Int(256)]);
        assert_eq!(kinds("1f32"), vec![Tok::Float(1.0)]);
    }

    #[test]
    fn radix_literals() {
        assert_eq!(kinds("0x3c003c00u32"), vec![Tok::Int(0x3c00_3c00)]);
        assert_eq!(kinds("0xFFFF_FFFFu32"), vec![Tok::Int(0xffff_ffff)]);
        assert_eq!(kinds("0x1f32"), vec![Tok::Int(0x1f32)]);
        assert_eq!(kinds("0b1010i32"), vec![Tok::Int(10)]);
        assert_eq!(kinds("0o17"), vec![Tok::Int(15)]);
        assert_eq!(kinds("0u32"), vec![Tok::Int(0)]);
        assert!(lex("0x").is_err());
        assert!(lex("0b102").is_err());
        assert!(lex("4294967296").is_err());
        assert!(lex("0x1_0000_0000").is_err());
    }

    #[test]
    fn u64_literals_take_the_wide_suffix() {
        assert_eq!(kinds("1u64"), vec![Tok::U64(1)]);
        assert_eq!(kinds("4294967296u64"), vec![Tok::U64(1 << 32)]);
        assert_eq!(kinds("0xFFFF_FFFF_FFFF_FFFFu64"), vec![Tok::U64(u64::MAX)]);
        assert!(lex("18446744073709551616u64").is_err());
        assert!(lex("0x1_0000_0000_0000_0000u64").is_err());
    }

    #[test]
    fn f64_literals_take_the_double_suffix() {
        assert_eq!(kinds("1.5f64"), vec![Tok::F64(1.5)]);
        assert_eq!(kinds("2f64"), vec![Tok::F64(2.0)]);
        assert_eq!(kinds("1e-300f64"), vec![Tok::F64(1e-300)]);
    }

    #[test]
    fn range_and_field_access_are_not_floats() {
        assert_eq!(
            kinds("0..n"),
            vec![Tok::Int(0), Tok::DotDot, Tok::Ident("n".into())]
        );
        assert_eq!(
            kinds("id.x"),
            vec![Tok::Ident("id".into()), Tok::Dot, Tok::Ident("x".into())]
        );
    }

    #[test]
    fn operators_and_punctuation() {
        assert_eq!(
            kinds("<= >= == != && || -> .. < > ="),
            vec![
                Tok::Le,
                Tok::Ge,
                Tok::EqEq,
                Tok::Ne,
                Tok::AndAnd,
                Tok::OrOr,
                Tok::Arrow,
                Tok::DotDot,
                Tok::Lt,
                Tok::Gt,
                Tok::Eq,
            ]
        );
        assert_eq!(
            kinds("(){}[],:;@"),
            vec![
                Tok::LParen,
                Tok::RParen,
                Tok::LBrace,
                Tok::RBrace,
                Tok::LBracket,
                Tok::RBracket,
                Tok::Comma,
                Tok::Colon,
                Tok::Semi,
                Tok::At,
            ]
        );
    }

    #[test]
    fn comments_skipped() {
        assert_eq!(
            kinds("a // line\n b /* block */ c"),
            vec![
                Tok::Ident("a".into()),
                Tok::Ident("b".into()),
                Tok::Ident("c".into())
            ]
        );
    }

    #[test]
    fn lex_errors_are_reported() {
        assert!(lex("a /* unterminated").is_err());
        let e = lex("a $ b").unwrap_err();
        assert!(e.msg.contains("unexpected character"));
    }

    #[test]
    fn spans_are_tracked() {
        let toks = lex("ab cd").unwrap();
        assert_eq!(toks[0].span, Span { start: 0, end: 2 });
        assert_eq!(toks[1].span, Span { start: 3, end: 5 });
    }
}
