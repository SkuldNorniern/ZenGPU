//! Kernel parameters: `const NAME: u32 = expr` and `type NAME = scalar` before anything else in the
//! source. Uses become literals and type names ahead of parsing, so they fit wherever those do:
//! `@workgroup_size`, array lengths, tile types.
//!
//! ```text
//! param := "const" Ident ":" ("u32" | "f32") "=" expr
//!        | "type" Ident "=" Ident
//! expr  := + - * / % << >> and parentheses over literals and earlier constants
//! ```

use std::collections::HashMap;

use super::lex::{Tok, Token};
use super::parser::ParseError;

/// What a parameter stands for.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U32(u32),
    F32(f32),
    /// A ZSL type name.
    Type(String),
}

impl Value {
    fn kind(&self) -> &'static str {
        match self {
            Value::U32(_) => "u32",
            Value::F32(_) => "f32",
            Value::Type(_) => "type",
        }
    }

    fn tokens(&self) -> Vec<Tok> {
        match self {
            Value::U32(v) => vec![Tok::Int(u64::from(*v))],
            Value::F32(v) if v.is_sign_negative() => vec![
                Tok::LParen,
                Tok::Minus,
                Tok::Float(f64::from(-v)),
                Tok::RParen,
            ],
            Value::F32(v) => vec![Tok::Float(f64::from(*v))],
            Value::Type(name) => vec![Tok::Ident(name.clone())],
        }
    }
}

/// Whether the source declares parameters.
pub fn declared(toks: &[Token]) -> bool {
    Reader::after_module(toks).at_param()
}

/// `toks` with its parameters replaced, `set` winning over the defaults in the source.
pub fn resolve(toks: Vec<Token>, set: &[(&str, Value)]) -> Result<Vec<Token>, ParseError> {
    let mut reader = Reader::after_module(&toks);
    let start = reader.pos;
    let mut values = HashMap::new();
    while reader.at_param() {
        let (name, at, default) = reader.param(&values)?;
        let value = match set.iter().rev().find(|(set, _)| *set == name) {
            Some((_, value)) if value.kind() != default.kind() => {
                return Err(ParseError {
                    msg: format!("`{name}` is a {}, not a {}", default.kind(), value.kind()),
                    at,
                });
            }
            Some((_, Value::F32(v))) if !v.is_finite() => {
                return Err(ParseError {
                    msg: format!("`{name}` is not finite"),
                    at,
                });
            }
            Some((_, value)) => value.clone(),
            None => default,
        };
        if values.insert(name.clone(), value).is_some() {
            return Err(ParseError {
                msg: format!("`{name}` is declared twice"),
                at,
            });
        }
    }
    if let Some((name, _)) = set.iter().find(|(name, _)| !values.contains_key(*name)) {
        return Err(ParseError {
            msg: format!("no `const` or `type` named `{name}`"),
            at: None,
        });
    }
    if values.is_empty() {
        return Ok(toks);
    }
    let body = reader.pos;
    let mut out = toks[..start].to_vec();
    for (i, token) in toks.iter().enumerate().skip(body) {
        let value = match &token.tok {
            Tok::Ident(name) if toks[i - 1].tok != Tok::Dot => {
                values.get(name).map(|value| (name, value))
            }
            _ => None,
        };
        let Some((name, value)) = value else {
            out.push(token.clone());
            continue;
        };
        let declares = matches!(&toks[i - 1].tok,
            Tok::Ident(kw) if matches!(kw.as_str(), "let" | "for" | "fn" | "push" | "view" | "shared" | "kernel"));
        if declares || toks.get(i + 1).is_some_and(|next| next.tok == Tok::Colon) {
            return Err(ParseError {
                msg: format!("`{name}` is already a parameter"),
                at: Some(token.span.start),
            });
        }
        out.extend(value.tokens().into_iter().map(|tok| Token {
            tok,
            span: token.span,
        }));
    }
    Ok(out)
}

struct Reader<'a> {
    toks: &'a [Token],
    pos: usize,
}

impl<'a> Reader<'a> {
    /// At the first token behind `module a.b`.
    fn after_module(toks: &'a [Token]) -> Self {
        let mut reader = Reader { toks, pos: 0 };
        if reader.at("module") {
            reader.pos += 2;
            while reader.eat(&Tok::Dot) {
                reader.pos += 1;
            }
        }
        reader
    }

    fn peek(&self) -> Option<&'a Tok> {
        self.toks.get(self.pos).map(|token| &token.tok)
    }

    fn at(&self, word: &str) -> bool {
        matches!(self.peek(), Some(Tok::Ident(name)) if name == word)
    }

    fn at_param(&self) -> bool {
        self.at("const") || self.at("type")
    }

    fn eat(&mut self, tok: &Tok) -> bool {
        let found = self.peek() == Some(tok);
        self.pos += usize::from(found);
        found
    }

    fn span(&self) -> Option<usize> {
        let last = || self.toks.last().map(|token| token.span.end);
        self.toks
            .get(self.pos)
            .map(|token| token.span.start)
            .or_else(last)
    }

    fn err<T>(&self, msg: impl Into<String>) -> Result<T, ParseError> {
        Err(ParseError {
            msg: msg.into(),
            at: self.span(),
        })
    }

    fn expect(&mut self, tok: &Tok, what: &str) -> Result<(), ParseError> {
        if self.eat(tok) {
            Ok(())
        } else {
            self.err(format!("expected {what}"))
        }
    }

    fn ident(&mut self) -> Result<String, ParseError> {
        let Some(Tok::Ident(name)) = self.peek() else {
            return self.err("expected identifier");
        };
        self.pos += 1;
        Ok(name.clone())
    }

    /// Name, where it stands, default.
    fn param(
        &mut self,
        earlier: &HashMap<String, Value>,
    ) -> Result<(String, Option<usize>, Value), ParseError> {
        let is_type = self.at("type");
        self.pos += 1;
        let at = self.span();
        let name = self.ident()?;
        if is_type {
            self.expect(&Tok::Eq, "`=` after the type name")?;
            let named = self.ident()?;
            let default = match earlier.get(&named) {
                Some(Value::Type(earlier)) => earlier.clone(),
                Some(_) => return self.err(format!("`{named}` is a constant, not a type")),
                None => named,
            };
            return Ok((name, at, Value::Type(default)));
        }
        self.expect(&Tok::Colon, "`:` after the constant name")?;
        let ty = self.ident()?;
        self.expect(&Tok::Eq, "`=` after the constant type")?;
        let start = self.pos;
        let value = self.expr(0, earlier)?;
        if value.kind() != ty {
            self.pos = start;
            return match ty.as_str() {
                "u32" | "f32" => self.err(format!("expected {ty}, found {}", value.kind())),
                _ => self.err(format!("a constant is u32 or f32, not {ty}")),
            };
        }
        Ok((name, at, value))
    }

    fn expr(&mut self, min: u8, earlier: &HashMap<String, Value>) -> Result<Value, ParseError> {
        let mut left = self.atom(earlier)?;
        loop {
            let (op, power) = match self.peek() {
                Some(op @ (Tok::Shl | Tok::Shr)) => (op, 1),
                Some(op @ (Tok::Plus | Tok::Minus)) => (op, 2),
                Some(op @ (Tok::Star | Tok::Slash | Tok::Percent)) => (op, 3),
                _ => return Ok(left),
            };
            if power <= min {
                return Ok(left);
            }
            let at = self.pos;
            self.pos += 1;
            let right = self.expr(power, earlier)?;
            let Some(value) = apply(op, &left, &right) else {
                self.pos = at;
                return self.err("constant does not fit its type, or mixes types");
            };
            left = value;
        }
    }

    fn atom(&mut self, earlier: &HashMap<String, Value>) -> Result<Value, ParseError> {
        let value = match self.peek() {
            Some(Tok::Int(v)) => u32::try_from(*v).ok().map(Value::U32),
            Some(Tok::Float(v)) => Some(Value::F32(*v as f32)),
            Some(Tok::Ident(name)) => earlier.get(name).cloned(),
            Some(Tok::Minus) => {
                self.pos += 1;
                let Value::F32(v) = self.atom(earlier)? else {
                    return self.err("only an f32 constant can be negative");
                };
                return Ok(Value::F32(-v));
            }
            Some(Tok::LParen) => {
                self.pos += 1;
                let value = self.expr(0, earlier)?;
                self.expect(&Tok::RParen, "`)`")?;
                return Ok(value);
            }
            _ => None,
        };
        let Some(value) = value else {
            return self.err("expected a literal or an earlier constant");
        };
        self.pos += 1;
        Ok(value)
    }
}

fn apply(op: &Tok, left: &Value, right: &Value) -> Option<Value> {
    match (left, right) {
        (Value::U32(a), Value::U32(b)) => match op {
            Tok::Plus => a.checked_add(*b),
            Tok::Minus => a.checked_sub(*b),
            Tok::Star => a.checked_mul(*b),
            Tok::Slash => a.checked_div(*b),
            Tok::Percent => a.checked_rem(*b),
            Tok::Shl => a.checked_shl(*b).filter(|v| v.checked_shr(*b) == Some(*a)),
            Tok::Shr => a.checked_shr(*b),
            _ => None,
        }
        .map(Value::U32),
        (Value::F32(a), Value::F32(b)) => match op {
            Tok::Plus => Some(a + b),
            Tok::Minus => Some(a - b),
            Tok::Star => Some(a * b),
            Tok::Slash => Some(a / b),
            _ => None,
        }
        .filter(|v| v.is_finite())
        .map(Value::F32),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frontend::lex::lex;

    fn resolved(src: &str, set: &[(&str, Value)]) -> Result<Vec<Tok>, String> {
        let toks = resolve(lex(src).unwrap(), set).map_err(|e| e.msg)?;
        Ok(toks.into_iter().map(|token| token.tok).collect())
    }

    fn same(src: &str, set: &[(&str, Value)], plain: &str) {
        assert_eq!(resolved(src, set), resolved(plain, &[]));
    }

    #[test]
    fn uses_become_values_and_later_constants_follow() {
        let src = "const N: u32 = 4 const HALF: u32 = N * (2 + 6) / 2 type T = f32
            @workgroup_size(N, HALF) x: T p.N";
        same(src, &[], "@workgroup_size(4, 16) x: f32 p.N");
        let set = [("N", Value::U32(8)), ("T", Value::Type("bf16".into()))];
        same(src, &set, "@workgroup_size(8, 32) x: bf16 p.N");
    }

    #[test]
    fn a_negative_constant_binds_as_one_value() {
        same("const K: f32 = -1.5 a * K", &[], "a * (-1.5)");
    }

    #[test]
    fn mistakes_are_refused() {
        let n = "const N: u32 = 4 kernel k";
        for (src, set) in [
            (n, vec![("M", Value::U32(1))]),
            (n, vec![("N", Value::F32(1.0))]),
            ("const N: u32 = 4 const N: u32 = 5", vec![]),
            ("const N: u32 = 1 - 2", vec![]),
            ("const N: u32 = 1 / 0", vec![]),
            ("const N: u32 = 0x80000000 << 1", vec![]),
            ("const N: u32 = 1.5", vec![]),
            ("const N: u32 = LATER const LATER: u32 = 1", vec![]),
            ("const N: u32 = 4 let N = 5", vec![]),
            ("const N: u32 = 4 push P { N: u32 }", vec![]),
        ] {
            assert!(resolved(src, &set).is_err(), "accepted {src} with {set:?}");
        }
    }
}
