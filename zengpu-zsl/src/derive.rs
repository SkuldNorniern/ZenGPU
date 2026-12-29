//! `#[derive(ZslType)]`: checks the layout of a Rust struct and hands its fields to `zsl!`.
//!
//! A macro cannot look at a type, so the derive also makes a macro of the struct's name. `zsl!`
//! calls that with the rest of its input and gets everything back with the `struct` added.

use std::fmt::Write;

use proc_macro::{Delimiter, Group, Ident, Span, TokenStream, TokenTree};

use crate::tokens;

type Failure = (String, Span);

struct Field {
    name: Ident,
    /// `f32`, `u32`, `i32`, `f64` or `u64`.
    scalar: String,
    /// Array lengths, outermost first.
    dims: Vec<u32>,
}

impl Field {
    fn rust(&self) -> String {
        let mut ty = format!("::core::primitive::{}", self.scalar);
        for dim in self.dims.iter().rev() {
            ty = format!("[{ty}; {dim}]");
        }
        ty
    }

    fn zsl(&self) -> String {
        if self.dims.is_empty() {
            return self.scalar.clone();
        }
        let dims: Vec<_> = self.dims.iter().map(u32::to_string).collect();
        format!("array<{}, {}>", self.scalar, dims.join(", "))
    }

    /// The place of every value in it: `a`, or `a[0]`, `a[1]`...
    fn places(&self) -> Vec<String> {
        self.dims
            .iter()
            .fold(vec![self.name.to_string()], |places, dim| {
                places
                    .iter()
                    .flat_map(|place| (0..*dim).map(move |i| format!("{place}[{i}]")))
                    .collect()
            })
    }
}

pub fn expand(input: TokenStream) -> Result<TokenStream, Failure> {
    let mut toks = input.into_iter().peekable();
    let mut repr_c = false;
    let mut vis = "";
    let name = loop {
        match toks.next() {
            Some(TokenTree::Punct(p)) if p.as_char() == '#' => {
                if let Some(TokenTree::Group(attr)) = toks.next() {
                    repr_c |= is_repr_c(attr.stream());
                }
            }
            Some(TokenTree::Ident(kw)) if kw.to_string() == "pub" => vis = "pub(crate) ",
            // of `pub(super)`
            Some(TokenTree::Group(_)) => {}
            Some(TokenTree::Ident(kw)) if kw.to_string() == "struct" => match toks.next() {
                Some(TokenTree::Ident(name)) => break name,
                _ => return Err(("ZslType: expected a struct name".into(), kw.span())),
            },
            Some(other) => return Err(("ZslType is for structs".into(), other.span())),
            None => return Err(("ZslType is for structs".into(), Span::call_site())),
        }
    };
    if !repr_c {
        return Err((
            "ZslType: add `#[repr(C)]`, so the fields stay in the order written".into(),
            name.span(),
        ));
    }
    let body = match toks.next() {
        Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Brace => g,
        _ => {
            return Err((
                "ZslType: a struct with named fields and no generics".into(),
                name.span(),
            ));
        }
    };
    let fields = fields(&body)?;
    if fields.is_empty() {
        return Err(("ZslType: no fields".into(), name.span()));
    }
    let failed = |msg| (msg, name.span());
    tokens(&code(&name.to_string(), vis, &fields)).map_err(failed)
}

fn code(name: &str, vis: &str, fields: &[Field]) -> String {
    let (mut zsl, mut checks) = (String::new(), String::new());
    for field in fields {
        let name = field.name.to_string();
        let name = name.strip_prefix("r#").unwrap_or(&name);
        let _ = write!(zsl, "{name}: {}, ", field.zsl());
        let _ = write!(checks, "let _: &{} = &value.{};", field.rust(), field.name);
    }
    let sizes: Vec<_> = fields
        .iter()
        .map(|field| format!("::core::mem::size_of::<{}>()", field.rust()))
        .collect();
    let plain = name.strip_prefix("r#").unwrap_or(name);
    let mut code = format!(
        "const _: () = {{
            ::core::assert!(
                ::core::mem::size_of::<{name}>() == {},
                \"ZslType: `{plain}` has padding; fill it with a field or reorder\"
            );
            #[allow(dead_code)]
            fn fields(value: &{name}) {{ {checks} }}
            // SAFETY: `repr(C)`, numbers only, and as large as they are together.
            unsafe impl ::zengpu_shader::_zsl_priv::Pod for {name} {{}}
        }};
        #[doc(hidden)]
        #[allow(unused_macros)]
        macro_rules! __zsl_type_{plain} {{
            ($zsl:ident $name:ident $($rest:tt)*) => {{
                ::zengpu_shader::$zsl! {{ $($rest)* struct $name {{ {zsl} }} }}
            }};
        }}
        #[doc(hidden)]
        #[allow(unused_imports)]
        {vis}use __zsl_type_{plain} as {name};",
        sizes.join(" + ")
    );
    // push constants hold no 8-byte values
    if fields.iter().all(|field| !field.scalar.ends_with("64")) {
        let scalars: Vec<_> = fields
            .iter()
            .flat_map(|field| {
                let kind = field.scalar.to_uppercase();
                field.places().into_iter().map(move |place| {
                    format!("::zengpu_shader::_zsl_priv::Scalar::{kind}(self.{place})")
                })
            })
            .collect();
        let _ = write!(
            code,
            "impl {name} {{
                /// Its values in order, for `Bindings::scalars` of the raw HAL.
                #[allow(dead_code)]
                pub fn to_scalars(&self) -> [::zengpu_shader::_zsl_priv::Scalar; {}] {{ [{}] }}
            }}",
            scalars.len(),
            scalars.join(", ")
        );
    }
    code
}

fn is_repr_c(attr: TokenStream) -> bool {
    let mut attr = attr.into_iter();
    matches!(attr.next(), Some(TokenTree::Ident(i)) if i.to_string() == "repr")
        && matches!(attr.next(), Some(TokenTree::Group(g)) if g.stream().into_iter().any(
            |t| matches!(t, TokenTree::Ident(i) if i.to_string() == "C")
        ))
}

fn fields(body: &Group) -> Result<Vec<Field>, Failure> {
    let mut out = Vec::new();
    let mut toks = body.stream().into_iter().peekable();
    while let Some(token) = toks.next() {
        match token {
            TokenTree::Punct(p) if p.as_char() == '#' => {
                toks.next();
            }
            TokenTree::Ident(kw) if kw.to_string() == "pub" => {
                if matches!(toks.peek(), Some(TokenTree::Group(_))) {
                    toks.next();
                }
            }
            TokenTree::Ident(name) => {
                toks.next(); // `:`
                let ty: Vec<_> = toks
                    .by_ref()
                    .take_while(|t| !matches!(t, TokenTree::Punct(p) if p.as_char() == ','))
                    .collect();
                let mut dims = Vec::new();
                let Some(scalar) = field_type(&ty, &mut dims) else {
                    return Err((
                        "ZslType: a field is f32, u32, i32, f64 or u64, or an array of them with \
                         its length in digits"
                            .into(),
                        ty.first().map_or(name.span(), TokenTree::span),
                    ));
                };
                out.push(Field { name, scalar, dims });
            }
            other => return Err(("ZslType: expected a field".into(), other.span())),
        }
    }
    Ok(out)
}

fn field_type(ty: &[TokenTree], dims: &mut Vec<u32>) -> Option<String> {
    match ty {
        [TokenTree::Ident(name)] => {
            let name = name.to_string();
            ["f32", "u32", "i32", "f64", "u64"]
                .contains(&name.as_str())
                .then_some(name)
        }
        [TokenTree::Group(g)] => {
            let inner: Vec<_> = g.stream().into_iter().collect();
            match g.delimiter() {
                // a type that came through a macro
                Delimiter::None => field_type(&inner, dims),
                Delimiter::Bracket => match inner.as_slice() {
                    [item @ .., TokenTree::Punct(semi), TokenTree::Literal(len)]
                        if semi.as_char() == ';' =>
                    {
                        let len = len.to_string().replace('_', "");
                        dims.push(len.trim_end_matches("usize").parse().ok()?);
                        field_type(item, dims)
                    }
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}
