//! Macro tokens as ZSL text, keeping where each token came from.

use proc_macro::{Delimiter, Spacing, Span, TokenStream, TokenTree};

pub struct Source {
    pub text: String,
    /// Where each token starts in `text`, in order.
    places: Vec<(usize, Span)>,
}

impl Source {
    pub fn new(input: TokenStream) -> Self {
        let mut source = Self {
            text: String::new(),
            places: Vec::new(),
        };
        source.append(input);
        source
    }

    /// The Rust token that covers byte `at` of the text.
    pub fn span(&self, at: usize) -> Span {
        let after = self.places.partition_point(|&(start, _)| start <= at);
        match after.checked_sub(1) {
            Some(index) => self.places[index].1,
            None => Span::call_site(),
        }
    }

    fn append(&mut self, input: TokenStream) {
        let mut tokens = input.into_iter().peekable();
        while let Some(token) = tokens.next() {
            match token {
                // a doc comment reaches a macro as `#[doc = ".."]`
                TokenTree::Punct(p)
                    if p.as_char() == '#'
                        && matches!(tokens.peek(), Some(TokenTree::Group(g)) if is_doc(g.stream())) =>
                {
                    tokens.next();
                }
                TokenTree::Punct(p) => {
                    self.push(&p.as_char().to_string(), p.span());
                    // `<` `=` side by side is one operator, apart it is two
                    if p.spacing() == Spacing::Alone {
                        self.text.push(' ');
                    }
                }
                TokenTree::Group(g) => {
                    let (open, close) = match g.delimiter() {
                        Delimiter::Parenthesis => ("(", ")"),
                        Delimiter::Brace => ("{", "}"),
                        Delimiter::Bracket => ("[", "]"),
                        Delimiter::None => ("", ""),
                    };
                    self.push(open, g.span_open());
                    self.append(g.stream());
                    self.push(close, g.span_close());
                    self.text.push(' ');
                }
                TokenTree::Ident(i) => {
                    let name = i.to_string();
                    self.word(name.strip_prefix("r#").unwrap_or(&name), i.span());
                }
                TokenTree::Literal(l) => self.word(&l.to_string(), l.span()),
            }
        }
    }

    fn push(&mut self, text: &str, span: Span) {
        self.places.push((self.text.len(), span));
        self.text.push_str(text);
    }

    fn word(&mut self, text: &str, span: Span) {
        self.push(text, span);
        self.text.push(' ');
    }
}

fn is_doc(attribute: TokenStream) -> bool {
    matches!(attribute.into_iter().next(), Some(TokenTree::Ident(i)) if i.to_string() == "doc")
}
