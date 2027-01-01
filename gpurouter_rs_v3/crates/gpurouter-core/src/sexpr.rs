// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Pure-CPU Specctra S-Expression lexer / AST / serializer. Zero external crates.

use std::fmt::Write as _;

/// Atom token (bare or quoted). Quoted atoms are stored without their delimiters.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sym(pub String);

impl Sym {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// S-Expression node: either an atom or a list of nodes.
#[derive(Clone, Debug, PartialEq)]
pub enum Node {
    Atom(Sym),
    List(Vec<Node>),
}

impl Node {
    pub fn head(&self) -> Option<&str> {
        match self {
            Node::List(v) => match v.first() {
                Some(Node::Atom(s)) => Some(s.as_str()),
                _ => None,
            },
            Node::Atom(s) => Some(s.as_str()),
        }
    }

    pub fn is_list(&self) -> bool {
        matches!(self, Node::List(_))
    }

    pub fn as_list(&self) -> &[Node] {
        match self {
            Node::List(v) => v,
            Node::Atom(_) => &[],
        }
    }

    pub fn children(&self, name: Option<&str>) -> Vec<&Node> {
        match self {
            Node::List(v) => v
                .iter()
                .skip(1)
                .filter(|c| match c {
                    Node::List(_) => name.map_or(true, |n| c.head() == Some(n)),
                    Node::Atom(_) => false,
                })
                .collect(),
            Node::Atom(_) => Vec::new(),
        }
    }

    pub fn child(&self, name: &str) -> Option<&Node> {
        self.children(Some(name)).into_iter().next()
    }

    pub fn atoms(&self) -> Vec<&Sym> {
        match self {
            Node::List(v) => v
                .iter()
                .skip(1)
                .filter_map(|c| match c {
                    Node::Atom(s) => Some(s),
                    _ => None,
                })
                .collect(),
            Node::Atom(s) => vec![s],
        }
    }

    pub fn atom_strings(&self) -> Vec<String> {
        self.atoms().into_iter().map(|s| s.0.clone()).collect()
    }

    pub fn atom_f64(&self, idx: usize) -> Option<f64> {
        self.atoms().get(idx).and_then(|s| parse_f64(s.as_str()))
    }

    pub fn atom_index(&self, idx: usize) -> Option<String> {
        self.atoms().get(idx).map(|s| s.0.clone())
    }

    pub fn serialize(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    pub fn write_to(&self, out: &mut String) {
        match self {
            Node::Atom(s) => out.push_str(&quote_atom(s.as_str())),
            Node::List(v) => {
                out.push('(');
                for (i, child) in v.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    child.write_to(out);
                }
                out.push(')');
            }
        }
    }
}

/// Parse a floating point number (integers, exponents, surrounding spaces).
pub fn parse_f64(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    t.parse::<f64>().ok()
}

/// Quote an atom when Specctra syntax requires it.
pub fn quote_atom(s: &str) -> String {
    if s.is_empty() || s.bytes().any(|b| matches!(b, b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')' | b'"')) {
        let mut out = String::with_capacity(s.len() + 2);
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                _ => out.push(ch),
            }
        }
        out.push('"');
        out
    } else {
        s.to_string()
    }
}

/// Tokenizer compatible with Python `gpurouter.io.sexpr.tokenize`:
/// bare atoms, double-quoted strings, single-quoted atoms and escape sequences.
/// `string_quote` overrides the quote character used by the dialect.
pub fn tokenize(text: &str, string_quote: Option<char>) -> Vec<Sym> {
    tokenize_impl(text, string_quote, true)
}

/// Python-compatible tokenizer for the EasyEDA `(string_quote ")` dialect
/// (`gpurouter.io.sexpr.tokenize` uses a literal `text.find(q, i+1)` with no escapes).
pub fn tokenize_python_compat(text: &str) -> Vec<Sym> {
    tokenize_impl(text, Some('"'), false)
}

fn tokenize_impl(text: &str, string_quote: Option<char>, escapes: bool) -> Vec<Sym> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if matches!(c, ' ' | '\t' | '\r' | '\n') {
            i += 1;
        } else if c == '(' || c == ')' {
            out.push(Sym(c.to_string()));
            i += 1;
        } else if c == '"' || c == '\'' || Some(c) == string_quote {
            let q = c;
            let j = if escapes {
                let mut j = i + 1;
                let mut found = None;
                while j < n {
                    if chars[j] == '\\' && j + 1 < n && chars[j + 1] == '"' {
                        j += 2;
                        continue;
                    }
                    if chars[j] == q {
                        found = Some(j);
                        break;
                    }
                    j += 1;
                }
                found
            } else {
                chars[i + 1..].iter().position(|&ch| ch == q).map(|p| i + 1 + p)
            };
            match j {
                Some(end) => {
                    let raw: String = chars[i + 1..end].iter().collect();
                    let value = if escapes { raw.replace("\\\"", "\"") } else { raw };
                    out.push(Sym(value));
                    i = end + 1;
                }
                None => {
                    out.push(Sym(chars[i + 1..].iter().collect()));
                    i = n;
                }
            }
        } else {
            let mut j = i;
            while j < n && !matches!(chars[j], ' ' | '\t' | '\r' | '\n' | '(' | ')') {
                j += 1;
            }
            out.push(Sym(chars[i..j].iter().collect()));
            i = j;
        }
    }
    out
}

/// Parse S-Expression text into a single root `Node` (list or atom).
pub fn parse(text: &str) -> Result<Node, String> {
    parse_with_quote(text, None)
}

/// Parse with an optional dialect-specific `string_quote` character.
pub fn parse_with_quote(text: &str, string_quote: Option<char>) -> Result<Node, String> {
    let toks = match string_quote {
        Some(_) => tokenize_python_compat(text),
        None => tokenize(text, None),
    };
    let mut stack: Vec<Vec<Node>> = vec![Vec::new()];
    for tok in toks {
        match tok.0.as_str() {
            "(" => {
                stack.push(Vec::new());
            }
            ")" => {
                if stack.len() > 1 {
                    let node = stack.pop().unwrap();
                    stack.last_mut().unwrap().push(Node::List(node));
                }
            }
            _ => {
                stack.last_mut().unwrap().push(Node::Atom(tok));
            }
        }
    }
    if stack.len() == 1 {
        let items = stack.pop().unwrap();
        if items.is_empty() {
            return Err("empty S-expression".to_string());
        }
        return Ok(if items.len() == 1 {
            items.into_iter().next().unwrap()
        } else {
            Node::List(items)
        });
    }
    // Python's tolerant parser keeps unwinding even unclosed parentheses,
    // so the first top-level form is the remainder of `stack[1]`.
    Ok(Node::List(stack.remove(1)))
}

/// UTF-8 file read (handles Windows Chinese paths and CRLF transparently).
pub fn read_file(path: &str) -> Result<String, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read '{}': {}", path, e))
}

pub fn write_file(path: &str, text: &str) -> Result<(), String> {
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir for '{}': {}", path, e))?;
        }
    }
    std::fs::write(path, text.as_bytes())
        .map_err(|e| format!("failed to write '{}': {}", path, e))
}

/// Convenience builder for S-expression lists.
pub fn list(items: Vec<Node>) -> Node {
    Node::List(items)
}

pub fn atom(s: &str) -> Node {
    Node::Atom(Sym(s.to_string()))
}

pub fn fnode(name: &str, value: f64) -> Node {
    let mut buf = String::new();
    let _ = write!(buf, "{}", value);
    list(vec![atom(name), atom(&buf)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_quoted_and_escaped() {
        let src = "(pcb \"CyberDuck_1_1\"\n  (parser\n    (host_cad \"EasyEDA Pro\")\n  )\n  (resolution mil 1000)\n  (rule(clear -6.03)))\n";
        let root = parse(src).unwrap();
        assert_eq!(root.head(), Some("pcb"));
        assert_eq!(root.atom_index(0).as_deref(), Some("CyberDuck_1_1"));
        let parser = root.child("parser").unwrap();
        assert_eq!(parser.child("host_cad").unwrap().atom_index(0).as_deref(), Some("EasyEDA Pro"));
        let clear = root.child("rule").unwrap().child("clear").unwrap();
        assert_eq!(clear.atom_f64(0), Some(-6.03));

        // EasyEDA `(string_quote ")` dialect: Python's tolerant lexer does not
        // treat it as an open quote; the next `)` closes (parser).
        let dialect = "(pcb \"CyberDuck_1_1\"\n  (parser\n    (string_quote \")\n    (space_in_quoted_tokens on)\n    (host_cad \"EasyEDA Pro\")\n    (host_version \"4.1.140\")\n  )\n  (resolution mil 1000)\n)\n";
        let dr = parse_with_quote(&dialect, Some('"')).unwrap();
        assert_eq!(dr.head(), Some("pcb"));
        assert_eq!(dr.atom_index(0).as_deref(), Some("CyberDuck_1_1"));
        assert!(dr.child("resolution").is_some());
    }

    #[test]
    fn single_quote_and_roundtrip() {
        let src = "(net 'N 1' (pins u1-1 u1-2))";
        let root = parse(src).unwrap();
        assert_eq!(root.atom_index(0).as_deref(), Some("N 1"));
        let ser = root.serialize();
        let again = parse(&ser).unwrap();
        assert_eq!(root, again);
    }

    #[test]
    fn serialize_quotes_special_chars() {
        let n = list(vec![atom("net"), atom("a b(c)\"d")]);
        let s = n.serialize();
        assert_eq!(parse(&s).unwrap(), n);
    }
}
