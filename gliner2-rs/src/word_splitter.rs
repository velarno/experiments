//! Port of `gliner2.processor.WhitespaceTokenSplitter` /
//! `gliner2.inference.chunking.iter_word_offsets` (the two are the same regex).
//!
//! Python's `re` module indexes `str` by Unicode code point, not UTF-8 byte.
//! Rust's `regex` crate indexes `&str` by UTF-8 byte. To keep `start`/`end`
//! offsets identical to the Python library (which downstream callers rely on
//! for `include_spans` output), every offset returned by this module is a
//! **char (Unicode scalar) index**, converted from the underlying byte-offset
//! match via a byte->char lookup built once per input string.

use std::collections::HashMap;
use std::sync::OnceLock;

use regex::Regex;

// Direct translation of:
//   r"""(?:https?://[^\s]+|www\.[^\s]+)
//   |[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
//   |@[a-z0-9_]+
//   |\w+(?:[-_]\w+)*
//   |\S"""
//   re.VERBOSE | re.IGNORECASE
const PATTERN: &str = r#"(?ix)
(?:https?://\S+|www\.\S+)
|[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,}
|@[a-z0-9_]+
|\w+(?:[-_]\w+)*
|\S
"#;

fn regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(PATTERN).expect("word splitter regex is valid"))
}

/// One token yielded by the word splitter: the token text plus its
/// `[start, end)` char-offset span into the (possibly lowercased) input.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WordToken {
    pub text: String,
    pub start: usize,
    pub end: usize,
}

/// Build a byte-offset -> char-offset lookup. `regex` match boundaries are
/// always on char boundaries, so every offset we need to look up is present.
fn byte_to_char_map(text: &str) -> HashMap<usize, usize> {
    let mut map = HashMap::with_capacity(text.len() + 1);
    let mut char_idx = 0usize;
    for (byte_idx, _) in text.char_indices() {
        map.insert(byte_idx, char_idx);
        char_idx += 1;
    }
    map.insert(text.len(), char_idx);
    map
}

/// Split `text` into word tokens with char-offset spans, mirroring
/// `WhitespaceTokenSplitter.__call__` / `iter_word_offsets`.
///
/// `lower`: whether to lowercase `text` before splitting (GLiNER2 always
/// calls this with `lower=True` in the code paths we port).
pub fn split(text: &str, lower: bool) -> Vec<WordToken> {
    let owned;
    let haystack: &str = if lower {
        owned = text.to_lowercase();
        &owned
    } else {
        text
    };

    let b2c = byte_to_char_map(haystack);
    regex()
        .find_iter(haystack)
        .map(|m| WordToken {
            text: m.as_str().to_string(),
            start: b2c[&m.start()],
            end: b2c[&m.end()],
        })
        .collect()
}

/// Convenience: tokens only (no offsets), matching `_tokenize_text`.
pub fn tokenize_words(text: &str) -> Vec<String> {
    split(text, true).into_iter().map(|t| t.text).collect()
}

/// Maps Python-style char (Unicode scalar) offsets to Rust byte offsets for a
/// given string, so `text[start_char..end_char]` slicing matches Python's
/// `text[start:end]` semantics exactly (including for non-ASCII text).
///
/// Built once per document and reused for every span/chunk slice into that
/// same document.
pub struct CharIndexer {
    /// `byte_offsets[i]` = byte offset of the i-th char; `byte_offsets[len]`
    /// = `text.len()` (sentinel for end-of-string slices).
    byte_offsets: Vec<usize>,
}

impl CharIndexer {
    pub fn new(text: &str) -> Self {
        let mut byte_offsets: Vec<usize> = text.char_indices().map(|(b, _)| b).collect();
        byte_offsets.push(text.len());
        Self { byte_offsets }
    }

    pub fn char_len(&self) -> usize {
        self.byte_offsets.len() - 1
    }

    /// Slice `text` (must be the same string this indexer was built from) by
    /// `[start_char, end_char)`, clamped to the string bounds.
    pub fn slice<'a>(&self, text: &'a str, start_char: usize, end_char: usize) -> &'a str {
        let n = self.char_len();
        let start = start_char.min(n);
        let end = end_char.clamp(start, n);
        &text[self.byte_offsets[start]..self.byte_offsets[end]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splits_basic_sentence() {
        let toks = split(
            "Apple CEO Tim Cook announced the iPhone 15 launch in Cupertino on September 12.",
            true,
        );
        let expected: Vec<(&str, usize, usize)> = vec![
            ("apple", 0, 5),
            ("ceo", 6, 9),
            ("tim", 10, 13),
            ("cook", 14, 18),
            ("announced", 19, 28),
            ("the", 29, 32),
            ("iphone", 33, 39),
            ("15", 40, 42),
            ("launch", 43, 49),
            ("in", 50, 52),
            ("cupertino", 53, 62),
            ("on", 63, 65),
            ("september", 66, 75),
            ("12", 76, 78),
            (".", 78, 79),
        ];
        let got: Vec<(&str, usize, usize)> = toks
            .iter()
            .map(|t| (t.text.as_str(), t.start, t.end))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn keeps_urls_emails_mentions_intact() {
        // Oracle: python gliner2.inference.chunking.iter_word_offsets on the same string.
        // Note www.foo.org greedily swallows the trailing comma (\S+), while the
        // email pattern does not (it has an explicit [a-z]{2,} tail).
        let toks = split(
            "Visit https://Example.com or www.foo.org, email me@x.io, ping @bob_smith now.",
            true,
        );
        let expected: Vec<(&str, usize, usize)> = vec![
            ("visit", 0, 5),
            ("https://example.com", 6, 25),
            ("or", 26, 28),
            ("www.foo.org,", 29, 41),
            ("email", 42, 47),
            ("me@x.io", 48, 55),
            (",", 55, 56),
            ("ping", 57, 61),
            ("@bob_smith", 62, 72),
            ("now", 73, 76),
            (".", 76, 77),
        ];
        let got: Vec<(&str, usize, usize)> = toks
            .iter()
            .map(|t| (t.text.as_str(), t.start, t.end))
            .collect();
        assert_eq!(got, expected);
    }

    #[test]
    fn hyphenated_and_underscored_words_stay_joined() {
        let toks = split("state-of-the-art multi_word_token", true);
        let words: Vec<&str> = toks.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(words, vec!["state-of-the-art", "multi_word_token"]);
    }

    #[test]
    fn unicode_offsets_are_char_based() {
        // "café " has a combined é (1 code point), so byte len (6) != char len (5).
        let toks = split("café bar", false);
        assert_eq!(toks[0].text, "café");
        assert_eq!(toks[0].start, 0);
        assert_eq!(toks[0].end, 4); // char offset, not byte offset (5)
        assert_eq!(toks[1].text, "bar");
        assert_eq!(toks[1].start, 5);
        assert_eq!(toks[1].end, 8);
    }
}
