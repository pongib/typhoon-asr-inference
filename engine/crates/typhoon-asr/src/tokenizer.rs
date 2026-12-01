//! SentencePiece-BPE detokeniser over the exported piece list (ids -> text).

use anyhow::{Context, Result};
use std::path::Path;

pub struct Tokenizer {
    pub pieces: Vec<String>,
    pub unk_id: usize,
    /// what `<unk>` is written as: the tokenizer's `trainer_spec.unk_surface` when it stores one
    /// (`unk_surface` in tokenizer.json, e.g. "⁇" without the spaces), else
    /// SentencePiece's default " ⁇ "
    pub unk_surface: String,
}

/// SentencePiece's default surface of the unknown piece.
pub const DEFAULT_UNK_SURFACE: &str = " \u{2047} ";

const SARA_AM: char = '\u{0e33}';
const NIKHAHIT: char = '\u{0e4d}';
const SARA_AA: char = '\u{0e32}';

/// How a vocabulary writes SARA AM (ำ). SentencePiece's default normaliser (nmt_nfkc) decomposes it
/// into NIKHAHIT + SARA AA (U+0E4D U+0E32) before training, so checkpoints with such a tokenizer
/// emit and expect that pair; a tokenizer trained with the identity normaliser
/// keeps the single code point U+0E33 and has no piece for a bare NIKHAHIT at all. The two spellings
/// render the same and a client can send either, so text that is matched against the pieces (keyword
/// lists, a transcript that is tokenised again) is brought to the vocabulary's form first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SaraAm {
    Composed,
    Decomposed,
}

impl SaraAm {
    /// Read off the pieces: composed when some piece holds U+0E33.
    pub fn of<S: AsRef<str>>(pieces: &[S]) -> Self {
        if pieces.iter().any(|p| p.as_ref().contains(SARA_AM)) {
            SaraAm::Composed
        } else {
            SaraAm::Decomposed
        }
    }

    /// Rewrite every SARA AM of `chars` in this form. Composing also takes the order with the tone
    /// mark between the two halves (นํ้า), which renders like น้ำ.
    pub fn apply(self, chars: &mut Vec<char>) {
        match self {
            SaraAm::Decomposed => {
                if chars.contains(&SARA_AM) {
                    let mut out = Vec::with_capacity(chars.len() + 2);
                    for &c in chars.iter() {
                        if c == SARA_AM {
                            out.extend([NIKHAHIT, SARA_AA]);
                        } else {
                            out.push(c);
                        }
                    }
                    *chars = out;
                }
            }
            SaraAm::Composed => {
                if !chars.contains(&NIKHAHIT) {
                    return;
                }
                let is_tone = |c: char| ('\u{0e48}'..='\u{0e4b}').contains(&c);
                let mut out = Vec::with_capacity(chars.len());
                let mut i = 0;
                while i < chars.len() {
                    if chars[i] == NIKHAHIT {
                        if chars.get(i + 1) == Some(&SARA_AA) {
                            out.push(SARA_AM);
                            i += 2;
                            continue;
                        }
                        if chars.get(i + 1).copied().map_or(false, is_tone) && chars.get(i + 2) == Some(&SARA_AA) {
                            out.push(chars[i + 1]);
                            out.push(SARA_AM);
                            i += 3;
                            continue;
                        }
                    }
                    out.push(chars[i]);
                    i += 1;
                }
                *chars = out;
            }
        }
    }
}

impl Tokenizer {
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let pieces: Vec<String> = serde_json::from_str(&s)?;
        let mut tok = Tokenizer::from_pieces(pieces);
        // the surface of `<unk>` travels in tokenizer.json next to the piece list
        let meta = path.parent().map(|d| d.join("tokenizer.json")).filter(|p| p.exists());
        if let Some(p) = meta {
            let s = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
            let v: serde_json::Value = serde_json::from_str(&s).with_context(|| format!("parse {}", p.display()))?;
            if let Some(u) = v.get("unk_surface").and_then(|u| u.as_str()) {
                tok.unk_surface = u.to_string();
            }
        }
        Ok(tok)
    }

    /// A tokenizer over `pieces` with SentencePiece's defaults (`<unk>` found by name).
    pub fn from_pieces(pieces: Vec<String>) -> Self {
        let unk_id = pieces.iter().position(|p| p == "<unk>").unwrap_or(0);
        Tokenizer { pieces, unk_id, unk_surface: DEFAULT_UNK_SURFACE.to_string() }
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }

    /// Mirrors sentencepiece `DecodeIds`: pieces are concatenated, U+2581 becomes a space,
    /// control pieces are dropped, `<unk>` is rendered as the tokenizer's unknown surface.
    pub fn decode(&self, ids: &[usize]) -> String {
        let mut out = String::new();
        for &id in ids {
            let p = match self.pieces.get(id) {
                Some(p) => p,
                None => continue,
            };
            if id == self.unk_id {
                out.push_str(&self.unk_surface);
                continue;
            }
            if p.starts_with('<') && p.ends_with('>') && p.len() > 2 {
                continue; // <s>, </s>, <pad>, ...
            }
            for ch in p.chars() {
                out.push(if ch == '\u{2581}' { ' ' } else { ch });
            }
        }
        out.trim_start_matches(' ').to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(form: SaraAm, s: &str) -> String {
        let mut v: Vec<char> = s.chars().collect();
        form.apply(&mut v);
        v.into_iter().collect()
    }

    #[test]
    fn unk_is_written_with_the_tokenizer_s_surface() {
        let pieces: Vec<String> = ["<unk>", "\u{2581}E", "x"].iter().map(|s| s.to_string()).collect();
        let mut tok = Tokenizer::from_pieces(pieces);
        assert_eq!(tok.decode(&[1, 0, 2]), "E \u{2047} x"); // SentencePiece's default
        tok.unk_surface = "\u{2047}".to_string();
        assert_eq!(tok.decode(&[1, 0, 0, 2]), "E\u{2047}\u{2047}x"); // as sentencepiece decodes a tokenizer that stores this surface
    }

    #[test]
    fn sara_am_form_follows_the_vocabulary() {
        assert_eq!(SaraAm::of(&["ก", "ทำ"]), SaraAm::Composed);
        assert_eq!(SaraAm::of(&["ก", "ท\u{0e4d}\u{0e32}"]), SaraAm::Decomposed);
        assert_eq!(SaraAm::of(&["a", "b"]), SaraAm::Decomposed);
    }

    #[test]
    fn sara_am_both_ways() {
        let composed = "น\u{0e49}\u{0e33} สำนักงาน กำไร"; // น้ำ สำนักงาน กำไร
        let decomposed = "น\u{0e49}\u{0e4d}\u{0e32} ส\u{0e4d}\u{0e32}นักงาน ก\u{0e4d}\u{0e32}ไร";
        assert_eq!(conv(SaraAm::Composed, decomposed), composed);
        assert_eq!(conv(SaraAm::Decomposed, composed), decomposed);
        assert_eq!(conv(SaraAm::Composed, composed), composed);
        assert_eq!(conv(SaraAm::Decomposed, decomposed), decomposed);
        // the tone mark typed after the nikhahit
        assert_eq!(conv(SaraAm::Composed, "น\u{0e4d}\u{0e49}\u{0e32}"), "น\u{0e49}\u{0e33}");
        // a nikhahit that is not half of a sara am stays
        assert_eq!(conv(SaraAm::Composed, "ก\u{0e4d}ก"), "ก\u{0e4d}ก");
        assert_eq!(conv(SaraAm::Composed, "abc"), "abc");
    }
}
