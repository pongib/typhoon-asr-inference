//! Text -> piece ids: the SentencePiece BPE encoder of the models' tokenizer, from
//! `models/<model>/tokenizer.json` (pieces with their scores, written by tools/export_weights.py).
//!
//! The keyword verifier scores whole transcripts under both heads, and a transcript with a
//! keyword spliced in has to be tokenised the way the model was trained on: the tokenizer's own
//! normaliser (`normalizer` in tokenizer.json: SentencePiece's default nmt_nfkc, or identity for a
//! tokenizer trained without normalisation), spaces as `▁` with a dummy prefix, then BPE merges in score
//! order (the score of the merged piece, highest first, leftmost pair on ties) — what
//! `sentencepiece` does for a BPE model. Characters no piece covers become `<unk>`.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use unicode_normalization::UnicodeNormalization;

use crate::tokenizer::SaraAm;

pub const WORD_BOUNDARY: char = '\u{2581}';

pub struct SpmEncoder {
    pub pieces: Vec<String>,
    scores: Vec<f32>,
    ids: HashMap<String, usize>,
    pub unk_id: usize,
    add_dummy_prefix: bool,
    /// the tokenizer normalises with NFKC (nmt_nfkc / nfkc); false = identity
    nfkc: bool,
    /// the form of SARA AM the pieces are written in
    sara_am: SaraAm,
}

#[derive(serde::Deserialize)]
struct TokenizerFile {
    #[serde(default)]
    r#type: String,
    /// SentencePiece `normalizer_spec.name`; absent in files of older exports, which are nmt_nfkc
    #[serde(default)]
    normalizer: String,
    #[serde(default = "default_true")]
    add_dummy_prefix: bool,
    #[serde(default)]
    unk_id: usize,
    pieces: Vec<String>,
    scores: Vec<f32>,
}

fn default_true() -> bool {
    true
}

impl SpmEncoder {
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let f: TokenizerFile = serde_json::from_str(&s).with_context(|| format!("parse {}", path.display()))?;
        if f.r#type != "bpe" {
            anyhow::bail!("{}: tokenizer type {:?} (only bpe is implemented)", path.display(), f.r#type);
        }
        let nfkc = match f.normalizer.as_str() {
            "" | "nmt_nfkc" | "nfkc" => true,
            "identity" => false,
            other => anyhow::bail!("{}: normaliser {other:?} (nmt_nfkc, nfkc and identity are implemented)", path.display()),
        };
        let mut enc = Self::new(f.pieces, f.scores, f.unk_id, f.add_dummy_prefix);
        enc.nfkc = nfkc;
        Ok(enc)
    }

    /// An encoder with the nmt_nfkc normaliser (`load` takes the normaliser from the file).
    pub fn new(pieces: Vec<String>, scores: Vec<f32>, unk_id: usize, add_dummy_prefix: bool) -> Self {
        let mut ids = HashMap::with_capacity(pieces.len());
        for (i, p) in pieces.iter().enumerate() {
            // control / special pieces (<s>, </s>, <unk>, ...) are never matched from text
            if !(p.starts_with('<') && p.ends_with('>') && p.len() > 2) {
                ids.entry(p.clone()).or_insert(i);
            }
        }
        let sara_am = SaraAm::of(&pieces);
        SpmEncoder { pieces, scores, ids, unk_id, add_dummy_prefix, nfkc: true, sara_am }
    }

    /// The tokenizer's normaliser as far as this family's text needs it: NFKC (not for an identity
    /// tokenizer), SARA AM in the form the pieces use, whitespace runs collapsed to one `▁`,
    /// leading / trailing whitespace dropped, the dummy prefix added.
    pub fn normalize(&self, text: &str) -> Vec<char> {
        self.normalize_with(text, self.add_dummy_prefix)
    }

    fn normalize_with(&self, text: &str, dummy_prefix: bool) -> Vec<char> {
        let mut out: Vec<char> = Vec::with_capacity(text.len() + 1);
        if dummy_prefix {
            out.push(WORD_BOUNDARY);
        }
        let mut pending_space = false;
        let mut src: Vec<char> = if self.nfkc { text.nfkc().collect() } else { text.chars().collect() };
        self.sara_am.apply(&mut src);
        for c in src {
            if c.is_whitespace() || c == WORD_BOUNDARY {
                pending_space = true;
                continue;
            }
            if c.is_control() {
                continue;
            }
            if pending_space {
                // leading whitespace is dropped (the dummy prefix already stands for it)
                if out.last().map_or(false, |&l| l != WORD_BOUNDARY) {
                    out.push(WORD_BOUNDARY);
                }
                pending_space = false;
            }
            out.push(c);
        }
        if out.len() <= 1 && out.first().map_or(true, |&c| c == WORD_BOUNDARY) {
            return Vec::new(); // nothing but whitespace: no pieces (sentencepiece encodes "" as [])
        }
        out
    }

    pub fn id_of(&self, piece: &str) -> Option<usize> {
        self.ids.get(piece).copied()
    }

    /// Piece ids of `text` (no BOS / EOS).
    pub fn encode(&self, text: &str) -> Vec<usize> {
        self.encode_chars(self.normalize(text))
    }

    /// Piece ids of a fragment cut out of a sentence: the dummy prefix (a word boundary) only when
    /// the fragment starts a word.
    pub fn encode_fragment(&self, text: &str, word_start: bool) -> Vec<usize> {
        self.encode_chars(self.normalize_with(text, word_start && self.add_dummy_prefix))
    }

    fn encode_chars(&self, chars: Vec<char>) -> Vec<usize> {
        if chars.is_empty() {
            return Vec::new();
        }
        // symbols as strings; `alive` marks merged-away slots
        let mut syms: Vec<String> = chars.iter().map(|c| c.to_string()).collect();
        let mut alive = vec![true; syms.len()];
        loop {
            // the best adjacent pair: highest score, leftmost on ties
            let mut best: Option<(f32, usize, usize, usize)> = None; // (score, left, right, id)
            let mut l = match alive.iter().position(|&a| a) {
                Some(i) => i,
                None => break,
            };
            while let Some(r) = (l + 1..syms.len()).find(|&j| alive[j]) {
                let merged = format!("{}{}", syms[l], syms[r]);
                if let Some(&id) = self.ids.get(&merged) {
                    let sc = self.scores[id];
                    if best.map_or(true, |(bs, _, _, _)| sc > bs) {
                        best = Some((sc, l, r, id));
                    }
                }
                l = r;
            }
            match best {
                Some((_, l, r, _)) => {
                    let right = std::mem::take(&mut syms[r]);
                    syms[l].push_str(&right);
                    alive[r] = false;
                }
                None => break,
            }
        }
        let mut out = Vec::with_capacity(syms.len());
        for (s, &a) in syms.iter().zip(&alive) {
            if !a {
                continue;
            }
            match self.ids.get(s) {
                Some(&id) => out.push(id),
                None => {
                    // a multi-char symbol is always a piece; a lone character may be unknown
                    for c in s.chars() {
                        out.push(self.ids.get(&c.to_string()).copied().unwrap_or(self.unk_id));
                    }
                }
            }
        }
        out
    }

    /// The pieces of `text` (for tests and diagnostics).
    pub fn encode_pieces(&self, text: &str) -> Vec<String> {
        self.encode(text).into_iter().map(|i| self.pieces[i].clone()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tokenizer of the public checkpoints (`typhoon-asr-realtime`; nmt_nfkc), tracked in the repository.
    fn real() -> Option<SpmEncoder> {
        let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../models/typhoon-asr-realtime/tokenizer.json");
        p.exists().then(|| SpmEncoder::load(&p).unwrap())
    }

    /// Reference encodings from `sentencepiece`: `Stanley`, `LVMH` and its Thai spelling on the
    /// checkpoint's own model file (tools/export_weights.py era), the other four on a model rebuilt
    /// from the pieces and scores of this `tokenizer.json`, which gives those three as well.
    #[test]
    fn matches_sentencepiece() {
        let Some(sp) = real() else { return };
        let cases: &[(&str, &[usize])] = &[
            ("สวัสดีครับ เครื่องนี้ใช้ Linux", &[193, 1577, 47, 1943, 775, 29, 286, 1943, 2029, 1994, 1996, 2006, 2033]),
            ("Silicon Valley", &[1943, 2014, 1994, 2002, 1994, 1999, 1989, 1996, 1943, 2034, 1991, 2002, 2002, 1990, 2013]),
            ("อาคาร B ขีด LAB ห้าร้อย P", &[1943, 90, 1154, 1943, 2021, 693, 1133, 1943, 2029, 2015, 2021, 1943, 1340, 1943, 2018]),
            ("Stanley", &[1943, 2014, 1995, 1991, 1996, 2002, 1990, 2013]),
            ("วันที่ยี่สิบเอ็ด เดือนกันยายน พ.ศ. สองพันห้าร้อยเจ็ดสิบ", &[1943, 703, 563, 1069, 1943, 672, 68, 649, 1929, 240, 1987, 1972, 1987, 1943, 1846, 540, 134]),
            ("LVMH", &[1943, 2029, 2034, 2022, 2032]),
            ("แอลวีเอ็มเอช", &[1943, 1956, 692, 929, 219, 715, 219, 1964]),
        ];
        for (text, ids) in cases {
            assert_eq!(&sp.encode(text), ids, "{text}: {:?}", sp.encode_pieces(text));
        }
    }

    #[test]
    fn whitespace_and_empty() {
        let Some(sp) = real() else { return };
        assert!(sp.encode("").is_empty());
        assert_eq!(sp.encode("  Silicon   Valley "), sp.encode("Silicon Valley"));
    }

    /// A client may type SARA AM as one code point or as NIKHAHIT + SARA AA (what NFKC makes of it):
    /// both spellings reach the same pieces, and neither is unknown. (For a vocabulary that holds the
    /// single code point the pair is composed instead, where `sentencepiece` itself would give `<unk>`.)
    #[test]
    fn sara_am_in_either_spelling() {
        let Some(sp) = real() else { return };
        let composed = "ส\u{0e33}นักงานใหญ่ น้\u{0e33}มัน";
        let decomposed = "ส\u{0e4d}\u{0e32}นักงานใหญ่ น้\u{0e4d}\u{0e32}มัน";
        assert_eq!(sp.encode(composed), sp.encode(decomposed));
        assert!(!sp.encode(composed).contains(&sp.unk_id), "{:?}", sp.encode_pieces(composed));
    }
}
