//! Writing an accepted keyword into the transcript (after the fusion step of the reference
//! Python pipeline, see `pipeline.rs`).
//!
//! The spotter knows frames; the transcript is characters. The CTC greedy string knows the frame
//! of every character (each piece carries the frame it was emitted on), so a spot's frame span
//! becomes a character span of the CTC string; a Levenshtein alignment maps that span into the
//! text being edited (the TDT decode, or any base text), which is then replaced by the listed
//! spelling. A span the base text dropped entirely is inserted after the nearest aligned
//! character. Edge snapping keeps the replacement from leaving pieces of the old word behind:
//! level 1 never cuts a Latin word and never strands a Thai mark or leading vowel; level 2 also
//! moves an edge by up to three characters when the replaced text then sounds closer to the
//! keyword (`xsim`).

use crate::decoder::Decoded;
use crate::tokenizer::Tokenizer;

/// The CTC greedy decode as characters, each with the frame of the piece it came from.
pub struct CharFrames {
    pub chars: Vec<char>,
    pub frames: Vec<usize>,
}

impl CharFrames {
    pub fn from_decoded(tok: &Tokenizer, ctc: &Decoded) -> Self {
        let mut chars = Vec::new();
        let mut frames = Vec::new();
        for (&id, &f) in ctc.tokens.iter().zip(&ctc.frames) {
            let p = &tok.pieces[id];
            if p.starts_with('<') && p.ends_with('>') && p.len() > 2 {
                continue;
            }
            for c in p.chars() {
                chars.push(if c == '\u{2581}' { ' ' } else { c });
                frames.push(f);
            }
        }
        CharFrames { chars, frames }
    }

    pub fn text(&self) -> String {
        self.chars.iter().collect::<String>().trim().to_string()
    }
}

/// For each character of `a`, the aligned index in `b` (`None` when deleted): Levenshtein
/// backtrace, matches preferred, then deletions, then insertions.
pub fn align(a: &[char], b: &[char]) -> Vec<Option<usize>> {
    let (n, m) = (a.len(), b.len());
    let w = m + 1;
    let mut d = vec![0u32; (n + 1) * w];
    for i in 0..=n {
        d[i * w] = i as u32;
    }
    for j in 0..=m {
        d[j] = j as u32;
    }
    for i in 1..=n {
        for j in 1..=m {
            let sub = d[(i - 1) * w + j - 1] + (a[i - 1] != b[j - 1]) as u32;
            d[i * w + j] = sub.min(d[(i - 1) * w + j] + 1).min(d[i * w + j - 1] + 1);
        }
    }
    let mut out = vec![None; n];
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let here = d[i * w + j];
        if here == d[(i - 1) * w + j - 1] + (a[i - 1] != b[j - 1]) as u32 {
            out[i - 1] = Some(j - 1);
            i -= 1;
            j -= 1;
        } else if here == d[(i - 1) * w + j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    out
}

/// Character edit distance (the verifier's `nchg`).
pub fn edit_distance(a: &[char], b: &[char]) -> usize {
    let (n, m) = (a.len(), b.len());
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut cur = vec![0usize; m + 1];
    for i in 1..=n {
        cur[0] = i;
        for j in 1..=m {
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + (a[i - 1] != b[j - 1]) as usize);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[m]
}

const FOLLOW: &str = "ะัาำิีึืฺุู็่้๊๋์ํๅ";
const LEAD: &str = "เแโใไ";

fn is_lat(c: char) -> bool {
    c.is_ascii_alphabetic()
}

/// A replacement span of the target text.
#[derive(Clone, Debug, PartialEq)]
pub struct Edit {
    pub start: usize,
    pub end: usize,
    pub text: String,
}

/// Level-1 snapping of `[s, e)` in `target`: never cut a Latin word, never strand a Thai mark
/// or leading vowel at either edge.
pub fn snap1(target: &[char], mut s: usize, mut e: usize) -> (usize, usize) {
    let n = target.len();
    if e <= s {
        return (s, e);
    }
    while s > 0 && is_lat(target[s - 1]) && is_lat(target[s]) {
        s -= 1;
    }
    while e < n && is_lat(target[e - 1]) && is_lat(target[e]) {
        e += 1;
    }
    while e < n && FOLLOW.contains(target[e]) {
        e += 1;
    }
    while s > 0 && FOLLOW.contains(target[s]) {
        s -= 1;
    }
    if s > 0 && LEAD.contains(target[s - 1]) {
        s -= 1;
    }
    (s, e)
}

/// The substring of `text[lo..hi]` closest to `pattern` (edit distance with free start and end in
/// the text, Sellers' algorithm): `(start, end, distance)`. The span the base text already uses for
/// the entity, in whatever spelling, is usually this one; the frame-derived span can fall short
/// when the spotter's path skipped characters.
pub fn best_match_span(pattern: &[char], text: &[char], lo: usize, hi: usize) -> Option<(usize, usize, usize)> {
    let (m, lo, hi) = (pattern.len(), lo.min(text.len()), hi.min(text.len()));
    if m == 0 || hi <= lo {
        return None;
    }
    let n = hi - lo;
    let w = n + 1;
    // d[i][j]: distance of pattern[..i] against the best suffix of text[lo..lo+j]
    let mut d = vec![0u32; (m + 1) * w];
    let mut start = vec![0usize; (m + 1) * w]; // where that suffix begins (text index)
    for j in 0..=n {
        start[j] = lo + j;
    }
    for i in 1..=m {
        d[i * w] = i as u32;
        start[i * w] = lo;
        for j in 1..=n {
            let sub = d[(i - 1) * w + j - 1] + (pattern[i - 1] != text[lo + j - 1]) as u32;
            let del = d[(i - 1) * w + j] + 1; // pattern char unmatched
            let ins = d[i * w + j - 1] + 1; // extra text char inside the match
            let (v, st) = if sub <= del && sub <= ins {
                (sub, start[(i - 1) * w + j - 1])
            } else if del <= ins {
                (del, start[(i - 1) * w + j])
            } else {
                (ins, start[i * w + j - 1])
            };
            d[i * w + j] = v;
            start[i * w + j] = st;
        }
    }
    // the least distance; among equal distances the span whose length is closest to the pattern's
    let mut best: Option<(usize, usize, usize)> = None;
    let key = |st: usize, en: usize, v: usize| (v, (en - st).abs_diff(m));
    for j in 1..=n {
        let v = d[m * w + j] as usize;
        let st = start[m * w + j];
        let en = lo + j;
        if en > st && best.map_or(true, |(bs, be, bv)| key(st, en, v) < key(bs, be, bv)) {
            best = Some((st, en, v));
        }
    }
    best
}

/// Level-2 snapping: try moving the start back by up to 3 and the end forward by up to 3
/// characters (never across a space) and keep the span whose text sounds closest to the keyword
/// according to `sound` (a similarity in `[0, 1]`, see `xsim::sound_similarity`).
pub fn snap2(target: &[char], s: usize, e: usize, mut sound: impl FnMut(&str) -> f32) -> (usize, usize) {
    let n = target.len();
    if e <= s {
        return (s, e);
    }
    let seg = |a: usize, b: usize| target[a..b].iter().collect::<String>();
    let mut best = sound(&seg(s, e));
    let mut bs = (s, e);
    for s2 in (s.saturating_sub(3)..=s).rev() {
        for e2 in e..=(e + 3).min(n) {
            if (s2, e2) == (s, e) {
                continue;
            }
            if target[s2..s].contains(&' ') || target[e..e2].contains(&' ') {
                continue;
            }
            let v = sound(&seg(s2, e2));
            if v > best + 1e-9 {
                best = v;
                bs = (s2, e2);
            }
        }
    }
    bs
}

/// Map a spot's frame span onto `target` through the CTC characters: the edit to apply, or
/// `None` when the span holds no CTC character at all.
pub fn edit_for(cf: &CharFrames, al: &[Option<usize>], target: &[char], t0: usize, t1: usize, text: &str, snap: u8, sound: Option<&mut dyn FnMut(&str) -> f32>) -> Option<Edit> {
    let idx: Vec<usize> = (0..cf.frames.len()).filter(|&i| t0 <= cf.frames[i] && cf.frames[i] <= t1).collect();
    if idx.is_empty() {
        return None;
    }
    let tj: Vec<usize> = idx.iter().filter_map(|&i| al[i]).collect();
    let (s, e) = if let (Some(&lo), Some(&hi)) = (tj.iter().min(), tj.iter().max()) {
        let (mut s, mut e) = (lo, hi + 1);
        // the entity as the base text already spells it: the closest substring to the keyword
        // around the frame span, when it is a clear match (at most half the characters differ)
        let pat: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
        if pat.len() >= 4 {
            let k = pat.len();
            let plain: Vec<(usize, char)> = target.iter().enumerate().filter(|(_, c)| !c.is_whitespace()).map(|(i, &c)| (i, c)).collect();
            // search in the whitespace-free text, then map back to target indices
            let pc: Vec<char> = plain.iter().map(|x| x.1).collect();
            let ps = plain.iter().position(|&(i, _)| i >= s).unwrap_or(pc.len());
            let pe = plain.iter().rposition(|&(i, _)| i < e).map_or(ps, |x| x + 1);
            let lo2 = ps.saturating_sub(k + 4);
            let hi2 = (pe + k + 4).min(pc.len());
            if let Some((bs, be, dist)) = best_match_span(&pat, &pc, lo2, hi2) {
                if dist * 2 <= k && be > bs {
                    s = plain[bs].0;
                    e = plain[be - 1].0 + 1;
                }
            }
        }
        if snap >= 1 {
            let r = snap1(target, s, e);
            s = r.0;
            e = r.1;
        }
        if snap >= 2 {
            if let Some(f) = sound {
                let r = snap2(target, s, e, f);
                s = r.0;
                e = r.1;
            }
        }
        (s, e)
    } else {
        // the base text dropped the whole word: insert after the nearest aligned character to the left
        let left = (0..idx[0]).rev().find_map(|i| al[i]);
        let p = left.map_or(0, |j| j + 1);
        (p, p)
    };
    Some(Edit { start: s, end: e, text: text.to_string() })
}

/// Apply non-overlapping edits (sorted by start; a later edit starting inside an earlier one is
/// dropped) to `target`.
pub fn apply(target: &[char], edits: &[Edit]) -> String {
    let mut sorted: Vec<&Edit> = edits.iter().collect();
    sorted.sort_by_key(|e| (e.start, e.end));
    let mut out = String::new();
    let mut pos = 0usize;
    for e in sorted {
        if e.start < pos {
            continue;
        }
        out.extend(&target[pos..e.start]);
        out.push_str(&e.text);
        pos = e.end.max(e.start);
    }
    out.extend(&target[pos.min(target.len())..]);
    out
}

/// The alignment of the CTC characters onto `target` (computed once per base text).
pub fn align_ctc(cf: &CharFrames, target: &[char]) -> Vec<Option<usize>> {
    align(&cf.chars, target)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cf(s: &str) -> CharFrames {
        // one character per frame
        CharFrames { chars: s.chars().collect(), frames: (0..s.chars().count()).collect() }
    }

    #[test]
    fn align_maps_matching_characters() {
        let a: Vec<char> = "abcde".chars().collect();
        let b: Vec<char> = "abXde".chars().collect();
        assert_eq!(align(&a, &b), vec![Some(0), Some(1), Some(2), Some(3), Some(4)]);
        let b2: Vec<char> = "abde".chars().collect();
        assert_eq!(align(&a, &b2), vec![Some(0), Some(1), None, Some(2), Some(3)]);
        assert_eq!(edit_distance(&a, &b2), 1);
    }

    #[test]
    fn transplant_replaces_the_aligned_span() {
        let c = cf("เครื่องนี้ใช้ลินุ๊กซ์ครับ");
        let target: Vec<char> = "เครื่องนี้ใช้ ลินุกซ์ ครับ".chars().collect();
        let al = align_ctc(&c, &target);
        let (t0, t1) = (13, 20); // frames of ลินุ๊กซ์ in the CTC string
        let e = edit_for(&c, &al, &target, t0, t1, "Linux", 1, None).unwrap();
        let out = apply(&target, &[e]);
        assert_eq!(out, "เครื่องนี้ใช้ Linux ครับ");
    }

    #[test]
    fn snapping_does_not_cut_latin_words_or_thai_marks() {
        let t: Vec<char> = "ใช้ Silicon Valley นะ".chars().collect();
        // a span that starts inside "Silicon" and ends inside "Valley"
        let (s, e) = snap1(&t, 6, 15);
        assert_eq!(t[s..e].iter().collect::<String>(), "Silicon Valley");
        let t2: Vec<char> = "เดอะไบรท์".chars().collect();
        let (s, e) = snap1(&t2, 1, 8); // starts after the leading vowel, ends before the karan
        assert_eq!(t2[s..e].iter().collect::<String>(), "เดอะไบรท์");
    }

    #[test]
    fn best_match_finds_the_entity_as_written() {
        let t: Vec<char> = "เลขพัสดุสามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสองนะครับ".chars().collect();
        let p: Vec<char> = "สามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสอง".chars().collect();
        let (s, e, d) = best_match_span(&p, &t, 0, t.len()).unwrap();
        assert_eq!(t[s..e].iter().collect::<String>(), "สามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสอง");
        assert_eq!(d, 0);
        let p2: Vec<char> = "สามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสาม".chars().collect(); // the last syllable differs
        let (s, e, d) = best_match_span(&p2, &t, 0, t.len()).unwrap();
        assert_eq!(t[s..e].iter().collect::<String>(), "สามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสอง");
        assert_eq!(d, 2);
    }

    #[test]
    fn partial_spot_still_replaces_the_whole_entity() {
        // the spotter's span covers only the first half of the number; the base already has it all
        let c = cf("เลขพัสดุสามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสองครับ");
        let target: Vec<char> = "เลขพัสดุสามขีดหนึ่งสี่หนึ่งห้าขีดเก้าสองครับ".chars().collect();
        let al = align_ctc(&c, &target);
        let e = edit_for(&c, &al, &target, 8, 15, "สาม ขีด หนึ่งสี่หนึ่งห้า ขีด เก้าสอง", 1, None).unwrap();
        assert_eq!(apply(&target, &[e]), "เลขพัสดุสาม ขีด หนึ่งสี่หนึ่งห้า ขีด เก้าสองครับ");
    }

    #[test]
    fn dropped_word_is_inserted() {
        let c = cf("สวัสดีสแตนลีครับ");
        let target: Vec<char> = "สวัสดีครับ".chars().collect();
        let al = align_ctc(&c, &target);
        let e = edit_for(&c, &al, &target, 6, 11, "Stanley", 1, None).unwrap();
        let out = apply(&target, &[e]);
        // identical characters at the edges (ี) make the exact seam a tie of the alignment; the
        // keyword must land between the greeting and ครับ with nothing of it left behind
        assert!(out.starts_with("สวัส") && out.contains("Stanley") && out.ends_with("ครับ"), "{out}");
    }
}
