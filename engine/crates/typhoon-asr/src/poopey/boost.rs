//! Word boost for PoopeyASR checkpoints: names and terms the recognizer should prefer when it is
//! unsure. Written from the model's reference package (`poopeyasr/boost.py`) and checked against
//! it; this is not the keyword boosting of the FastConformer models (`kws`), which works on
//! sub-word pieces and needs the transducer and CTC pair.
//!
//! The model reads each syllable into a few places and writes the likeliest character, or
//! nothing, at each. With boost words, a beam search picks instead the characters that score
//! best on
//!
//! ```text
//! log P(the characters at the places) + score x (the characters of the boost words in the text)
//! ```
//!
//! so a boost word wins where the model heard something close to it. Where no boost word is
//! close, the text is the model's own.

use std::collections::HashMap;

/// a boost word's bonus for each of its characters, in natural log probability
pub const SCORE: f64 = 2.0;
/// paths kept
pub const BEAM: usize = 8;
/// a place tries its `BEAM` likeliest characters this close to its likeliest (log probability),
/// and any this close that carries a boost word on
pub const NEAR: f32 = 8.0;

/// Boost words over the model's characters: a trie of the words with Aho-Corasick fail links (a
/// node is the longest end of the text that begins a word).
pub struct WordBoost {
    next: Vec<HashMap<u16, u32>>,
    fail: Vec<u32>,
    /// the bonus a path holds while it is this far into a word
    gain: Vec<f64>,
    /// the bonus of the longest word that ends at a node
    hit: Vec<f64>,
    /// the characters that carry a word on from a node, ascending
    ahead: Vec<Vec<u16>>,
    /// words left out, each with the characters the model never writes
    pub left_out: Vec<(String, String)>,
    /// words taken, as the model writes them
    pub words: Vec<String>,
    /// the bonus a path gets for each of `words`: its score times its characters
    pub bonus: Vec<f64>,
}

/// Unicode punctuation, symbols and separators (general categories P, S, Z), as far as the
/// standard library can tell: not a letter, a digit, a combining mark or a control or format
/// character.
fn is_separator(c: char) -> bool {
    if c.is_alphanumeric() || c.is_control() || unicode_normalization::char::is_combining_mark(c) {
        return false;
    }
    !matches!(c, '\u{00AD}' | '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2064}' | '\u{FEFF}')
}

impl WordBoost {
    /// `words`: each with its score a character (`SCORE` unless you have a reason). The model
    /// writes English in lower case, numbers as words, and no punctuation: punctuation in a
    /// boost word reads as a space ("Wi-Fi" as "wi fi"), and a word with characters the model
    /// never writes, such as digits, is left out (`left_out` says which).
    pub fn new(words: &[(String, f64)], chars: &[String]) -> Self {
        let ids: HashMap<char, u16> = chars
            .iter()
            .enumerate()
            .filter(|(i, c)| *i > 1 && c.chars().count() == 1)
            .map(|(i, c)| (c.chars().next().unwrap(), i as u16))
            .collect();
        // each word once (its last score), the higher scores first, else in the order given
        let mut uniq: Vec<(String, f64)> = Vec::new();
        for (w, sc) in words {
            match uniq.iter_mut().find(|(u, _)| u == w) {
                Some(u) => u.1 = *sc,
                None => uniq.push((w.clone(), *sc)),
            }
        }
        uniq.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut b = WordBoost { next: vec![HashMap::new()], fail: vec![0], gain: vec![0.0], hit: Vec::new(), ahead: Vec::new(), left_out: Vec::new(), words: Vec::new(), bonus: Vec::new() };
        let mut won = vec![0f64];
        for (w, sc) in &uniq {
            let spaced: String = w.to_lowercase().chars().map(|c| if !ids.contains_key(&c) && is_separator(c) { ' ' } else { c }).collect();
            let t = spaced.split_whitespace().collect::<Vec<_>>().join(" ");
            let mut bad: Vec<char> = t.chars().filter(|c| !ids.contains_key(c)).collect();
            bad.sort_unstable();
            bad.dedup();
            if !bad.is_empty() || t.is_empty() {
                b.left_out.push((w.clone(), bad.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(" ")));
                continue;
            }
            let mut s = 0usize;
            let n = t.chars().count();
            for c in t.chars() {
                let id = ids[&c];
                s = match b.next[s].get(&id) {
                    Some(v) => *v as usize,
                    None => {
                        let v = b.next.len();
                        b.next[s].insert(id, v as u32);
                        b.next.push(HashMap::new());
                        b.fail.push(0);
                        b.gain.push(b.gain[s] + sc);
                        won.push(0.0);
                        v
                    }
                };
            }
            won[s] = won[s].max(sc * n as f64);
            b.words.push(t);
            b.bonus.push(sc * n as f64);
        }
        // breadth first from the root's children: a node's fail link is set before its children's
        let mut order: Vec<usize> = b.next[0].values().map(|v| *v as usize).collect();
        let mut i = 0;
        while i < order.len() {
            let u = order[i];
            i += 1;
            let kids: Vec<(u16, u32)> = b.next[u].iter().map(|(c, v)| (*c, *v)).collect();
            for (c, v) in kids {
                let mut f = b.fail[u] as usize;
                while f != 0 && !b.next[f].contains_key(&c) {
                    f = b.fail[f] as usize;
                }
                b.fail[v as usize] = b.next[f].get(&c).copied().unwrap_or(0);
                order.push(v as usize);
            }
        }
        b.hit = vec![0.0; b.next.len()];
        b.ahead = vec![Vec::new(); b.next.len()];
        b.ahead[0] = b.next[0].keys().copied().collect();
        b.ahead[0].sort_unstable();
        for v in order {
            let f = b.fail[v] as usize;
            b.hit[v] = if won[v] != 0.0 { won[v] } else { b.hit[f] };
            let mut a: Vec<u16> = b.next[v].keys().copied().chain(b.ahead[f].iter().copied()).collect();
            a.sort_unstable();
            a.dedup();
            b.ahead[v] = a;
        }
        b
    }

    /// A list of words, each character worth `score`.
    pub fn from_list<S: AsRef<str>>(words: &[S], score: f64, chars: &[String]) -> Self {
        let w: Vec<(String, f64)> = words.iter().map(|s| (s.as_ref().to_string(), score)).collect();
        Self::new(&w, chars)
    }

    /// No word was taken: the search would only spell the model's own text.
    pub fn is_empty(&self) -> bool {
        self.next.len() == 1
    }

    /// the node after node `s` and character `t`
    fn step(&self, s: usize, t: u16) -> usize {
        let mut u = s;
        while u != 0 && !self.next[u].contains_key(&t) {
            u = self.fail[u] as usize;
        }
        self.next[u].get(&t).copied().unwrap_or(0) as usize
    }
}

struct Hyp {
    node: usize,
    /// the character at the last place (-1 before the first)
    last: i32,
    logp: f64,
    bonus: f64,
    /// the characters at the places that are not settled yet
    tail: Vec<u16>,
}

/// The best path through the places as they come: `extend` with more places, `path` the
/// character at each place so far. A path's score is its log probability plus the bonus of each
/// boost word it writes; while a word is half written, the half counts, so the path survives the
/// beam until the word is done or broken.
pub struct Search {
    boost: std::sync::Arc<WordBoost>,
    beam: usize,
    fixed: Vec<u16>,
    hyps: Vec<Hyp>,
    lp: Vec<f32>,
}

impl Search {
    pub fn new(boost: std::sync::Arc<WordBoost>) -> Self {
        Search { boost, beam: BEAM, fixed: Vec::new(), hyps: vec![Hyp { node: 0, last: -1, logp: 0.0, bonus: 0.0, tail: Vec::new() }], lp: Vec::new() }
    }

    /// One more place: its character logits.
    pub fn extend(&mut self, logits: &[f32]) {
        let b = &*self.boost;
        // log-softmax
        let mx = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let lse = mx + logits.iter().map(|v| (v - mx).exp()).sum::<f32>().ln();
        self.lp.clear();
        self.lp.extend(logits.iter().map(|v| v - lse));
        let row = &self.lp;
        let rmax = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut ok: Vec<u16> = (0..row.len()).filter(|i| row[*i] >= rmax - NEAR).map(|i| i as u16).collect();
        ok.sort_by(|a, b| row[*b as usize].partial_cmp(&row[*a as usize]).unwrap_or(std::cmp::Ordering::Equal));
        let top = &ok[..ok.len().min(self.beam)];
        let mut more: Vec<u16> = ok[top.len()..].to_vec();
        more.sort_unstable();
        let mut new: Vec<Hyp> = Vec::new();
        let mut at: HashMap<(usize, u16), usize> = HashMap::new();
        for h in &self.hyps {
            let extra = b.ahead[h.node].iter().copied().filter(|t| more.binary_search(t).is_ok());
            for t in top.iter().copied().chain(extra) {
                let v = row[t as usize] as f64;
                // a repeat or nothing: no new character (CTC)
                let (node, bonus) = if t as i32 == h.last || t < 2 {
                    (h.node, h.bonus)
                } else {
                    let n = b.step(h.node, t);
                    (n, h.bonus + b.hit[n])
                };
                let total = h.logp + v + bonus;
                match at.get(&(node, t)) {
                    Some(&i) => {
                        if total > new[i].logp + new[i].bonus {
                            let mut tail = h.tail.clone();
                            tail.push(t);
                            new[i] = Hyp { node, last: t as i32, logp: h.logp + v, bonus, tail };
                        }
                    }
                    None => {
                        let mut tail = h.tail.clone();
                        tail.push(t);
                        at.insert((node, t), new.len());
                        new.push(Hyp { node, last: t as i32, logp: h.logp + v, bonus, tail });
                    }
                }
            }
        }
        // the beam is ranked with the half-written word's bonus; the best finished path stays in
        let mut ranked: Vec<usize> = (0..new.len()).collect();
        let key = |i: usize| new[i].logp + new[i].bonus + b.gain[new[i].node];
        ranked.sort_by(|x, y| key(*y).partial_cmp(&key(*x)).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(self.beam);
        let mut best = 0;
        for i in 1..new.len() {
            if new[i].logp + new[i].bonus > new[best].logp + new[best].bonus {
                best = i;
            }
        }
        if !ranked.contains(&best) {
            ranked.push(best);
        }
        let mut slots: Vec<Option<Hyp>> = new.into_iter().map(Some).collect();
        self.hyps = ranked.into_iter().map(|i| slots[i].take().expect("a path is kept once")).collect();
        // what every path agrees on is settled
        if self.hyps.len() == 1 || self.hyps[0].tail.len() > 64 {
            let first = &self.hyps[0].tail;
            let mut n = 0;
            while n < first.len() && self.hyps[1..].iter().all(|h| h.tail[n] == first[n]) {
                n += 1;
            }
            if n > 0 {
                self.fixed.extend_from_slice(&self.hyps[0].tail[..n]);
                for h in self.hyps.iter_mut() {
                    h.tail.drain(..n);
                }
            }
        }
    }

    /// Places whose character can no longer change.
    pub fn settled(&self) -> usize {
        self.fixed.len()
    }

    /// The character at each place on the best path, a half-written word given no credit.
    pub fn path(&self) -> Vec<u16> {
        let mut best = &self.hyps[0];
        for h in &self.hyps[1..] {
            if h.logp + h.bonus > best.logp + best.bonus {
                best = h;
            }
        }
        let mut p = self.fixed.clone();
        p.extend_from_slice(&best.tail);
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chars() -> Vec<String> {
        ["<blank>", "<unk>", " ", "'", "a", "b", "c", "d", "w", "i", "f"].iter().map(|s| s.to_string()).collect()
    }

    /// one place: the listed characters at the listed log-odds, the rest far below
    fn place(n: usize, hot: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![-30.0; n];
        for (i, x) in hot {
            v[*i] = *x;
        }
        v
    }

    #[test]
    fn words_are_written_as_the_model_writes_them() {
        let b = WordBoost::from_list(&["Wi-Fi", "cab", "B2B", "  ", "ça"], 2.0, &chars());
        assert_eq!(b.words, vec!["wi fi", "cab"]);
        assert_eq!(b.bonus, vec![10.0, 6.0]);
        let out: Vec<&str> = b.left_out.iter().map(|(w, _)| w.as_str()).collect();
        assert_eq!(out, vec!["B2B", "  ", "ça"]);
        assert_eq!(b.left_out[0].1, "2");
        assert!(WordBoost::from_list(&["42"], 2.0, &chars()).is_empty());
    }

    #[test]
    fn a_close_word_wins_and_a_far_one_does_not() {
        let c = chars();
        let n = c.len();
        // the model hears "cad": at the third place "d" leads "b" by 3
        let places = vec![place(n, &[(6, 5.0)]), place(n, &[(4, 5.0)]), place(n, &[(7, 4.0), (5, 1.0)])];
        let spell = |words: &[&str]| -> String {
            let mut s = Search::new(std::sync::Arc::new(WordBoost::from_list(words, 2.0, &c)));
            for p in &places {
                s.extend(p);
            }
            s.path().iter().filter(|t| **t > 1).map(|t| c[*t as usize].as_str()).collect()
        };
        assert_eq!(spell(&[]), "cad");
        assert_eq!(spell(&["cab"]), "cab"); // three characters at 2.0 against a lead of 3
        assert_eq!(spell(&["wi fi"]), "cad");
    }

    #[test]
    fn repeats_and_blanks_write_nothing() {
        let c = chars();
        let n = c.len();
        let mut s = Search::new(std::sync::Arc::new(WordBoost::from_list(&["ab"], 2.0, &c)));
        for p in [place(n, &[(4, 5.0)]), place(n, &[(4, 5.0)]), place(n, &[(0, 5.0)]), place(n, &[(5, 5.0)])] {
            s.extend(&p);
        }
        assert_eq!(s.path(), vec![4, 4, 0, 5]);
        // one path is left after every place here, so everything is settled
        assert_eq!(s.settled(), 4);
    }
}
