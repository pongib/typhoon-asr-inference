//! Cross-script evidence for the keyword verifier (after the reference Python pipeline,
//! see `pipeline.rs`): how close the base-text span a keyword would replace is to the
//! keyword, over spelling variants in both scripts and on a rough sound key.
//!
//! Many correct keywords look wrong to a likelihood test because the base text already says the
//! word in another spelling or script (นุ้ย / Nui, LVMH / แอลวีเอ็มเอช, คาซาน่า / คาซานาห์): the
//! listed form's whole-sentence likelihood is poor although the audio matches. These features let
//! the verifier see that.

/// Lower-case, without whitespace, hyphens, dots and apostrophes.
pub fn norm(t: &str) -> String {
    t.chars().filter(|c| !c.is_whitespace() && !"-.'’".contains(*c)).flat_map(|c| c.to_lowercase()).collect()
}

const MARKS: &str = "่้๊๋็ํ";

fn merge_sound(c: char) -> char {
    match c {
        'ร' | 'ฬ' | 'ฦ' | 'ฤ' => 'ล',
        'ศ' | 'ษ' | 'ซ' => 'ส',
        'ฎ' => 'ด',
        'ฏ' => 'ต',
        'ฑ' | 'ฒ' | 'ธ' => 'ท',
        'ฐ' => 'ถ',
        'ณ' => 'น',
        'ภ' => 'พ',
        'ฆ' | 'ฅ' => 'ค',
        'ฌ' => 'ช',
        'ญ' => 'ย',
        c => c,
    }
}

fn is_thai_consonant(c: char) -> bool {
    ('ก'..='ฮ').contains(&c)
}

/// Rough sound key of a Thai string: karan-silenced letters and tone marks dropped, same-sound
/// consonants merged.
pub fn phon(s: &str) -> String {
    let cs: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(cs.len());
    let mut i = 0;
    while i < cs.len() {
        // [consonant][ิ|ุ]?์  -> dropped
        if is_thai_consonant(cs[i]) {
            let mut j = i + 1;
            if j < cs.len() && (cs[j] == 'ิ' || cs[j] == 'ุ') {
                j += 1;
            }
            if j < cs.len() && cs[j] == '์' {
                i = j + 1;
                continue;
            }
        }
        if !MARKS.contains(cs[i]) {
            out.push(merge_sound(cs[i]));
        }
        i += 1;
    }
    out
}

/// Levenshtein distance on characters.
pub fn lev(a: &[char], b: &[char]) -> usize {
    crate::transplant::edit_distance(a, b)
}

/// `1 - distance / max(len)` (1 for two empty strings).
pub fn similarity(a: &str, b: &str) -> f32 {
    let (x, y): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let m = x.len().max(y.len());
    if m == 0 {
        return 1.0;
    }
    1.0 - lev(&x, &y) as f32 / m as f32
}

/// `rapidfuzz.fuzz.partial_ratio(a, b) / 100`: the best normalised InDel similarity
/// (`2 * LCS / (len + len)`) between the shorter string and a window of the longer one - every
/// window of the shorter string's length, and the shorter windows at both ends. 0 when either
/// string is empty. Windows are skipped exactly where rapidfuzz skips them (a full or leading
/// window whose last character, or a trailing window whose first character, does not occur in the
/// shorter string), so the value is rapidfuzz's.
pub fn partial_ratio(a: &str, b: &str) -> f32 {
    let x: Vec<char> = a.chars().collect();
    let y: Vec<char> = b.chars().collect();
    if x.is_empty() || y.is_empty() {
        return 0.0;
    }
    let (short, long) = if x.len() <= y.len() { (&x, &y) } else { (&y, &x) };
    let mut best = partial_ratio_impl(short, long);
    if best < 1.0 && x.len() == y.len() {
        best = best.max(partial_ratio_impl(long, short));
    }
    best
}

fn partial_ratio_impl(s1: &[char], s2: &[char]) -> f32 {
    let (len1, len2) = (s1.len(), s2.len());
    // one bit per position of s1 for every character (bit-parallel LCS; a needle of more than 64
    // characters falls back to the table)
    let mut masks: Vec<(char, u64)> = Vec::new();
    if len1 <= 64 {
        for (i, &c) in s1.iter().enumerate() {
            match masks.iter_mut().find(|(m, _)| *m == c) {
                Some((_, bits)) => *bits |= 1u64 << i,
                None => masks.push((c, 1u64 << i)),
            }
        }
    }
    let mask_of = |c: char| masks.iter().find(|(m, _)| *m == c).map_or(0u64, |(_, b)| *b);
    let has = |c: char| if len1 <= 64 { mask_of(c) != 0 } else { s1.contains(&c) };
    let lcs = |w: &[char]| -> usize {
        if len1 <= 64 {
            let mut v = !0u64;
            for &c in w {
                let u = v & mask_of(c);
                v = v.wrapping_add(u) | v.wrapping_sub(u);
            }
            let low = if len1 == 64 { !0u64 } else { (1u64 << len1) - 1 };
            (!v & low).count_ones() as usize
        } else {
            let mut prev = vec![0usize; w.len() + 1];
            let mut cur = vec![0usize; w.len() + 1];
            for &c in s1 {
                for (j, &d) in w.iter().enumerate() {
                    cur[j + 1] = if c == d { prev[j] + 1 } else { prev[j + 1].max(cur[j]) };
                }
                std::mem::swap(&mut prev, &mut cur);
            }
            prev[w.len()]
        }
    };
    let ratio = |w: &[char]| 2.0 * lcs(w) as f32 / (len1 + w.len()) as f32;
    let mut best = 0.0f32;
    for i in 1..len1 {
        if has(s2[i - 1]) {
            best = best.max(ratio(&s2[..i]));
        }
    }
    for i in 0..len2 - len1 {
        if has(s2[i + len1 - 1]) {
            best = best.max(ratio(&s2[i..i + len1]));
        }
    }
    for i in len2 - len1..len2 {
        if has(s2[i]) {
            best = best.max(ratio(&s2[i..]));
        }
    }
    best
}

/// The part of `base` the splice replaced: the smallest span covering every non-equal opcode of
/// the character alignment (empty when nothing changed).
pub fn span_of(base: &[char], edited: &[char]) -> String {
    // alignment of base onto edited; a base char without a partner or with a different partner
    // is part of the change, and so is the stretch between the first and the last such char
    let al = crate::transplant::align(base, edited);
    let mut lo = usize::MAX;
    let mut hi = 0usize;
    let mut prev: Option<usize> = None;
    for (i, a) in al.iter().enumerate() {
        let changed = match a {
            None => true,
            Some(j) => base[i] != edited[*j] || prev.map_or(false, |p| *j != p + 1),
        };
        if let Some(j) = a {
            prev = Some(*j);
        }
        if changed {
            lo = lo.min(i);
            hi = hi.max(i + 1);
        }
    }
    // an insertion between two unchanged characters leaves no base char changed; report nothing
    if lo == usize::MAX {
        return String::new();
    }
    base[lo..hi].iter().collect()
}

/// Spelling variants of a string: itself plus the Thai aliases of its Latin words, normalised.
pub struct Variants<'a> {
    alias_fn: &'a dyn Fn(&str) -> Vec<String>,
    memo: std::cell::RefCell<std::collections::HashMap<String, Vec<String>>>,
}

impl<'a> Variants<'a> {
    pub fn new(alias_fn: &'a dyn Fn(&str) -> Vec<String>) -> Self {
        Variants { alias_fn, memo: Default::default() }
    }

    pub fn of(&self, s: &str) -> Vec<String> {
        if let Some(v) = self.memo.borrow().get(s) {
            return v.clone();
        }
        let mut v = vec![s.to_string()];
        if crate::translit::has_latin(s) {
            v.extend((self.alias_fn)(s));
        }
        let mut seen = std::collections::HashSet::new();
        let out: Vec<String> = v.iter().map(|x| norm(x)).filter(|x| !x.is_empty() && seen.insert(x.clone())).collect();
        self.memo.borrow_mut().insert(s.to_string(), out.clone());
        out
    }
}

/// Best similarity between the sound keys of the variants of `kw` and of `seg` (0 for a blank segment).
pub fn sound_similarity(v: &Variants, kw: &str, seg: &str) -> f32 {
    if seg.trim().is_empty() {
        return 0.0;
    }
    let a: Vec<String> = v.of(kw).iter().map(|x| phon(x)).collect();
    let b: Vec<String> = v.of(seg).iter().map(|x| phon(x)).collect();
    let mut best = 0.0f32;
    for x in &a {
        for y in &b {
            if x.is_empty() && y.is_empty() {
                continue;
            }
            best = best.max(similarity(x, y));
        }
    }
    best
}

/// Raw evidence for one candidate: `kw` spliced into `base` gives `edited`; `ctc_text` is the
/// CTC greedy string.
#[derive(Clone, Debug, Default)]
pub struct Measure {
    pub span: String,
    pub span_lat: bool,
    pub span_len: usize,
    pub in_ctc: bool,
    pub in_base: bool,
    pub sim: f32,
    pub sim_direct: f32,
    pub sim_phon: f32,
}

pub fn measure(v: &Variants, kw: &str, base: &[char], edited: &[char], ctc_text: &str) -> Measure {
    let sp = span_of(base, edited);
    let kv = v.of(kw);
    let base_s: String = base.iter().collect();
    let nb = norm(&base_s);
    let nc = norm(ctc_text);
    let mut m = Measure {
        span_lat: crate::translit::has_latin(&sp),
        span_len: norm(&sp).chars().count(),
        in_ctc: kv.iter().any(|x| nc.contains(x.as_str())),
        in_base: kv.iter().any(|x| nb.contains(x.as_str())),
        span: sp.clone(),
        ..Default::default()
    };
    if !sp.trim().is_empty() {
        let sv = v.of(&sp);
        m.sim = kv.iter().flat_map(|x| sv.iter().map(move |y| similarity(x, y))).fold(0.0, f32::max);
        m.sim_direct = similarity(&norm(kw), &norm(&sp));
        m.sim_phon = sound_similarity(v, kw, &sp);
    }
    m
}

pub const N_EXTRA: usize = 8;

/// The eight features appended to the verifier's base features.
pub fn vector(m: &Measure, lat: bool, k: usize) -> [f32; N_EXTRA] {
    [
        m.sim,
        m.sim_direct,
        m.sim - m.sim_direct,
        (m.span_lat != lat) as u8 as f32,
        m.span_len.min(40) as f32 / k.max(1) as f32,
        m.in_base as u8 as f32,
        m.in_ctc as u8 as f32,
        m.sim_phon,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sound_key_merges_and_drops() {
        assert_eq!(phon("สแตนลีย์"), "สแตนลี");
        assert_eq!(phon("คาซาน่า"), "คาสานา");
        assert_eq!(phon("ศรี"), "สลี");
    }

    /// Reference values from `rapidfuzz.fuzz.partial_ratio` (3.14.6): the cases the windows are for
    /// (inside, at an end, equal lengths, nothing in common), Thai and Latin, and random strings.
    #[test]
    fn partial_ratio_is_rapidfuzz_s() {
        let cases: &[(&str, &str, f32)] = &[
            ("stanley", "hellostanleyครับ", 1.000000),
            ("stanley", "hellostarleyครับ", 0.857143),
            ("abcd", "xxabdxx", 0.750000),
            ("กขค", "zzzzzz", 0.000000),
            ("ฉะเชิงเทรา", "ผมย้ายไปอยู่ฉเชิงเซาแล้วครับ", 0.700000),
            ("linux", "เครื่องนี้ใช้ลีนุกซ์ครับ", 0.000000),
            ("ลีนุกซ์", "เครื่องนี้ใช้ลินุกซ์ครับ", 0.857143),
            ("lvmh", "แอลวีเอ็มเอช", 0.000000),
            ("abc", "abc", 1.000000),
            ("abc", "abd", 0.800000),
            ("abcdef", "abc", 1.000000),
            ("aaaa", "aaab", 0.857143),
            ("สวัสดี", "สวัสดีครับผม", 1.000000),
            ("กรุงเทพมหานคร", "ไปกรุงเทพ", 0.875000),
            ("x", "abcxdef", 1.000000),
            ("xy", "yx", 0.666667),
            ("abab", "baba", 0.857143),
            ("typhoon", "ไต้ฝุ่นtyphon asr", 0.857143),
            ("สิบเอ็ดชั่วโมง", "ใช้เวลาสิบเอ็ดชั่วโมงครึ่ง", 1.000000),
            ("สิบเอ็ดชั่วโมง", "ใช้เวลาสิบเอ็ดโมงครึ่ง", 0.714286),
            ("siliconvalley", "ซิลิคอนวัลเลย์", 0.000000),
            ("a", "b", 0.000000),
            ("ab", "a", 1.000000),
            ("cงabbค", "aกabงงbกbงabกaงaกac", 0.500000),
            ("งcbขc", "กคbb", 0.285714),
            ("ก", "งคจจคขกcกbขจคจขb", 1.000000),
            ("งc", "cจงabคคคจจb", 0.666667),
            ("ขจ", "baขจขงคaจคcbจaกขcกงงจbc", 1.000000),
            ("งขcงขงคง", "cbccกกaจ", 0.222222),
            ("ขขa", "งคคca", 0.500000),
            ("งงงงbจงa", "bกจcbคa", 0.545455),
            ("ac", "bคabกงcขคคจbbจจจจข", 0.500000),
            ("cb", "คขจcaกคcaขbขคcคกคกกกงกกจ", 0.500000),
            ("aaขจขก", "คจคคbกbกจกคกจaจคbbงกจcง", 0.333333),
            ("bงจงbc", "cacจcจ", 0.444444),
            ("ccaabc", "กกaขกขกคขงcaคจ", 0.400000),
            ("งccaจcacc", "จbaคจ", 0.400000),
            ("aก", "ขabจabจ", 0.500000),
            ("กขจจกข", "กจcงbงจคbกงbกขbcคc", 0.500000),
            ("cจกbง", "cกcงงคงกคคbคaคจจ", 0.666667),
            ("ง", "ขbbกbbขขacข", 0.000000),
            ("งขง", "จคbขa", 0.400000),
            ("งbข", "b", 1.000000),
            ("bกbขb", "aคงขcaกbcขacกขข", 0.600000),
            ("กขจcขคaขa", "a", 1.000000),
            ("กจกจbงจงข", "กกคกcงคacabขงcabงขกขaจc", 0.444444),
            ("ขจa", "คคคกaขกคc", 0.333333),
            ("ค", "bจขกกabขbcงaง", 0.000000),
        ];
        for (a, b, want) in cases {
            let got = partial_ratio(a, b);
            assert!((got - want).abs() < 1e-5, "{a:?} / {b:?}: {got} != {want}");
        }
        assert_eq!(partial_ratio("", "abc"), 0.0);
        assert_eq!(partial_ratio("abc", ""), 0.0);
        // a needle longer than 64 characters takes the table instead of the bit vector: same values
        let long: &[(&str, &str, f32)] = &[
            ("คงคคงจdcงคฉจcbคecbงฉaจขคฉจฉcจaงbaaddจaคกคจdงdฉeคaฉbคฉeขงbeกdงeabจ", "dbaaคคcฉงdคงdcขฉขคงaคคงขdcงคฉจcbคecbงฉaจขคeฉจcจaงbaaddจbaกคจงdฉeคaฉbคeขงbeกdงeabจbขขdaeจeadcขจฉจbacdคeaจกeขbbbdจฉdaจกกจคcจคจcขcฉcedจddcฉงdฉข", 0.923077),
            ("คจbขabbaงedขeขจคeงcbcdคงฉจจbeddabeขคdaaceกงจcbกcคกฉงจcจaaคกeaaจฉbคbeกc", "ขจคคคงbงงaคbจbขacbbadขeขขคeงcbcdคงฉจจbeddabeขคdaaceกงbcbกcจกฉงจจaaคกกaaจฉabคbeกceจbคadbคจฉ", 0.900000),
            ("คeaกecฉจdงcกฉคคdกขฉedฉขddขdจกdccคกabecbคคedขขฉงคฉกจคกbaeจaฉeจกeฉจaฉcขคdaedcaฉbคb", "คงaกcฉจdงcกขคคdกคฉedฉขdddaจกdกcคกabecbคคedขขฉงฉกจคกdbaeจaฉeจกcฉจaฉccฉขคdงaedcaฉbคb", 0.887500),
            ("งจฉงกคกฉdbฉbddขbeงกeaกงbaคกงขeคadbขacงกฉcคcงงฉคคจbdคงงeงฉcงงงeeฉขจdecงงeจคdขงbงaจขaงaงขงจbคbcbงคข", "ขฉงeจฉcคกฉdbฉbdจขจbeงกeกงbจคกงขeคadคdbขacงกฉcคกcคงฉคคจbddงงeงฉcงงceeฉขจdbcงงeจคdขงbงaจขaงaงขขงจคbcbงคขขงจcงdฉงฉdงdงจจcdฉกcกจกdddbcdcbeขbขขงcdขฉฉabdจฉกกbงฉกงฉdbคbaaงจงจคcdcbdcceฉbจacฉคbbกขคขงกขdจกaฉadc", 0.876289),
        ];
        for (a, b, want) in long {
            assert!(a.chars().count() > 64);
            let got = partial_ratio(a, b);
            assert!((got - want).abs() < 1e-5, "long needle: {got} != {want}");
        }
    }

    #[test]
    fn similarity_and_span() {
        assert!((similarity("abc", "abc") - 1.0).abs() < 1e-6);
        assert!((similarity("abc", "abd") - 2.0 / 3.0).abs() < 1e-6);
        let base: Vec<char> = "ไปที่สตาร์ลีครับ".chars().collect();
        let edited: Vec<char> = "ไปที่Stanleyครับ".chars().collect();
        assert_eq!(span_of(&base, &edited), "สตาร์ลี");
        let f = |s: &str| crate::translit::aliases(s, 4);
        let v = Variants::new(&f);
        let s = sound_similarity(&v, "Stanley", "สตาร์ลี");
        assert!(s > 0.15, "{s}"); // the rule alias สทันเล is a rough fit
        let g = |_: &str| vec!["สแตนลี".to_string()];
        let v2 = Variants::new(&g);
        let s2 = sound_similarity(&v2, "Stanley", "สตาร์ลี");
        assert!(s2 > 0.6, "{s2}"); // with the learned alias (the reference pipeline's own example gives 0.67)
    }
}
