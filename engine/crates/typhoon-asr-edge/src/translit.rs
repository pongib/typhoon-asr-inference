//! Rule-based Latin -> Thai aliases for keyword entries (after the rules of the reference
//! Python pipeline, see `pipeline.rs`). A name written in Latin script is usually said in Thai, and the
//! acoustic model then emits Thai characters; an alias only needs to land *near* that spelling
//! (the spotter tolerates a skipped character) and the listed spelling is what gets written, so
//! alias spelling never reaches the output. The learned transliterator (`translit_nn`) gives the
//! better spellings; these rules cover spelled-out acronyms (LVMH -> แอลวีเอ็มเอช) and digits.

use std::sync::OnceLock;

const LETTER: [(&str, &str); 26] = [
    ("a", "เอ"), ("b", "บี"), ("c", "ซี"), ("d", "ดี"), ("e", "อี"), ("f", "เอฟ"), ("g", "จี"), ("h", "เอช"), ("i", "ไอ"), ("j", "เจ"),
    ("k", "เค"), ("l", "แอล"), ("m", "เอ็ม"), ("n", "เอ็น"), ("o", "โอ"), ("p", "พี"), ("q", "คิว"), ("r", "อาร์"), ("s", "เอส"), ("t", "ที"),
    ("u", "ยู"), ("v", "วี"), ("w", "ดับเบิลยู"), ("x", "เอ็กซ์"), ("y", "วาย"), ("z", "แซด"),
];
const DIGIT: [&str; 10] = ["ศูนย์", "หนึ่ง", "สอง", "สาม", "สี่", "ห้า", "หก", "เจ็ด", "แปด", "เก้า"];
// onset consonants, longest first
const ONSET: &[(&str, &str)] = &[
    ("sch", "ช"), ("sh", "ช"), ("ch", "ช"), ("th", "ท"), ("ph", "ฟ"), ("wh", "ว"), ("kn", "น"), ("kh", "ค"), ("wr", "ร"), ("qu", "คว"), ("ck", "ค"), ("gh", "ก"),
    ("b", "บ"), ("c", "ค"), ("d", "ด"), ("f", "ฟ"), ("g", "ก"), ("h", "ฮ"), ("j", "จ"), ("k", "ค"), ("l", "ล"), ("m", "ม"), ("n", "น"), ("p", "พ"),
    ("q", "ค"), ("r", "ร"), ("s", "ส"), ("t", "ท"), ("v", "ว"), ("w", "ว"), ("x", "ซ"), ("y", "ย"), ("z", "ซ"),
];
// coda consonants
const CODA: &[(&str, &str)] = &[
    ("ck", "ก"), ("ng", "ง"), ("nk", "งค์"), ("sh", "ช"), ("ch", "ช"), ("th", "ธ"), ("x", "กซ์"), ("b", "บ"), ("c", "ก"), ("d", "ด"), ("f", "ฟ"), ("g", "ก"),
    ("k", "ก"), ("l", "ล"), ("m", "ม"), ("n", "น"), ("p", "ป"), ("r", "ร์"), ("s", "ส"), ("t", "ต"), ("v", "ฟ"), ("z", "ส"),
];
// vowels: (pattern, with-coda form, open form)
const VOWEL: &[(&str, &str, &str)] = &[
    ("ar", "าร์", "าร์"), ("or", "อร์", "อร์"), ("er", "เอร์", "เอร์"), ("ir", "เอร์", "เอร์"), ("ur", "เอร์", "เอร์"), ("ee", "ี", "ี"), ("ea", "ี", "ี"),
    ("oo", "ู", "ู"), ("ou", "า", "าว"), ("ow", "า", "าว"), ("ai", "เ", "เ"), ("ay", "เ", "เ"), ("ei", "เ", "เ"), ("ey", "เ", "เ"), ("oa", "โ", "โ"),
    ("oe", "โ", "โ"), ("au", "อ", "อ"), ("aw", "อ", "อ"), ("oi", "อย", "อย"), ("oy", "อย", "อย"), ("ie", "ี", "ี"), ("ue", "ู", "ู"), ("ui", "ู", "ู"),
    ("eu", "ิว", "ิว"), ("a", "ั", "า"), ("e", "เ็", "เ"), ("i", "ิ", "ิ"), ("o", "อ", "โ"), ("u", "ั", "ู"), ("y", "ี", "ี"),
];
const LEAD: &str = "เแโไใ";

fn letter(c: char) -> &'static str {
    LETTER.iter().find(|(l, _)| l.chars().next() == Some(c)).map_or("", |(_, t)| t)
}

fn digit(c: char) -> &'static str {
    c.to_digit(10).map_or("", |d| DIGIT[d as usize])
}

fn match_at<'a>(s: &str, i: usize, table: impl Iterator<Item = (&'a str, &'a str)>) -> Option<(&'a str, &'a str)> {
    for (pat, val) in table {
        if s[i..].starts_with(pat) {
            return Some((pat, val));
        }
    }
    None
}

fn match_vowel(s: &str, i: usize) -> Option<(&'static str, &'static str, &'static str)> {
    VOWEL.iter().copied().find(|(pat, _, _)| s[i..].starts_with(pat))
}

/// Greedy (onset, vowel, coda) split of a lowercase ASCII word.
fn syllables(word: &str) -> Vec<(&'static str, Option<(&'static str, &'static str)>, &'static str)> {
    let n = word.len();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < n {
        let on = match_at(word, i, ONSET.iter().copied());
        if let Some((p, _)) = on {
            i += p.len();
        }
        let vw = match_vowel(word, i);
        if let Some((p, _, _)) = vw {
            i += p.len();
        }
        let mut coda: Option<(&str, &str)> = None;
        if i < n {
            coda = match_at(word, i, CODA.iter().copied());
            if let Some((cp, _)) = coda {
                let after = i + cp.len();
                // a coda followed by a vowel is the next syllable's onset instead
                if after < n && match_vowel(word, after).is_some() {
                    coda = None;
                }
            }
            if let Some((cp, _)) = coda {
                i += cp.len();
            }
        }
        if on.is_none() && vw.is_none() && coda.is_none() {
            i += word[i..].chars().next().map_or(1, |c| c.len_utf8());
            continue;
        }
        out.push((on.map_or("", |(_, v)| v), vw.map(|(_, c, o)| (c, o)), coda.map_or("", |(_, v)| v)));
    }
    out
}

fn render(syl: &(&str, Option<(&str, &str)>, &str)) -> String {
    let (on, vw, coda) = *syl;
    let on = if on.is_empty() { "อ" } else { on };
    let Some((with_coda, open)) = vw else { return format!("{on}{coda}") };
    let form = if coda.is_empty() { open } else { with_coda };
    let mut s = String::new();
    match form.chars().next() {
        Some(f) if LEAD.contains(f) => {
            s.push(f);
            s.push_str(on);
            s.extend(form.chars().skip(1));
        }
        _ => {
            s.push_str(on);
            s.push_str(form);
        }
    }
    s.push_str(coda);
    s
}

/// Thai spellings of one Latin word (lowercased): the spelled-out letters for a consonant-cluster
/// acronym, then the syllable rendering.
pub fn word_to_thai(w: &str) -> Vec<String> {
    let mut w = w.to_lowercase();
    if w.len() > 2 && w.ends_with('e') && !"aeiou".contains(w.as_bytes()[w.len() - 2] as char) {
        w.pop(); // silent final e: line -> lin
    }
    if !w.is_empty() && w.chars().all(|c| c.is_ascii_digit()) {
        return vec![w.chars().map(digit).collect()];
    }
    if !w.chars().all(|c| c.is_ascii_lowercase()) {
        return vec![w.chars().map(|c| if c.is_ascii_digit() { digit(c) } else { letter(c) }).collect()];
    }
    let mut out: Vec<String> = Vec::new();
    if w.len() <= 4 && !w[1..].chars().any(|c| "aeiou".contains(c)) {
        out.push(w.chars().map(letter).collect());
    }
    out.push(syllables(&w).iter().map(render).collect());
    let mut seen = std::collections::HashSet::new();
    out.into_iter().filter(|s| !s.is_empty() && seen.insert(s.clone())).collect()
}

/// Thai-script aliases of a mixed-script entry (Thai parts kept verbatim; punctuation dropped),
/// at most `max_alias`. Empty for an entry without Latin letters or digits.
pub fn aliases(entry: &str, max_alias: usize) -> Vec<String> {
    if !entry.chars().any(|c| c.is_ascii_alphanumeric()) {
        return Vec::new();
    }
    let mut variants: Vec<String> = vec![String::new()];
    for part in parts(entry) {
        let opts: Vec<String> = if part.chars().all(|c| c.is_ascii_alphabetic()) {
            let mut o = word_to_thai(&part);
            let upper = part.chars().all(|c| c.is_ascii_uppercase());
            if upper && (part.len() <= 3 || !part[1..].chars().any(|c| "AEIOU".contains(c))) {
                let spelled: String = part.to_lowercase().chars().map(letter).collect();
                o.retain(|x| *x != spelled);
                o.insert(0, spelled);
            }
            o
        } else if part.chars().all(|c| c.is_ascii_digit()) {
            vec![part.chars().map(digit).collect()]
        } else {
            vec![String::new()] // Thai text is kept as it is; spaces and punctuation vanish
        };
        let opts = if part.chars().any(|c| !c.is_ascii()) { vec![part.clone()] } else { opts };
        let mut next = Vec::new();
        for v in &variants {
            for o in &opts {
                if next.len() >= max_alias {
                    break;
                }
                next.push(format!("{v}{o}"));
            }
        }
        variants = next;
    }
    let plain: String = entry.chars().filter(|c| !c.is_whitespace()).collect();
    let mut seen = std::collections::HashSet::new();
    variants.into_iter().filter(|v| !v.is_empty() && *v != plain && seen.insert(v.clone())).collect()
}

/// Split into runs: Latin letters, digits, other non-space characters, whitespace.
fn parts(entry: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut kind_prev = 9u8;
    for c in entry.chars() {
        let kind = if c.is_ascii_alphabetic() { 0 } else if c.is_ascii_digit() { 1 } else if c.is_whitespace() { 3 } else { 2 };
        if kind != kind_prev || kind == 2 && !c.is_ascii() && out.last().map_or(true, |s| s.chars().all(|x| x.is_ascii())) {
            out.push(String::new());
        }
        out.last_mut().unwrap().push(c);
        kind_prev = kind;
    }
    out
}

/// Thai abbreviations as they are said: the twelve months (full and short), eras, and a few common
/// ones (company forms, organisations, units). Each entry: (abbreviation, spoken forms).
const THAI_ABBREV: &[(&str, &[&str])] = &[
    ("ม.ค.", &["มกราคม", "มกรา"]), ("ก.พ.", &["กุมภาพันธ์", "กุมภา"]), ("มี.ค.", &["มีนาคม", "มีนา"]), ("เม.ย.", &["เมษายน", "เมษา"]),
    ("พ.ค.", &["พฤษภาคม", "พฤษภา"]), ("มิ.ย.", &["มิถุนายน", "มิถุนา"]), ("ก.ค.", &["กรกฎาคม", "กรกฎา"]), ("ส.ค.", &["สิงหาคม", "สิงหา"]),
    ("ก.ย.", &["กันยายน", "กันยา"]), ("ต.ค.", &["ตุลาคม", "ตุลา"]), ("พ.ย.", &["พฤศจิกายน", "พฤศจิกา"]), ("ธ.ค.", &["ธันวาคม", "ธันวา"]),
    ("พ.ศ.", &["พอศอ", "พุทธศักราช"]), ("ค.ศ.", &["คอศอ", "คริสต์ศักราช"]), ("บมจ.", &["บอมอจอ", "บริษัทมหาชนจำกัด"]),
    ("บจก.", &["บอจอกอ", "บริษัทจำกัด"]), ("จก.", &["จำกัด"]), ("กทม.", &["กอทอมอ", "กรุงเทพมหานคร"]), ("ตร.", &["ตำรวจ"]), ("ร.พ.", &["โรงพยาบาล"]),
    ("รพ.", &["โรงพยาบาล"]), ("อพวช.", &["ออพอวอชอ"]), ("อภ.", &["ออภอ"]), ("ชม.", &["ชั่วโมง"]), ("น.", &["นาฬิกา"]),
];

/// Spoken forms of the abbreviations inside an entry (`ก.พ.` -> `กุมภาพันธ์`, `กุมภา`), each
/// abbreviation replaced in turn; the first spoken form of every abbreviation, then the second.
pub fn thai_abbrev_aliases(entry: &str) -> Vec<String> {
    if !entry.contains('.') {
        return Vec::new();
    }
    let mut out: Vec<String> = Vec::new();
    for variant in 0..2 {
        let mut s = entry.to_string();
        let mut changed = false;
        // longest abbreviations first so ร.พ. is not read as a lone น.
        let mut table: Vec<&(&str, &[&str])> = THAI_ABBREV.iter().collect();
        table.sort_by_key(|(a, _)| std::cmp::Reverse(a.chars().count()));
        for (abbr, forms) in table {
            if s.contains(abbr) {
                let f = forms.get(variant).or(forms.first()).unwrap();
                s = s.replace(abbr, f);
                changed = true;
            }
        }
        if changed && !out.contains(&s) {
            out.push(s);
        }
    }
    out
}

/// `true` when the entry has Latin letters (the alias route applies).
pub fn has_latin(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic())
}

#[allow(dead_code)]
fn _once() -> &'static OnceLock<()> {
    static O: OnceLock<()> = OnceLock::new();
    &O
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What the Python original gives for entries of this shape (compared when the table was
    /// ported): every abbreviation replaced by its first spoken form, then by its second.
    #[test]
    fn abbreviations_are_spoken() {
        assert_eq!(thai_abbrev_aliases("ยี่สิบเอ็ด กันยา พ.ศ. สองห้าเจ็ดศูนย์"), vec!["ยี่สิบเอ็ด กันยา พอศอ สองห้าเจ็ดศูนย์", "ยี่สิบเอ็ด กันยา พุทธศักราช สองห้าเจ็ดศูนย์"]);
        assert_eq!(thai_abbrev_aliases("ก.พ."), vec!["กุมภาพันธ์", "กุมภา"]);
        assert!(thai_abbrev_aliases("ฉะเชิงเทรา").is_empty()); // no abbreviation, no alias
    }

    /// Reference outputs of the Python original. The last case is where this port differs on
    /// purpose: it keeps the Thai parts of a mixed entry, the original drops them.
    #[test]
    fn matches_the_python_rules() {
        let cases: &[(&str, &[&str])] = &[
            ("DNS SERVER", &["ดีเอ็นเอสเสอร์เวอร์", "ดนสเสอร์เวอร์"]),
            ("Warorot", &["วาร์ออร์ออต"]),
            ("Grab", &["กรับ"]),
            ("Khlong Toei", &["คลองโทอิ"]),
            ("Line", &["ลิน"]),
            ("Stanley", &["สทันเล"]),
            ("LVMH", &["แอลวีเอ็มเอช", "ลฟมฮ"]),
            ("Tbilisi", &["ทบิลิสิ"]),
            ("Silicon Valley", &["สิลิคอนวัลเล"]),
            ("PDF Reader", &["พีดีเอฟรีเดอร์", "พดฟรีเดอร์"]),
            ("Chatuchak", &["ชาทูชัก"]),
            ("Pomelo", &["โพเมโล"]),
            ("B-LAB500P", &["บีแอลเอบีห้าศูนย์ศูนย์พี", "บีแอลเอบีห้าศูนย์ศูนย์พ", "บีลับห้าศูนย์ศูนย์พี", "บีลับห้าศูนย์ศูนย์พ"]),
        ];
        for (e, want) in cases {
            assert_eq!(aliases(e, 4), want.iter().map(|s| s.to_string()).collect::<Vec<_>>(), "{e}");
        }
        assert!(aliases("ฉะเชิงเทรา", 4).is_empty());
        let mixed = aliases("อาคาร B ขีด LAB", 4);
        assert_eq!(mixed[0], "อาคารบีขีดแอลเอบี", "{mixed:?}");
    }
}
