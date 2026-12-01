"""Thai CER helpers shared by the NeMo baseline harness and the Rust engine eval.

Views reported for every dataset:
  cer_raw         micro (corpus) CER after NFC + whitespace collapse only (a naive `jiwer.cer`).
  cer_norm        micro CER after NFC + sara-am unification (U+0E4D U+0E32 -> U+0E33) + dropping all
                  whitespace, punctuation and symbols + lowercase.
  cer_macro       mean of the per-utterance CER (same normalisation as cer_norm): the "macro CER"
                  convention some model cards report.
  cer_macro_sp    macro CER with spaces stripped only (NFC, no punctuation/case handling), to show
                  how much the two normalisations differ.
"""
import re
import statistics
import unicodedata

try:  # C implementation when it is installed (the NeMo venv has it)
    import editdistance

    _edit_distance = editdistance.eval
except ImportError:  # pure-Python fallback, so report.py runs anywhere

    def _edit_distance(a: str, b: str) -> int:
        """Levenshtein distance, bit-parallel (Myers 1999 / Hyyro 2003) on Python integers."""
        if len(a) < len(b):
            a, b = b, a
        m = len(b)
        if m == 0:
            return len(a)
        peq = {}
        for i, ch in enumerate(b):
            peq[ch] = peq.get(ch, 0) | (1 << i)
        mask = (1 << m) - 1
        last = 1 << (m - 1)
        pv, mv, score = mask, 0, m
        for ch in a:
            eq = peq.get(ch, 0)
            xv = eq | mv
            xh = (((eq & pv) + pv) ^ pv) | eq
            ph = mv | ~(xh | pv)
            mh = pv & xh
            if ph & last:
                score += 1
            elif mh & last:
                score -= 1
            ph = ((ph << 1) | 1) & mask
            mh = (mh << 1) & mask
            pv = (mh | ~(xv | ph)) & mask
            mv = ph & xv
        return score

_WS = re.compile(r"\s+")


def norm_raw(s: str) -> str:
    s = unicodedata.normalize("NFC", s or "")
    return _WS.sub(" ", s).strip()


def norm_spaces(s: str) -> str:
    """NFC + sara-am unification + drop whitespace only."""
    s = unicodedata.normalize("NFC", s or "").replace("ํา", "ำ")
    return "".join(ch for ch in s if not ch.isspace())


def norm_strict(s: str) -> str:
    s = norm_raw(s).lower()
    s = s.replace("ํา", "ำ")  # nikhahit + sara aa -> sara am
    out = []
    for ch in s:
        cat = unicodedata.category(ch)
        if ch.isspace() or cat[0] in ("P", "S", "Z", "C"):
            continue
        out.append(ch)
    return "".join(out)


def cer_pair(ref: str, hyp: str):
    """Return (edit_distance, ref_len) for a single pair (already normalized)."""
    return _edit_distance(ref, hyp), len(ref)


def corpus_cer(refs, hyps, normalizer):
    ed = n = 0
    for r, h in zip(refs, hyps):
        rr, hh = normalizer(r), normalizer(h)
        e, l = cer_pair(rr, hh)
        ed += e
        n += l
    return ed / max(n, 1), ed, n


def macro_cer(refs, hyps, normalizer):
    per = []
    for r, h in zip(refs, hyps):
        rr, hh = normalizer(r), normalizer(h)
        if not rr:
            continue
        e, l = cer_pair(rr, hh)
        per.append(e / l)
    return (statistics.fmean(per) if per else 0.0), per


def both_cers(refs, hyps):
    raw = corpus_cer(refs, hyps, norm_raw)
    strict = corpus_cer(refs, hyps, norm_strict)
    macro, _ = macro_cer(refs, hyps, norm_strict)
    macro_sp, _ = macro_cer(refs, hyps, norm_spaces)
    return {
        "cer_raw": raw[0], "edits_raw": raw[1], "ref_chars_raw": raw[2],
        "cer_norm": strict[0], "edits_norm": strict[1], "ref_chars_norm": strict[2],
        "cer_macro": macro, "cer_macro_sp": macro_sp,
    }
