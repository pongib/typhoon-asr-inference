//! A live stream over a PoopeyASR checkpoint: the model's own streaming, written from its
//! reference code (`infer.py`, class `Stream`) and checked against it.
//!
//! The stream reads chunks of 640 ms (32 frames of 20 ms). Each chunk goes through the frame
//! encoder twice: when it arrives, and again with the chunk after it, over the stored block
//! inputs of the 12 chunks before. The syllables are cut on the states of that moment (the
//! boundary classifier's stream output), and the syllables heard in a chunk are read together
//! with those after them and the 8 before them; they are final one chunk later. A chunk is read
//! once 50 ms of sound past it have arrived, because the features look that far ahead. The work
//! of a step is bounded, and so is what the stream keeps: the samples, feature rows and states
//! it has passed are dropped (a pause holds its frames until the next syllable ends).
//!
//! ```no_run
//! # use std::path::Path;
//! # use typhoon_asr::poopey::{PoopeyModel, PoopeyStream};
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let model = PoopeyModel::load(Path::new("models/paxa-poopeyasr-50m"))?;
//! let mut stream = PoopeyStream::new(&model);
//! # let microphone: Vec<Vec<f32>> = Vec::new();
//! for piece in microphone {
//!     stream.feed(&piece); // 16 kHz mono, any length
//!     println!("{}", stream.text());
//! }
//! stream.finish();
//! println!("{}", stream.text());
//! # Ok(())
//! # }
//! ```

use super::boost::{Search, WordBoost};
use super::mel::{self, HOP, NFFT, NMEL, SR};
use super::{frame_time, PoopeyModel, Syllable};
use crate::tensor::Mat;
use std::sync::Arc;
use std::time::Instant;

/// chunks of stored block inputs a frame may look back on
pub const BACK: usize = 12;
/// syllables before the new ones that are read again with them
pub const SLOTS: usize = 8;

/// seconds of sound a stream keeps (what `speech_end` listens to, and a second more)
const KEEP_S: usize = 31;

/// What a stream has written so far.
#[derive(Debug, Clone, serde::Serialize, PartialEq)]
pub struct StreamText {
    /// the final text: with boost words, its end may still change (`settled` says how much holds)
    pub text: String,
    pub syllables: Vec<Syllable>,
    /// the first syllables of `syllables` that can no longer change (all of them without boost words)
    pub settled: usize,
}

pub struct PoopeyStream<'m> {
    m: &'m PoopeyModel,
    /// frames a chunk
    ch: usize,
    fixed_peak: Option<f32>,
    /// also read the newest chunk's syllables for `pending` when nothing became final
    want_pending: bool,
    /// samples `buf_off ..` of the stream
    buf: Vec<f32>,
    buf_off: usize,
    total: usize,
    /// raw log-mel rows `rows_off .. have`
    rows: Vec<f32>,
    rows_off: usize,
    have: usize,
    /// the loudest feature value so far: the level the rows are floored against
    peak: f32,
    /// the next chunk to read
    s: usize,
    /// per frame block: its inputs for the final frames of the last `BACK` chunks
    cache: Vec<Mat>,
    /// the chunk of each cached frame
    cc: Vec<usize>,
    /// the front end's outputs (before the position term) for frames `proj_off ..`
    proj: Mat,
    proj_off: usize,
    /// final frame states for frames `st_off .. s * ch`
    states: Vec<f32>,
    st_off: usize,
    /// the frames that end a syllable, in order (those of the newest chunks may still change)
    ends: Vec<usize>,
    done: bool,
    /// the character at every final place, the syllable of each, and every final syllable's frames
    toks: Vec<u16>,
    slots: Vec<u32>,
    spans: Vec<(u32, u32)>,
    search: Option<Search>,
    pending: Vec<Syllable>,
    sc: mel::MelScratch,
    /// chunks read, and the seconds of work they took
    pub reads: usize,
    pub work_s: f64,
}

impl<'m> PoopeyStream<'m> {
    pub fn new(m: &'m PoopeyModel) -> Self {
        let df = m.cfg.df;
        PoopeyStream {
            m,
            ch: m.cfg.chunk_ms / 20,
            fixed_peak: None,
            want_pending: false,
            buf: Vec::new(),
            buf_off: 0,
            total: 0,
            rows: Vec::new(),
            rows_off: 0,
            have: 0,
            peak: -1e9,
            s: 0,
            cache: m.net.fblocks.iter().map(|_| Mat::zeros(0, df)).collect(),
            cc: Vec::new(),
            proj: Mat::zeros(0, df),
            proj_off: 0,
            states: Vec::new(),
            st_off: 0,
            ends: Vec::new(),
            done: false,
            toks: Vec::new(),
            slots: Vec::new(),
            spans: Vec::new(),
            search: None,
            pending: Vec::new(),
            sc: m.mel.scratch(),
            reads: 0,
            work_s: 0.0,
        }
    }

    /// The characters picked with boost words (`boost::WordBoost`). A boost word may replace what
    /// was heard once the stream has heard it whole, so the end of the text can change.
    pub fn with_boost(mut self, boost: Arc<WordBoost>) -> Self {
        self.search = if boost.is_empty() { None } else { Some(Search::new(boost)) };
        self
    }

    /// A fixed level for the features instead of the loudest value so far (log10 power).
    pub fn with_peak(mut self, peak: f32) -> Self {
        self.fixed_peak = Some(peak);
        self
    }

    /// Keep `pending` up to date: the syllables heard after the final ones, on their first
    /// reading. This is not part of the model's reference stream and never changes the final
    /// text; it costs one more reading of the newest syllables in the chunks where nothing
    /// became final.
    pub fn with_pending(mut self, on: bool) -> Self {
        self.want_pending = on;
        self
    }

    /// Seconds of sound a chunk holds.
    pub fn chunk_s(&self) -> f64 {
        self.ch as f64 * 0.02
    }

    /// Seconds of sound fed so far.
    pub fn audio_s(&self) -> f64 {
        self.total as f64 / SR as f64
    }

    pub fn finished(&self) -> bool {
        self.done
    }

    /// Feed 16 kHz mono samples (any number); every chunk whose features are whole is read.
    /// Returns the number of chunks read.
    pub fn feed(&mut self, piece: &[f32]) -> usize {
        assert!(!self.done, "feed after finish");
        self.buf.extend_from_slice(piece);
        self.total += piece.len();
        let mut n = 0;
        loop {
            // chunk s is read once its frames' features are whole: frames up to u1 - 1 look at
            // mel row 2 * u1 + 1
            let u1 = (self.s + 1) * self.ch;
            if (2 * u1 + 1) * HOP + NFFT / 2 > self.total {
                break;
            }
            self.read(self.s, u1, None);
            n += 1;
        }
        if n > 0 {
            self.trim();
        }
        n
    }

    /// The end of the sound: the chunks left are read, the last one as the clip's end.
    pub fn finish(&mut self) {
        if self.done {
            return;
        }
        self.done = true;
        let n = self.total / HOP;
        let olen = if n >= 2 { (n - 1) / 2 + 1 } else { 0 };
        if olen > 0 {
            let chunks = (olen - 1) / self.ch + 1;
            while self.s < chunks {
                let last = self.s == chunks - 1;
                self.read(self.s, ((self.s + 1) * self.ch).min(olen), last.then_some(olen));
            }
        }
        self.pending.clear();
    }

    /// The text made final so far (with boost words: as the search stands).
    pub fn text(&self) -> String {
        self.result().text
    }

    /// The final text with its syllables.
    pub fn result(&self) -> StreamText {
        let path;
        let (toks, settled_places) = match &self.search {
            Some(s) => {
                path = s.path();
                (&path[..], if self.done { path.len() } else { s.settled() })
            }
            None => (&self.toks[..], self.toks.len()),
        };
        let mut out = StreamText { text: String::new(), syllables: Vec::new(), settled: 0 };
        // a syllable holds once every place of it is settled
        let open = self.slots.get(settled_places).copied();
        let mut prev = 0u16;
        let mut cur: Option<u32> = None;
        for (&t, &k) in toks.iter().zip(&self.slots) {
            if t != prev && t > 1 {
                let c = &self.m.cfg.chars[t as usize];
                if cur != Some(k) {
                    let (f0, f1) = self.spans[k as usize];
                    out.syllables.push(Syllable { start: frame_time(f0 as usize), end: frame_time(f1 as usize), text: String::new() });
                    cur = Some(k);
                    if open.is_none_or(|o| k < o) {
                        out.settled = out.syllables.len();
                    }
                }
                out.syllables.last_mut().expect("pushed above").text.push_str(c);
                out.text.push_str(c);
            }
            prev = t;
        }
        out
    }

    /// `result` as the model's reference package gives it: the vowels written before their
    /// consonant moved to the syllable they are spoken in (`tidy`), and once the stream is
    /// finished the last syllable ended where its speech ends (`speech_end`). The text is the
    /// same; `settled` leaves out the last settled syllable while the stream runs, because a
    /// vowel at its end may still move to the next one.
    pub fn result_tidied(&self) -> StreamText {
        use super::recording::{speech_end_at, tidy};
        let mut r = self.result();
        if self.done {
            if let Some(last) = r.syllables.last_mut() {
                last.end = speech_end_at(&self.buf, self.buf_off, last.start, last.end);
            }
        }
        // a tidied syllable holds once the one after it is settled too
        let whole = self.done && r.settled == r.syllables.len();
        let stable = if whole { usize::MAX } else { tidy(&r.syllables[..r.settled]).len().saturating_sub(1) };
        r.syllables = tidy(&r.syllables);
        r.settled = stable.min(r.syllables.len());
        r
    }

    /// The syllables heard after the final ones, on their first reading (`with_pending`); they
    /// are read again, and may come out differently, when they become final.
    pub fn pending(&self) -> &[Syllable] {
        &self.pending
    }

    // ------------------------------------------------------------ the features

    /// sample `i` of the stream as the features see it: reflected before the first sample, and
    /// at the end zeros to whole seconds and then the reflection of that
    fn sample(&self, i: isize) -> f32 {
        let get = |j: usize| -> f32 {
            if j >= self.total {
                return 0.0;
            }
            debug_assert!(j >= self.buf_off, "sample {j} was dropped");
            self.buf[j - self.buf_off]
        };
        if i < 0 {
            return get((-i) as usize);
        }
        let i = i as usize;
        if i < self.total {
            return get(i);
        }
        let padded = self.total.div_ceil(SR) * SR;
        if i < padded {
            0.0
        } else {
            (2 * padded).checked_sub(2 + i).map_or(0.0, get)
        }
    }

    /// compute the raw rows up to `upto` (exclusive) and take them into the peak
    fn mel_upto(&mut self, upto: usize) {
        if upto <= self.have {
            return;
        }
        let m = self.m;
        let mut new = vec![0f32; (upto - self.have) * NMEL];
        let mut sc = std::mem::replace(&mut self.sc, m.mel.scratch());
        for r in self.have..upto {
            let first = (r * HOP) as isize - (NFFT / 2) as isize;
            if first >= self.buf_off as isize && first as usize + NFFT <= self.total {
                let a = first as usize - self.buf_off;
                sc.frame.copy_from_slice(&self.buf[a..a + NFFT]);
            } else {
                for (j, v) in sc.frame.iter_mut().enumerate() {
                    *v = self.sample(first + j as isize);
                }
            }
            m.mel.frame_row(&mut sc, &mut new[(r - self.have) * NMEL..(r - self.have + 1) * NMEL]);
        }
        self.sc = sc;
        if self.fixed_peak.is_none() {
            self.peak = new.iter().copied().fold(self.peak, f32::max);
        }
        self.rows.extend_from_slice(&new);
        self.have = upto;
    }

    /// drop what no later chunk reads
    fn trim(&mut self) {
        // samples: the rows still to come start 200 samples before their centre; the last half
        // minute stays for the end of the last syllable (`result_tidied`)
        let keep = (self.have * HOP).saturating_sub(NFFT / 2).min(self.total.saturating_sub(KEEP_S * SR));
        if keep > self.buf_off + 4 * SR {
            self.buf.drain(..keep - self.buf_off);
            self.buf_off = keep;
        }
        // rows: the next reading's front starts four rows before its first frame
        let keep = (2 * self.s.saturating_sub(1) * self.ch).saturating_sub(4).min(self.have);
        if keep > self.rows_off {
            self.rows.drain(..(keep - self.rows_off) * NMEL);
            self.rows_off = keep;
        }
        // states: from the frame before the chunk that is read again, or from the first of the
        // syllables the next reading takes along, whichever is earlier
        let df = self.m.cfg.df;
        let again = self.s.saturating_sub(1) * self.ch;
        let a = self.ends.partition_point(|e| e + 1 < again);
        let s0 = a.saturating_sub(SLOTS);
        let f0 = if s0 > 0 { self.ends[s0 - 1] + 1 } else { 0 };
        let keep = f0.min(again.saturating_sub(1));
        if keep > self.st_off {
            self.states.drain(..(keep - self.st_off) * df);
            self.st_off = keep;
        }
    }

    // ------------------------------------------------------------ one chunk

    /// Read chunk `s` (frames up to `u1`); `olen`: the stream ends in this chunk, with that many frames.
    fn read(&mut self, s: usize, u1: usize, olen: Option<usize>) {
        let t0 = Instant::now();
        let m = self.m;
        let net = &m.net;
        let (ch, df) = (self.ch, m.cfg.df);
        let last = olen.is_some();
        let u0 = s.saturating_sub(1) * ch;
        let n = self.total / HOP;

        // the front end for frames u0 .. u1 (mel rows from 2 * u0 - 4; one more frame past u1
        // for the second convolution), levelled against the peak of this moment
        let m0 = (2 * u0).saturating_sub(4);
        let upto = if last { n.min(2 * u1 + 2) } else { 2 * u1 + 2 };
        self.mel_upto(upto);
        let mut x = Mat::from_vec(upto - m0, NMEL, self.rows[(m0 - self.rows_off) * NMEL..(upto - self.rows_off) * NMEL].to_vec());
        mel::level(&mut x.data, self.fixed_peak.unwrap_or(self.peak));
        let p = net.front_at(&x, m0, u0, u1, olen.unwrap_or(usize::MAX));
        drop(x);
        // the position term looks 30 frames back: the stored outputs before u0, the new ones from it
        let lo = u0.saturating_sub(30);
        debug_assert!(self.proj_off <= lo && self.proj_off + self.proj.rows >= u0);
        let mut pr = Mat::uninit(u1 - lo, df);
        pr.data[..(u0 - lo) * df].copy_from_slice(&self.proj.data[(lo - self.proj_off) * df..(u0 - self.proj_off) * df]);
        pr.data[(u0 - lo) * df..].copy_from_slice(&p.data);
        drop(p);
        let mut h = net.with_pos(&pr, u0 - lo);
        self.proj = pr;
        self.proj_off = lo;

        // the frame net: chunk s - 1 read again (final), chunk s read for the first time, over
        // the stored final inputs. A frame sees the stored frames of the BACK chunks before its
        // own, and every frame of this reading.
        let fin = if s >= 1 { ch } else { 0 };
        let cached = self.cc.len();
        let total_keys = cached + h.rows;
        let cc = std::mem::take(&mut self.cc);
        let keys = |q: usize| -> (usize, usize) {
            let qc = (u0 + q) / ch;
            (cc.partition_point(|c| c + BACK < qc), total_keys)
        };
        for (i, b) in net.fblocks.iter().enumerate() {
            let own = h.data[..fin * df].to_vec();
            b.forward(&mut h, Some(&self.cache[i]), &keys);
            let c = &mut self.cache[i];
            c.data.extend_from_slice(&own);
            c.rows += fin;
        }
        self.cc = cc;
        self.cc.extend(std::iter::repeat_n(s.saturating_sub(1), fin));
        let gone = self.cc.partition_point(|c| c + BACK < s);
        if gone > 0 {
            self.cc.drain(..gone);
            for c in self.cache.iter_mut() {
                c.data.drain(..gone * df);
                c.rows -= gone;
            }
        }
        net.fnorm.forward_inplace(&mut h);
        // chunk s - 1 is final
        self.states.extend_from_slice(&h.data[..fin * df]);

        // the cuts on the states of the moment (final before chunk s, the first reading in it):
        // the verdicts from the frame before chunk s - 1 on are new (their next frames are), the
        // earlier ones are kept
        let e = olen.unwrap_or(u1);
        let w0 = if s >= 1 { ((s - 1) * ch).saturating_sub(1) } else { 0 };
        let moment = |f0: usize, f1: usize| -> Mat {
            // the states of frames f0 .. f1: final below s * ch, this reading's from there
            let mut st = Mat::uninit(f1 - f0, df);
            let split = f1.min(s * ch).max(f0);
            debug_assert!(f0 >= self.st_off, "frame {f0} was dropped");
            st.data[..(split - f0) * df].copy_from_slice(&self.states[(f0 - self.st_off) * df..(split - self.st_off) * df]);
            if f1 > split {
                let h0 = fin + split - s * ch;
                st.data[(split - f0) * df..].copy_from_slice(&h.data[h0 * df..(h0 + f1 - split) * df]);
            }
            st
        };
        let cut = net.cut(&moment(w0, e), last);
        self.ends.truncate(self.ends.partition_point(|x| *x < w0));
        self.ends.extend((0..cut.rows).filter(|r| cut.row(*r)[1] > 0.0).map(|r| w0 + r));
        if last && self.ends.is_empty() {
            self.ends.push(e - 1);
        }
        let ends = &self.ends;
        let total = ends.len();
        // syllables a .. z become final: those that end in chunk s - 1 (at the end: all that are left)
        let a = if s >= 1 { ends.partition_point(|x| x + 1 < (s - 1) * ch) } else { 0 };
        let z = if last { total } else if s >= 1 { ends.partition_point(|x| x + 1 < s * ch) } else { 0 };
        debug_assert_eq!(a, self.spans.len());
        self.pending.clear();
        if z > a || (self.want_pending && total > z) {
            // read them with the SLOTS syllables before and every syllable after
            let s0 = a.saturating_sub(SLOTS);
            let f0 = if s0 > 0 { ends[s0 - 1] + 1 } else { 0 };
            let f1 = if last { e } else { ends[total - 1] + 1 };
            let bounds: Vec<(usize, usize)> = (s0..total)
                .map(|k| (if k > s0 { ends[k - 1] + 1 - f0 } else { 0 }, if k + 1 < total { ends[k] + 1 - f0 } else { f1 - f0 }))
                .collect();
            let reading = net.read(&moment(f0, f1), &bounds, None);
            let span = |k: usize| -> (u32, u32) {
                let start = if k > 0 { ends[k - 1] + 1 } else { 0 };
                let end = if k + 1 < total || !last { ends[k] + 1 } else { e };
                (start as u32, end as u32)
            };
            // the places in order: the final syllables' first, then the ones still to come
            let mut prev = self.toks.last().copied().unwrap_or(0);
            let mut shown = usize::MAX;
            for (r, &k) in reading.slot.iter().enumerate() {
                let k = k + s0;
                if k < a {
                    continue;
                }
                let row = reading.logits.row(r);
                let t = crate::tensor::argmax(row) as u16;
                if k < z {
                    match self.search.as_mut() {
                        Some(search) => search.extend(row),
                        None => self.toks.push(t),
                    }
                    self.slots.push(k as u32);
                } else if !self.want_pending {
                    break;
                } else if t != prev && t > 1 {
                    if shown != k {
                        let (f0, f1) = span(k);
                        self.pending.push(Syllable { start: frame_time(f0 as usize), end: frame_time(f1 as usize), text: String::new() });
                        shown = k;
                    }
                    self.pending.last_mut().expect("pushed above").text.push_str(&m.cfg.chars[t as usize]);
                }
                prev = t;
            }
            for k in a..z {
                self.spans.push(span(k));
            }
        }
        self.s = s + 1;
        self.reads += 1;
        self.work_s += t0.elapsed().as_secs_f64();
    }
}
