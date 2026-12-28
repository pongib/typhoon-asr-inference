use anyhow::{anyhow, Context, Result};
use clap::{Parser, Subcommand};
use serde::Deserialize;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::collections::HashMap;
use std::io::{BufRead, Write};
use typhoon_asr::kws::{splice, Keyword, KeywordSpotter, ScoreMode};
use typhoon_asr::poopey::{self, PoopeyModel};
use typhoon_asr::tensor::Mat;
use typhoon_asr::{parse_list, read_wav_16k, Boost, Entry, Head, Model};

// every allocation of 1 KB or more on a cache-line boundary (see `aligned`)
#[global_allocator]
static GLOBAL: typhoon_asr::aligned::AlignedAlloc = typhoon_asr::aligned::AlignedAlloc;

#[derive(Parser)]
#[command(name = "typhoon-asr", about = "CPU inference engine for the Typhoon ASR FastConformer models: RNN-T, TDT and CTC heads (Rust)")]
struct Cli {
    /// worker threads of the engine (0 = all cores; 2 on macOS, where Accelerate does the products)
    #[arg(long, default_value_t = 0)]
    threads: usize,
    /// transducer decode: adaptive beam `N[,margin[,ctc_weight[,prune[,dur_margin]]]]` (`6` = the
    /// preset; absent = greedy). Costs ~1.5 ms of decoder work per utterance.
    #[arg(long)]
    beam: Option<String>,
    /// transducer decode of hybrid checkpoints: patch decoding (the default) - greedy with
    /// local alternatives judged by both heads; `off` = plain greedy, a spec
    /// `margin[,dur_margin[,prune[,horizon[,max_alts[,ctc_weight[,theta[,depth[,script_margin[,script_horizon[,script_prune[,script_alts]]]]]]]]]]]`
    /// sets its parameters (the last four: the alternatives at a Thai-vs-Latin close call)
    /// (`verify` always decodes greedily unless this is given)
    #[arg(long, num_args = 0..=1, default_missing_value = "1")]
    patch: Option<String>,
    /// hybrid checkpoints: fall back to the CTC greedy decode when the transducer decode loops
    #[arg(long)]
    loop_guard: bool,
    /// log-mel normalisation: `per_feature` (the checkpoint's, over the whole utterance) or
    /// `global` (the fixed per-bin statistics of a streaming checkpoint's config, what a stream
    /// uses)
    #[arg(long)]
    norm: Option<String>,
    /// attention context `L,R` (encoder frames of 80 ms, -1 = unlimited) for a streaming checkpoint
    /// trained with several: e.g. `130,12` (0.96 s of look-ahead), `70,6` (0.48 s) or `-1,-1`
    /// (full context). Default: the one in the model's config
    #[arg(long, allow_hyphen_values = true)]
    att_context: Option<String>,
    /// the arithmetic of the linear layers: `auto` (by CPU: bf16 with AMX, else f32, the model's
    /// own numbers as closely as the CPU allows), `f32`, or `int8` (weights and activations in 8
    /// bits on a CPU with VNNI: two to three times f32's speed, the results no longer the
    /// model's to float precision)
    #[arg(long)]
    precision: Option<String>,
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Transcribe one or more 16 kHz wav files
    Transcribe {
        #[arg(long)]
        model: PathBuf,
        /// which head decodes the encoder output: transducer (default; RNN-T or TDT, whichever the
        /// checkpoint has) or ctc (hybrid checkpoints only)
        #[arg(long, default_value = "transducer")]
        head: Head,
        /// keyword boosting (hybrid checkpoint): entries separated by commas, or `@file` with one
        /// entry per line — `text`, or `text = spoken | spoken` for a word said differently from
        /// how it is written (Linux = ลินุกซ์); the hits are reported with the transcript
        #[arg(long)]
        keywords: Option<String>,
        /// threshold for --keywords: minimum per-piece mean log-prob of a spot (default -4)
        #[arg(long, allow_negative_numbers = true)]
        tau: Option<f32>,
        /// PoopeyASR checkpoints: the bonus of a --keywords word for each of its characters
        /// (natural log probability)
        #[arg(long, default_value_t = poopey::boost::SCORE)]
        boost_score: f64,
        /// PoopeyASR checkpoints: read each file as a live stream reads it (640 ms chunks)
        #[arg(long)]
        as_stream: bool,
        files: Vec<PathBuf>,
    },
    /// Run every utterance of a manifest sequentially (batch=1) and write per-utterance timings + hyps
    Bench {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long, default_value = "transducer")]
        head: Head,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long, default_value_t = 3)]
        warmup: usize,
        #[arg(long)]
        out: Option<PathBuf>,
        /// afterwards run the `batch` comparison with batches of N
        #[arg(long)]
        batch: Option<usize>,
    },
    /// Transcribe a manifest in batches (several utterances through the encoder and the decoder
    /// together, `Model::transcribe_batch`) and compare with the one-at-a-time path: every
    /// transcript's tokens / frames / durations, the encoder output bit for bit, and the time per
    /// utterance
    Batch {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        /// comma-separated batch sizes
        #[arg(long, default_value = "2,4,8")]
        sizes: String,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Simulate a live stream over a manifest: the audio arrives in packets; a
    /// cache-aware checkpoint decodes chunk by chunk (`--mode cache`, text never changes), an
    /// offline checkpoint re-decodes the growing utterance every --every-ms (`--mode redecode`,
    /// what the server's WebSocket does). Per utterance: the text against the one-shot
    /// transcription, when every token became final relative to its frame, the lag of the text
    /// behind the audio, revisions, compute per step and the latency of the final text
    Stream {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        manifest: PathBuf,
        #[arg(long)]
        limit: Option<usize>,
        /// the audio arrives in packets of this many ms
        #[arg(long, default_value_t = 100)]
        packet_ms: usize,
        /// `cache` or `redecode`
        #[arg(long, default_value = "cache")]
        mode: String,
        /// redecode: decode the utterance so far every this many ms of new audio
        #[arg(long, default_value_t = 480)]
        every_ms: usize,
        /// write per-utterance results (hyp / ref for the scorer, the events and the steps)
        #[arg(long)]
        out: Option<PathBuf>,
        /// run this many streams at once (the manifest split among them, each on one thread:
        /// use --threads 1): the capacity test, reports audio seconds per wall second
        #[arg(long, default_value_t = 1)]
        concurrency: usize,
        /// cache: the final text of an utterance - `stream` (the greedy tokens as they came, the
        /// default) or `polish` (the model's own decode over the whole utterance at the end:
        /// patch decoding; the partials stay as they were, the final may differ)
        #[arg(long, default_value = "stream")]
        r#final: String,
    },
    /// Keyword boosting (tau-splice on the CTC head) over a benchmark: for every utterance and bias-list
    /// condition write {"utt_id","condition","text"} lines for the benchmark scorer
    Spot {
        #[arg(long)]
        model: PathBuf,
        /// manifest with id/audio_filepath (thai-contextasr-bench: utt_id = id)
        #[arg(long)]
        manifest: PathBuf,
        /// bias_lists.jsonl[.gz]: {"utt_id","condition","entries":[...]}
        #[arg(long)]
        lists: PathBuf,
        /// comma-separated conditions; "none" = no list
        #[arg(long, default_value = "none,bias@0,bias@50,dis@50")]
        conditions: String,
        /// transcript the spots are spliced into: ctc (greedy CTC) or transducer. The `card`
        /// pipeline only: `verified` always writes into the transducer's text
        #[arg(long, default_value = "ctc")]
        base: Head,
        /// minimum score for a spot (in the units of --score); mean -4 is the operating point of
        /// the model card's recipe
        #[arg(long, default_value_t = -4.0, allow_negative_numbers = true)]
        tau: f32,
        /// how a candidate is scored: raw (sum of frame log-probs), mean (per piece),
        /// llr (log-likelihood ratio vs the greedy path over the span), llr-mean (per piece)
        #[arg(long, default_value = "mean")]
        score: ScoreMode,
        /// maximum number of blank frames between two pieces of a keyword
        #[arg(long, default_value_t = 6)]
        max_gap: usize,
        /// widen the replaced span by this many frames on each side (0 for ctc, 1 for tdt is sensible)
        #[arg(long)]
        pad: Option<usize>,
        #[arg(long)]
        limit: Option<usize>,
        #[arg(long)]
        out: PathBuf,
        /// also run every (utterance, condition) through `Model::transcribe_full` — the path the
        /// server takes — and count the lines whose text differs (needs the default score,
        /// max-gap and pad)
        #[arg(long)]
        check: bool,
        /// card = the model card's tau-splice (above); verified = the verified pipeline (aliases,
        /// loose gates, verifier or fixed gates, transplant with snapping)
        #[arg(long, default_value = "card")]
        pipeline: String,
        /// verified: write one JSON line per gated candidate (features, label, probability) here
        #[arg(long)]
        dump_features: Option<PathBuf>,
        /// verified: fixed gates even when a verifier file exists
        #[arg(long)]
        no_verify: bool,
        /// verified: alias route for Latin entries (none | rule | nn | nn-rule)
        #[arg(long)]
        aliases: Option<String>,
        /// verified: edge snapping level of the written keyword (0, 1, 2)
        #[arg(long)]
        snap: Option<u8>,
        /// verified: verifier thresholds (Thai / Latin), overriding the verifier file's
        #[arg(long, allow_negative_numbers = true)]
        theta: Option<f32>,
        #[arg(long, allow_negative_numbers = true)]
        theta_latin: Option<f32>,
        /// verified: loose gates in front of the verifier (per-character score; worst piece + 0.05/char)
        #[arg(long, allow_negative_numbers = true)]
        loose_tau: Option<f32>,
        #[arg(long, allow_negative_numbers = true)]
        loose_floor: Option<f32>,
        /// verified: the spotter's limits, overriding the verifier file's (a number, or `none` for no
        /// limit) - most frames in a row a path may wait on one character, and one skipped character
        /// in this many. For dumping the rows a verifier is fitted on: the fit stores them in its file
        #[arg(long)]
        spot_max_gap: Option<String>,
        #[arg(long)]
        spot_skip_div: Option<String>,
    },
    /// Compare intermediate tensors and both heads' outputs against NeMo dumps (tools/dump_reference.py)
    Verify {
        #[arg(long)]
        model: PathBuf,
        #[arg(long)]
        r#ref: PathBuf,
    },
}

#[derive(Deserialize)]
struct ManifestRow {
    id: Option<String>,
    audio_filepath: String,
    duration: f64,
    text: String,
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    if let Some(b) = &cli.beam {
        if typhoon_asr::decoder::BeamCfg::parse(b).is_none() {
            return Err(anyhow!("--beam takes N[,margin[,ctc_weight[,prune[,dur_margin]]]]"));
        }
        std::env::set_var("TYPHOON_BEAM", b); // read by Model::load (every subcommand loads through it)
    }
    if let Some(p) = &cli.patch {
        if typhoon_asr::patch::PatchCfg::parse(p).is_none() && !matches!(p.as_str(), "0" | "off" | "none") {
            return Err(anyhow!("--patch takes off | margin[,dur_margin[,prune[,horizon[,max_alts[,ctc_weight[,theta[,depth[,script_margin[,script_horizon[,script_prune[,script_alts]]]]]]]]]]]"));
        }
        std::env::set_var("TYPHOON_PATCH", p);
    } else if matches!(cli.cmd, Cmd::Verify { .. }) {
        std::env::set_var("TYPHOON_PATCH", "off"); // the NeMo references are greedy decodes
    } else if matches!(&cli.cmd, Cmd::Stream { mode, r#final, .. } if mode == "cache" && r#final != "polish") {
        std::env::set_var("TYPHOON_PATCH", "off"); // the stream decodes greedily; its one-shot twin must too
    }
    if cli.loop_guard {
        std::env::set_var("TYPHOON_LOOP_GUARD", "1");
    }
    if let Some(n) = &cli.norm {
        if !matches!(n.as_str(), "per_feature" | "global") {
            return Err(anyhow!("--norm takes per_feature or global"));
        }
        std::env::set_var("TYPHOON_NORM", n);
    }
    if let Some(p) = &cli.precision {
        if !typhoon_asr::precision::is_choice(p) {
            return Err(anyhow!("--precision takes {}", typhoon_asr::precision::CHOICES));
        }
        std::env::set_var("TYPHOON_PRECISION", p); // read once, before the first model is loaded
    }
    if let Some(c) = &cli.att_context {
        let ok = c.split_once(',').map_or(false, |(l, r)| l.trim().parse::<i64>().is_ok() && r.trim().parse::<i64>().is_ok());
        if !ok {
            return Err(anyhow!("--att-context takes L,R (encoder frames, -1 = unlimited), e.g. 70,6"));
        }
        std::env::set_var("TYPHOON_ATT_CONTEXT", c); // read when a model is loaded
    }
    typhoon_asr::tune_allocator();
    let threads = typhoon_asr::pool::init(if cli.threads > 0 { cli.threads } else { typhoon_asr::pool::default_threads() });
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().ok(); // only the f32 fallback GEMM uses rayon
    match cli.cmd {
        // a PoopeyASR checkpoint: the other model family (`poopey`), with its own handlers below
        Cmd::Transcribe { model, keywords, boost_score, as_stream, files, .. } if poopey::is_poopey_dir(&model) => poopey_transcribe(&model, &files, keywords.as_deref(), boost_score, as_stream)?,
        Cmd::Bench { model, manifest, limit, warmup, out, .. } if poopey::is_poopey_dir(&model) => poopey_bench(&model, &manifest, limit, warmup, out.as_deref())?,
        Cmd::Verify { model, r#ref } if poopey::is_poopey_dir(&model) => poopey_verify(&model, &r#ref)?,
        Cmd::Stream { model, manifest, limit, packet_ms, out, concurrency, .. } if poopey::is_poopey_dir(&model) => poopey_stream_sim(&model, &manifest, limit, packet_ms, out.as_deref(), concurrency)?,
        Cmd::Batch { model, .. } | Cmd::Spot { model, .. } if poopey::is_poopey_dir(&model) => {
            return Err(anyhow!("{} is a PoopeyASR checkpoint: this command is for the FastConformer checkpoints (transcribe, bench, stream and verify take both)", model.display()));
        }
        Cmd::Transcribe { as_stream: true, .. } => return Err(anyhow!("--as-stream is for PoopeyASR checkpoints; a FastConformer checkpoint streams with the `stream` command")),
        Cmd::Transcribe { model, head, keywords, tau, files, .. } => {
            let t = Instant::now();
            let m = Model::load(&model)?;
            eprintln!("model loaded in {:.0} ms, backend {}, {}", t.elapsed().as_secs_f64() * 1000.0, m.backend(), serde_json::to_string(&m.info())?);
            let kws = match &keywords {
                Some(k) => Some(m.compile_entries(&read_keyword_arg(k)?)?),
                None => None,
            };
            let boost = kws.as_ref().map(|k| Boost { keywords: k, tau, entries: None });
            for f in files {
                let samples = read_wav_16k(&f)?;
                let tr = m.transcribe_full(&samples, head, boost)?;
                typhoon_asr::profile::report();
                #[cfg(target_arch = "x86_64")]
                {
                    let (b, ns) = typhoon_asr::amx::take_sweep_stats();
                    if ns > 0 {
                        eprintln!("weight sweep: {:.1} MB in {:.2} ms = {:.1} GB/s", b as f64 / 1e6, ns as f64 / 1e6, b as f64 / ns as f64);
                    }
                }
                println!(
                    "{}",
                    serde_json::json!({
                        "file": f, "audio_s": samples.len() as f64 / 16000.0, "head": head.to_string(), "decoder": m.decoder_type(), "text": tr.text,
                        "n_tokens": tr.tokens.len(), "enc_frames": tr.n_enc_frames,
                        "feat_ms": tr.timing.feat_ms, "enc_ms": tr.timing.enc_ms, "dec_ms": tr.timing.dec_ms,
                        "kws_ms": tr.timing.kws_ms, "total_ms": tr.timing.total_ms,
                        "keywords": tr.keywords,
                    })
                );
            }
        }
        Cmd::Bench { model, manifest, head, limit, warmup, out, batch } => {
            bench(&model, &manifest, head, limit, warmup, out.as_deref())?;
            if let Some(b) = batch {
                batch_check(&model, &manifest, limit, &[b], None)?;
            }
        }
        Cmd::Stream { model, manifest, limit, packet_ms, mode, every_ms, out, concurrency, r#final } => {
            if !matches!(r#final.as_str(), "stream" | "polish") {
                return Err(anyhow!("--final takes stream or polish"));
            }
            stream_sim(&model, &manifest, limit, packet_ms, &mode, every_ms, out.as_deref(), concurrency, r#final == "polish")?
        }
        Cmd::Batch { model, manifest, limit, sizes, out } => {
            let sizes: Vec<usize> = sizes.split(',').filter_map(|v| v.trim().parse().ok()).filter(|&v| v > 0).collect();
            batch_check(&model, &manifest, limit, &sizes, out.as_deref())?;
        }
        Cmd::Verify { model, r#ref } => verify(&model, &r#ref)?,
        Cmd::Spot { model, manifest, lists, conditions, base, tau, score, max_gap, pad, limit, out, check, pipeline, dump_features, no_verify, aliases, snap, theta, theta_latin, loose_tau, loose_floor, spot_max_gap, spot_skip_div } => {
            if pipeline == "verified" {
                let opts = VerifiedOpts { dump: dump_features, no_verify, aliases, snap, theta, theta_latin, loose_tau, loose_floor, spot_max_gap: parse_limit("--spot-max-gap", spot_max_gap)?, spot_skip_div: parse_limit("--spot-skip-div", spot_skip_div)? };
                spot_verified(&model, &manifest, &lists, &conditions, limit, &out, check, opts)?
            } else {
                spot(&model, &manifest, &lists, &conditions, base, tau, score, max_gap, pad, limit, &out, check)?
            }
        }
    }
    Ok(())
}

/// `--keywords`: comma-separated entries, or `@path` = one entry per line; an entry is `text` or
/// `text = spoken | spoken` (what the server accepts, see `kws::Entry`)
fn read_keyword_arg(arg: &str) -> Result<Vec<Entry>> {
    let text = if let Some(path) = arg.strip_prefix('@') {
        std::fs::read_to_string(path).with_context(|| format!("read {path}"))?
    } else {
        arg.to_string()
    };
    parse_list(&text, false).map_err(|e| anyhow!(e))
}

// ---------------------------------------------------------------------------------- spot

#[derive(Deserialize)]
struct ListRow {
    utt_id: String,
    condition: String,
    entries: Vec<String>,
}

fn read_lists(path: &Path) -> Result<HashMap<(String, String), Vec<String>>> {
    let f = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader: Box<dyn std::io::Read> = if path.extension().map_or(false, |e| e == "gz") {
        Box::new(flate2::read::GzDecoder::new(f))
    } else {
        Box::new(f)
    };
    let mut map = HashMap::new();
    for line in std::io::BufReader::new(reader).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let r: ListRow = serde_json::from_str(&line)?;
        map.insert((r.utt_id, r.condition), r.entries);
    }
    Ok(map)
}

#[allow(clippy::too_many_arguments)]
fn spot(model: &Path, manifest: &Path, lists: &Path, conditions: &str, base: Head, tau: f32, score: ScoreMode, max_gap: usize, pad: Option<usize>, limit: Option<usize>, out: &Path, check: bool) -> Result<()> {
    let m = Model::load(model)?;
    let ctc = m.ctc.as_ref().ok_or_else(|| anyhow!("this checkpoint has no CTC head"))?;
    let spotter = KeywordSpotter::new(&m.tokenizer, ctc.blank, max_gap, tau).with_mode(score);
    if check && (score != ScoreMode::Mean || max_gap != 6 || pad.is_some()) {
        return Err(anyhow!("--check compares with the engine's fixed setting: --score mean --max-gap 6 and the default pad"));
    }
    let pad = pad.unwrap_or(match base {
        Head::Ctc => 0,
        Head::Transducer => 1,
    });
    let conds: Vec<String> = conditions.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let lists = read_lists(lists)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    let mut cache: HashMap<String, Option<Keyword>> = HashMap::new();
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let t0 = Instant::now();
    let (mut n_lines, mut n_spots, mut n_skipped, mut n_checked, mut n_diff) = (0usize, 0usize, 0usize, 0usize, 0usize);
    for (ui, r) in rows.iter().enumerate() {
        let id = r.id.clone().unwrap_or_default();
        let samples = read_wav_16k(Path::new(&r.audio_filepath))?;
        let feats = m.features(&samples);
        let enc = m.encoder.forward(&feats);
        let logp = ctc.log_probs(&enc);
        let base_dec = m.decode(&enc, base)?;
        for c in &conds {
            let (text, api_text) = if c == "none" {
                let t = m.tokenizer.decode(&base_dec.tokens);
                let a = if check { Some(m.transcribe_with(&samples, base)?.text) } else { None };
                (t, a)
            } else {
                let Some(entries) = lists.get(&(id.clone(), c.clone())) else {
                    n_skipped += 1;
                    continue;
                };
                let mut kws: Vec<Keyword> = Vec::with_capacity(entries.len());
                for e in entries {
                    let k = cache.entry(e.clone()).or_insert_with(|| spotter.compile(e));
                    if let Some(k) = k {
                        kws.push(k.clone());
                    }
                }
                let spots = spotter.spot_all(&logp, &kws);
                n_spots += spots.len();
                let t = splice(&m.tokenizer, &base_dec, &spots, &kws, pad);
                // the API path compiles the raw list itself (same lattices) and splices the same way
                let a = if check { Some(m.transcribe_full(&samples, base, Some(Boost { keywords: &m.compile_keywords(entries)?, tau: Some(tau), entries: None }))?.text) } else { None };
                (t, a)
            };
            if let Some(a) = api_text {
                n_checked += 1;
                if a != text {
                    n_diff += 1;
                    if n_diff <= 5 {
                        eprintln!("DIFF {id} {c}:\n  spot: {text}\n  api:  {a}");
                    }
                }
            }
            writeln!(w, "{}", serde_json::json!({"utt_id": id, "condition": c, "text": text}))?;
            n_lines += 1;
        }
        if (ui + 1) % 200 == 0 {
            eprintln!("{}/{} utts, {} lines, {} spots, {:.0} s", ui + 1, rows.len(), n_lines, n_spots, t0.elapsed().as_secs_f64());
        }
    }
    w.flush()?;
    eprintln!("wrote {} lines ({} spots, {} (utt,condition) pairs without a list) to {} in {:.0} s", n_lines, n_spots, n_skipped, out.display(), t0.elapsed().as_secs_f64());
    if check {
        eprintln!("check: {} of {} lines identical through Model::transcribe_full", n_checked - n_diff, n_checked);
        if n_diff > 0 {
            return Err(anyhow!("{n_diff} lines differ between the spot command and the engine's boosted transcription"));
        }
    }
    Ok(())
}

struct VerifiedOpts {
    dump: Option<PathBuf>,
    no_verify: bool,
    aliases: Option<String>,
    snap: Option<u8>,
    theta: Option<f32>,
    theta_latin: Option<f32>,
    loose_tau: Option<f32>,
    loose_floor: Option<f32>,
    spot_max_gap: Option<Option<usize>>,
    spot_skip_div: Option<Option<usize>>,
}

/// A spotter limit from the command line: a number, or `none` for no limit (`None` = not given).
fn parse_limit(flag: &str, v: Option<String>) -> Result<Option<Option<usize>>> {
    match v.as_deref() {
        None => Ok(None),
        Some("none") => Ok(Some(None)),
        Some(n) => Ok(Some(Some(n.parse::<usize>().map_err(|_| anyhow!("{flag} takes a number or `none`: got `{n}`"))?))),
    }
}

/// The verified pipeline over a benchmark: entries as the list file gives them (`text`, or
/// `text = spoken | spoken`), one spot per entry, the verifier (or the fixed gates), transplant.
/// `--dump-features` writes every gated candidate with its features and the label "the entry is
/// in the utterance's bias@0 list" for `tools/kws_verifier_fit.py`; even-index utterances are the
/// dev half, odd the test half.
#[allow(clippy::too_many_arguments)]
fn spot_verified(model: &Path, manifest: &Path, lists: &Path, conditions: &str, limit: Option<usize>, out: &Path, check: bool, o: VerifiedOpts) -> Result<()> {
    let mut m = Model::load(model)?;
    {
        let bo = m.booster.as_mut().ok_or_else(|| anyhow!("the verified pipeline needs tokenizer.json next to the model (and a CTC head)"))?;
        if o.no_verify {
            bo.cfg.verify = false;
        }
        if let Some(a) = &o.aliases {
            bo.cfg.aliases = match a.as_str() {
                "none" => typhoon_asr::pipeline::AliasMode::None,
                "rule" => typhoon_asr::pipeline::AliasMode::Rule,
                "nn" => typhoon_asr::pipeline::AliasMode::Nn,
                "nn-rule" | "nn+rule" => typhoon_asr::pipeline::AliasMode::NnRule,
                _ => return Err(anyhow!("--aliases none | rule | nn | nn-rule")),
            };
        }
        if let Some(sn) = o.snap {
            bo.cfg.snap = sn;
        }
        if o.theta.is_some() {
            bo.cfg.theta = o.theta;
        }
        if o.theta_latin.is_some() {
            bo.cfg.theta_latin = o.theta_latin;
        }
        if let Some(v) = o.loose_tau {
            bo.cfg.loose_tau = v;
        }
        if let Some(v) = o.loose_floor {
            bo.cfg.loose_floor = v;
        }
        if let Some(v) = o.spot_max_gap {
            bo.cfg.spotter.max_gap = v;
        }
        if let Some(v) = o.spot_skip_div {
            bo.cfg.spotter.skip_div = v;
        }
        eprintln!("verified pipeline: {} (loose gates {} / {})", bo.describe(), bo.cfg.loose_tau, bo.cfg.loose_floor);
    }
    let conds: Vec<String> = conditions.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect();
    let lists = read_lists(lists)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    let mut w = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut dump = match &o.dump {
        Some(p) => Some(std::io::BufWriter::new(std::fs::File::create(p)?)),
        None => None,
    };
    let t0 = Instant::now();
    let (mut n_lines, mut n_hits, mut n_cands, mut n_skipped, mut n_checked, mut n_diff) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    let (mut kws_ms, mut n_req) = (0.0f64, 0usize);
    for (ui, r) in rows.iter().enumerate() {
        let id = r.id.clone().unwrap_or_default();
        let samples = read_wav_16k(Path::new(&r.audio_filepath))?;
        let feats = m.features(&samples);
        let enc = m.encoder.forward(&feats);
        let base_dec = m.decode(&enc, Head::Transducer)?;
        let gold: std::collections::HashSet<String> = lists.get(&(id.clone(), "bias@0".to_string())).map(|v| v.iter().cloned().collect()).unwrap_or_default();
        for c in &conds {
            let (text, api_text) = if c == "none" {
                let t = m.tokenizer.decode(&base_dec.tokens);
                let a = if check { Some(m.transcribe_with(&samples, Head::Transducer)?.text) } else { None };
                (t, a)
            } else {
                let Some(raw) = lists.get(&(id.clone(), c.clone())) else {
                    n_skipped += 1;
                    continue;
                };
                let entries: Vec<Entry> = raw.iter().filter_map(|e| Entry::parse(e)).collect();
                let bo = m.booster.as_ref().unwrap();
                let tk = Instant::now();
                let res = bo.boost(&m, &enc, &base_dec, &entries, dump.is_some())?;
                kws_ms += tk.elapsed().as_secs_f64() * 1e3;
                n_req += 1;
                n_hits += res.hits.len();
                if let Some(d) = dump.as_mut() {
                    // every entry with a spot (evidence when it passed the loose gates), then the
                    // gold entries that produced no spot at all: the miss report needs both.
                    // `helps`: writing this candidate in alone lowers the character edit distance
                    // to the reference — the label the verifier is fitted on
                    let ref_chars: Vec<char> = r.text.chars().filter(|c| !c.is_whitespace()).collect();
                    let base_chars: Vec<char> = m.tokenizer.decode(&base_dec.tokens).chars().filter(|c| !c.is_whitespace()).collect();
                    let base_err = typhoon_asr::transplant::edit_distance(&ref_chars, &base_chars);
                    for cd in &res.candidates {
                        if cd.evidence.is_some() {
                            n_cands += 1;
                        }
                        let helps = cd.edited.as_ref().map(|e| {
                            let ec: Vec<char> = e.chars().filter(|c| !c.is_whitespace()).collect();
                            let err = typhoon_asr::transplant::edit_distance(&ref_chars, &ec);
                            (err as i64) - (base_err as i64)
                        });
                        writeln!(d, "{}", serde_json::json!({
                            "utt_id": id, "condition": c, "entry": cd.text, "surface": cd.surface, "via_alias": cd.via_alias,
                            "gold": gold.contains(&cd.text), "helps": helps.map(|d| d < 0), "derr": helps, "dev": ui % 2 == 0, "lat": cd.lat, "k": cd.k,
                            "spot": cd.spot, "p": cd.p, "accepted": cd.accepted, "gated": cd.evidence.is_some(),
                            "x": cd.evidence.as_ref().map(|e| e.features_ext()), "evidence": cd.evidence,
                            // what the spotter was allowed: the fit stores it in the verifier file
                            "spotter": cd.evidence.as_ref().map(|_| bo.cfg.spotter),
                        }))?;
                    }
                    let spotted: std::collections::HashSet<&str> = res.candidates.iter().map(|cd| cd.text.as_str()).collect();
                    for e in entries.iter().filter(|e| gold.contains(&e.text) && !spotted.contains(e.text.as_str())) {
                        writeln!(d, "{}", serde_json::json!({
                            "utt_id": id, "condition": c, "entry": e.text, "gold": true, "dev": ui % 2 == 0,
                            "lat": e.text.chars().any(|ch| ch.is_ascii_alphabetic()), "no_spot": true, "gated": false, "accepted": false,
                        }))?;
                    }
                }
                let a = if check { Some(m.transcribe_full(&samples, Head::Transducer, Some(Boost { keywords: &[], tau: None, entries: Some(&entries) }))?.text) } else { None };
                (res.text, a)
            };
            if let Some(a) = api_text {
                n_checked += 1;
                if a != text {
                    n_diff += 1;
                    if n_diff <= 5 {
                        eprintln!("DIFF {id} {c}:\n  spot: {text}\n  api:  {a}");
                    }
                }
            }
            writeln!(w, "{}", serde_json::json!({"utt_id": id, "condition": c, "text": text}))?;
            n_lines += 1;
        }
        if (ui + 1) % 200 == 0 {
            eprintln!("{}/{} utts, {} lines, {} hits, {:.0} s", ui + 1, rows.len(), n_lines, n_hits, t0.elapsed().as_secs_f64());
        }
    }
    w.flush()?;
    if let Some(d) = dump.as_mut() {
        d.flush()?;
    }
    eprintln!("wrote {} lines ({} hits, {} gated candidates dumped, {} (utt,condition) pairs without a list) to {} in {:.0} s; keyword work {:.2} ms per list request", n_lines, n_hits, n_cands, n_skipped, out.display(), t0.elapsed().as_secs_f64(), kws_ms / n_req.max(1) as f64);
    typhoon_asr::profile::report();
    if check {
        eprintln!("check: {} of {} lines identical through Model::transcribe_full", n_checked - n_diff, n_checked);
        if n_diff > 0 {
            return Err(anyhow!("{n_diff} lines differ between the spot command and the engine's boosted transcription"));
        }
    }
    Ok(())
}

fn read_manifest(path: &Path) -> Result<Vec<ManifestRow>> {
    let s = std::fs::read_to_string(path)?;
    let mut rows = Vec::new();
    for line in s.lines() {
        if line.trim().is_empty() {
            continue;
        }
        rows.push(serde_json::from_str::<ManifestRow>(line)?);
    }
    Ok(rows)
}

fn pct(xs: &[f64], p: f64) -> f64 {
    if xs.is_empty() {
        return f64::NAN;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let k = (v.len() - 1) as f64 * p / 100.0;
    let lo = k.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (v[hi] - v[lo]) * (k - lo as f64)
}

fn bench(model: &Path, manifest: &Path, head: Head, limit: Option<usize>, warmup: usize, out: Option<&Path>) -> Result<()> {
    let t = Instant::now();
    let m = Model::load(model)?;
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    for r in rows.iter().take(warmup) {
        let s = read_wav_16k(Path::new(&r.audio_filepath))?;
        m.transcribe_with(&s, head)?;
    }
    let mut utts = Vec::with_capacity(rows.len());
    let mut lat = Vec::with_capacity(rows.len());
    let mut audio_total = 0.0;
    let dump_patches = std::env::var("TYPHOON_PATCH_DUMP").is_ok();
    let wall0 = Instant::now();
    for r in &rows {
        let s = read_wav_16k(Path::new(&r.audio_filepath))?;
        let tr = m.transcribe_with(&s, head)?;
        audio_total += r.duration;
        lat.push(tr.timing.total_ms / 1000.0);
        let mut u = serde_json::json!({
            "id": r.id, "duration": r.duration, "ref": r.text, "hyp": tr.text,
            "total_s": tr.timing.total_ms / 1000.0, "feat_s": tr.timing.feat_ms / 1000.0,
            "enc_s": tr.timing.enc_ms / 1000.0, "dec_s": tr.timing.dec_ms / 1000.0,
            "enc_frames": tr.n_enc_frames, "n_tokens": tr.tokens.len(),
        });
        if let Some(st) = &tr.patch_stats {
            // TYPHOON_PATCH_DUMP=1: every candidate patch with the text it would give (for tuning offline)
            u["patch_stats"] = serde_json::to_value(st)?;
            if dump_patches {
                // the greedy tokens: undo the applied patches (their positions are in the greedy
                // sequence; walking left to right keeps track of the length changes)
                let mut applied: Vec<&typhoon_asr::patch::Patch> = tr.patches.iter().filter(|p| p.applied).collect();
                applied.sort_by_key(|p| p.start);
                let mut base = Vec::with_capacity(tr.tokens.len());
                let (mut pos, mut off) = (0usize, 0isize);
                for p in applied {
                    let s = (p.start as isize + off) as usize;
                    base.extend_from_slice(&tr.tokens[pos..s]);
                    base.extend_from_slice(&p.orig);
                    pos = s + p.tokens.len();
                    off += p.tokens.len() as isize - p.orig.len() as isize;
                }
                base.extend_from_slice(&tr.tokens[pos..]);
                u["greedy"] = serde_json::Value::String(m.tokenizer.decode(&base));
                u["greedy_tokens"] = serde_json::to_value(&base)?;
                u["patches"] = serde_json::Value::Array(tr.patches.iter().map(|p| {
                    let mut v = serde_json::to_value(p).unwrap();
                    let mut toks = base.clone();
                    toks.splice(p.start..p.end, p.tokens.iter().cloned());
                    v["text"] = serde_json::Value::String(m.tokenizer.decode(&toks));
                    v
                }).collect());
            }
        }
        utts.push(u);
    }
    let wall = wall0.elapsed().as_secs_f64();
    typhoon_asr::profile::report(); // TYPHOON_PROFILE=1: per-op time summed over the manifest
    let mean = lat.iter().sum::<f64>() / lat.len() as f64;
    let summary = serde_json::json!({
        "engine": "typhoon-asr-rust", "backend": m.backend(), "head": head.to_string(), "mode": "latency",
        "model": model.file_name().map(|n| n.to_string_lossy().to_string()), "model_info": m.info(),
        "manifest": manifest, "n_utts": rows.len(),
        "threads": typhoon_asr::pool::threads(), "model_load_s": load_ms / 1000.0,
        "audio_seconds": audio_total, "wall_seconds": wall, "rtfx": audio_total / wall,
        "latency_s": {"n": lat.len(), "mean": mean, "p50": pct(&lat, 50.0), "p90": pct(&lat, 90.0),
                      "p95": pct(&lat, 95.0), "p99": pct(&lat, 99.0),
                      "min": lat.iter().cloned().fold(f64::INFINITY, f64::min),
                      "max": lat.iter().cloned().fold(f64::NEG_INFINITY, f64::max)},
        "rtf_mean": lat.iter().zip(rows.iter()).map(|(l, r)| l / r.duration).sum::<f64>() / lat.len() as f64,
        "utts": utts,
    });
    let mut brief = summary.clone();
    brief.as_object_mut().unwrap().remove("utts");
    println!("{}", serde_json::to_string_pretty(&brief)?);
    if let Some(o) = out {
        if let Some(p) = o.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(o, serde_json::to_string(&summary)?)?;
        eprintln!("wrote {}", o.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------- stream simulation

/// When each token of the final sequence `fin` became final: for snapshot k (taken at audio
/// time `times[k]`, token sequence `snaps[k]`), token i is final from the first k on such that
/// every later snapshot agrees with `fin` on tokens 0..=i. Returns that time per token.
fn stable_times(snaps: &[Vec<usize>], times: &[f64], fin: &[usize]) -> Vec<f64> {
    let n = snaps.len();
    let mut agree = vec![0usize; n];
    for k in 0..n {
        agree[k] = snaps[k].iter().zip(fin.iter()).take_while(|(a, b)| a == b).count();
    }
    // suffix minimum: the agreement every snapshot from k on reaches
    let mut suf = vec![0usize; n + 1];
    suf[n] = usize::MAX;
    for k in (0..n).rev() {
        suf[k] = agree[k].min(suf[k + 1]);
    }
    (0..fin.len())
        .map(|i| {
            let k = (0..n).find(|&k| suf[k] > i).unwrap_or(n - 1);
            times[k]
        })
        .collect()
}

fn mean(xs: &[f64]) -> f64 {
    if xs.is_empty() { 0.0 } else { xs.iter().sum::<f64>() / xs.len() as f64 }
}

#[allow(clippy::too_many_arguments)]
fn stream_sim(model: &Path, manifest: &Path, limit: Option<usize>, packet_ms: usize, mode: &str, every_ms: usize, out: Option<&Path>, concurrency: usize, polish: bool) -> Result<()> {
    let mut m = Model::load(model)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    if concurrency > 1 {
        return stream_capacity(&mut m, &rows, packet_ms, mode, every_ms, concurrency);
    }
    let cache = match mode {
        "cache" => true,
        "redecode" => false,
        _ => return Err(anyhow!("--mode takes cache or redecode")),
    };
    if cache {
        // the stream normalises with the fixed statistics; the one-shot comparison must too
        let g = m.global_norm().ok_or_else(|| anyhow!("--mode cache needs a checkpoint with preprocessor.global_stats"))?;
        m.set_norm(g);
        if m.stream_cfg().is_none() {
            return Err(anyhow!("--mode cache needs a cache-aware streaming checkpoint; this one is offline (use --mode redecode)"));
        }
    }
    let fs = m.enc_frame_s() as f64;
    let sr = m.cfg.sample_rate;
    let packet = sr * packet_ms / 1000;
    let every = sr * every_ms / 1000;
    // warm-up
    if let Some(r) = rows.first() {
        let s = read_wav_16k(Path::new(&r.audio_filepath))?;
        m.transcribe(&s)?;
    }
    let mut utts = Vec::with_capacity(rows.len());
    let (mut n_same, mut all_delay, mut all_lag, mut all_step_ms, mut all_final_ms, mut all_compute_ms, mut all_revisions, mut all_retracted, mut all_partials) =
        (0usize, Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut audio_total = 0.0;
    for r in &rows {
        let samples = read_wav_16k(Path::new(&r.audio_filepath))?;
        audio_total += r.duration;
        let one_shot = m.transcribe(&samples)?;
        // snapshots of the token sequence shown to the user: (audio time, tokens, the frame of the
        // last shown token, compute ms of the step)
        let mut snaps: Vec<Vec<usize>> = Vec::new();
        let mut times: Vec<f64> = Vec::new();
        let mut last_frames: Vec<Option<usize>> = Vec::new();
        let mut step_ms: Vec<f64> = Vec::new();
        let mut events = Vec::new();
        let (text, frames, tokens, steps_json) = if cache {
            let mut s = typhoon_asr::StreamSession::with_polish(&m, polish)?;
            let mut pos = 0;
            while pos < samples.len() {
                let end = (pos + packet).min(samples.len());
                let ev = s.push(&samples[pos..end]);
                events.extend(ev);
                pos = end;
            }
            events.extend(s.finish());
            // one snapshot per step (the text after it)
            let mut acc: Vec<usize> = Vec::new();
            let mut last_frame = None;
            let mut ei = 0;
            for st in &s.stats {
                while ei < events.len() && events[ei].step == st.step {
                    acc.push(events[ei].token);
                    last_frame = Some(events[ei].frame);
                    ei += 1;
                }
                snaps.push(acc.clone());
                times.push(st.audio_s);
                last_frames.push(last_frame);
                step_ms.push(st.enc_ms + st.dec_ms + st.feat_ms);
            }
            let tr = s.transcript(None)?;
            if polish {
                // the final decode is one more step the user waits for after the last chunk
                step_ms.push(tr.timing.dec_ms - s.stats.iter().map(|st| st.dec_ms).sum::<f64>());
                snaps.push(tr.tokens.clone());
                times.push(s.audio_s());
                last_frames.push(tr.frames.last().copied());
            }
            let steps_json: Vec<serde_json::Value> = s.stats.iter().map(|st| serde_json::json!({
                "step": st.step, "feat_frames": st.feat_frames, "enc_frames": st.enc_frames, "audio_s": st.audio_s,
                "feat_ms": st.feat_ms, "enc_ms": st.enc_ms, "dec_ms": st.dec_ms, "emitted": st.n_emitted})).collect();
            (tr.text, tr.frames, tr.tokens, steps_json)
        } else {
            // the offline model re-decodes the utterance so far every `every` samples and at the end
            let mut cuts: Vec<usize> = (1..).map(|k| k * every).take_while(|&c| c < samples.len()).collect();
            cuts.push(samples.len());
            let mut last = None;
            let mut steps_json = Vec::new();
            for &c in &cuts {
                let t0 = Instant::now();
                let tr = m.transcribe(&samples[..c])?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                snaps.push(tr.tokens.clone());
                times.push(c as f64 / sr as f64);
                last_frames.push(tr.frames.last().copied());
                step_ms.push(ms);
                steps_json.push(serde_json::json!({"audio_s": c as f64 / sr as f64, "ms": ms, "n_tokens": tr.tokens.len(), "text": tr.text}));
                last = Some(tr);
            }
            let tr = last.unwrap();
            (tr.text, tr.frames, tr.tokens, steps_json)
        };
        let same = text == one_shot.text;
        n_same += same as usize;
        // when each final token became final, relative to the end of its emission frame
        let st = stable_times(&snaps, &times, &tokens);
        let delays: Vec<f64> = st.iter().zip(frames.iter()).map(|(t, f)| t - (*f + 1) as f64 * fs).collect();
        // lag of the shown text behind the audio at every snapshot that has text: audio time minus
        // the end of the frame of the last token on display (whatever a later snapshot does to it)
        let mut lags = Vec::new();
        for (k, lf) in last_frames.iter().enumerate() {
            if let Some(f) = lf {
                lags.push(times[k] - (*f + 1) as f64 * fs);
            }
        }
        // revisions: snapshots whose predecessor is not a prefix of them
        let mut revisions = 0usize;
        let mut retracted = 0usize;
        for k in 1..snaps.len() {
            let common = snaps[k - 1].iter().zip(snaps[k].iter()).take_while(|(a, b)| a == b).count();
            if common < snaps[k - 1].len() {
                revisions += 1;
                retracted += snaps[k - 1].len() - common;
            }
        }
        let compute: f64 = step_ms.iter().sum();
        let final_ms = step_ms.last().copied().unwrap_or(0.0);
        all_delay.extend(delays.iter().cloned());
        all_lag.extend(lags.iter().cloned());
        all_step_ms.extend(step_ms.iter().cloned());
        all_final_ms.push(final_ms);
        all_compute_ms.push(compute);
        all_revisions.push(revisions as f64);
        all_retracted.push(retracted as f64);
        all_partials.push(snaps.len() as f64);
        utts.push(serde_json::json!({
            "id": r.id, "duration": r.duration, "ref": r.text, "hyp": text, "one_shot": one_shot.text, "same_as_one_shot": same,
            "n_tokens": tokens.len(), "steps": snaps.len(), "compute_ms": compute, "final_ms": final_ms,
            "delay_mean_s": mean(&delays), "lag_mean_s": mean(&lags), "revisions": revisions, "tokens_retracted": retracted,
            "step_ms": step_ms, "steps_detail": steps_json,
            "events": events.iter().map(|e| serde_json::json!({"token": e.token, "frame": e.frame, "step": e.step, "audio_s": e.audio_s})).collect::<Vec<_>>(),
        }));
    }
    let n = rows.len();
    let summary = serde_json::json!({
        "engine": "typhoon-asr-rust", "backend": m.backend(), "mode": mode, "final": if cache { if polish { "polish" } else { "stream" } } else { "redecode" }, "packet_ms": packet_ms, "every_ms": if cache { serde_json::Value::Null } else { serde_json::json!(every_ms) },
        "model": model.file_name().map(|n| n.to_string_lossy().to_string()), "model_info": m.info(), "stream_cfg": m.stream_cfg(),
        "manifest": manifest, "n_utts": n, "threads": typhoon_asr::pool::threads(), "audio_seconds": audio_total,
        "same_as_one_shot": n_same, "token_delay_s": {"mean": mean(&all_delay), "p50": pct(&all_delay, 50.0), "p90": pct(&all_delay, 90.0), "max": all_delay.iter().cloned().fold(f64::NEG_INFINITY, f64::max)},
        "lag_s": {"mean": mean(&all_lag), "p50": pct(&all_lag, 50.0), "p90": pct(&all_lag, 90.0)},
        "step_ms": {"mean": mean(&all_step_ms), "p50": pct(&all_step_ms, 50.0), "p90": pct(&all_step_ms, 90.0), "p99": pct(&all_step_ms, 99.0), "max": all_step_ms.iter().cloned().fold(f64::NEG_INFINITY, f64::max)},
        "final_ms": {"mean": mean(&all_final_ms), "p50": pct(&all_final_ms, 50.0), "p90": pct(&all_final_ms, 90.0)},
        "compute_ms_per_utt": {"mean": mean(&all_compute_ms), "p50": pct(&all_compute_ms, 50.0)},
        "compute_per_audio": mean(&all_compute_ms) / 1000.0 / (audio_total / n as f64),
        "partials_per_utt": mean(&all_partials), "revisions_per_utt": mean(&all_revisions), "tokens_retracted_per_utt": mean(&all_retracted),
        "utts": utts,
    });
    let mut brief = summary.clone();
    brief.as_object_mut().unwrap().remove("utts");
    println!("{}", serde_json::to_string_pretty(&brief)?);
    if let Some(o) = out {
        if let Some(p) = o.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(o, serde_json::to_string(&summary)?)?;
        eprintln!("wrote {}", o.display());
    }
    Ok(())
}

/// `stream --concurrency N`: N threads each stream their share of the manifest (packets fed as
/// fast as the engine takes them, every stream's state its own); the result is how many seconds
/// of audio the machine streams per second of wall time = how many real-time streams it holds.
fn stream_capacity(m: &mut Model, rows: &[ManifestRow], packet_ms: usize, mode: &str, every_ms: usize, concurrency: usize) -> Result<()> {
    let cache = mode == "cache";
    if cache {
        let g = m.global_norm().ok_or_else(|| anyhow!("--mode cache needs a checkpoint with preprocessor.global_stats"))?;
        m.set_norm(g);
    }
    let sr = m.cfg.sample_rate;
    let packet = sr * packet_ms / 1000;
    let every = sr * every_ms / 1000;
    let audio: Vec<Vec<f32>> = rows.iter().map(|r| read_wav_16k(Path::new(&r.audio_filepath))).collect::<Result<_>>()?;
    let audio_total: f64 = rows.iter().map(|r| r.duration).sum();
    let m: &Model = m;
    let t0 = Instant::now();
    let step_ms: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..concurrency)
            .map(|w| {
                let audio = &audio;
                sc.spawn(move || -> Result<Vec<f64>> {
                    let mut ms = Vec::new();
                    for (i, s) in audio.iter().enumerate() {
                        if i % concurrency != w {
                            continue;
                        }
                        if cache {
                            let mut ses = typhoon_asr::StreamSession::new(m)?;
                            let mut pos = 0;
                            while pos < s.len() {
                                let end = (pos + packet).min(s.len());
                                ses.push(&s[pos..end]);
                                pos = end;
                            }
                            ses.finish();
                            ms.extend(ses.stats.iter().map(|st| st.enc_ms + st.dec_ms + st.feat_ms));
                        } else {
                            let mut cuts: Vec<usize> = (1..).map(|k| k * every).take_while(|&c| c < s.len()).collect();
                            cuts.push(s.len());
                            for &c in &cuts {
                                let t = Instant::now();
                                m.transcribe(&s[..c])?;
                                ms.push(t.elapsed().as_secs_f64() * 1000.0);
                            }
                        }
                    }
                    Ok(ms)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("stream thread")).collect::<Result<Vec<_>>>()
    })?;
    let wall = t0.elapsed().as_secs_f64();
    let all: Vec<f64> = step_ms.into_iter().flatten().collect();
    let summary = serde_json::json!({
        "mode": mode, "concurrency": concurrency, "threads_per_stream": typhoon_asr::pool::threads(), "n_utts": rows.len(),
        "audio_seconds": audio_total, "wall_seconds": wall, "audio_per_wall": audio_total / wall,
        "step_ms": {"mean": mean(&all), "p50": pct(&all, 50.0), "p90": pct(&all, 90.0), "p99": pct(&all, 99.0)},
        "backend": m.backend(),
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}

// ---------------------------------------------------------------------------------- batch check

/// Transcribe the manifest in batches of every size in `sizes` with `Model::transcribe_batch` and
/// compare with one utterance at a time: tokens, frames and durations of every transcript, the
/// encoder output bit for bit, and the time per utterance. The two ways alternate chunk by chunk
/// (the chunk one at a time, then the same chunk as a batch), so whatever else slows the machine
/// during the run slows both.
fn batch_check(model: &Path, manifest: &Path, limit: Option<usize>, sizes: &[usize], out: Option<&Path>) -> Result<()> {
    use typhoon_asr::tensor::Mat;
    let m = Model::load(model)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    let audio: Vec<Vec<f32>> = rows.iter().map(|r| read_wav_16k(Path::new(&r.audio_filepath))).collect::<Result<_>>()?;
    let n = audio.len() as f64;
    let audio_s: f64 = audio.iter().map(|a| a.len() as f64 / 16000.0).sum();
    for s in audio.iter().take(3) {
        m.transcribe(s)?;
    }
    let prof = typhoon_asr::profile::enabled();
    let mut batched = Vec::new();
    for &b in sizes {
        let (mut same, mut diff) = (0usize, 0usize);
        // [feat, enc, dec] per way, summed over utterances
        let (mut st, mut bt) = ([0.0f64; 3], [0.0f64; 3]);
        let (mut single_ms, mut single_lat, mut batch_ms) = (0.0f64, Vec::new(), Vec::new());
        for chunk in audio.chunks(b) {
            let t = Instant::now();
            let mut one = Vec::with_capacity(chunk.len());
            for s in chunk {
                let tr = m.transcribe(s)?;
                st[0] += tr.timing.feat_ms;
                st[1] += tr.timing.enc_ms;
                st[2] += tr.timing.dec_ms;
                single_lat.push(tr.timing.total_ms);
                one.push(tr);
            }
            single_ms += t.elapsed().as_secs_f64() * 1000.0;
            let refs: Vec<&[f32]> = chunk.iter().map(|v| v.as_slice()).collect();
            let t = Instant::now();
            let trs = m.transcribe_batch(&refs)?;
            batch_ms.push(t.elapsed().as_secs_f64() * 1000.0);
            for (s, tr) in one.iter().zip(trs.iter()) {
                bt[0] += tr.timing.feat_ms;
                bt[1] += tr.timing.enc_ms;
                bt[2] += tr.timing.dec_ms;
                if s.tokens == tr.tokens && s.frames == tr.frames && s.durations == tr.durations && s.text == tr.text {
                    same += 1;
                } else {
                    diff += 1;
                    if diff <= 3 {
                        eprintln!("  DIFF single  {:?}\n       batched {:?}", s.tokens, tr.tokens);
                    }
                }
            }
        }
        let batch_total: f64 = batch_ms.iter().sum();
        if prof {
            eprintln!("### batch {b} (one at a time and batched together), {} utterances", audio.len());
            typhoon_asr::profile::report();
        }
        // the encoder output bit for bit (not timed)
        let (mut enc_same, mut enc_diff, mut max_abs) = (0usize, 0usize, 0.0f32);
        for chunk in audio.chunks(b) {
            let feats: Vec<Mat> = chunk.iter().map(|s| m.mel.compute(s)).collect();
            let encs = m.encoder.forward_batch(&feats.iter().collect::<Vec<_>>());
            for (f, e) in feats.iter().zip(encs.iter()) {
                let one = m.encoder.forward(f);
                if one.rows == e.rows && one.data.iter().zip(e.data.iter()).all(|(a, b)| a.to_bits() == b.to_bits()) {
                    enc_same += 1;
                } else {
                    enc_diff += 1;
                    for (a, b) in one.data.iter().zip(e.data.iter()) {
                        max_abs = max_abs.max((a - b).abs());
                    }
                }
            }
        }
        if prof {
            typhoon_asr::profile::report(); // the comparison pass: not part of the timing
        }
        let r = serde_json::json!({
            "batch": b,
            "single": {"ms_per_utt": single_ms / n, "feat_ms": st[0] / n, "enc_ms": st[1] / n, "dec_ms": st[2] / n,
                       "p50_ms": pct(&single_lat, 50.0), "p99_ms": pct(&single_lat, 99.0), "rtfx": audio_s / (single_ms / 1000.0)},
            "batched": {"ms_per_utt": batch_total / n, "feat_ms": bt[0] / n, "enc_ms": bt[1] / n, "dec_ms": bt[2] / n,
                        "batch_ms_mean": batch_total / batch_ms.len() as f64, "batch_ms_p50": pct(&batch_ms, 50.0), "batch_ms_p99": pct(&batch_ms, 99.0),
                        "rtfx": audio_s / (batch_total / 1000.0)},
            "speedup": single_ms / batch_total,
            "transcripts_identical": same, "transcripts_different": diff,
            "encoder_bit_identical": enc_same, "encoder_different": enc_diff, "encoder_max_abs_diff": max_abs,
        });
        eprintln!(
            "batch {b:2}: one at a time {:6.2} ms/utt (enc {:5.2} dec {:4.2}) | batched {:6.2} ms/utt (enc {:5.2} dec {:4.2}) | x{:.2} | transcripts {same}/{} identical, encoder bits {enc_same}/{}",
            single_ms / n, st[1] / n, st[2] / n, batch_total / n, bt[1] / n, bt[2] / n, single_ms / batch_total, same + diff, enc_same + enc_diff
        );
        batched.push(r);
    }
    let summary = serde_json::json!({
        "engine": "typhoon-asr-rust", "backend": m.backend(), "mode": "batch",
        "model": model.file_name().map(|n| n.to_string_lossy().to_string()),
        "manifest": manifest, "n_utts": rows.len(), "audio_seconds": audio_s, "threads": typhoon_asr::pool::threads(),
        "sizes": batched,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    if let Some(o) = out {
        if let Some(p) = o.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(o, serde_json::to_string(&summary)?)?;
        eprintln!("wrote {}", o.display());
    }
    Ok(())
}

// ---------------------------------------------------------------------------------- verify

#[derive(Deserialize)]
struct RefMeta {
    id: String,
    n_samples: usize,
    audio: Vec<usize>,
    feats: Vec<usize>,
    pre_encode: Vec<usize>,
    pos_emb: Vec<usize>,
    encoder: Vec<usize>,
    tokens: Vec<usize>,
    text: String,
    #[serde(default)]
    timestamps: Option<Vec<usize>>,
    #[serde(default)]
    ctc_tokens: Option<Vec<usize>>,
    #[serde(default)]
    ctc_text: Option<String>,
    #[serde(default)]
    ctc_logprobs: Option<Vec<usize>>,
    #[serde(rename = "ref")]
    reference: String,
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let b = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

/// Returns the relative L1 error (sum|d| / sum|want|).
fn diff_report(name: &str, got: &[f32], want: &[f32]) -> f32 {
    if got.len() != want.len() {
        println!("  {name:12} SIZE MISMATCH got {} want {}", got.len(), want.len());
        return f32::INFINITY;
    }
    let mut max = 0.0f32;
    let mut sum = 0.0f64;
    let mut ref_abs = 0.0f64;
    for (g, w) in got.iter().zip(want.iter()) {
        let d = (g - w).abs();
        if d > max {
            max = d;
        }
        sum += d as f64;
        ref_abs += w.abs() as f64;
    }
    let mean = sum / got.len() as f64;
    let rel = sum / ref_abs.max(1e-12);
    println!("  {name:12} max|d| {max:.3e}  mean|d| {mean:.3e}  rel {rel:.3e}  (n={})", got.len());
    rel as f32
}

fn verify(model: &Path, ref_dir: &Path) -> Result<()> {
    let m = Model::load(model)?;
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(ref_dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.join("meta.json").exists())
        .collect();
    dirs.sort();
    if dirs.is_empty() {
        return Err(anyhow!("no reference dumps under {}", ref_dir.display()));
    }
    let mut all_ok = true;
    let bf16 = m.amx_layers > 0 || m.q8_layers > 0;
    for d in dirs {
        let meta: RefMeta = serde_json::from_str(&std::fs::read_to_string(d.join("meta.json"))?)?;
        println!("== {} ({} samples)", meta.id, meta.n_samples);
        let audio = read_f32(&d.join("audio.f32"))?;
        assert_eq!(audio.len(), meta.audio[0]);
        // features: NeMo dumps [80, T]; ours is [T, 80]
        let feats = m.features(&audio);
        let want = read_f32(&d.join("feats.f32"))?;
        let (nm, tf) = (meta.feats[0], meta.feats[1]);
        let mut want_tm = vec![0.0f32; want.len()];
        for c in 0..nm {
            for t in 0..tf {
                want_tm[t * nm + c] = want[c * tf + t];
            }
        }
        println!("  frames: got {} want {}", feats.rows, tf);
        diff_report("feats", &feats.data, &want_tm);
        let (pre, scaled, l0) = m.encoder.forward_debug(&feats, 1);
        println!("  enc frames: got {} want {}", pre.rows, meta.pre_encode[0]);
        diff_report("pre_encode", &pre.data, &read_f32(&d.join("pre_encode.f32"))?);
        diff_report("xscaled", &scaled.data, &read_f32(&d.join("xscaled.f32"))?);
        let pe = typhoon_asr::encoder::rel_pos_emb(pre.rows, m.encoder.d_model);
        assert_eq!(meta.pos_emb[0], 2 * pre.rows - 1);
        diff_report("pos_emb", &pe.data, &read_f32(&d.join("pos_emb.f32"))?);
        diff_report("layer0", &l0.data, &read_f32(&d.join("layer0.f32"))?);
        let enc = m.encoder.forward(&feats);
        let dmax = diff_report("encoder", &enc.data, &read_f32(&d.join("encoder.f32"))?);
        let _ = meta.encoder;
        // ---- transducer head (RNN-T or TDT)
        let dt = m.decoder_type();
        let dec = m.decoder.greedy(&enc);
        let text = m.tokenizer.decode(&dec.tokens);
        let tok_ok = dec.tokens == meta.tokens;
        let txt_ok = text == meta.text;
        let ts_ok = meta.timestamps.as_ref().map_or(true, |ts| *ts == dec.frames);
        println!("  {dt} tokens {} (got {} want {}), timestamps {}", if tok_ok { "MATCH" } else { "DIFF" }, dec.tokens.len(), meta.tokens.len(), if ts_ok { "MATCH" } else { "DIFF" });
        println!("  {dt} text   {}\n    got : {}\n    nemo: {}\n    ref : {}", if txt_ok { "MATCH" } else { "DIFF" }, text, meta.text, meta.reference);
        if (!bf16 && !(txt_ok && ts_ok)) || dmax > 2e-2 {
            all_ok = false;
        }
        if bf16 && !txt_ok {
            println!("  (bf16 mode: text differs by a near-tie decision; numeric error {dmax:.2e} is within tolerance)");
        }
        // ---- CTC head
        if let (Some(ctc), Some(want_tokens)) = (&m.ctc, &meta.ctc_tokens) {
            if let Some(shape) = &meta.ctc_logprobs {
                let lp = ctc.log_probs(&enc);
                assert_eq!(shape[0], lp.rows);
                let rel = diff_report("ctc_logprobs", &lp.data, &read_f32(&d.join("ctc_logprobs.f32"))?);
                if rel > 2e-2 {
                    all_ok = false;
                }
            }
            let cd = ctc.greedy(&enc);
            let ctext = m.tokenizer.decode(&cd.tokens);
            let c_ok = &cd.tokens == want_tokens;
            println!("  ctc tokens {} (got {} want {})\n    got : {}\n    nemo: {}", if c_ok { "MATCH" } else { "DIFF" }, cd.tokens.len(), want_tokens.len(), ctext, meta.ctc_text.as_deref().unwrap_or(""));
            if !bf16 && !c_ok {
                all_ok = false;
            }
        }
        let _ = Mat::zeros(1, 1);
    }
    println!("{} ({})", if all_ok { "ALL MATCH" } else { "MISMATCHES FOUND" }, m.backend());
    Ok(())
}

// ---------------------------------------------------------------------------------- PoopeyASR checkpoints

fn poopey_load(model: &Path) -> Result<(PoopeyModel, f64)> {
    let t = Instant::now();
    let m = PoopeyModel::load(model)?;
    let load_ms = t.elapsed().as_secs_f64() * 1000.0;
    eprintln!("model loaded in {load_ms:.0} ms, backend {}, PoopeyASR, {:.1}M parameters", m.backend(), m.n_params() as f64 / 1e6);
    Ok((m, load_ms))
}

/// `--keywords` for a PoopeyASR checkpoint: the words of the model's own word boost (an entry's
/// spoken forms are for the FastConformer models and are not read here).
fn poopey_boost(m: &PoopeyModel, keywords: Option<&str>, score: f64) -> Result<Option<std::sync::Arc<poopey::WordBoost>>> {
    let Some(k) = keywords else { return Ok(None) };
    let words: Vec<String> = read_keyword_arg(k)?.into_iter().map(|e| e.text).collect();
    let b = m.word_boost(&words, score);
    for (w, bad) in &b.left_out {
        eprintln!("boost word {w:?} left out: the model never writes {bad}");
    }
    eprintln!("word boost: {} words, {score} a character", b.words.len());
    Ok(Some(b))
}

fn poopey_transcribe(model: &Path, files: &[PathBuf], keywords: Option<&str>, score: f64, as_stream: bool) -> Result<()> {
    let (m, _) = poopey_load(model)?;
    let boost = poopey_boost(&m, keywords, score)?;
    for f in files {
        let samples = read_wav_16k(f)?;
        let audio_s = samples.len() as f64 / 16000.0;
        if as_stream {
            // the file in pieces of 100 ms, as fast as the engine takes them
            let mut s = m.stream();
            if let Some(b) = &boost {
                s = s.with_boost(b.clone());
            }
            let t = Instant::now();
            for piece in samples.chunks(1600) {
                s.feed(piece);
            }
            s.finish();
            let r = s.result_tidied();
            println!(
                "{}",
                serde_json::json!({
                    "file": f, "audio_s": audio_s, "decoder": "poopey-ctc", "mode": "stream", "text": r.text, "syllables": r.syllables,
                    "chunks": s.reads, "chunk_ms": s.work_s * 1000.0 / s.reads.max(1) as f64, "total_ms": t.elapsed().as_secs_f64() * 1000.0,
                })
            );
            continue;
        }
        let tr = m.recognize(&samples, boost.as_ref())?;
        typhoon_asr::profile::report();
        println!(
            "{}",
            serde_json::json!({
                "file": f, "audio_s": audio_s, "decoder": "poopey-ctc", "text": tr.text,
                "syllables": tr.syllables, "frames": tr.n_frames, "n_syllables": tr.n_syllables, "places": tr.n_places,
                "feat_ms": tr.timing.feat_ms, "enc_ms": tr.timing.enc_ms, "dec_ms": tr.timing.dec_ms, "total_ms": tr.timing.total_ms,
            })
        );
    }
    Ok(())
}

/// `stream` for a PoopeyASR checkpoint: every utterance of the manifest through the model's own
/// stream (640 ms chunks), the audio arriving in packets. Per utterance: the stream's text, the
/// one-shot text beside it (the two readings differ by design: the stream sees one chunk ahead),
/// the work of every chunk, and how far the final text is behind the audio. `--concurrency N`:
/// N threads each stream their share, for how many real-time streams the machine holds.
fn poopey_stream_sim(model: &Path, manifest: &Path, limit: Option<usize>, packet_ms: usize, out: Option<&Path>, concurrency: usize) -> Result<()> {
    let (m, _) = poopey_load(model)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    let packet = (16 * packet_ms).max(1);
    let audio_total: f64 = rows.iter().map(|r| r.duration).sum();
    if concurrency > 1 {
        let audio: Vec<Vec<f32>> = rows.iter().map(|r| read_wav_16k(Path::new(&r.audio_filepath))).collect::<Result<_>>()?;
        let m = &m;
        let t0 = Instant::now();
        let step_ms: Vec<Vec<f64>> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..concurrency)
                .map(|w| {
                    let audio = &audio;
                    sc.spawn(move || {
                        let mut ms = Vec::new();
                        for s in audio.iter().skip(w).step_by(concurrency) {
                            let mut st = m.stream();
                            for piece in s.chunks(packet) {
                                let t = Instant::now();
                                if st.feed(piece) > 0 {
                                    ms.push(t.elapsed().as_secs_f64() * 1000.0);
                                }
                            }
                            let t = Instant::now();
                            st.finish();
                            ms.push(t.elapsed().as_secs_f64() * 1000.0);
                        }
                        ms
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("stream thread")).collect()
        });
        let wall = t0.elapsed().as_secs_f64();
        let all: Vec<f64> = step_ms.into_iter().flatten().collect();
        let summary = serde_json::json!({
            "mode": "poopey-stream", "concurrency": concurrency, "threads_per_stream": typhoon_asr::pool::threads(), "n_utts": rows.len(),
            "audio_seconds": audio_total, "wall_seconds": wall, "audio_per_wall": audio_total / wall,
            "step_ms": {"mean": mean(&all), "p50": pct(&all, 50.0), "p90": pct(&all, 90.0), "p99": pct(&all, 99.0)},
            "backend": m.backend(),
        });
        println!("{}", serde_json::to_string_pretty(&summary)?);
        return Ok(());
    }
    let (mut utts, mut all_step, mut all_final, mut all_lag) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut n_same, mut compute_total) = (0usize, 0.0f64);
    for r in &rows {
        let s = read_wav_16k(Path::new(&r.audio_filepath))?;
        let one_shot = m.transcribe(&s)?;
        let mut st = m.stream();
        let (mut step_ms, mut lags) = (Vec::new(), Vec::new());
        let mut settled = 0usize;
        for piece in s.chunks(packet) {
            let t = Instant::now();
            if st.feed(piece) > 0 {
                step_ms.push(t.elapsed().as_secs_f64() * 1000.0);
                // how long after its end a syllable became final, in audio time
                let res = st.result();
                for syl in &res.syllables[settled..] {
                    lags.push(st.audio_s() - syl.end);
                }
                settled = res.syllables.len();
            }
        }
        let t = Instant::now();
        st.finish();
        let final_ms = t.elapsed().as_secs_f64() * 1000.0;
        step_ms.push(final_ms);
        let res = st.result();
        let same = res.text == one_shot.text;
        n_same += same as usize;
        compute_total += st.work_s;
        all_step.extend(step_ms.iter().cloned());
        all_final.push(final_ms);
        all_lag.extend(lags.iter().cloned());
        utts.push(serde_json::json!({
            "id": r.id, "duration": r.duration, "ref": r.text, "hyp": res.text, "syllables": res.syllables, "one_shot": one_shot.text, "same_as_one_shot": same,
            "chunks": st.reads, "compute_ms": st.work_s * 1000.0, "final_ms": final_ms, "step_ms": step_ms, "lag_mean_s": mean(&lags),
        }));
    }
    let n = rows.len();
    let summary = serde_json::json!({
        "engine": "typhoon-asr-rust", "backend": m.backend(), "mode": "poopey-stream", "packet_ms": packet_ms, "chunk_ms": m.cfg.chunk_ms,
        "model": model.file_name().map(|n| n.to_string_lossy().to_string()),
        "model_info": {"family": "poopeyasr", "params_m": (m.n_params() as f64 / 1e5).round() / 10.0},
        "manifest": manifest, "n_utts": n, "threads": typhoon_asr::pool::threads(), "audio_seconds": audio_total,
        "same_as_one_shot": n_same,
        "lag_s": {"mean": mean(&all_lag), "p50": pct(&all_lag, 50.0), "p90": pct(&all_lag, 90.0)},
        "step_ms": {"mean": mean(&all_step), "p50": pct(&all_step, 50.0), "p90": pct(&all_step, 90.0), "p99": pct(&all_step, 99.0), "max": all_step.iter().cloned().fold(f64::NEG_INFINITY, f64::max)},
        "final_ms": {"mean": mean(&all_final), "p50": pct(&all_final, 50.0), "p90": pct(&all_final, 90.0)},
        "compute_per_audio": compute_total / audio_total,
        "utts": utts,
    });
    let mut brief = summary.clone();
    brief.as_object_mut().unwrap().remove("utts");
    println!("{}", serde_json::to_string_pretty(&brief)?);
    if let Some(o) = out {
        if let Some(p) = o.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(o, serde_json::to_string(&summary)?)?;
        eprintln!("wrote {}", o.display());
    }
    Ok(())
}

/// `bench` for a PoopeyASR checkpoint: the same summary as the FastConformer one.
fn poopey_bench(model: &Path, manifest: &Path, limit: Option<usize>, warmup: usize, out: Option<&Path>) -> Result<()> {
    let (m, load_ms) = poopey_load(model)?;
    let mut rows = read_manifest(manifest)?;
    if let Some(l) = limit {
        rows.truncate(l);
    }
    for r in rows.iter().take(warmup) {
        m.transcribe(&read_wav_16k(Path::new(&r.audio_filepath))?)?;
    }
    let mut utts = Vec::with_capacity(rows.len());
    let mut lat = Vec::with_capacity(rows.len());
    let mut audio_total = 0.0;
    let wall0 = Instant::now();
    for r in &rows {
        let s = read_wav_16k(Path::new(&r.audio_filepath))?;
        let tr = m.transcribe(&s)?;
        audio_total += r.duration;
        lat.push(tr.timing.total_ms / 1000.0);
        utts.push(serde_json::json!({
            "id": r.id, "duration": r.duration, "ref": r.text, "hyp": tr.text,
            "total_s": tr.timing.total_ms / 1000.0, "feat_s": tr.timing.feat_ms / 1000.0,
            "enc_s": tr.timing.enc_ms / 1000.0, "dec_s": tr.timing.dec_ms / 1000.0,
            "frames": tr.n_frames, "n_syllables": tr.n_syllables,
        }));
    }
    let wall = wall0.elapsed().as_secs_f64();
    typhoon_asr::profile::report();
    let mean = lat.iter().sum::<f64>() / lat.len() as f64;
    let summary = serde_json::json!({
        "engine": "typhoon-asr-rust", "backend": m.backend(), "head": "poopey-ctc", "mode": "latency",
        "model": model.file_name().map(|n| n.to_string_lossy().to_string()),
        "model_info": {"family": "poopeyasr", "params_m": (m.n_params() as f64 / 1e5).round() / 10.0},
        "manifest": manifest, "n_utts": rows.len(),
        "threads": typhoon_asr::pool::threads(), "model_load_s": load_ms / 1000.0,
        "audio_seconds": audio_total, "wall_seconds": wall, "rtfx": audio_total / wall,
        "latency_s": {"n": lat.len(), "mean": mean, "p50": pct(&lat, 50.0), "p90": pct(&lat, 90.0),
                      "p95": pct(&lat, 95.0), "p99": pct(&lat, 99.0),
                      "min": lat.iter().cloned().fold(f64::INFINITY, f64::min),
                      "max": lat.iter().cloned().fold(f64::NEG_INFINITY, f64::max)},
        "rtf_mean": lat.iter().zip(rows.iter()).map(|(l, r)| l / r.duration).sum::<f64>() / lat.len() as f64,
        "utts": utts,
    });
    let mut brief = summary.clone();
    brief.as_object_mut().unwrap().remove("utts");
    println!("{}", serde_json::to_string_pretty(&brief)?);
    if let Some(o) = out {
        if let Some(p) = o.parent() {
            std::fs::create_dir_all(p)?;
        }
        std::fs::write(o, serde_json::to_string(&summary)?)?;
        eprintln!("wrote {}", o.display());
    }
    Ok(())
}

#[derive(Deserialize, PartialEq, Debug)]
struct PoopeyRefSyl {
    start: f64,
    end: f64,
    text: String,
}

#[derive(Deserialize)]
struct PoopeyRefRow {
    name: String,
    audio_filepath: String,
    text: String,
    /// the model's own stream over the clip (infer.py)
    stream_text: Option<String>,
    stream_syllables: Option<Vec<PoopeyRefSyl>>,
    /// with the reference package: boost words, the clip whole and as a stream with them, and
    /// the clip as the package's recognizer reads it (cut at pauses, tidied)
    boost_words: Option<Vec<String>>,
    boost_text: Option<String>,
    boost_stream_text: Option<String>,
    recognize_text: Option<String>,
    recognize_syllables: Option<Vec<PoopeyRefSyl>>,
    recognize_stream_syllables: Option<Vec<PoopeyRefSyl>>,
}

fn poopey_same_syllables(got: &[poopey::Syllable], want: &[PoopeyRefSyl]) -> bool {
    got.len() == want.len() && got.iter().zip(want).all(|(g, w)| g.text == w.text && (g.start - w.start).abs() < 1e-6 && (g.end - w.end).abs() < 1e-6)
}

/// `verify` for a PoopeyASR checkpoint, against what the model's own `infer.py` computes: every
/// stage of every clip of the reference directory and the text, then the model's own stream over the clip
/// (text and syllable times, fed in pieces of two sizes), and, when the reference was written
/// with the model's package, the boost words and the recognizer for recordings of any length.
/// On the f32 path every stage has to agree to float precision and every text has to be the
/// reference's; with AMX the linear layers round to bf16, the stages are reported and a text may
/// differ at a near-tie.
fn poopey_verify(model: &Path, ref_dir: &Path) -> Result<()> {
    let (m, _) = poopey_load(model)?;
    let manifest = ref_dir.join("manifest.jsonl");
    let rows: Vec<PoopeyRefRow> = std::fs::read_to_string(&manifest)
        .with_context(|| format!("read {} (the reference directory's list of clips)", manifest.display()))?
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(serde_json::from_str)
        .collect::<std::result::Result<_, _>>()?;
    if rows.is_empty() {
        return Err(anyhow!("no clips in {}", manifest.display()));
    }
    let exact = m.amx_layers == 0 && m.int8_layers == 0;
    let (mut texts_equal, mut worst_rel, mut all_ok) = (0usize, 0f32, true);
    let mut extra: std::collections::BTreeMap<String, (usize, usize)> = std::collections::BTreeMap::new();
    for r in &rows {
        let samples = read_wav_16k(Path::new(&r.audio_filepath))?;
        let (tr, taps) = m.transcribe_tapped(&samples)?;
        println!("== {} ({} samples, {} frames, {} syllables)", r.name, samples.len(), tr.n_frames, tr.n_syllables);
        let stages = ref_dir.join(format!("{}.safetensors", r.name));
        match if stages.exists() { poopey::compare_with_reference(&taps, &stages) } else { Ok(Vec::new()) } {
            // (a reference written with --texts-only has no stages: the texts below are the check)
            Ok(diffs) => {
                for d in &diffs {
                    let rel = d.max_abs_diff / d.ref_max_abs.max(1e-6);
                    println!("  {:8} {:>5}x{:<5} max|d| {:.3e}  rel {:.3e}", d.stage, d.shape.0, d.shape.1, d.max_abs_diff, rel);
                    // indices (ends, tokens, slots) are exact or wrong; activations are judged relative to their size
                    let index = matches!(d.stage.as_str(), "ends" | "tokens" | "slots" | "places");
                    if !index {
                        worst_rel = worst_rel.max(rel);
                    }
                    if exact && ((index && d.max_abs_diff != 0.0) || (!index && rel > 1e-3)) {
                        all_ok = false;
                    }
                }
            }
            Err(e) => {
                // a different cut: nothing after it lines up
                println!("  stages not comparable: {e}");
                if exact {
                    all_ok = false;
                }
            }
        }
        let same = tr.text == r.text;
        texts_equal += same as usize;
        println!("  text {}\n    got : {}\n    ref : {}", if same { "MATCH" } else { "DIFF" }, tr.text, r.text);
        if exact && !same {
            all_ok = false;
        }
        // one more check of the same kind: `what` equal to the reference, or the verdict fails on the exact path
        let mut check = |what: &str, same: bool, got: &str, want: &str| {
            extra.entry(what.to_string()).or_insert((0usize, 0usize)).1 += 1;
            if same {
                extra.get_mut(what).expect("inserted above").0 += 1;
                println!("  {what} MATCH");
            } else {
                println!("  {what} DIFF\n    got : {got}\n    ref : {want}");
                if exact {
                    all_ok = false;
                }
            }
        };
        let stream_of = |piece: usize, boost: Option<&std::sync::Arc<poopey::WordBoost>>| {
            let mut s = m.stream();
            if let Some(b) = boost {
                s = s.with_boost(b.clone());
            }
            for p in samples.chunks(piece) {
                s.feed(p);
            }
            s.finish();
            s
        };
        if let Some(want) = &r.stream_text {
            // pieces of 100 ms, as the reference fed them, and of an odd size: the stream does not depend on it
            let (a, b) = (stream_of(1600, None).result(), stream_of(977, None).result());
            let times = r.stream_syllables.as_ref().is_none_or(|w| poopey_same_syllables(&a.syllables, w));
            check("stream text", a.text == *want, &a.text, want);
            check("stream syllable times", times, "", "");
            check("stream in other pieces", a == b, &b.text, &a.text);
        }
        if let (Some(words), Some(want)) = (&r.boost_words, &r.boost_text) {
            let b = m.word_boost(words, poopey::boost::SCORE);
            let got = m.transcribe_with(&samples, Some(&b))?;
            check("boost text", got.text == *want, &got.text, want);
            if let Some(want) = &r.boost_stream_text {
                let got = stream_of(1600, Some(&b)).result();
                check("boost stream text", got.text == *want, &got.text, want);
            }
        }
        if let Some(want) = &r.recognize_text {
            let got = m.recognize(&samples, None)?;
            let times = r.recognize_syllables.as_ref().is_none_or(|w| poopey_same_syllables(&got.syllables, w));
            check("recognizer text", got.text == *want, &got.text, want);
            check("recognizer syllables", times, "", "");
        }
        if let Some(want) = &r.recognize_stream_syllables {
            let got = stream_of(1600, None).result_tidied();
            check("recognizer stream syllables", poopey_same_syllables(&got.syllables, want), "", "");
        }
    }
    println!("\n{} of {} texts equal to the reference; largest relative difference of an activation {:.2e}; backend {}", texts_equal, rows.len(), worst_rel, m.backend());
    for (what, (ok, n)) in &extra {
        println!("{what}: {ok} of {n} equal to the reference");
    }
    if !exact {
        if m.int8_layers > 0 {
            println!("(int8 linear layers: the activations differ by the rounding to 8 bits and texts differ where two readings are close; --precision f32 checks the f32 path exactly)");
        } else {
            println!("(bf16 linear layers: the activations differ by the rounding, a text may differ at a near-tie; TYPHOON_NO_AMX=1 checks the f32 path exactly)");
        }
    }
    if all_ok {
        println!("VERIFY OK");
        Ok(())
    } else {
        Err(anyhow!("verify failed"))
    }
}
