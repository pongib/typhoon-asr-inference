//! Model assembly: config + safetensors -> front end, encoder, transducer decoder (RNN-T or TDT),
//! optional CTC head, tokenizer. Everything is sized from config.json, so one binary serves every
//! checkpoint of the family (typhoon-asr-realtime 115M, the 33M TDT+CTC hybrid, ...).

use anyhow::{anyhow, Context, Result};
use std::path::Path;
use std::time::Instant;

use crate::decoder::{CtcHead, Decoded, Lstm, TransducerDecoder};
use crate::encoder::{ConformerEncoder, ConformerLayer, ConvModule, FeedForward, RelPosAttention};
use crate::features::MelExtractor;
use crate::kws::{splice, Entry, Hit, Keyword, KeywordSpotter, ScoreMode};
use crate::subsampling::DwStridingSubsampling;
use crate::tensor::{LayerNorm, Linear, Mat};
use crate::tokenizer::Tokenizer;
use crate::weights::{ModelCfg, Weights};

/// Which head decodes the shared encoder output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Head {
    /// the transducer head every checkpoint has: plain RNN-T (typhoon-asr-realtime) or TDT (hybrid
    /// checkpoints); `Model::decoder_type` says which
    #[serde(alias = "tdt", alias = "rnnt")]
    Transducer,
    /// the auxiliary CTC head of a hybrid checkpoint (frame-synchronous log-probs; used for
    /// keyword spotting)
    Ctc,
}

impl std::str::FromStr for Head {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "transducer" | "tdt" | "rnnt" => Ok(Head::Transducer),
            "ctc" => Ok(Head::Ctc),
            _ => Err(anyhow!("unknown head {s:?} (transducer | ctc; tdt and rnnt are accepted for transducer)")),
        }
    }
}

impl std::fmt::Display for Head {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Head::Transducer => "transducer",
            Head::Ctc => "ctc",
        })
    }
}

/// What a loaded checkpoint is, for `/v1/models` and the bench output.
#[derive(Debug, Clone, serde::Serialize)]
pub struct ModelInfo {
    /// "rnnt" or "tdt"
    pub decoder: &'static str,
    /// heads a request may ask for
    pub heads: Vec<&'static str>,
    pub params_m: f64,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub vocab_size: usize,
    /// TDT duration table (empty for RNN-T)
    pub durations: Vec<usize>,
    /// the checkpoint has a CTC head, so requests may pass a keyword list
    pub keyword_boosting: bool,
    /// cache-aware streaming checkpoint: look-ahead seconds and chunk seconds; absent otherwise
    #[serde(skip_serializing_if = "Option::is_none")]
    pub streaming: Option<serde_json::Value>,
    pub normalize: &'static str,
}

/// The chunk grid of a cache-aware streaming checkpoint, in feature frames (10 ms) and encoder
/// frames (80 ms); see `StreamSession`.
#[derive(Debug, Clone, Copy, serde::Serialize)]
pub struct StreamCfg {
    /// encoder frames per chunk (= right context + 1)
    pub chunk_enc: usize,
    /// feature frames per chunk after the first
    pub chunk_feat: usize,
    /// feature frames of the first chunk
    pub first_chunk_feat: usize,
    /// feature frames of the previous chunk prepended to each chunk (subsampling context)
    pub feat_cache: usize,
    /// subsampled rows dropped at the start of every step after the first (they belong to the
    /// cache frames)
    pub drop: usize,
    /// attention left context kept per layer, in encoder frames
    pub left_frames: usize,
    /// ... in chunks
    pub left_chunks: usize,
    /// the look-ahead the model was trained with (seconds)
    pub lookahead_s: f32,
    /// whether the model is set to the streamable normalisation
    pub global_norm: bool,
}

pub struct Model {
    pub cfg: ModelCfg,
    pub mel: MelExtractor,
    pub encoder: ConformerEncoder,
    pub decoder: TransducerDecoder,
    pub ctc: Option<CtcHead>,
    /// keyword spotter over the CTC head (hybrid checkpoints), at the model card's operating
    /// point: per-piece mean log-prob, tau -4, up to 6 blank frames between pieces
    pub spotter: Option<KeywordSpotter>,
    /// the verified keyword pipeline: needs `tokenizer.json` next to the weights; the
    /// transliterator (`../translit/`) and the verifier (`kws_verifier.json`) when present
    pub booster: Option<crate::pipeline::Booster>,
    /// adaptive beam for the transducer decode (`None` = greedy)
    pub beam: Option<crate::decoder::BeamCfg>,
    /// patch decoding: greedy with local alternatives judged by both heads (`None` = plain greedy)
    pub patch: Option<crate::patch::PatchCfg>,
    /// fall back to the CTC greedy decode when the transducer decode loops (hybrid checkpoints)
    pub loop_guard: bool,
    pub tokenizer: Tokenizer,
    pub amx_layers: usize,
    pub int8_layers: usize,
    /// linear layers in 8 bits (`TYPHOON_PRECISION=int8`, `i8k`)
    pub q8_layers: usize,
    /// linears on the Accelerate f32 path (Apple Silicon)
    pub accel_layers: usize,
    /// parameters in the checkpoint (f32 elements of model.safetensors, front-end buffers excluded)
    pub n_params: usize,
}

#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Timing {
    pub feat_ms: f64,
    pub enc_ms: f64,
    pub dec_ms: f64,
    /// CTC log-probs + keyword alignment + splice (0 without a keyword list)
    pub kws_ms: f64,
    pub total_ms: f64,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct Transcript {
    pub text: String,
    pub head: Head,
    pub tokens: Vec<usize>,
    /// encoder frame (80 ms) at which each token was emitted
    pub frames: Vec<usize>,
    /// TDT only: predicted duration (frames) per token
    pub durations: Vec<usize>,
    pub n_mel_frames: usize,
    pub n_enc_frames: usize,
    pub timing: Timing,
    /// keywords found and spliced into `text` (empty unless the request carried a list);
    /// `tokens` / `frames` stay those of the plain decode
    pub keywords: Vec<Hit>,
    /// patch decoding: every candidate patch with its scores (`applied` = written in), and counters
    #[serde(skip_serializing_if = "Vec::is_empty", default)]
    pub patches: Vec<crate::patch::Patch>,
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub patch_stats: Option<crate::patch::PatchStats>,
}

/// Keyword boosting for one transcription (hybrid checkpoints): the compiled list
/// (`Model::compile_keywords`) and, optionally, a threshold other than the spotter's default.
#[derive(Clone, Copy)]
pub struct Boost<'a> {
    pub keywords: &'a [Keyword],
    /// minimum per-piece mean log-prob of an accepted spot (default -4, the model card's point)
    pub tau: Option<f32>,
    /// the raw entries, for the verified pipeline (`Model::booster`); `None` = the card recipe
    pub entries: Option<&'a [Entry]>,
}

fn linear(w: &Weights, prefix: &str, out_f: usize, in_f: usize, bias: bool) -> Result<Linear> {
    let wt = w.get(&format!("{prefix}.weight"))?;
    if wt.len() != out_f * in_f {
        return Err(anyhow!("{prefix}.weight: {} elements, expected {}x{}", wt.len(), out_f, in_f));
    }
    let b = if bias { Some(w.get_checked(&format!("{prefix}.bias"), &[out_f])?) } else { None };
    Ok(Linear::new(out_f, in_f, wt, b))
}

fn layer_norm(w: &Weights, prefix: &str, d: usize) -> Result<LayerNorm> {
    Ok(LayerNorm::new(
        w.get_checked(&format!("{prefix}.weight"), &[d])?,
        w.get_checked(&format!("{prefix}.bias"), &[d])?,
    ))
}

impl Model {
    pub fn load(dir: &Path) -> Result<Self> {
        let cfg = ModelCfg::load(&dir.join("config.json"))?;
        let tokenizer = Tokenizer::load(&dir.join("vocab.json"))?;
        let w = Weights::open(&dir.join("model.safetensors"))?;

        // ---- front end
        let pc = &cfg.preprocessor;
        let window = w.get_checked("preprocessor.featurizer.window", &[pc.win_length])?;
        let n_bins = pc.n_fft / 2 + 1;
        let fb = w.get_checked("preprocessor.featurizer.fb", &[1, pc.n_mels, n_bins])?;
        let mut mel = MelExtractor::new(pc.n_fft, pc.hop_length, pc.win_length, pc.n_mels, &window, &fb);
        // the normalisation: the checkpoint's per_feature unless TYPHOON_NORM=global asks for the
        // fixed statistics the config carries (what a stream uses)
        let global = pc.global_stats.as_ref().map(|g| crate::features::Norm::global(&g.mean, &g.std));
        match std::env::var("TYPHOON_NORM").ok().as_deref() {
            Some("global") => mel.norm = global.clone().ok_or_else(|| anyhow!("TYPHOON_NORM=global: this checkpoint's config has no preprocessor.global_stats"))?,
            Some("per_feature") | None => {}
            Some(other) => return Err(anyhow!("TYPHOON_NORM={other}: expected per_feature or global")),
        }

        // ---- subsampling
        let ec = &cfg.encoder;
        let c = ec.subsampling_conv_channels;
        let d = ec.d_model;
        if ec.subsampling_factor != 8 {
            return Err(anyhow!("only 8x dw_striding subsampling is implemented"));
        }
        let f3 = DwStridingSubsampling::freq_out(ec.feat_in, ec.causal_downsampling);
        let pre_encode = DwStridingSubsampling::new(
            c,
            ec.feat_in,
            d,
            w.get_checked("encoder.pre_encode.conv.0.weight", &[c, 1, 3, 3])?,
            w.get_checked("encoder.pre_encode.conv.0.bias", &[c])?,
            [
                w.get_checked("encoder.pre_encode.conv.2.weight", &[c, 1, 3, 3])?,
                w.get_checked("encoder.pre_encode.conv.5.weight", &[c, 1, 3, 3])?,
            ],
            [
                w.get_checked("encoder.pre_encode.conv.2.bias", &[c])?,
                w.get_checked("encoder.pre_encode.conv.5.bias", &[c])?,
            ],
            [
                linear(&w, "encoder.pre_encode.conv.3", c, c, true)?,
                linear(&w, "encoder.pre_encode.conv.6", c, c, true)?,
            ],
            linear(&w, "encoder.pre_encode.out", d, c * f3, true)?,
            ec.causal_downsampling,
        );

        // ---- attention context (chunked-limited for cache-aware streaming checkpoints)
        if let (Some(c), Some(trained)) = (crate::weights::att_context_override(), &ec.att_context_sizes) {
            if !trained.contains(&c) {
                return Err(anyhow!("TYPHOON_ATT_CONTEXT={},{}: this checkpoint was trained with the contexts {:?}", c.0, c.1, trained));
            }
        }
        let chunk = ec.chunk_mask();
        let (ctx_l, ctx_r) = ec.att_context();
        if chunk.is_none() && (ctx_l >= 0 || ctx_r >= 0) {
            return Err(anyhow!("att_context_size {:?} with att_context_style {:?} is not implemented (full context or chunked_limited)", (ctx_l, ctx_r), ec.att_context_style));
        }
        let conv_pad = ec.conv_pad();
        if conv_pad.0 + conv_pad.1 != ec.conv_kernel_size - 1 {
            return Err(anyhow!("conv_context_size {:?}: padding {:?} does not fit kernel {}", ec.conv_context_size, conv_pad, ec.conv_kernel_size));
        }

        // ---- conformer layers
        let d_ff = d * ec.ff_expansion_factor;
        let nh = ec.n_heads;
        let dk = d / nh;
        let k = ec.conv_kernel_size;
        let mut layers = Vec::with_capacity(ec.n_layers);
        for i in 0..ec.n_layers {
            let p = format!("encoder.layers.{i}");
            let ff1 = FeedForward {
                norm: layer_norm(&w, &format!("{p}.norm_feed_forward1"), d)?,
                lin1: linear(&w, &format!("{p}.feed_forward1.linear1"), d_ff, d, true)?,
                lin2: linear(&w, &format!("{p}.feed_forward1.linear2"), d, d_ff, true)?,
            };
            let ff2 = FeedForward {
                norm: layer_norm(&w, &format!("{p}.norm_feed_forward2"), d)?,
                lin1: linear(&w, &format!("{p}.feed_forward2.linear1"), d_ff, d, true)?,
                lin2: linear(&w, &format!("{p}.feed_forward2.linear2"), d, d_ff, true)?,
            };
            // fused qkv
            let mut qkv_w = Vec::with_capacity(3 * d * d);
            let mut qkv_b = Vec::with_capacity(3 * d);
            for name in ["linear_q", "linear_k", "linear_v"] {
                qkv_w.extend(w.get_checked(&format!("{p}.self_attn.{name}.weight"), &[d, d])?);
                qkv_b.extend(w.get_checked(&format!("{p}.self_attn.{name}.bias"), &[d])?);
            }
            let attn = RelPosAttention {
                norm: layer_norm(&w, &format!("{p}.norm_self_att"), d)?,
                n_heads: nh,
                d_k: dk,
                qkv: Linear::new(3 * d, d, qkv_w, Some(qkv_b)),
                pos: linear(&w, &format!("{p}.self_attn.linear_pos"), d, d, false)?,
                out: linear(&w, &format!("{p}.self_attn.linear_out"), d, d, true)?,
                bias_u: w.get_checked(&format!("{p}.self_attn.pos_bias_u"), &[nh, dk])?,
                bias_v: w.get_checked(&format!("{p}.self_attn.pos_bias_v"), &[nh, dk])?,
                chunk,
            };
            // conv module with BatchNorm folded into the depthwise conv
            let dw_w = w.get_checked(&format!("{p}.conv.depthwise_conv.weight"), &[d, 1, k])?;
            let dw_b = w.get_checked(&format!("{p}.conv.depthwise_conv.bias"), &[d])?;
            let gamma = w.get_checked(&format!("{p}.conv.batch_norm.weight"), &[d])?;
            let beta = w.get_checked(&format!("{p}.conv.batch_norm.bias"), &[d])?;
            let mean = w.get_checked(&format!("{p}.conv.batch_norm.running_mean"), &[d])?;
            let var = w.get_checked(&format!("{p}.conv.batch_norm.running_var"), &[d])?;
            let mut fw = vec![0.0f32; d * k]; // tap-major [k][d]
            let mut fb_ = vec![0.0f32; d];
            for ch in 0..d {
                let scale = gamma[ch] / (var[ch] + 1e-5).sqrt();
                for t in 0..k {
                    fw[t * d + ch] = dw_w[ch * k + t] * scale;
                }
                fb_[ch] = (dw_b[ch] - mean[ch]) * scale + beta[ch];
            }
            let conv = ConvModule {
                norm: layer_norm(&w, &format!("{p}.norm_conv"), d)?,
                pw1: linear(&w, &format!("{p}.conv.pointwise_conv1"), 2 * d, d, true)?,
                dw_w: fw,
                dw_b: fb_,
                kernel: k,
                pad_lo: conv_pad.0,
                pw2: linear(&w, &format!("{p}.conv.pointwise_conv2"), d, d, true)?,
            };
            layers.push(ConformerLayer {
                ff1,
                attn,
                conv,
                ff2,
                norm_out: layer_norm(&w, &format!("{p}.norm_out"), d)?,
            });
        }
        let mut encoder = ConformerEncoder {
            pre_encode,
            layers,
            d_model: d,
            xscale: if ec.xscaling { (d as f32).sqrt() } else { 1.0 },
            pos_cache: Vec::new(),
            pos_t_cache: Vec::new(),
            cache_frames: if chunk.is_some() && ctx_l >= 0 { ctx_l as usize } else { 0 },
        };
        let mut n_amx = 0usize;
        let mut n_i8 = 0usize;
        // `TYPHOON_PRECISION=int8`: every linear layer in 8 bits (`i8k`): the subsampling's and
        // the encoder blocks' here, the decoder's and the CTC head's below. A layer packed that
        // way takes no other packing.
        let mut q8_layers = 0usize;
        if crate::precision::int8() {
            q8_layers += encoder.pre_encode.enable_int8();
            for l in encoder.layers.iter_mut() {
                for lin in [&mut l.ff1.lin1, &mut l.ff1.lin2, &mut l.ff2.lin1, &mut l.ff2.lin2, &mut l.attn.qkv, &mut l.attn.pos, &mut l.attn.out, &mut l.conv.pw1, &mut l.conv.pw2] {
                    q8_layers += lin.enable_int8() as usize;
                }
            }
        }
        // TYPHOON_INT8 = "ff" (feed-forward only) | "all" (every encoder projection)
        let int8_mode = std::env::var("TYPHOON_INT8").unwrap_or_default();
        if crate::amx::amx_available() {
            n_amx += encoder.pre_encode.enable_amx();
            for l in encoder.layers.iter_mut() {
                for lin in [&mut l.ff1.lin1, &mut l.ff1.lin2, &mut l.ff2.lin1, &mut l.ff2.lin2] {
                    n_amx += lin.enable_amx() as usize;
                    if int8_mode == "ff" || int8_mode == "all" {
                        n_i8 += lin.enable_amx_int8() as usize;
                    }
                }
                for lin in [&mut l.attn.qkv, &mut l.attn.pos, &mut l.attn.out, &mut l.conv.pw1, &mut l.conv.pw2] {
                    n_amx += lin.enable_amx() as usize;
                    if int8_mode == "all" {
                        n_i8 += lin.enable_amx_int8() as usize;
                    }
                }
            }
        }
        let mut amx_layers = n_amx;
        let int8_layers = n_i8;
        // Apple Silicon (no AMX): every linear multiplies through Accelerate with its weight kept
        // as B[k][n]; done before the positional cache so the cache is built by the same kernel
        let mut accel_layers = 0usize;
        if n_amx == 0 {
            accel_layers += encoder.pre_encode.enable_accelerate();
            for l in encoder.layers.iter_mut() {
                for lin in [&mut l.ff1.lin1, &mut l.ff1.lin2, &mut l.ff2.lin1, &mut l.ff2.lin2, &mut l.attn.qkv, &mut l.attn.pos, &mut l.attn.out, &mut l.conv.pw1, &mut l.conv.pw2] {
                    accel_layers += lin.enable_accelerate(true) as usize;
                }
            }
        }
        // positional projections are input-independent: precompute them with the packed kernels
        if std::env::var("TYPHOON_NO_POS_CACHE").is_err() {
            encoder.build_pos_cache();
        }

        // ---- transducer decoder + joint (RNN-T or TDT)
        let dc = &cfg.decoder;
        let jc = &cfg.joint;
        let ph = dc.pred_hidden;
        let vocab1 = dc.vocab_size + 1;
        if dc.pred_rnn_layers != 1 {
            return Err(anyhow!("only a 1-layer prediction LSTM is implemented"));
        }
        let durations = if cfg.decoding.model_type == "tdt" {
            if cfg.decoding.durations.is_empty() {
                return Err(anyhow!("config says model_type tdt but has no durations"));
            }
            cfg.decoding.durations.clone()
        } else {
            Vec::new()
        };
        let n_joint_out = jc.num_classes + 1 + durations.len();
        let embed = w.get_checked("decoder.prediction.embed.weight", &[vocab1, ph])?;
        let mut decoder = TransducerDecoder {
            pred_hidden: ph,
            lstm: Lstm::new(
                ph,
                ph,
                &embed,
                vocab1,
                w.get_checked("decoder.prediction.dec_rnn.lstm.weight_ih_l0", &[4 * ph, ph])?,
                w.get_checked("decoder.prediction.dec_rnn.lstm.weight_hh_l0", &[4 * ph, ph])?,
                w.get_checked("decoder.prediction.dec_rnn.lstm.bias_ih_l0", &[4 * ph])?,
                w.get_checked("decoder.prediction.dec_rnn.lstm.bias_hh_l0", &[4 * ph])?,
            ),
            joint_enc: linear(&w, "joint.enc", jc.joint_hidden, d, true)?,
            joint_pred: linear(&w, "joint.pred", jc.joint_hidden, ph, true)?,
            joint_out: linear(&w, "joint.joint_net.2", n_joint_out, jc.joint_hidden, true)?,
            blank: cfg.blank_id,
            max_symbols: cfg.decoding.max_symbols,
            durations,
            sos: std::sync::OnceLock::new(),
            script: Vec::new(),
        };
        {
            let n_tok = decoder.joint_out.out_f - decoder.durations.len();
            decoder.script = tokenizer.pieces.iter().map(|p| crate::patch::script_class(p)).chain(std::iter::repeat(0)).take(n_tok).collect();
        }
        if crate::precision::int8() {
            q8_layers += decoder.enable_int8();
        } else if crate::amx::amx_available() && std::env::var("TYPHOON_DEC_F32").is_err() {
            amx_layers += decoder.enable_amx();
        } else if amx_layers == 0 {
            accel_layers += decoder.enable_accelerate();
        }

        // ---- auxiliary CTC head (hybrid checkpoints)
        let ctc = match &cfg.ctc {
            Some(cc) if w.has("ctc_decoder.decoder_layers.0.weight") => {
                let n = cc.num_classes + 1;
                let wt = w.get_checked("ctc_decoder.decoder_layers.0.weight", &[n, cc.feat_in, 1])?;
                let b = w.get_checked("ctc_decoder.decoder_layers.0.bias", &[n])?;
                if cc.feat_in != d {
                    return Err(anyhow!("ctc head feat_in {} != d_model {}", cc.feat_in, d));
                }
                let mut head = CtcHead { proj: Linear::new(n, cc.feat_in, wt, Some(b)), blank: cc.blank_id };
                if crate::precision::int8() {
                    q8_layers += head.proj.enable_int8() as usize;
                } else if crate::amx::amx_available() && std::env::var("TYPHOON_DEC_F32").is_err() {
                    amx_layers += head.enable_amx();
                } else if amx_layers == 0 {
                    accel_layers += head.enable_accelerate();
                }
                Some(head)
            }
            _ => None,
        };
        if tokenizer.len() != dc.vocab_size {
            return Err(anyhow!("vocab.json has {} pieces, config says {}", tokenizer.len(), dc.vocab_size));
        }
        let spotter = ctc.as_ref().map(|c| KeywordSpotter::new(&tokenizer, c.blank, 6, -4.0).with_mode(ScoreMode::Mean));
        let mut n_params = 0usize;
        for name in w.names() {
            // the mel window / filterbank and the BatchNorm running statistics are buffers, not parameters
            if name.starts_with("preprocessor.") || name.ends_with(".running_mean") || name.ends_with(".running_var") {
                continue;
            }
            n_params += w.shape(name)?.iter().product::<usize>();
        }
        let beam = std::env::var("TYPHOON_BEAM").ok().and_then(|v| crate::decoder::BeamCfg::parse(&v)).filter(|b| b.max_hyps > 1);
        let loop_guard = std::env::var("TYPHOON_LOOP_GUARD").map_or(false, |v| v != "0");
        // patch decoding is the default for hybrid checkpoints (it needs the CTC head);
        // TYPHOON_PATCH=off restores plain greedy, a spec sets its parameters
        let patch = match std::env::var("TYPHOON_PATCH").ok() {
            Some(v) => crate::patch::PatchCfg::parse(&v).filter(|_| ctc.is_some()),
            None => ctc.as_ref().map(|_| crate::patch::PatchCfg::preset()),
        };
        let mut m = Model { cfg, mel, encoder, decoder, ctc, spotter, booster: None, beam, patch, loop_guard, tokenizer, amx_layers, int8_layers, q8_layers, accel_layers, n_params };
        m.booster = crate::pipeline::Booster::new(&m, dir, crate::pipeline::PipelineCfg::default())?;
        Ok(m)
    }

    /// "tdt" when the joint also predicts durations, "rnnt" otherwise.
    /// The adaptive beam (`None` / `max_hyps <= 1` = greedy), e.g. `BeamCfg::preset(6)`.
    pub fn set_beam(&mut self, beam: Option<crate::decoder::BeamCfg>) {
        self.beam = beam.filter(|b| b.max_hyps > 1);
    }

    pub fn set_loop_guard(&mut self, on: bool) {
        self.loop_guard = on;
    }

    /// Patch decoding (`None` = plain greedy), e.g. `PatchCfg::preset()`; the beam takes precedence,
    /// and a checkpoint without a CTC head always decodes greedily.
    pub fn set_patch(&mut self, patch: Option<crate::patch::PatchCfg>) {
        self.patch = patch.filter(|_| self.ctc.is_some());
    }

    pub fn decoder_type(&self) -> &'static str {
        if self.decoder.is_tdt() {
            "tdt"
        } else {
            "rnnt"
        }
    }

    pub fn info(&self) -> ModelInfo {
        let ec = &self.cfg.encoder;
        ModelInfo {
            decoder: self.decoder_type(),
            heads: if self.has_ctc() { vec!["transducer", "ctc"] } else { vec!["transducer"] },
            params_m: (self.n_params as f64 / 1e5).round() / 10.0,
            d_model: ec.d_model,
            n_layers: ec.n_layers,
            n_heads: ec.n_heads,
            vocab_size: self.cfg.decoder.vocab_size,
            durations: self.decoder.durations.clone(),
            keyword_boosting: self.spotter.is_some(),
            streaming: self.stream_cfg().map(|c| serde_json::json!({
                "lookahead_s": c.lookahead_s, "chunk_s": c.chunk_enc as f32 * self.enc_frame_s(),
                "left_context_s": c.left_frames as f32 * self.enc_frame_s(), "global_norm": c.global_norm,
            })),
            normalize: self.norm_name(),
        }
    }

    pub fn backend(&self) -> String {
        if self.q8_layers > 0 {
            let rest = if self.amx_layers > 0 { format!(" + amx-bf16 ({} linears)", self.amx_layers) } else if self.accel_layers > 0 { format!(" + f32 ({} linears)", self.accel_layers) } else { String::new() };
            format!("int8 ({}, {} linears W8A8){rest}", crate::i8k::kernels(), self.q8_layers)
        } else if self.int8_layers > 0 {
            format!("amx-int8 ({} linears W8A8) + bf16 ({} linears)", self.int8_layers, self.amx_layers - self.int8_layers)
        } else if self.amx_layers > 0 {
            format!("amx-bf16 ({} linears)", self.amx_layers)
        } else if self.accel_layers > 0 {
            match crate::f32k::isa() {
                Some(isa) if cfg!(not(target_os = "macos")) => format!("f32 (packed {}, {} linears)", isa.name(), self.accel_layers),
                _ => format!("f32 (Accelerate, {} linears)", self.accel_layers),
            }
        } else {
            "f32 (gemm crate)".to_string()
        }
    }

    pub fn has_ctc(&self) -> bool {
        self.ctc.is_some()
    }

    /// The chunk grid of a cache-aware streaming checkpoint (None for an offline one): what
    /// `StreamSession` feeds the encoder per step.
    pub fn stream_cfg(&self) -> Option<StreamCfg> {
        let ec = &self.cfg.encoder;
        let (chunk_enc, left_chunks) = ec.chunk_mask()?;
        if !ec.causal_downsampling || ec.conv_pad().1 != 0 {
            return None; // chunked attention without causal convolutions cannot be streamed exactly
        }
        let sub = ec.subsampling_factor;
        let chunk_feat = chunk_enc * sub;
        // NeMo: the first chunk is chunk - (subsampling - 1) feature frames, so that it yields
        // exactly `chunk_enc` encoder frames (frame e reads feature frames up to sub * e); the
        // pre-encode cache is subsampling + 1 frames, whose own subsampled rows are dropped
        let feat_cache = sub + 1;
        Some(StreamCfg {
            chunk_enc,
            chunk_feat,
            first_chunk_feat: chunk_feat - (sub - 1),
            feat_cache,
            drop: self.encoder.pre_encode.out_len(feat_cache),
            left_frames: self.encoder.cache_frames,
            left_chunks,
            lookahead_s: (chunk_enc - 1) as f32 * self.enc_frame_s(),
            global_norm: matches!(self.mel.norm, crate::features::Norm::Global { .. }),
        })
    }

    /// The streamable normalisation of the checkpoint (fixed per-bin statistics), if it has one.
    pub fn global_norm(&self) -> Option<crate::features::Norm> {
        self.cfg.preprocessor.global_stats.as_ref().map(|g| crate::features::Norm::global(&g.mean, &g.std))
    }

    /// Set the normalisation every transcription uses.
    pub fn set_norm(&mut self, norm: crate::features::Norm) {
        self.mel.norm = norm;
    }

    /// Name of the normalisation in use ("per_feature" / "global").
    pub fn norm_name(&self) -> &'static str {
        self.mel.norm.name()
    }

    pub fn features(&self, samples: &[f32]) -> Mat {
        self.mel.compute(samples)
    }

    /// Decode an encoder output [T, d_model] with the chosen head. The transducer decode is the
    /// adaptive beam when `beam` is set (`TYPHOON_BEAM=N[,margin[,ctc_weight]]` or `Model::beam`),
    /// else greedy; with a CTC head the loop guard swaps in the CTC greedy decode when the
    /// transducer locked into a repetition.
    pub fn decode(&self, enc: &Mat, head: Head) -> Result<Decoded> {
        Ok(self.decode_full(enc, head)?.0)
    }

    /// `decode` plus, in patch mode, every candidate patch with its scores and the counters.
    pub fn decode_full(&self, enc: &Mat, head: Head) -> Result<(Decoded, Vec<crate::patch::Patch>, Option<crate::patch::PatchStats>)> {
        match head {
            Head::Transducer => {
                let mut patches = Vec::new();
                let mut pstats = None;
                let dec = match (&self.beam, &self.patch) {
                    (Some(cfg), _) if cfg.max_hyps > 1 => {
                        let lp = self.ctc.as_ref().filter(|_| cfg.ctc_weight != 0.0).map(|c| (c.log_probs(enc), c.blank));
                        self.decoder.decode_beam(enc, cfg, lp.as_ref().map(|(m, b)| (m, *b))).0
                    }
                    (_, Some(pc)) => {
                        let ctc_lp = |wins: &[(usize, usize)]| -> Option<(Mat, usize, bool)> {
                            let c = self.ctc.as_ref()?;
                            if wins.is_empty() {
                                return Some((c.log_probs(enc), c.blank, false));
                            }
                            // the windows merged; when they cover most of the utterance, do all of it
                            let mut w: Vec<(usize, usize)> = wins.iter().map(|&(a, b)| (a, b.min(enc.rows))).filter(|(a, b)| a < b).collect();
                            w.sort_unstable();
                            let mut merged: Vec<(usize, usize)> = Vec::new();
                            for (a, b) in w {
                                match merged.last_mut() {
                                    Some(l) if a <= l.1 => l.1 = l.1.max(b),
                                    _ => merged.push((a, b)),
                                }
                            }
                            let covered: usize = merged.iter().map(|(a, b)| b - a).sum();
                            if covered * 2 >= enc.rows {
                                return Some((c.log_probs(enc), c.blank, false));
                            }
                            Some((c.log_probs_rows(enc, &merged), c.blank, true))
                        };
                        // the CTC judge on the canonical pieces of each side's text (experiment switch)
                        let canon_on = std::env::var("TYPHOON_PATCH_CTC_CANON").map_or(false, |v| v != "0" && v != "off");
                        let canon = self.booster.as_ref().filter(|_| canon_on).map(|b| {
                            move |ids: &[usize]| -> Vec<usize> {
                                if ids.is_empty() {
                                    return Vec::new();
                                }
                                let text = self.tokenizer.decode(ids);
                                let word_start = self.tokenizer.pieces.get(ids[0]).map_or(false, |p| p.starts_with('\u{2581}'));
                                b.spm.encode_fragment(&text, word_start)
                            }
                        });
                        let canon_ref: Option<&dyn Fn(&[usize]) -> Vec<usize>> = canon.as_ref().map(|c| c as &dyn Fn(&[usize]) -> Vec<usize>);
                        let (d, ps, st) = self.decoder.decode_patch(enc, pc, &ctc_lp, canon_ref);
                        patches = ps;
                        pstats = Some(st);
                        d
                    }
                    _ => self.decoder.greedy(enc),
                };
                if self.loop_guard {
                    if let Some(c) = &self.ctc {
                        if crate::pipeline::has_loop(&self.tokenizer.decode(&dec.tokens)) {
                            let cd = c.greedy(enc);
                            if !crate::pipeline::has_loop(&self.tokenizer.decode(&cd.tokens)) {
                                return Ok((cd, patches, pstats));
                            }
                        }
                    }
                }
                Ok((dec, patches, pstats))
            }
            Head::Ctc => self.ctc.as_ref().map(|c| (c.greedy(enc), Vec::new(), None)).ok_or_else(|| anyhow!("this checkpoint has no CTC head")),
        }
    }

    /// Features + encoder only (for batched decoding): returns the encoder output and the two timings.
    pub fn encode(&self, samples: &[f32]) -> (Mat, f64, f64) {
        let t0 = Instant::now();
        let feats = self.mel.compute(samples);
        let t1 = Instant::now();
        let enc = self.encoder.forward(&feats);
        let t2 = Instant::now();
        (enc, ms(t1 - t0), ms(t2 - t1))
    }

    /// Compile a keyword list for `transcribe_boosted`; entries no SentencePiece piece can produce
    /// are left out (the model could never emit them).
    pub fn compile_keywords<S: AsRef<str>>(&self, texts: &[S]) -> Result<Vec<Keyword>> {
        let sp = self.spotter.as_ref().ok_or_else(|| anyhow!("keyword boosting needs the CTC head of the hybrid checkpoint; this model has none"))?;
        Ok(sp.compile_all(texts))
    }

    /// Compile a list of entries (text, spoken forms, own tau; see `kws::Entry`) for `Boost`.
    pub fn compile_entries(&self, entries: &[Entry]) -> Result<Vec<Keyword>> {
        let sp = self.spotter.as_ref().ok_or_else(|| anyhow!("keyword boosting needs the CTC head of the hybrid checkpoint; this model has none"))?;
        Ok(sp.compile_entries(entries))
    }

    /// Seconds per encoder frame (hop 10 ms x 8 = 80 ms).
    pub fn enc_frame_s(&self) -> f32 {
        (self.mel.hop * 8) as f32 / 16000.0
    }

    /// Keyword spotting on one encoder output and the splice into its decode: the CTC log-probs
    /// (one GEMM over the encoder output), the alignment of every keyword, then each accepted spot
    /// replaces the tokens emitted in its span (widened by one frame on each side for the
    /// transducer decode, whose emission frames lag the CTC head's). Returns (text, hits).
    pub(crate) fn boost(&self, enc: &Mat, base: &Decoded, head: Head, b: Boost) -> Result<(String, Vec<Hit>)> {
        if let (Some(entries), Some(bo), Head::Transducer) = (b.entries, &self.booster, head) {
            let out = bo.boost(self, enc, base, entries, false)?;
            return Ok((out.text, out.hits));
        }
        let ctc = self.ctc.as_ref().ok_or_else(|| anyhow!("keyword boosting needs the CTC head of the hybrid checkpoint; this model has none"))?;
        let sp = self.spotter.as_ref().ok_or_else(|| anyhow!("no keyword spotter"))?;
        let spots = if b.keywords.is_empty() {
            Vec::new()
        } else {
            let logp = ctc.log_probs(enc);
            sp.spot_all_tau(&logp, b.keywords, b.tau.unwrap_or(sp.tau))
        };
        let pad = match head {
            Head::Ctc => 0,
            Head::Transducer => 1,
        };
        let text = splice(&self.tokenizer, base, &spots, b.keywords, pad);
        let fs = self.enc_frame_s();
        let hits = spots
            .iter()
            .map(|s| {
                let k = &b.keywords[s.keyword];
                Hit {
                    text: k.text.clone(),
                    spoken: (k.spoken != k.text).then(|| k.spoken.clone()),
                    start_s: s.start as f32 * fs,
                    end_s: (s.end + 1) as f32 * fs,
                    score: s.score,
                }
            })
            .collect();
        Ok((text, hits))
    }

    /// Transcribe several utterances together with the transducer head: one pass over the encoder
    /// weights for all of them (`ConformerEncoder::forward_batch`) and one pass over the decoder
    /// weights per step (`batch_step`, plain greedy; with patch or beam decoding on, the decode runs
    /// per utterance on the batched encoder output). Each transcript is bit-identical to
    /// `transcribe` on that utterance alone; the feature and encoder timings are the batch's,
    /// shared equally.
    pub fn transcribe_batch(&self, samples: &[&[f32]]) -> Result<Vec<Transcript>> {
        self.transcribe_batch_boosted(samples, &vec![None; samples.len()])
    }

    /// `transcribe_batch` with a keyword list per utterance (`None` = plain): the keyword work
    /// runs per utterance on the batch's encoder output, after the shared decode.
    pub fn transcribe_batch_boosted(&self, samples: &[&[f32]], boosts: &[Option<Boost>]) -> Result<Vec<Transcript>> {
        if boosts.len() != samples.len() {
            return Err(anyhow!("{} utterances but {} boost entries", samples.len(), boosts.len()));
        }
        if samples.len() <= 1 {
            return samples.iter().zip(boosts).map(|(s, b)| self.transcribe_full(s, Head::Transducer, *b)).collect();
        }
        let t0 = Instant::now();
        let feats: Vec<Mat> = { let _s = crate::profile::span("features"); samples.iter().map(|s| self.mel.compute(s)).collect() };
        let t1 = Instant::now();
        let encs = self.encoder.forward_batch(&feats.iter().collect::<Vec<_>>());
        let t2 = Instant::now();
        // The batched decoder step is the plain greedy decode. With patch (or beam) decoding on,
        // the shared encoder pass stays - its output is bit-identical to the single path - and
        // each utterance is decoded on its own, so a request gets the same text whether or not
        // others rode with it.
        let per_utt = self.patch.is_some() || self.beam.as_ref().map_or(false, |c| c.max_hyps > 1);
        let n = samples.len() as f64;
        // (decode, patches, patch stats, decoder ms of this utterance)
        let mut outs: Vec<(Decoded, Vec<crate::patch::Patch>, Option<crate::patch::PatchStats>, f64)> = Vec::with_capacity(samples.len());
        {
            let _s = crate::profile::span("decoder");
            if per_utt {
                for e in &encs {
                    let td = Instant::now();
                    let (d, ps, st) = self.decode_full(e, Head::Transducer)?;
                    outs.push((d, ps, st, ms(td.elapsed())));
                }
            } else {
                let mut items: Vec<_> = encs.iter().map(|e| self.decoder.batch_new(e)).collect();
                loop {
                    let mut refs: Vec<&mut crate::decoder::BatchItem> = items.iter_mut().collect();
                    if self.decoder.batch_step(&mut refs) == 0 {
                        break;
                    }
                }
                let share = ms(t2.elapsed()) / n;
                outs.extend(items.into_iter().map(|it| (it.out, Vec::new(), None, share)));
            }
        }
        let shared = Timing { feat_ms: ms(t1 - t0) / n, enc_ms: ms(t2 - t1) / n, dec_ms: 0.0, kws_ms: 0.0, total_ms: 0.0 };
        let mut out = Vec::with_capacity(samples.len());
        for (i, (dec, patches, patch_stats, dec_ms)) in outs.into_iter().enumerate() {
            let (f, e) = (&feats[i], &encs[i]);
            let mut timing = shared.clone();
            timing.dec_ms = dec_ms;
            timing.total_ms = timing.feat_ms + timing.enc_ms + timing.dec_ms;
            let (text, keywords) = match boosts[i] {
                Some(b) => {
                    let tk = Instant::now();
                    let r = self.boost(e, &dec, Head::Transducer, b)?;
                    timing.kws_ms = ms(tk.elapsed());
                    timing.total_ms += timing.kws_ms;
                    r
                }
                None => (self.tokenizer.decode(&dec.tokens), Vec::new()),
            };
            out.push(Transcript {
                text,
                head: Head::Transducer,
                tokens: dec.tokens,
                frames: dec.frames,
                durations: dec.durations,
                n_mel_frames: f.rows,
                n_enc_frames: e.rows,
                timing,
                keywords,
                patches,
                patch_stats,
            });
        }
        Ok(out)
    }

    /// Transcribe with the primary (transducer) head.
    pub fn transcribe(&self, samples: &[f32]) -> Result<Transcript> {
        self.transcribe_full(samples, Head::Transducer, None)
    }

    pub fn transcribe_with(&self, samples: &[f32], head: Head) -> Result<Transcript> {
        self.transcribe_full(samples, head, None)
    }

    /// Transcribe with the transducer head and a keyword list (hybrid checkpoints; `None` = plain).
    pub fn transcribe_boosted(&self, samples: &[f32], boost: Option<Boost>) -> Result<Transcript> {
        self.transcribe_full(samples, Head::Transducer, boost)
    }

    /// Any head, optionally with keyword boosting (the spots are detected on the CTC head and
    /// spliced into whichever decode `head` produced).
    pub fn transcribe_full(&self, samples: &[f32], head: Head, boost: Option<Boost>) -> Result<Transcript> {
        let t0 = Instant::now();
        let feats = { let _s = crate::profile::span("features"); self.mel.compute(samples) };
        let t1 = Instant::now();
        let enc = self.encoder.forward(&feats);
        let t2 = Instant::now();
        let (dec, patches, patch_stats) = { let _s = crate::profile::span("decoder"); self.decode_full(&enc, head)? };
        let t3 = Instant::now();
        let (text, keywords) = match boost {
            Some(b) => { let _s = crate::profile::span("keywords"); self.boost(&enc, &dec, head, b)? }
            None => (self.tokenizer.decode(&dec.tokens), Vec::new()),
        };
        let t4 = Instant::now();
        Ok(Transcript {
            text,
            head,
            tokens: dec.tokens,
            frames: dec.frames,
            durations: dec.durations,
            n_mel_frames: feats.rows,
            n_enc_frames: enc.rows,
            timing: Timing {
                feat_ms: ms(t1 - t0),
                enc_ms: ms(t2 - t1),
                dec_ms: ms(t3 - t2),
                kws_ms: if boost.is_some() { ms(t4 - t3) } else { 0.0 },
                total_ms: ms(t4 - t0),
            },
            keywords,
            patches,
            patch_stats,
        })
    }
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1000.0
}

/// Read a 16 kHz mono PCM wav into f32 samples in [-1, 1) (same scaling as soundfile/NeMo).
pub fn read_wav_16k(path: &Path) -> Result<Vec<f32>> {
    let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
    let spec = r.spec();
    if spec.sample_rate != 16000 {
        return Err(anyhow!("{}: sample rate {} != 16000", path.display(), spec.sample_rate));
    }
    let ch = spec.channels as usize;
    let mut out = Vec::with_capacity(r.len() as usize / ch);
    match (spec.sample_format, spec.bits_per_sample) {
        (hound::SampleFormat::Int, 16) => {
            let mut acc = 0.0f32;
            let mut n = 0;
            for s in r.samples::<i16>() {
                acc += s? as f32 / 32768.0;
                n += 1;
                if n == ch {
                    out.push(acc / ch as f32);
                    acc = 0.0;
                    n = 0;
                }
            }
        }
        (hound::SampleFormat::Float, 32) => {
            let mut acc = 0.0f32;
            let mut n = 0;
            for s in r.samples::<f32>() {
                acc += s?;
                n += 1;
                if n == ch {
                    out.push(acc / ch as f32);
                    acc = 0.0;
                    n = 0;
                }
            }
        }
        (f, b) => return Err(anyhow!("{}: unsupported wav format {:?}/{}", path.display(), f, b)),
    }
    Ok(out)
}
