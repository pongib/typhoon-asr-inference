//! safetensors loader (f32 only) + the model hyper-parameter file written by tools/export_weights.py

use anyhow::{anyhow, Context, Result};
use memmap2::Mmap;
use safetensors::SafeTensors;
use serde::Deserialize;
use std::fs::File;
use std::path::Path;

pub struct Weights {
    _mmap: Mmap,
    // SAFETY: `st` borrows from `_mmap`; we keep both alive together and never move the mmap.
    st: SafeTensors<'static>,
}

impl Weights {
    pub fn open(path: &Path) -> Result<Self> {
        let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mmap = unsafe { Mmap::map(&f)? };
        let slice: &'static [u8] = unsafe { std::mem::transmute::<&[u8], &'static [u8]>(&mmap[..]) };
        let st = SafeTensors::deserialize(slice).context("safetensors deserialize")?;
        Ok(Weights { _mmap: mmap, st })
    }

    pub fn names(&self) -> Vec<&str> {
        self.st.names()
    }

    pub fn has(&self, name: &str) -> bool {
        self.st.tensor(name).is_ok()
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>> {
        Ok(self.st.tensor(name).map_err(|e| anyhow!("{name}: {e}"))?.shape().to_vec())
    }

    /// Copy a tensor out as a contiguous Vec<f32>.
    pub fn get(&self, name: &str) -> Result<Vec<f32>> {
        let t = self.st.tensor(name).map_err(|e| anyhow!("missing tensor {name}: {e}"))?;
        if t.dtype() != safetensors::Dtype::F32 {
            return Err(anyhow!("{name}: expected f32, got {:?}", t.dtype()));
        }
        let bytes = t.data();
        let mut out = vec![0f32; bytes.len() / 4];
        for (i, ch) in bytes.chunks_exact(4).enumerate() {
            out[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        Ok(out)
    }

    pub fn get_checked(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let s = self.shape(name)?;
        if s != shape {
            return Err(anyhow!("{name}: shape {:?} != expected {:?}", s, shape));
        }
        self.get(name)
    }
}

/// Per-bin mean / std of the unnormalised log-mel over a sample of training-like audio: the
/// streamable normalisation of a cache-aware checkpoint (`per_feature` needs the whole utterance).
#[derive(Debug, Clone, Deserialize)]
pub struct GlobalStats {
    pub mean: Vec<f32>,
    pub std: Vec<f32>,
    #[serde(default)]
    pub source: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct PreprocessorCfg {
    pub n_fft: usize,
    pub win_length: usize,
    pub hop_length: usize,
    pub n_mels: usize,
    /// NeMo's `normalize` ("per_feature" for every checkpoint of the family)
    #[serde(default)]
    pub normalize: Option<String>,
    #[serde(default)]
    pub global_stats: Option<GlobalStats>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct EncoderCfg {
    pub feat_in: usize,
    pub n_layers: usize,
    pub d_model: usize,
    pub n_heads: usize,
    pub ff_expansion_factor: usize,
    pub subsampling_factor: usize,
    pub subsampling_conv_channels: usize,
    pub conv_kernel_size: usize,
    pub xscaling: bool,
    /// `[left, right]` attention context in encoder frames (-1 = unlimited); NeMo may write a list
    /// of lists (several trained contexts, the first is the default)
    #[serde(default)]
    pub att_context_size: Option<serde_json::Value>,
    /// every context a multi-context checkpoint was trained with (absent when there is only one);
    /// `att_context_size` is the one in use unless `TYPHOON_ATT_CONTEXT` names another of these
    #[serde(default)]
    pub att_context_sizes: Option<Vec<(i64, i64)>>,
    /// "regular" (the default) or "chunked_limited" (cache-aware streaming checkpoints)
    #[serde(default)]
    pub att_context_style: Option<String>,
    /// depthwise conv context: "causal", `[left, right]` or absent (symmetric)
    #[serde(default)]
    pub conv_context_size: Option<serde_json::Value>,
    /// causal 8x subsampling (pads 2 before / 1 after on both axes, like NeMo's CausalConv2D)
    #[serde(default)]
    pub causal_downsampling: bool,
}

/// `TYPHOON_ATT_CONTEXT=L,R` (encoder frames, -1 = unlimited): the attention context to run a
/// multi-context streaming checkpoint with, instead of the one its config names.
pub fn att_context_override() -> Option<(i64, i64)> {
    static O: std::sync::OnceLock<Option<(i64, i64)>> = std::sync::OnceLock::new();
    *O.get_or_init(|| {
        let v = std::env::var("TYPHOON_ATT_CONTEXT").ok()?;
        let (l, r) = v.split_once(',')?;
        Some((l.trim().parse().ok()?, r.trim().parse().ok()?))
    })
}

impl EncoderCfg {
    /// (left, right) attention context in encoder frames, -1 = unlimited.
    pub fn att_context(&self) -> (i64, i64) {
        fn pair(v: &serde_json::Value) -> Option<(i64, i64)> {
            let a = v.as_array()?;
            match (a.first(), a.get(1)) {
                (Some(l), Some(r)) if l.is_number() && r.is_number() => Some((l.as_i64()?, r.as_i64()?)),
                (Some(first), _) if first.is_array() => pair(first),
                _ => None,
            }
        }
        let default = self.att_context_size.as_ref().and_then(pair).unwrap_or((-1, -1));
        // one set of weights, several look-aheads: the override applies to a checkpoint that was
        // trained with that context and to no other (`Model::load` rejects a context it lacks)
        match (att_context_override(), &self.att_context_sizes) {
            (Some(c), Some(trained)) if trained.contains(&c) => c,
            _ => default,
        }
    }

    /// Chunked-limited attention (NeMo `att_context_style: chunked_limited`): every frame sees its
    /// own chunk of `chunk` frames (right context + 1) and `left_chunks` whole chunks before it.
    pub fn chunk_mask(&self) -> Option<(usize, usize)> {
        if self.att_context_style.as_deref() != Some("chunked_limited") {
            return None;
        }
        let (l, r) = self.att_context();
        if r < 0 {
            return None;
        }
        let chunk = r as usize + 1;
        let left_chunks = if l >= 0 { l as usize / chunk } else { usize::MAX / 2 };
        Some((chunk, left_chunks))
    }

    /// Zero padding (before, after) of the conformer depthwise conv over time.
    pub fn conv_pad(&self) -> (usize, usize) {
        let k = self.conv_kernel_size;
        match &self.conv_context_size {
            Some(serde_json::Value::String(s)) if s == "causal" => (k - 1, 0),
            Some(serde_json::Value::Array(a)) if a.len() == 2 => (a[0].as_u64().unwrap_or(0) as usize, a[1].as_u64().unwrap_or(0) as usize),
            _ => ((k - 1) / 2, (k - 1) / 2),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecoderCfg {
    pub pred_hidden: usize,
    pub pred_rnn_layers: usize,
    pub vocab_size: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct JointCfg {
    pub joint_hidden: usize,
    pub num_classes: usize,
}

fn default_model_type() -> String {
    "rnnt".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct DecodingCfg {
    pub max_symbols: usize,
    /// "rnnt" or "tdt"
    #[serde(default = "default_model_type")]
    pub model_type: String,
    /// TDT duration table (encoder frames); empty for RNN-T
    #[serde(default)]
    pub durations: Vec<usize>,
}

/// The hybrid model's auxiliary CTC head (absent for a pure transducer checkpoint).
#[derive(Debug, Clone, Deserialize)]
pub struct CtcCfg {
    pub feat_in: usize,
    pub num_classes: usize,
    pub blank_id: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ModelCfg {
    pub sample_rate: usize,
    pub preprocessor: PreprocessorCfg,
    pub encoder: EncoderCfg,
    pub decoder: DecoderCfg,
    pub joint: JointCfg,
    pub decoding: DecodingCfg,
    #[serde(default)]
    pub ctc: Option<CtcCfg>,
    pub blank_id: usize,
}

impl ModelCfg {
    pub fn load(path: &Path) -> Result<Self> {
        let s = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        Ok(serde_json::from_str(&s)?)
    }
}
