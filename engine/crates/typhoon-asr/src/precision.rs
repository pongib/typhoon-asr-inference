//! Which arithmetic the linear layers use, when the caller chooses it.
//!
//! By default the engine picks by CPU and gives the model's own numbers as closely as that CPU
//! allows: bf16 on the AMX tiles, else f32. `TYPHOON_PRECISION` (the programs' `--precision`)
//! asks for something else:
//!
//! * `f32`: f32 everywhere, also on a CPU with AMX (what `TYPHOON_NO_AMX=1` does);
//! * `int8`: weights and activations of the linear layers in 8 bits (`i8k`), sums in integers:
//!   on the VNNI instructions (AVX-512 VNNI or AVX-VNNI) several times the multiply-adds a
//!   second of f32, with a quarter of the weights to read, and on the AMX tiles ahead of bf16.
//!   The results are no longer the model's to float precision: transcripts differ from f32's
//!   where two readings are close (one clip in eight or so; the error rate stays).
//!
//! A CPU that cannot do what was asked runs the default, and the backend line says which it was.

use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Precision {
    /// by CPU: bf16 with AMX, else f32
    Auto,
    F32,
    Int8,
}

/// The precision asked for with `TYPHOON_PRECISION` (read once).
pub fn precision() -> Precision {
    static P: OnceLock<Precision> = OnceLock::new();
    *P.get_or_init(|| match std::env::var("TYPHOON_PRECISION").unwrap_or_default().to_ascii_lowercase().as_str() {
        "f32" | "fp32" | "float32" => Precision::F32,
        "int8" | "i8" | "w8a8" => Precision::Int8,
        _ => Precision::Auto,
    })
}

/// What `--precision` / `TYPHOON_PRECISION` accepts.
pub const CHOICES: &str = "auto (by CPU: bf16 with AMX, else f32), f32 or int8";

/// True for a value `precision` understands.
pub fn is_choice(v: &str) -> bool {
    matches!(v.to_ascii_lowercase().as_str(), "auto" | "f32" | "fp32" | "float32" | "int8" | "i8" | "w8a8")
}

/// True when the int8 kernels were asked for and this CPU has them.
pub fn int8() -> bool {
    precision() == Precision::Int8 && crate::i8k::isa().is_some()
}
