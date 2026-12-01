---
name: Bug report
about: Something is wrong, slow, or does not build
---

**What happened, and what did you expect?**

**How to reproduce it** (the command or request, and the audio if you can share it)

**Environment**

- Engine version (commit):
- Backend, as `GET /v1/models` or the first line of the command line reports it
  (`amx-bf16`, `f32 (Accelerate)`, `f32 (gemm crate)`):
- CPU model and operating system:
- Checkpoint:
- Rust version (`rustc --version`), if it is a build problem:

**If a transcript looks wrong**: the last lines of
`typhoon-asr-edge verify --model … --ref …` for this checkpoint, if you have NeMo at hand
(docs/verification.md) — it shows at which stage the engine and NeMo part ways.
