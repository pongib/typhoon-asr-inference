# Contributing

Bug reports, measurements on hardware we have not tried, and pull requests are welcome.

## Reporting a problem

Please include what `GET /v1/models` (or the first line the command line prints) says about the
backend — `amx-bf16`, `f32 (packed AVX-512)`, `f32 (packed AVX2)`, `f32 (Accelerate)` or
`f32 (gemm crate)` — the CPU model, the operating
system, and the checkpoint. If a transcript looks wrong, the most useful thing is the output of
`typhoon-asr verify` for that checkpoint ([docs/verification.md](docs/verification.md)): it
says at which stage the engine and NeMo part ways.

Security problems: see [SECURITY.md](SECURITY.md).

## Building and testing

```bash
cd engine
cargo build --release
cargo test --release
```

Rust 1.90 or newer. The unit tests need no model weights. Tests of the AMX kernels skip themselves
on a CPU without AMX, and CI has none, so a change to `amx.rs` has to be run on a Sapphire Rapids
(or later) machine before it can be merged — say in the pull request where you ran it.

## What a change has to show

The engine's contract is that it gives NeMo's output, so "it still passes the tests" is not
enough for anything that touches the numeric path.

- **Kernels, encoder, decoder, front end**: `verify` is `ALL MATCH` (on an AMX machine also with
  `TYPHOON_NO_AMX=1`), and the transcripts of a test set are identical, string for string, before
  and after: run `typhoon-asr bench --out` with both builds and compare the `hyp` fields. An
  optimisation that changes a transcript is a bug until proven otherwise.
- **A faster code path**: a unit test that it produces the bits of the code it replaces, and
  numbers from the same machine in the same session, alternating the two builds — cloud VMs drift
  by 10–20 % within minutes. Say what machine it was.
- **Keyword boosting**: `spot --check` over a benchmark reports no differing line.
- **Server**: the JSON of existing routes stays backward compatible; new fields are fine.

A pull request that makes something slower in exchange for clarity or correctness is fine; say so.

## Style

Follow the code around you. Comments explain why something is the way it is — what was measured,
what it must stay equal to — rather than what the next line does. Lines run long in this code base
and it is not formatted with rustfmt's defaults, so please do not reformat files you are not
changing.

## Licence

By contributing you agree that your contribution is licensed under the Apache License 2.0, as the
rest of the code is.
