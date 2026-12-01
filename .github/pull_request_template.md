**What this changes and why**

**How it was checked** (see CONTRIBUTING.md)

- [ ] `cargo test --release` passes
- [ ] numeric path touched: `verify` is ALL MATCH, and the transcripts of a test set are identical before and after
- [ ] `amx.rs` touched: tests and `verify` were run on a machine with AMX (which one?)
- [ ] a speed claim: both builds measured on the same machine in the same session (numbers below)
- [ ] docs / CHANGELOG updated if behaviour, flags or JSON fields changed
