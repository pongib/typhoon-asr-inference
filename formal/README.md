# Formal verification

Two tools for two kinds of claim. Lean 4 proves theorems about the keyword pipeline's algorithms
for every input; TLA+ (the TLC model checker) explores the engine's concurrent protocols
exhaustively for small configurations. Both are models of the Rust code, written by reading it:
what each model keeps, what it drops and where it could diverge from the code is listed below.
Nothing here is extracted from the Rust source; one model, the candidate spotter's, is also run
against the code on generated inputs (below, after claim 4).

| tool | about | code |
|---|---|---|
| Lean | the card recipe's spotter: its pruning bounds and its overlap rule (claims 1, 2) | `kws.rs` |
| Lean | the verified pipeline's spotter: its waiting limit, the bound in front of it, the shape of a spot (claims 3, 4) | `kwspot.rs` |
| Lean | which candidates are written once the verifier has scored them (claim 5) | `verify.rs`, `resolve` |
| TLA+ | the fork-join pool and the batched decoder | `pool.rs`, the server's `main.rs` |
| TLA+ | the two kinds of streaming session | the server's `stream.rs` |

## Lean 4 — `lean/`

`cd formal/lean && lake build` (Lean 4.34.1 through elan, no Mathlib; `lean-toolchain` pins the
version). Every theorem is complete: no `sorry`, and `#print axioms` lists only `propext`,
`Classical.choice` and `Quot.sound`. The worked examples of claim 3 depend on no axiom at all: the
kernel computes them.

### Claim 1: the pruning bounds never drop a spot (`kws.rs`)

Before a keyword is aligned in full, `kws.rs` tests three upper bounds on the score any
alignment could reach and skips the keyword when a bound is below the threshold. The
test suite and the whole benchmark showed the pruned and unpruned searches agree; the proofs say
why, for every log-prob matrix and every lattice.

| theorem (`Kws.`) | file | statement |
|---|---|---|
| `dp_bounds_chain` | `DP.lean` | The one-pass walk `node[dst] = max(node[dst], node[src] + w)` over a list of weighted edges that never puts an edge after one it feeds (`TopoList`) ends, at `v`, at least at `node[u] + Σ w` for every chain of its edges from `u` to `v`. All three bounds are this walk over some graph. |
| `bound_pieces_sound`, `_raw`, `_mean` | `BoundPieces.lean` | Bound 1: the walk over the lattice with weights `tokmax[tok] - adj` is ≥ every alignment's score minus `pieces * adj`. Hence an alignment the full search keeps (`score ≥ tau`, or `score ≥ pieces * tau` in the per-piece modes) passes the test `bound ≥ tau` / `bound ≥ 0`. |
| `bound_ordered_sound`, `_raw`, `_mean` | `BoundOrdered.lean` | Bound 3: the sliding-window DP over (frame, edge) — one node per `f[t][e]` and `g[t][v]`, edges in the order the Rust loops visit them, the window `t-1-maxGap .. t-1` as explicit edges — is ≥ every alignment's score minus `pieces * adj`; same corollaries. |
| `alignScore_le_pieces`, `pieceScore_le_emit` | `Lattice.lean` | Blank frames and stretched frames only subtract: an alignment scores at most the sum over its pieces' emission frames. |
| `chain_sublist_of_topo` | `DP.lean` | A chain of edges of a topological list is a subsequence of it — the reason one pass in list order suffices (the lattice from `compile` is sorted by source node; the sweep is frame by frame). |

The model (`Lattice.lean`): a lattice is a list of edges `src → dst` over character positions,
each emitting a token; `Lattice.WellFormed` is the shape `compile` produces (sorted by `src`,
every edge forward, none twice). An alignment (`Chain`) emits piece `i` on frame `s`, stretches
it over `len - 1` more frames, and starts the next piece at most `maxGap` frames after the
previous one ends; its score (`alignScore`) adds the per-frame value of every frame of the span,
the gap frames with the blank — the quantity `spot_core` compares with `tau`. The full search's
"blank between two identical tokens" rule is a restriction of `Chain`, so the bounds hold for it
too.

What the proofs assume, and where the model stops short of the code:

- Scores are integers. The Rust code uses `f32`; the theorems are about the algorithms in exact
  arithmetic, and the implementation adds `BOUND_SLACK = 1e-2` to the tests for rounding. A
  floating-point argument (max and + are monotone, so rounding stays within the slack) is not
  formalised.
- Per-frame values are ≤ 0 (`hneg`): true of log-probabilities, and of `logp - rowmax` in the
  llr modes (`llr_nonpos`). `tokmax` dominates every frame (`htm`); `FrameStats` computes the
  maximum, which does. The llr modes' score is `alignScore` of `logp - rowmax` because the
  alignment covers the span frame by frame; that rewriting is not proved separately.
- Bound 3's monotone queue (`ring`, `head`, `len`) is modelled as the window maximum it
  implements; the queue's correctness as a sliding-window maximum is not proved.
- Bound 2 (`bound_blocks`) is not proved. It is the same walk over blocks of frames and would use
  the same lemmas; it is the next piece.
- The correspondence between the `dp` table of `spot_core` and `Chain` (that the full search
  enumerates exactly the alignments) is the reading of the code, not a theorem.

### Claim 2: overlap resolution (`kws.rs`)

`Overlap.lean` models the `kept` loop of `spot_core` and `spot_all_tau`: candidates visited best
first, a candidate kept when it is disjoint from everything kept so far
(`c.end < k.start || c.start > k.end`).

| theorem | statement |
|---|---|
| `keep_pairwise_disjoint` | the kept spots never overlap |
| `keep_sublist` | the kept spots are a subsequence of the candidates (every kept spot is a candidate, order preserved) |
| `keep_blocked` | with the candidates sorted by score, every dropped candidate overlaps a kept spot of at least its score — the "short entry shadows a longer one" effect, stated exactly |

### Claim 3: the waiting limit of the candidate spotter (`kwspot.rs`)

The verified pipeline finds its candidates with a second spotter: token passing over the
segmentation lattice of a surface, a port of the Python original. Between two pieces a path may
wait on a node, paying `max(blank, its last piece again)` per frame. The original limits that wait
to 6 frames and counts it in a way of its own: a piece that can be emitted into the node resets the
counter, and a stay that then wins the node leaves it reset. The port first counted the frames a
path really waits, and with that count the same limit cuts paths: a name with a pause in it (a
first and a last name, a number read digit by digit) was lost before the verifier saw it.
`max_gap: None` is now the default; a verifier fitted on the earlier rows carries the earlier limit
in its file.

`Kwspot.lean` is the frame step of `spot` in the order the code runs it — the cut, the edges in
list order, the stays, the skips left to right, the harvest of the last node; an offer replaces a
node's token only when it scores strictly higher — with the counter kept both ways
(`GapRule.countStays` is `kwspot.rs`, `GapRule.resetOnOffer` the original). `KwspotGap.lean`
proves:

| theorem (`Kws.Kwspot.`) | statement |
|---|---|
| `reset_limit_never_cuts` | Counted the original's way, on a lattice in which every character is a piece by itself (`UnitLattice`; only asked for when characters may be skipped), the search with a limit of `g` frames is the search without a limit: the same arrays after every frame, the same spot. For every `g`, every margin matrix, every skip penalty and skip budget, every number of frames. |
| `nolimit_rule_irrelevant` | Without a limit the two ways of counting return the same spot. No hypothesis on the lattice. |
| `none_is_the_original` | So `max_gap: None` of `kwspot.rs` returns what the original returns with its limit. |
| `limit_cuts_when_stays_count` | The other half, on one input: two characters with two frames of silence between them. Without a limit the spot is frames 0 to 3 with a path sum of 0 (`pause_nolimit`); counting stays, a limit of 1 loses that path and what is left pays for the second character on a silent frame (sum -8, frames 0 to 1, `pause_limit_counting`); counted the original's way the same limit changes nothing (`pause_limit_reset`). |
| `unit_edges_needed` | The hypothesis cannot be dropped: three characters of which the second is not a piece, three frames. A token that skipped the second character waits one frame on a node no piece leads into; the original's limit of 0 cuts it (path sum -3 over frames 0 to 1, `gapped_limit`) where the search without a limit finds -2 over frames 0 to 2 (`gapped_nolimit`). |

Why the hypothesis: a node the path can only reach by skipping a character has no piece that is
ever emitted into it, so nothing resets its counter while a token waits there, and a limit cuts
it. When every character is a piece, the node after any character `u ≥ 1` has the edge `u → u+1`.
That is a property of a vocabulary, and the unit test
`kwspot::tests::every_character_of_the_public_vocabularies_is_a_piece` checks it for the public
checkpoints: every character a piece can emit is a piece by itself, and a lattice built over such
characters has the unit edge at every position.

What the model drops:

- Margins are integers. The theorems say the two searches are the same search in exact arithmetic;
  they do not say that two floating-point implementations of it round alike.
- A node without a path is `none`; the code holds `-1e9` there and reads anything above `-5e8` as
  a path, which is the same as long as no path sum falls that low.
- A spot's score is its path sum; the code divides it by the number of characters, the same number
  for every spot of a surface. `em e t`, the best margin of an edge's pieces on a frame, is given.
- A token on a node past the first has always emitted a piece, so the code's branch for "no last
  piece" is not in the model.
- The original is not part of this repository: `resetOnOffer` is its counting rule as the module
  note of `kwspot.rs` records it. Its optional substitution step, which the port does not have, is
  not modelled.

### Claim 4: the bound in front of the candidate spotter, and the shape of a spot (`kwspot.rs`)

`spot_entries` gives up a surface without spotting it when `bound` — every piece on its best
frame anywhere, skips at their penalty, stays free — is below the gate. `KwspotBound.lean`:

| theorem (`Kws.Kwspot.`) | statement |
|---|---|
| `spot_le_bound` | Whatever `spot` returns — any waiting limit, any skip budget, either way of counting — has a path sum of at most the bound (`boundTotal`: the walk of `bound` over the lattice edges and the skip edges, node by node). |
| `bound_keeps_gated` | So a spot at or above a gate comes from a surface whose bound is at or above it: the test never gives up a surface that would have passed. |
| `spot_wellformed` | The numbers of a spot belong to one path: path sum ≤ worst step ≤ 0, and first frame ≤ last frame < the number of frames. |
| `dpFold_closed` (`Kws.`) | What the first two rest on: after the one-pass walk over a topological list every edge of it is satisfied, `node[dst] ≥ node[src] + weight`. |

Since the bound reads neither limit, the same theorem covers every `spotter` entry a verifier file
can carry. For the pipeline this means: an entry's candidate is its best-scoring surface, and it is
used only when its score reaches the gate (the loose score gate when a verifier decides, the lower
of the two fixed thresholds otherwise); a surface whose bound is below the gate would have scored
below it, so leaving it out changes neither which entries pass nor their spots. (An entry that does
not pass may be listed with another surface in a feature dump, or not at all.)

Hypotheses (`Margins`): edges go forward and end inside the surface (`Lattice::build`), the values
are margins (`log p - max over the frame`, at most 0, for pieces and for the blank), and `tmax e` is
at least the edge's margin on every frame (`MarginStats::tokmax` is the maximum). `spot_wellformed`
also needs the skip penalty to be at most 0. As in claim 1 the arithmetic is exact; the code
subtracts `1e-3` from the gate for rounding, and that margin is not formalised.

### The model of the candidate spotter against the code

A model written by reading can be wrong about the code in ways no theorem about the model shows,
so this one is also run. `KwspotFixture.lean` holds a small generator of spotter inputs — lattices
of 2 to 6 characters, 1 to 12 frames, integer margins with many ties, with and without skips, skip
budgets and waiting limits — and `PrintFixture.lean` prints the model's answer to 2,000 of them:

```
cd formal/lean && lake env lean --run PrintFixture.lean > kwspot_fixture.txt
```

The unit test `kwspot::tests::agrees_with_the_lean_model` runs the same generator in Rust, calls
`spot` on each input and compares the four numbers of every spot with the lines of
`kwspot_fixture.txt`; CI also checks that the file is what the model prints. With integer margins
the answers turn on the order of the loops and on the strict comparisons, which is where such a
model goes wrong: an offer that wins a tie, or a stay that does not count, fails the test within
the first 150 inputs. What runs is `spotFast`, the model's step functions with the arrays copied
out after every frame (the model itself recomputes its past at every look), and `spotFast_eq`
proves it returns what `spot` of the theorems returns.

### Claim 5: what is written when the verifier has decided (`verify.rs`)

`Resolve.lean` models `resolve`: the candidates at or above their threshold (one threshold for
Thai entries, one for entries with Latin letters) are sorted best first, a candidate is taken when
its frames are disjoint from everything taken so far, and the taken ones come back in time order.

| theorem (`Kws.Resolve.`) | statement |
|---|---|
| `resolve_mem` | only candidates of the request that reached their threshold are written |
| `resolve_disjoint` | no two written candidates share a frame |
| `resolve_time_order` | they come back in time order, each ending before the next begins (given spans with first frame ≤ last frame, which `spot_wellformed` provides) |
| `resolve_blocked` | a candidate that reached its threshold and was not written overlaps a written one of at least its probability: a candidate is only ever displaced by a better one |
| `resolve_none` | when no candidate reaches its threshold nothing is written |

The model: probabilities are integers on any order-preserving scale (the code compares `f32`
values with `partial_cmp().unwrap()`, which presumes none is NaN; they are sigmoids of finite sums).
`sort` is an insertion sort that keeps equal elements in their order, as `sort_by` does, so for
these comparators it returns what `sort_by` returns. What happens to the text afterwards
(`transplant.rs`) is not modelled.

## TLA+ — `tla/` (four concurrent protocols)

```
TLA2TOOLS=/path/to/tla2tools.jar [JAVA=/path/to/java] formal/tla/run.sh
```
translates the PlusCal (`pcal.trans`) and runs TLC on every `<Module>.cfg`; it also runs every
`<Module>_bug*.cfg` — a deliberately wrong variant — and expects the violation that the file's
`\* expect:` line names: that the model can see the bug is part of the check. `tla2tools.jar` is
the TLA+ release jar (TLC 2.19); any Java 11+ runs it.

| spec | code | processes | checked | states (configuration) |
|---|---|---|---|---|
| `Pool.tla` | `pool.rs`: the spin-waiting fork-join pool (`dispatch`, `worker`) | 1 dispatcher running E regions, W workers that spin, park and run tasks | every task of every region runs exactly once (`NeverTwice`, `AllRan`); a worker only reads or calls the job while the dispatcher holds it (`JobLive`); `done ≤ W`; a worker never lags more than one epoch (`EpochLag`); every dispatch returns and all threads exit (`Termination`) | 92,281 (W = 2, E = 3, N = 3, region 2 static, 2 s); 984,883 (W = 3, E = 2, N = 3, region 1 static, `Pool_big.cfg`, 31 s) |
| `Pool.tla`, `BUG = TRUE` | the worker looks at the epoch first and announces the park second | | TLC finds the lost wake-up: the dispatcher publishes an epoch while the worker is between the two steps, sees `parked = 0`, does not unpark, and waits for `done` forever | counterexample in 17 states |
| `Batcher.tla` | `main.rs`: `Batcher::decode`, the leader/follower batched decoder (`--batch-decode`) | R workers submitting one item each; the leader admits, steps and replies | no item is answered twice (`ReplyOnce`); the queue is empty whenever nobody leads and the lock is free, so no item is stranded (`NoStranded`); at most `max_batch` items in flight (`InFlight`); only a leader holds items; every item is answered and every worker returns (`Termination`) | 2,169 (R = 3, max_batch = 2, items need 1–2 steps) |
| `Batcher.tla`, `BUG = TRUE` | the leader steps down as soon as its own batch is done, without draining the queue | | `NoStranded` violated: an item pushed while the leader was stepping waits forever | counterexample in 11 states |
| `SessionCache.tla` | `stream.rs`: `session_cache` and `stream_thread`, a streaming session of a cache-aware checkpoint | the client; the WebSocket task (reads the socket, runs the VAD, forwards events, keeps the packets of a message until the queue has room); the engine thread (takes the commands in order) | the queue to the engine thread never holds more than its capacity (`Bounded`); the client receives its events in segment order and nothing of a segment after its final (`Order`); `done` is the last event (`DoneLast`), comes only after the client's end, the idle time, the server's stop or an engine failure (`DoneAfterEnd`) and reports the finals the client received, one for every segment that had speech unless the engine failed (`DoneCounts`); every session ends and its engine thread returns, whatever the client does and whenever the server is asked to stop (`Termination`) | 3,026,062 (N = 2 messages of up to 2 packets, a queue of 2, the engine's session may fail to start, 70 s); 857,679 (N = 3 messages of one packet, `SessionCache_big.cfg`, 20 s) |
| `SessionCache.tla`, `BUG = TRUE` | the task sends `done` once the client said end and no event is waiting, without waiting for the engine thread | | `DoneCounts` violated: the final of the last segment is lost | counterexample of about 8 states |
| `SessionCache.tla`, `UNBOUNDED = TRUE` | commands go into the queue whether it has room or not | | `Bounded` violated | counterexample of about 8 states |
| `SessionCache.tla`, `IDLE = FALSE` | no idle timer | | a deadlock: the session of a client that stopped sending without a word never ends | counterexample of about 6 states |
| `Session.tla` | `stream.rs`: `session`, a streaming session of an offline checkpoint (decoded per segment through the worker pool) | the client; the task (VAD, the queue of finals, one decode in flight); a worker that finishes any of the session's jobs | one job in flight at most (`OneInFlight`); the queue of finals stays within the backlog plus what one message and the server's stop add (`Backlog`); `Order`, `DoneLast` as above; `done` comes only after the client's end, the idle time or the server's stop (`DoneAfterEnd`) and reports the finals the client received, one for every final decode issued (`DoneCounts`); every session ends and no job is left behind, whatever the client does, whenever the server is asked to stop and whichever queued finals go undecoded (`Termination`) | 451,019 (N = 3 messages, the socket read with at most one final waiting, 11 s); 2,469,887 (N = 4, `Session_big.cfg`, 52 s) |
| `Session.tla`, `BUG = TRUE` | a partial may be issued while another job is in flight | | `Order` violated: the pool returns results in any order, so a partial of the next segment arrives before the final of the one before it | counterexample of about 19 states |
| `Session.tla`, `ONEPOP = TRUE` | one queued final is looked at per turn of the loop, as the code once did | | a deadlock: a final is passed over with another behind it and no job in flight, and nothing wakes the loop - the socket is silent or, with the backlog over its limit, not read | counterexample of about 13 states |
| `Session.tla`, `IDLE = FALSE` | no idle timer | | a deadlock, as for `SessionCache.tla` | counterexample of about 5 states |

`Pool.tla` has one dispatcher because the code has one: a thread that asks for a region while
another thread's region is running does not enter the protocol at all (`DISPATCHING` in
`dispatch`; it runs its tasks itself), so the job slot always belongs to a single dispatching
thread.

Modelling decisions, `Pool.tla` and `Batcher.tla`: every atomic operation of the Rust code is one
step, under sequential consistency (the stores before the `SeqCst` epoch increment are visible to a
worker that observed the increment, by release/acquire; the `Relaxed` loads of `n_tasks`, `next`
and `static_mode` sit after that acquire). `SPIN_LIMIT` is a nondeterministic choice to park at any
spin. `park` blocks until an `unpark` token — the 20 ms `park_timeout` is left out on purpose,
so a lost wake-up shows as a stuck dispatch instead of a 20 ms delay; the workers leave through
the `shutdown` flag (which the Rust pool has but never sets, since the pool lives as long as the
process). Nested regions (`IN_REGION`, `IN_WORKER`), thread pinning and the QoS class are outside
the model. In `Batcher.tla` one `batch_step` advances every active item by one step and an item
needs 1..K steps, chosen when it is pushed; the decoder itself is not modelled.

Modelling decisions, the two session specs: the queue of events is unbounded, as in the code; the
queue of commands to the engine thread and the backlog of finals are bounded, as in the code; a
send into a channel whose reader is gone fails, as does a send to a client that left; `select!`
takes any branch that is ready. The audio, the VAD and the decoder are choices — one packet or two
in a message, speech or not, a cut or not, a partial due or not, new tokens or not — so every
order of events the code allows is explored, not the signal processing. Time is not modelled: the
idle timer may fire whenever the socket is being read and holds nothing, and the server may be
asked to stop at any moment, or never. A decode error is not modelled (it is an `error` event in
place of the result); the failure to create the engine's session is (`FAIL`). What the specs say
about the code, and what they leave open:

- **A client cannot hold a session open.** The client of the specs sends some messages and then
  says end, leaves, or stops for ever while staying connected; `Termination` holds for all three,
  and the variant without the idle timer shows that the timer is what ends the third.
- **A server that stops ends its sessions like any other end.** With the stop coming at any
  moment — before the first message, between a segment's end and its final, while the backlog is
  over its limit — `done` is still the last event, still counts the finals the client received,
  and every session still ends. What is below the specs is the connection itself: that a socket
  closed with unread audio in it is reset, and that the reset can take `done` with it, was found
  by running a rollout under clients that kept talking, and is held by the end-to-end test of the
  server (`tests/stream_sessions.rs`), not by a model.
- **A client cannot fill a session up.** The command queue of a cache-aware session never exceeds
  its capacity; the task keeps the packets it could not yet hand over and does not read the socket
  meanwhile. A per-segment session reads the socket only while its queue of finals is within the
  backlog. What the specs do not bound is the number of sessions: the server takes as many as
  connect.
- **A per-segment session does not depend on which finals are decoded.** Any queued final may go
  undecoded in the spec (in the code: a segment of one VAD frame, or a worker pool that is gone),
  because the loop works its queue off until a job is out or the queue is empty. The variant that
  looks at one final per turn, as the loop once did, deadlocks.
- The worker pool answers every job it accepted, and the engine thread finishes every command:
  the specs' fairness. A decode that never returns would leave its session waiting.

## Not covered

The AMX / Accelerate kernels and the numerical path (`verify` ALL MATCH and the CER gates are the
check there), the verifier's features and trees and the splice into the text (`transplant.rs`;
tests and feature dumps are the check), the VAD's arithmetic, the `--batch N` worker loop
(`run_many`, no shared state beyond the channel), the server's drain on shutdown, and the float
rounding of the bounds (covered by slack constants, not by a proof).
