import Kws.Kwspot

/-!
The model of `Kwspot.lean` against the code it models.

The model is written by reading `kwspot.rs`, so it can be wrong about the code in ways no theorem
about the model shows. This file makes it run: a small generator of spotter inputs (a lattice,
margins, a skip penalty, a skip budget, a waiting limit) and the model's answer to each of them, one
line per input. `PrintFixture.lean` prints the lines for `GapRule.countStays`; they are kept in
`kwspot_fixture.txt`, and the unit test `kwspot::tests::agrees_with_the_lean_model` runs the same
generator in Rust, calls `spot` and compares. The margins are small integers with many ties, so the
order of the loops and the strict comparisons - where a model of this kind goes wrong - decide most
of the answers.

`run` recomputes the frames before it at every look at the arrays, which is fine for proofs and
hopeless for running. `runFast` is the same step functions with the arrays copied out after every
frame (`Memo`), and `spotFast_eq` proves that it returns what `spot` returns.
-/

namespace Kws.Kwspot

/-- a function with its values below `arr.size` computed and kept -/
structure Memo (α : Type) where
  arr : Array α
  rest : Nat → α

def Memo.get {α : Type} (m : Memo α) (u : Nat) : α := if h : u < m.arr.size then m.arr[u] else m.rest u

def Memo.of {α : Type} (n : Nat) (f : Nat → α) : Memo α := ⟨Array.ofFn (n := n) (fun i => f i.val), f⟩

theorem Memo.get_of {α : Type} (n : Nat) (f : Nat → α) : (Memo.of n f).get = f := by
  funext u
  unfold Memo.of Memo.get
  simp

/-- `run`, with the arrays copied out after every frame: the tokens, the counters, the best spot -/
def runFast (rule : GapRule) (maxGap : Option Nat) (I : Inp) : Nat → Memo (Option Tok) × Memo Nat × Option Res
  | 0 => (Memo.of (I.k + 2) (fun _ => none), Memo.of (I.k + 2) (fun _ => 0), none)
  | T + 1 =>
    match runFast rule maxGap I T with
    | (tok, gap, best) =>
      let out := harvest I.k T (frame rule maxGap I T ⟨tok.get, gap.get⟩) best
      (Memo.of (I.k + 2) out.1.tok, Memo.of (I.k + 2) out.1.gap, out.2)

theorem runFast_eq (rule : GapRule) (maxGap : Option Nat) (I : Inp) :
    ∀ T, ((⟨(runFast rule maxGap I T).1.get, (runFast rule maxGap I T).2.1.get⟩ : St),
            (runFast rule maxGap I T).2.2) = run rule maxGap I T
  | 0 => by
    show ((⟨(Memo.of (I.k + 2) (fun _ => (none : Option Tok))).get, (Memo.of (I.k + 2) (fun _ => 0)).get⟩ : St),
            (none : Option Res)) = run rule maxGap I 0
    rw [Memo.get_of, Memo.get_of]
    rfl
  | T + 1 => by
    have ih := runFast_eq rule maxGap I T
    rw [run_succ, ← ih]
    show ((⟨(Memo.of (I.k + 2) (harvest I.k T (frame rule maxGap I T
                ⟨(runFast rule maxGap I T).1.get, (runFast rule maxGap I T).2.1.get⟩)
                (runFast rule maxGap I T).2.2).1.tok).get,
            (Memo.of (I.k + 2) (harvest I.k T (frame rule maxGap I T
                ⟨(runFast rule maxGap I T).1.get, (runFast rule maxGap I T).2.1.get⟩)
                (runFast rule maxGap I T).2.2).1.gap).get⟩ : St),
          (harvest I.k T (frame rule maxGap I T
                ⟨(runFast rule maxGap I T).1.get, (runFast rule maxGap I T).2.1.get⟩)
                (runFast rule maxGap I T).2.2).2) = _
    rw [Memo.get_of, Memo.get_of]

def spotFast (rule : GapRule) (maxGap : Option Nat) (I : Inp) (T : Nat) : Option Res :=
  (runFast rule maxGap I T).2.2

/-- what is run for the fixture is what the theorems are about -/
theorem spotFast_eq (rule : GapRule) (maxGap : Option Nat) (I : Inp) (T : Nat) :
    spotFast rule maxGap I T = spot rule maxGap I T := by
  unfold spotFast spot
  rw [← runFast_eq rule maxGap I T]

namespace Fixture

/-- the generator both sides run: `x <- (1103515245 x + 12345) mod 2^31`, a draw below `m` is
`(x / 65536) mod m` -/
def rnd (m : Nat) : StateM Nat Nat :=
  modifyGet fun x =>
    let y := (1103515245 * x + 12345) % 2147483648
    ((y / 65536) % m, y)

structure Case where
  inp : Inp
  frames : Nat
  maxGap : Option Nat

/-- One input. The draws, in order: `k = 2 + draw 5` characters; `1 + draw 12` frames; for every
`u < v <= k` in that order the edge `u -> v` when `draw 2 = 1`; for every edge, for every frame, its
margin `-(draw 4)`; for every frame the blank's margin `-(draw 4)`; the skip penalty (`draw 3`:
none, -1, -3); the skip budget (`draw 3`: none, 0, 1); the waiting limit (`draw 4`: none, 0, 1, 2). -/
def genCase : StateM Nat Case := do
  let k := 2 + (← rnd 5)
  let frames := 1 + (← rnd 12)
  let mut edges : Array LEdge := #[]
  for u in [0:k] do
    for v in [u + 1:k + 1] do
      if (← rnd 2) == 1 then
        edges := edges.push ⟨u, v⟩
  let mut em : Array (Array Int) := #[]
  for _ in [0:edges.size] do
    let mut row : Array Int := #[]
    for _ in [0:frames] do
      row := row.push (-(Int.ofNat (← rnd 4)))
    em := em.push row
  let mut blank : Array Int := #[]
  for _ in [0:frames] do
    blank := blank.push (-(Int.ofNat (← rnd 4)))
  let skipPen : Option Int := match (← rnd 3) with
    | 0 => none
    | 1 => some (-1)
    | _ => some (-3)
  let budget : Option Nat := match (← rnd 3) with
    | 0 => none
    | 1 => some 0
    | _ => some 1
  let maxGap : Option Nat := match (← rnd 4) with
    | 0 => none
    | g => some (g - 1)
  let es := edges.toList
  let emf : LEdge → Nat → Int := fun e t => (em.getD (es.idxOf e) #[]).getD t 0
  pure ⟨⟨k, es, emf, fun t => blank.getD t 0, skipPen, budget⟩, frames, maxGap⟩

/-- a spot as a line: `N`, or path sum, first frame, last frame, worst step -/
def line : Option Res → String
  | none => "N"
  | some r => s!"{r.total},{r.t0},{r.t1},{r.mn}"

/-- the model's answers to the first `n` inputs after `seed` -/
def lines (rule : GapRule) (seed n : Nat) : List String :=
  let go : StateM Nat (List String) := do
    let mut out : Array String := #[]
    for _ in [0:n] do
      let c ← genCase
      out := out.push (line (spotFast rule c.maxGap c.inp c.frames))
    pure out.toList
  (go.run seed).1

/-- the seed and the number of inputs of `kwspot_fixture.txt` -/
def seed : Nat := 20261125
def count : Nat := 2000

end Fixture

end Kws.Kwspot
