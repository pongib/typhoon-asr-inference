import Kws.Sum
import Kws.DP

/-!
The keyword lattice and what an alignment of it is (`kws.rs`, `compile` and `spot_core`).

A keyword compiles into a DAG over character positions `0 .. n`: an edge `src → dst` emits the
SentencePiece piece covering the characters `src .. dst-1`, as token `tok`. `compile` pushes the
edges by increasing `src`, each going forward, never the same edge twice (`WellFormed`).

An alignment (`Chain`) is a path from node 0 to the final node where piece `i` is emitted on frame
`s` and stretched over the `len - 1` frames after it, and the next piece starts at most `maxGap`
blank frames after the previous one ends. Its score adds the per-frame values of every frame of the
span: the pieces' frames with their token, the gap frames with the blank. (The full search also
asks for a gap of at least one frame between two identical consecutive tokens; the bounds hold
without that restriction, so it is not part of `Chain`.)
-/

namespace Kws

structure Edge where
  src : Nat
  dst : Nat
  tok : Nat
  deriving DecidableEq, Repr

structure Lattice where
  final : Nat
  edges : List Edge

/-- the edge list as `compile` builds it -/
structure Lattice.WellFormed (L : Lattice) : Prop where
  sorted : L.edges.Pairwise (fun a b => a.src ≤ b.src)
  forward : ∀ e ∈ L.edges, e.src < e.dst
  nodup : L.edges.Nodup

/-- piece `e` emitted on frame `s`, covering frames `s .. s + len - 1` -/
structure Piece where
  e : Edge
  s : Nat
  len : Nat

/-- `Chain L maxGap v ps`: `ps` aligns a path of the lattice from node `v` to `L.final` -/
inductive Chain (L : Lattice) (maxGap : Nat) : Nat → List Piece → Prop
  | last (p : Piece) (he : p.e ∈ L.edges) (hd : p.e.dst = L.final) (hl : 0 < p.len) :
      Chain L maxGap p.e.src [p]
  | cons (p q : Piece) (rest : List Piece) (he : p.e ∈ L.edges) (hl : 0 < p.len)
      (hn : p.e.dst = q.e.src) (hgap : p.s + p.len ≤ q.s) (hmax : q.s ≤ p.s + p.len + maxGap)
      (hc : Chain L maxGap q.e.src (q :: rest)) :
      Chain L maxGap p.e.src (p :: q :: rest)

/-- the frames of one piece with its token -/
def pieceScore (w : Nat → Nat → Int) (p : Piece) : Int :=
  sumFrom (fun f => w f p.e.tok) p.s p.len

/-- the path score of the full search: pieces plus the blank frames between them -/
def alignScore (w : Nat → Nat → Int) (blank : Nat) : List Piece → Int
  | [] => 0
  | [p] => pieceScore w p
  | p :: q :: rest =>
    pieceScore w p + sumFrom (fun f => w f blank) (p.s + p.len) (q.s - (p.s + p.len))
      + alignScore w blank (q :: rest)

def isum : List Int → Int
  | [] => 0
  | x :: xs => x + isum xs

theorem isum_map_le {α : Type} (f g : α → Int) : ∀ (l : List α), (∀ a ∈ l, f a ≤ g a) →
    isum (l.map f) ≤ isum (l.map g)
  | [], _ => Int.le_refl 0
  | a :: l, h => by
    show f a + isum (l.map f) ≤ g a + isum (l.map g)
    have h1 := h a (List.mem_cons_self)
    have h2 := isum_map_le f g l (fun b hb => h b (List.mem_cons_of_mem _ hb))
    omega

theorem chain_len_pos {L : Lattice} {g u : Nat} {ps : List Piece} (hc : Chain L g u ps) :
    ∀ p ∈ ps, 0 < p.len := by
  induction hc with
  | last p _ _ hl => intro q hq; rw [List.mem_singleton] at hq; subst hq; exact hl
  | cons p q rest _ hl _ _ _ _ ih =>
    intro r hr
    rcases List.mem_cons.1 hr with h | h
    · subst h; exact hl
    · exact ih r h

theorem chain_mem_edges {L : Lattice} {g u : Nat} {ps : List Piece} (hc : Chain L g u ps) :
    ∀ p ∈ ps, p.e ∈ L.edges := by
  induction hc with
  | last p he _ _ => intro q hq; rw [List.mem_singleton] at hq; subst hq; exact he
  | cons p q rest he _ _ _ _ _ ih =>
    intro r hr
    rcases List.mem_cons.1 hr with h | h
    · subst h; exact he
    · exact ih r h

/-- blank frames only subtract: the score is at most the sum over the pieces' own frames -/
theorem alignScore_le_pieces (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0) :
    ∀ ps : List Piece, alignScore w blank ps ≤ isum (ps.map (pieceScore w))
  | [] => Int.le_refl 0
  | [p] => by
    show pieceScore w p ≤ pieceScore w p + 0
    omega
  | p :: q :: rest => by
    show pieceScore w p + sumFrom (fun f => w f blank) (p.s + p.len) (q.s - (p.s + p.len))
        + alignScore w blank (q :: rest) ≤ pieceScore w p + isum ((q :: rest).map (pieceScore w))
    have h1 := sumFrom_nonpos (fun f => w f blank) (fun f => hneg f blank) (q.s - (p.s + p.len)) (p.s + p.len)
    have h2 := alignScore_le_pieces w blank hneg (q :: rest)
    omega

/-- a piece's frames are at most its emission frame (the stretched frames only subtract) -/
theorem pieceScore_le_emit (w : Nat → Nat → Int) (hneg : ∀ f t, w f t ≤ 0) (p : Piece) (hl : 0 < p.len) :
    pieceScore w p ≤ w p.s p.e.tok :=
  sumFrom_le_head (fun f => w f p.e.tok) (fun f => hneg f p.e.tok) p.s p.len hl

/-- the lattice as a relaxation graph, edge weights given by `wt` -/
def Lattice.gedges (L : Lattice) (wt : Edge → Int) : List (GEdge Nat) :=
  L.edges.map (fun e => ⟨e.src, e.dst, wt e⟩)

def toG (wt : Edge → Int) (p : Piece) : GEdge Nat := ⟨p.e.src, p.e.dst, wt p.e⟩

theorem chain_gchain {L : Lattice} {g u : Nat} {ps : List Piece} (hc : Chain L g u ps) (wt : Edge → Int) :
    GChain u (ps.map (toG wt)) L.final := by
  induction hc with
  | last p _ hd _ =>
    show GChain p.e.src [toG wt p] L.final
    have : GChain (toG wt p).dst [] L.final := by
      show GChain p.e.dst [] L.final
      rw [hd]; exact GChain.nil _
    exact GChain.cons (toG wt p) [] L.final this
  | cons p q rest _ _ hn _ _ _ ih =>
    show GChain p.e.src (toG wt p :: (q :: rest).map (toG wt)) L.final
    have : GChain (toG wt p).dst ((q :: rest).map (toG wt)) L.final := by
      show GChain p.e.dst ((q :: rest).map (toG wt)) L.final
      rw [hn]; exact ih
    exact GChain.cons (toG wt p) _ L.final this

theorem gwsum_map_toG (wt : Edge → Int) : ∀ ps : List Piece,
    gwsum (ps.map (toG wt)) = isum (ps.map (fun p => wt p.e))
  | [] => rfl
  | p :: ps => by
    show wt p.e + gwsum (ps.map (toG wt)) = wt p.e + isum (ps.map (fun p => wt p.e))
    rw [gwsum_map_toG wt ps]

theorem mem_gedges_of_chain {L : Lattice} {g u : Nat} {ps : List Piece} (hc : Chain L g u ps) (wt : Edge → Int) :
    ∀ e ∈ ps.map (toG wt), e ∈ L.gedges wt := by
  intro e he
  obtain ⟨p, hp, rfl⟩ := List.mem_map.1 he
  exact List.mem_map.2 ⟨p.e, chain_mem_edges hc p hp, rfl⟩

/-- a well-formed lattice's edge list is a topological processing order -/
theorem gedges_topo {L : Lattice} (hL : L.WellFormed) (wt : Edge → Int) : TopoList (L.gedges wt) := by
  unfold TopoList Lattice.gedges
  rw [List.pairwise_map]
  refine List.Pairwise.imp_of_mem ?_ hL.sorted
  intro a b _ hb hab
  have := hL.forward b hb
  show b.dst ≠ a.src
  omega

theorem gedges_noloop {L : Lattice} (hL : L.WellFormed) (wt : Edge → Int) :
    ∀ e ∈ L.gedges wt, e.src ≠ e.dst := by
  intro e he
  obtain ⟨a, ha, rfl⟩ := List.mem_map.1 he
  have := hL.forward a ha
  show a.src ≠ a.dst
  omega

/-- the initial node values of every bound: 0 at node 0, −∞ elsewhere -/
def node0 : Nat → Option Int := fun v => if v = 0 then some 0 else none

theorem node0_zero : ole (some 0) (node0 0) := by
  show ole (some 0) (if (0 : Nat) = 0 then some 0 else none)
  rw [ite_eq_left rfl]; exact Int.le_refl 0

end Kws
