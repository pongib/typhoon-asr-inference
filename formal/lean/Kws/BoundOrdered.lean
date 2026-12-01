import Kws.Lattice

/-!
Bound 3 of `kws.rs` (`bound_ordered`): the pieces in order over the frames, each emitted on one
frame at its real value (minus `adj` in the per-piece modes) or stretched over the following frames
at their real values, the next piece emitted within `maxGap` frames after the previous one ends,
the blank frames in between free. The Rust code is a sliding-window DP over (edge, frame): `f[t][e]`
= the best path whose last piece is `e` and covers frame `t`; `enter` reads, through a monotone
queue, the best `g[t'][src]` over the window `t - 1 - maxGap ≤ t' ≤ t - 1`; `g[t][v]` = the best
`f[t][e]` over the edges into `v`; the bound is the best `g[t][final]` over the frames.

That DP is the one-pass walk of `DP.lean` over the graph below — one node per (frame, edge) and per
(frame, lattice node), edges in the order the Rust loops visit them (frame by frame, lattice edges
in list order, each edge's `f` update then its `g` update). The monotone queue is modelled as the
window maximum it implements. `bound_ordered_sound`: the walk is at least every alignment's score
minus `pieces * adj`.
-/

namespace Kws

inductive CNode where
  | start
  | fr (t : Nat) (e : Edge)
  | nd (t : Nat) (v : Nat)
  | fin
  deriving DecidableEq

/-- the frame a node belongs to -/
def CNode.frame : CNode → Option Nat
  | .start => none
  | .fr t _ => some t
  | .nd t _ => some t
  | .fin => none

/-- the edges into `fr t e`: emitted here (from `start` for a first piece, else from the window of
`g` values of the source node) or stretched from the frame before -/
def inEdges (w : Nat → Nat → Int) (adj : Int) (maxGap t : Nat) (e : Edge) : List (GEdge CNode) :=
  (if e.src = 0 then [⟨.start, .fr t e, w t e.tok - adj⟩]
   else (List.range (min (maxGap + 1) t)).map
     (fun k => (⟨.nd (t - 1 - k) e.src, .fr t e, w t e.tok - adj⟩ : GEdge CNode)))
  ++ (if t = 0 then [] else [⟨.fr (t - 1) e, .fr t e, w t e.tok⟩])

/-- `g[t][dst] = max(g[t][dst], f[t][e])` -/
def outEdge (t : Nat) (e : Edge) : GEdge CNode := ⟨.fr t e, .nd t e.dst, 0⟩

def frameEdges (w : Nat → Nat → Int) (adj : Int) (maxGap : Nat) (L : Lattice) (t : Nat) :
    List (GEdge CNode) :=
  L.edges.flatMap (fun e => inEdges w adj maxGap t e ++ [outEdge t e])

/-- `bound = max_t g[t][final]` -/
def finEdges (L : Lattice) (T : Nat) : List (GEdge CNode) :=
  (List.range T).map (fun t => ⟨.nd t L.final, .fin, 0⟩)

def sweep (w : Nat → Nat → Int) (adj : Int) (maxGap : Nat) (L : Lattice) (T : Nat) :
    List (GEdge CNode) :=
  (List.range T).flatMap (frameEdges w adj maxGap L) ++ finEdges L T

def nodeStart : CNode → Option Int := fun v => if v = .start then some 0 else none

theorem nodeStart_start : ole (some 0) (nodeStart .start) := by
  show ole (some 0) (if CNode.start = CNode.start then some 0 else none)
  rw [ite_eq_left rfl]; exact Int.le_refl 0

/-! ## membership in the sweep -/

theorem mem_inEdges {w : Nat → Nat → Int} {adj : Int} {maxGap t : Nat} {e : Edge} {a : GEdge CNode}
    (h : a ∈ inEdges w adj maxGap t e) :
    a.dst = .fr t e ∧ (a.src = .start ∨ (∃ k, k < min (maxGap + 1) t ∧ a.src = .nd (t - 1 - k) e.src)
      ∨ (t ≠ 0 ∧ a.src = .fr (t - 1) e)) := by
  unfold inEdges at h
  rcases List.mem_append.1 h with h1 | h2
  · by_cases hs : e.src = 0
    · rw [ite_eq_left hs, List.mem_singleton] at h1; subst h1; exact ⟨rfl, Or.inl rfl⟩
    · rw [ite_eq_right hs] at h1
      obtain ⟨k, hk, rfl⟩ := List.mem_map.1 h1
      exact ⟨rfl, Or.inr (Or.inl ⟨k, List.mem_range.1 hk, rfl⟩)⟩
  · by_cases ht : t = 0
    · rw [ite_eq_left ht] at h2; cases h2
    · rw [ite_eq_right ht, List.mem_singleton] at h2; subst h2; exact ⟨rfl, Or.inr (Or.inr ⟨ht, rfl⟩)⟩

theorem mem_frameEdges {w : Nat → Nat → Int} {adj : Int} {maxGap : Nat} {L : Lattice} {t : Nat}
    {a : GEdge CNode} (h : a ∈ frameEdges w adj maxGap L t) :
    ∃ e ∈ L.edges, a ∈ inEdges w adj maxGap t e ∨ a = outEdge t e := by
  obtain ⟨e, he, ha⟩ := List.mem_flatMap.1 h
  refine ⟨e, he, ?_⟩
  rcases List.mem_append.1 ha with h1 | h2
  · exact Or.inl h1
  · exact Or.inr (List.mem_singleton.1 h2)

/-- sources of a frame's edges lie at or before the frame -/
theorem frameEdges_src_le {w : Nat → Nat → Int} {adj : Int} {maxGap : Nat} {L : Lattice} {t : Nat}
    {a : GEdge CNode} (h : a ∈ frameEdges w adj maxGap L t) : ∀ t', a.src.frame = some t' → t' ≤ t := by
  intro t' ht'
  obtain ⟨e, _, h1 | h2⟩ := mem_frameEdges h
  · rcases (mem_inEdges h1).2 with hs | ⟨k, hk, hs⟩ | ⟨_, hs⟩
    · rw [hs] at ht'; cases ht'
    · rw [hs] at ht'; simp [CNode.frame] at ht'; omega
    · rw [hs] at ht'; simp [CNode.frame] at ht'; omega
  · subst h2; simp [outEdge, CNode.frame] at ht'; omega

/-- destinations of a frame's edges lie on the frame -/
theorem frameEdges_dst_eq {w : Nat → Nat → Int} {adj : Int} {maxGap : Nat} {L : Lattice} {t : Nat}
    {a : GEdge CNode} (h : a ∈ frameEdges w adj maxGap L t) : a.dst.frame = some t := by
  obtain ⟨e, _, h1 | h2⟩ := mem_frameEdges h
  · rw [(mem_inEdges h1).1]; rfl
  · subst h2; rfl

theorem src_ne_fin {w : Nat → Nat → Int} {adj : Int} {maxGap : Nat} {L : Lattice} {t : Nat}
    {a : GEdge CNode} (h : a ∈ frameEdges w adj maxGap L t) : a.src ≠ .fin := by
  intro hfin
  obtain ⟨e, _, h1 | h2⟩ := mem_frameEdges h
  · rcases (mem_inEdges h1).2 with hs | ⟨_, _, hs⟩ | ⟨_, hs⟩ <;> (rw [hs] at hfin; cases hfin)
  · subst h2; cases hfin

/-! ## the sweep is a topological order -/

theorem pairwise_flatMap {α β : Type} {R : β → β → Prop} (f : α → List β) : ∀ (l : List α),
    l.Pairwise (fun x y => ∀ a ∈ f x, ∀ b ∈ f y, R a b) → (∀ x ∈ l, (f x).Pairwise R) →
    (l.flatMap f).Pairwise R
  | [], _, _ => List.Pairwise.nil
  | x :: l, hp, hin => by
    rw [List.flatMap_cons, List.pairwise_append]
    have hp' := List.pairwise_cons.1 hp
    refine ⟨hin x (List.mem_cons_self),
      pairwise_flatMap f l hp'.2 (fun y hy => hin y (List.mem_cons_of_mem _ hy)), ?_⟩
    intro a ha b hb
    obtain ⟨y, hy, hby⟩ := List.mem_flatMap.1 hb
    exact hp'.1 y hy a ha b hby

/-- within one lattice edge: the `f` updates, then the `g` update -/
theorem block_topo (w : Nat → Nat → Int) (adj : Int) (maxGap t : Nat) (e : Edge) :
    TopoList (inEdges w adj maxGap t e ++ [outEdge t e]) := by
  unfold TopoList
  rw [List.pairwise_append]
  refine ⟨?_, List.pairwise_singleton _ _, ?_⟩
  · -- every in-edge ends at `fr t e`, which is never a source of an in-edge
    apply List.Pairwise.imp_of_mem (R := fun a b => a ∈ inEdges w adj maxGap t e ∧ b ∈ inEdges w adj maxGap t e)
    · intro a b _ _ ⟨ha, hb⟩
      rw [(mem_inEdges hb).1]
      rcases (mem_inEdges ha).2 with hs | ⟨k, hk, hs⟩ | ⟨ht, hs⟩ <;> rw [hs]
      · intro h; cases h
      · intro h; cases h
      · intro h; injection h with h1 _; omega
    · exact List.pairwise_of_forall_mem_list (fun a ha b hb => ⟨ha, hb⟩) |>.imp (fun h => h) |> fun h => h
  · intro a ha b hb
    rw [List.mem_singleton] at hb; subst hb
    show CNode.nd t e.dst ≠ a.src
    rcases (mem_inEdges ha).2 with hs | ⟨k, hk, hs⟩ | ⟨ht, hs⟩ <;> rw [hs]
    · intro h; cases h
    · intro h; injection h with h1 _; omega
    · intro h; cases h

/-- one frame: lattice edges in list order, each one's block -/
theorem frame_topo {L : Lattice} (hL : L.WellFormed) (w : Nat → Nat → Int) (adj : Int) (maxGap t : Nat) :
    TopoList (frameEdges w adj maxGap L t) := by
  unfold TopoList frameEdges
  apply pairwise_flatMap
  · refine List.Pairwise.imp_of_mem ?_ hL.nodup
    intro x y _ _ hxy a ha b hb
    rcases List.mem_append.1 hb with hb1 | hb2
    · rw [(mem_inEdges hb1).1]
      rcases List.mem_append.1 ha with ha1 | ha2
      · rcases (mem_inEdges ha1).2 with hs | ⟨k, hk, hs⟩ | ⟨ht, hs⟩ <;> rw [hs]
        · intro h; cases h
        · intro h; cases h
        · intro h; injection h with h1 _; omega
      · rw [List.mem_singleton.1 ha2]
        show CNode.fr t y ≠ CNode.fr t x
        intro h; injection h with _ h2; exact hxy h2.symm
    · rw [List.mem_singleton.1 hb2]
      show CNode.nd t y.dst ≠ a.src
      rcases List.mem_append.1 ha with ha1 | ha2
      · rcases (mem_inEdges ha1).2 with hs | ⟨k, hk, hs⟩ | ⟨ht, hs⟩ <;> rw [hs]
        · intro h; cases h
        · intro h; injection h with h1 _; omega
        · intro h; cases h
      · rw [List.mem_singleton.1 ha2]; intro h; cases h
  · intro e _; exact block_topo w adj maxGap t e

theorem sweep_topo {L : Lattice} (hL : L.WellFormed) (w : Nat → Nat → Int) (adj : Int) (maxGap T : Nat) :
    TopoList (sweep w adj maxGap L T) := by
  unfold TopoList sweep
  rw [List.pairwise_append]
  refine ⟨?_, ?_, ?_⟩
  · apply pairwise_flatMap
    · refine List.Pairwise.imp_of_mem ?_ List.pairwise_lt_range
      intro t t'' _ _ htt a ha b hb heq
      have h1 := frameEdges_src_le ha t'' (by rw [← heq]; exact frameEdges_dst_eq hb)
      omega
    · intro t _; exact frame_topo hL w adj maxGap t
  · unfold finEdges
    rw [List.pairwise_map]
    apply List.pairwise_of_forall_mem_list
    intro _ _ _ _ h; cases h
  · intro a ha b hb
    obtain ⟨t, _, rfl⟩ := List.mem_map.1 hb
    intro h
    obtain ⟨t', _, hat⟩ := List.mem_flatMap.1 ha
    exact src_ne_fin hat h.symm

theorem sweep_noloop (w : Nat → Nat → Int) (adj : Int) (maxGap : Nat) (L : Lattice) (T : Nat) :
    ∀ e ∈ sweep w adj maxGap L T, e.src ≠ e.dst := by
  intro a ha
  unfold sweep at ha
  rcases List.mem_append.1 ha with h1 | h2
  · obtain ⟨t, _, hat⟩ := List.mem_flatMap.1 h1
    obtain ⟨e, _, hin | hout⟩ := mem_frameEdges hat
    · rw [(mem_inEdges hin).1]
      rcases (mem_inEdges hin).2 with hs | ⟨k, hk, hs⟩ | ⟨ht, hs⟩ <;> rw [hs]
      · intro h; cases h
      · intro h; cases h
      · intro h; injection h with h1 _; omega
    · subst hout; intro h; cases h
  · unfold finEdges at h2
    obtain ⟨t, _, rfl⟩ := List.mem_map.1 h2
    intro h; cases h

/-! ## an alignment as a chain of the sweep -/

/-- the stretch edges of a piece emitted on `s`: frames `s+1 .. s+k` -/
def stretchEdges (w : Nat → Nat → Int) (e : Edge) (s : Nat) : Nat → List (GEdge CNode)
  | 0 => []
  | k + 1 => stretchEdges w e s k ++ [⟨.fr (s + k) e, .fr (s + k + 1) e, w (s + k + 1) e.tok⟩]

/-- emission from `from`, the stretch, the `g` update at the last frame -/
def pieceEdges (w : Nat → Nat → Int) (adj : Int) (o : CNode) (p : Piece) : List (GEdge CNode) :=
  [⟨o, .fr p.s p.e, w p.s p.e.tok - adj⟩] ++ stretchEdges w p.e p.s (p.len - 1)
    ++ [outEdge (p.s + (p.len - 1)) p.e]

/-- where a piece's path ends: node `(last frame, dst)` -/
def pieceEnd (p : Piece) : CNode := .nd (p.s + (p.len - 1)) p.e.dst

def alignEdges (w : Nat → Nat → Int) (adj : Int) : CNode → List Piece → List (GEdge CNode)
  | _, [] => []
  | o, p :: rest => pieceEdges w adj o p ++ alignEdges w adj (pieceEnd p) rest

def lastEnd : List Piece → Nat
  | [] => 0
  | [p] => p.s + (p.len - 1)
  | _ :: q :: rest => lastEnd (q :: rest)

theorem gchain_append {ν : Type} : ∀ {l₁ l₂ : List (GEdge ν)} {u v x : ν},
    GChain u l₁ v → GChain v l₂ x → GChain u (l₁ ++ l₂) x := by
  intro l₁ l₂ u v x h1 h2
  induction h1 with
  | nil => exact h2
  | cons e es v' _ ih => exact GChain.cons e (es ++ l₂) x (ih h2)

theorem gwsum_append {ν : Type} : ∀ (l₁ l₂ : List (GEdge ν)), gwsum (l₁ ++ l₂) = gwsum l₁ + gwsum l₂
  | [], l₂ => by simp [gwsum]
  | e :: l₁, l₂ => by
    show e.wt + gwsum (l₁ ++ l₂) = e.wt + gwsum l₁ + gwsum l₂
    rw [gwsum_append l₁ l₂]; omega

theorem stretch_gchain (w : Nat → Nat → Int) (e : Edge) (s : Nat) : ∀ k,
    GChain (.fr s e) (stretchEdges w e s k) (.fr (s + k) e)
  | 0 => GChain.nil _
  | k + 1 => by
    unfold stretchEdges
    exact gchain_append (stretch_gchain w e s k)
      (GChain.cons (⟨CNode.fr (s + k) e, CNode.fr (s + k + 1) e, w (s + k + 1) e.tok⟩ : GEdge CNode) [] _ (GChain.nil _))

theorem stretch_gwsum (w : Nat → Nat → Int) (e : Edge) (s : Nat) : ∀ k,
    gwsum (stretchEdges w e s k) = sumFrom (fun f => w f e.tok) (s + 1) k
  | 0 => rfl
  | k + 1 => by
    unfold stretchEdges
    rw [gwsum_append, stretch_gwsum w e s k, sumFrom_succ_last]
    show _ + (w (s + k + 1) e.tok + 0) = _ + w (s + 1 + k) e.tok
    have : s + 1 + k = s + k + 1 := by omega
    rw [this]; omega

theorem piece_gchain (w : Nat → Nat → Int) (adj : Int) (o : CNode) (p : Piece) :
    GChain o (pieceEdges w adj o p) (pieceEnd p) := by
  unfold pieceEdges pieceEnd
  refine gchain_append (gchain_append ?_ (stretch_gchain w p.e p.s (p.len - 1))) ?_
  · exact GChain.cons (⟨o, CNode.fr p.s p.e, w p.s p.e.tok - adj⟩ : GEdge CNode) [] _ (GChain.nil _)
  · exact GChain.cons (outEdge (p.s + (p.len - 1)) p.e) [] _ (GChain.nil _)

theorem piece_gwsum (w : Nat → Nat → Int) (adj : Int) (o : CNode) (p : Piece) (hl : 0 < p.len) :
    gwsum (pieceEdges w adj o p) = pieceScore w p - adj := by
  unfold pieceEdges pieceScore
  rw [gwsum_append, gwsum_append, stretch_gwsum]
  show w p.s p.e.tok - adj + 0 + sumFrom (fun f => w f p.e.tok) (p.s + 1) (p.len - 1) + (0 + 0)
      = sumFrom (fun f => w f p.e.tok) p.s p.len - adj
  obtain ⟨n, hn⟩ : ∃ n, p.len = n + 1 := ⟨p.len - 1, by omega⟩
  rw [hn, sumFrom_succ]
  simp only [Nat.add_sub_cancel]
  omega

theorem align_gchain {L : Lattice} {maxGap u : Nat} {ps : List Piece} (hc : Chain L maxGap u ps)
    (w : Nat → Nat → Int) (adj : Int) :
    ∀ o, GChain o (alignEdges w adj o ps) (.nd (lastEnd ps) L.final) := by
  induction hc with
  | last p _ hd _ =>
    intro o
    show GChain o (pieceEdges w adj o p ++ []) (.nd (p.s + (p.len - 1)) L.final)
    rw [List.append_nil]
    have h := piece_gchain w adj o p
    unfold pieceEnd at h
    rw [hd] at h
    exact h
  | cons p q rest _ _ _ _ _ _ ih =>
    intro o
    show GChain o (pieceEdges w adj o p ++ alignEdges w adj (pieceEnd p) (q :: rest))
      (.nd (lastEnd (q :: rest)) L.final)
    exact gchain_append (piece_gchain w adj o p) (ih (pieceEnd p))

theorem align_gwsum (w : Nat → Nat → Int) (adj : Int) : ∀ (ps : List Piece) (o : CNode),
    (∀ p ∈ ps, 0 < p.len) → gwsum (alignEdges w adj o ps) = isum (ps.map (pieceScore w)) - ps.length * adj
  | [], _, _ => by simp [alignEdges, gwsum, isum]
  | p :: ps, o, hl => by
    show gwsum (pieceEdges w adj o p ++ alignEdges w adj (pieceEnd p) ps)
      = pieceScore w p + isum (ps.map (pieceScore w)) - ((ps.length + 1 : Nat) : Int) * adj
    rw [gwsum_append, piece_gwsum w adj o p (hl p (List.mem_cons_self)),
      align_gwsum w adj ps (pieceEnd p) (fun q hq => hl q (List.mem_cons_of_mem _ hq))]
    push_cast
    rw [Int.add_mul, Int.one_mul]
    omega

/-- the edges of an alignment are edges of the sweep: the first piece enters from `start`, every
later one from the `g` node of the previous piece's last frame, which lies in the window -/
theorem align_mem_sweep {L : Lattice} (hL : L.WellFormed) (w : Nat → Nat → Int) (adj : Int) (maxGap T : Nat) :
    ∀ (u : Nat) (ps : List Piece), Chain L maxGap u ps → (∀ p ∈ ps, p.s + p.len ≤ T) →
    ∀ (o : CNode), (u = 0 ∧ o = .start) ∨
      (∃ tprev, o = .nd tprev u ∧ u ≠ 0 ∧ ∀ p ∈ ps.head?, tprev + 1 ≤ p.s ∧ p.s ≤ tprev + 1 + maxGap) →
    ∀ a ∈ alignEdges w adj o ps, a ∈ sweep w adj maxGap L T := by
  intro u ps hc
  induction hc with
  | last p he hd hl =>
    intro hT o hfrom a ha
    rw [show alignEdges w adj o [p] = pieceEdges w adj o p from List.append_nil _] at ha
    exact piece_mem_sweep hL w adj maxGap T p he hl (hT p (List.mem_cons_self)) o
      (by rcases hfrom with ⟨h1, h2⟩ | ⟨tp, h1, h2, h3⟩
          · exact Or.inl ⟨h1, h2⟩
          · exact Or.inr ⟨tp, h1, h2, (h3 p rfl).1, (h3 p rfl).2⟩) a ha
  | cons p q rest he hl hn hgap hmax _ ih =>
    intro hT o hfrom a ha
    rcases List.mem_append.1 ha with h1 | h2
    · exact piece_mem_sweep hL w adj maxGap T p he hl (hT p (List.mem_cons_self)) o
        (by rcases hfrom with ⟨h1, h2⟩ | ⟨tp, h1, h2, h3⟩
            · exact Or.inl ⟨h1, h2⟩
            · exact Or.inr ⟨tp, h1, h2, (h3 p rfl).1, (h3 p rfl).2⟩) a h1
    · refine ih (fun r hr => hT r (List.mem_cons_of_mem _ hr)) (pieceEnd p) (Or.inr ⟨p.s + (p.len - 1), ?_, ?_, ?_⟩) a h2
      · unfold pieceEnd; rw [hn]
      · have := hL.forward p.e he; omega
      · intro r hr
        have hr' : r = q := by cases hr; rfl
        subst hr'
        constructor <;> omega
where
  piece_mem_sweep {L : Lattice} (hL : L.WellFormed) (w : Nat → Nat → Int) (adj : Int) (maxGap T : Nat)
      (p : Piece) (he : p.e ∈ L.edges) (hl : 0 < p.len) (hT : p.s + p.len ≤ T) (o : CNode)
      (hfrom : (p.e.src = 0 ∧ o = .start) ∨
        (∃ tprev, o = .nd tprev p.e.src ∧ p.e.src ≠ 0 ∧ tprev + 1 ≤ p.s ∧ p.s ≤ tprev + 1 + maxGap)) :
      ∀ a ∈ pieceEdges w adj o p, a ∈ sweep w adj maxGap L T := by
    intro a ha
    have hframe : ∀ t, t < T → ∀ b ∈ frameEdges w adj maxGap L t, b ∈ sweep w adj maxGap L T := by
      intro t ht b hb
      unfold sweep
      exact List.mem_append_left _ (List.mem_flatMap.2 ⟨t, List.mem_range.2 ht, hb⟩)
    have hin : ∀ t, t < T → ∀ b ∈ inEdges w adj maxGap t p.e, b ∈ sweep w adj maxGap L T := by
      intro t ht b hb
      exact hframe t ht b (List.mem_flatMap.2 ⟨p.e, he, List.mem_append_left _ hb⟩)
    have hout : ∀ t, t < T → outEdge t p.e ∈ sweep w adj maxGap L T := by
      intro t ht
      exact hframe t ht _ (List.mem_flatMap.2 ⟨p.e, he, List.mem_append_right _ (List.mem_singleton_self _)⟩)
    unfold pieceEdges at ha
    rcases List.mem_append.1 ha with h12 | h3
    · rcases List.mem_append.1 h12 with h1 | h2
      · rw [List.mem_singleton] at h1; subst h1
        apply hin p.s (by omega)
        unfold inEdges
        apply List.mem_append_left
        rcases hfrom with ⟨hs, hf⟩ | ⟨tp, hf, hs, hlo, hhi⟩
        · rw [ite_eq_left hs, hf]; exact List.mem_singleton_self _
        · rw [ite_eq_right hs, hf]
          refine List.mem_map.2 ⟨p.s - 1 - tp, List.mem_range.2 (by omega), ?_⟩
          have : p.s - 1 - (p.s - 1 - tp) = tp := by omega
          rw [this]
      · -- a stretch edge at frame `s + k + 1` for some `k < len - 1`
        obtain ⟨k, hk, rfl⟩ := mem_stretch h2
        apply hin (p.s + k + 1) (by omega)
        unfold inEdges
        apply List.mem_append_right
        rw [ite_eq_right (by omega)]
        have : p.s + k + 1 - 1 = p.s + k := by omega
        rw [this]; exact List.mem_singleton_self _
    · rw [List.mem_singleton] at h3; subst h3
      exact hout _ (by omega)
  mem_stretch {w : Nat → Nat → Int} {e : Edge} {s : Nat} : ∀ {k : Nat} {a : GEdge CNode},
      a ∈ stretchEdges w e s k → ∃ j, j < k ∧ a = ⟨.fr (s + j) e, .fr (s + j + 1) e, w (s + j + 1) e.tok⟩
    | 0, _, h => by cases h
    | k + 1, a, h => by
      unfold stretchEdges at h
      rcases List.mem_append.1 h with h1 | h2
      · obtain ⟨j, hj, rfl⟩ := mem_stretch h1
        exact ⟨j, by omega, rfl⟩
      · rw [List.mem_singleton] at h2; subst h2
        exact ⟨k, by omega, rfl⟩

theorem chain_first_src {L : Lattice} {maxGap u : Nat} {ps : List Piece} (hc : Chain L maxGap u ps) :
    ∀ p ∈ ps.head?, p.e.src = u := by
  cases hc with
  | last p _ _ _ => intro q hq; cases hq; rfl
  | cons p q rest _ _ _ _ _ _ => intro r hr; cases hr; rfl

theorem lastEnd_lt {ps : List Piece} (T : Nat) (hT : ∀ p ∈ ps, p.s + p.len ≤ T)
    (hl : ∀ p ∈ ps, 0 < p.len) (hne : ps ≠ []) : lastEnd ps < T := by
  induction ps with
  | nil => exact absurd rfl hne
  | cons p rest ih =>
    cases rest with
    | nil =>
      show p.s + (p.len - 1) < T
      have := hT p (List.mem_cons_self); have := hl p (List.mem_cons_self); omega
    | cons q rest' =>
      show lastEnd (q :: rest') < T
      exact ih (fun r hr => hT r (List.mem_cons_of_mem _ hr)) (fun r hr => hl r (List.mem_cons_of_mem _ hr))
        (List.cons_ne_nil _ _)

theorem chain_ne_nil {L : Lattice} {maxGap u : Nat} {ps : List Piece} (hc : Chain L maxGap u ps) : ps ≠ [] := by
  cases hc <;> exact List.cons_ne_nil _ _

/-! ## the theorem -/

/-- the walk of bound 3 dominates every alignment (minus the per-piece adjustment) -/
theorem bound_ordered_sound (L : Lattice) (hL : L.WellFormed) (maxGap T : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (hT : ∀ p ∈ ps, p.s + p.len ≤ T)
    (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0) (adj : Int) :
    ole (some (alignScore w blank ps - ps.length * adj)) (dpFold (sweep w adj maxGap L T) nodeStart .fin) := by
  have hne : ps ≠ [] := chain_ne_nil hal
  let path : List (GEdge CNode) := alignEdges w adj CNode.start ps ++ [⟨CNode.nd (lastEnd ps) L.final, CNode.fin, 0⟩]
  have hchain : GChain .start path .fin :=
    gchain_append (align_gchain hal w adj .start)
      (GChain.cons (⟨CNode.nd (lastEnd ps) L.final, CNode.fin, 0⟩ : GEdge CNode) [] _ (GChain.nil _))
  have hmem : ∀ a ∈ path, a ∈ sweep w adj maxGap L T := by
    intro a ha
    rcases List.mem_append.1 ha with h1 | h2
    · exact align_mem_sweep hL w adj maxGap T 0 ps hal hT CNode.start (Or.inl ⟨rfl, rfl⟩) a h1
    · rw [List.mem_singleton] at h2; subst h2
      unfold sweep finEdges
      exact List.mem_append_right _
        (List.mem_map.2 ⟨lastEnd ps, List.mem_range.2 (lastEnd_lt T hT (chain_len_pos hal) hne), rfl⟩)
  have hdp := dp_bounds_chain _ (sweep_topo hL w adj maxGap T) (sweep_noloop w adj maxGap L T) nodeStart
    hchain hmem nodeStart_start
  have hsum : gwsum path = isum (ps.map (pieceScore w)) - ps.length * adj := by
    show gwsum (alignEdges w adj CNode.start ps ++ [(⟨CNode.nd (lastEnd ps) L.final, CNode.fin, 0⟩ : GEdge CNode)]) = _
    rw [gwsum_append, align_gwsum w adj ps .start (chain_len_pos hal)]
    show _ + (0 + 0) = _
    omega
  rw [Int.zero_add, hsum] at hdp
  have h1 := alignScore_le_pieces w blank hneg ps
  exact ole_of_le (by omega) hdp

/-- raw / llr modes: a kept alignment passes `bound ≥ tau` -/
theorem bound_ordered_raw (L : Lattice) (hL : L.WellFormed) (maxGap T : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (hT : ∀ p ∈ ps, p.s + p.len ≤ T)
    (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0) (tau : Int)
    (hacc : tau ≤ alignScore w blank ps) :
    ∃ b, dpFold (sweep w 0 maxGap L T) nodeStart .fin = some b ∧ tau ≤ b := by
  have h := bound_ordered_sound L hL maxGap T ps hal hT w blank hneg 0
  rw [Int.mul_zero, Int.sub_zero] at h
  obtain ⟨b, hb, hle⟩ := ole_some_elim h
  exact ⟨b, hb, Int.le_trans hacc hle⟩

/-- mean / llr-mean modes: kept means `score ≥ pieces * tau`; then the walk with `adj = tau` ends at or above 0 -/
theorem bound_ordered_mean (L : Lattice) (hL : L.WellFormed) (maxGap T : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (hT : ∀ p ∈ ps, p.s + p.len ≤ T)
    (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0) (tau : Int)
    (hacc : ps.length * tau ≤ alignScore w blank ps) :
    ∃ b, dpFold (sweep w tau maxGap L T) nodeStart .fin = some b ∧ 0 ≤ b := by
  have h := bound_ordered_sound L hL maxGap T ps hal hT w blank hneg tau
  obtain ⟨b, hb, hle⟩ := ole_some_elim h
  exact ⟨b, hb, by omega⟩

end Kws
