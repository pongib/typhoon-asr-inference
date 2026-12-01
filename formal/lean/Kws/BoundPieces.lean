import Kws.Lattice

/-!
Bound 1 of `kws.rs` (`bound_pieces`): every piece on its best frame anywhere. The walk over the
lattice with weights `tokmax[tok] - adj` (`adj = tau` in the per-piece modes, 0 otherwise) is at
least the score of every alignment minus `pieces * adj`, so a keyword whose walk ends below the
threshold has no alignment the full search would keep — pruning it changes nothing.

Hypotheses: the per-frame values are ≤ 0 (log-probs; in the llr modes the value is
`logp - rowmax`, which is ≤ 0 by construction) and `tokmax` dominates every frame.
-/

namespace Kws

theorem isum_sub_mul (f : Piece → Int) (adj : Int) : ∀ ps : List Piece,
    isum (ps.map (fun p => f p - adj)) = isum (ps.map f) - ps.length * adj
  | [] => by simp [isum]
  | p :: ps => by
    show f p - adj + isum (ps.map (fun p => f p - adj)) = f p + isum (ps.map f) - (ps.length + 1 : Nat) * adj
    rw [isum_sub_mul f adj ps]
    push_cast
    rw [Int.add_mul, Int.one_mul]
    omega

/-- the walk of bound 1 dominates every alignment (minus the per-piece adjustment) -/
theorem bound_pieces_sound (L : Lattice) (hL : L.WellFormed) (maxGap : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0)
    (tokmax : Nat → Int) (htm : ∀ f t, w f t ≤ tokmax t) (adj : Int) :
    ole (some (alignScore w blank ps - ps.length * adj))
        (dpFold (L.gedges (fun e => tokmax e.tok - adj)) node0 L.final) := by
  let wt : Edge → Int := fun e => tokmax e.tok - adj
  have h1 := alignScore_le_pieces w blank hneg ps
  have h2 : isum (ps.map (pieceScore w)) ≤ isum (ps.map (fun p => tokmax p.e.tok)) :=
    isum_map_le _ _ ps (fun p hp =>
      Int.le_trans (pieceScore_le_emit w hneg p (chain_len_pos hal p hp)) (htm p.s p.e.tok))
  have h3 : gwsum (ps.map (toG wt)) = isum (ps.map (fun p => tokmax p.e.tok)) - ps.length * adj := by
    rw [gwsum_map_toG]
    exact isum_sub_mul (fun p => tokmax p.e.tok) adj ps
  have hdp := dp_bounds_chain (L.gedges wt) (gedges_topo hL wt) (gedges_noloop hL wt) node0
    (chain_gchain hal wt) (mem_gedges_of_chain hal wt) node0_zero
  rw [Int.zero_add, h3] at hdp
  exact ole_of_le (by omega) hdp

/-- raw / llr modes: an alignment the full search keeps (`score ≥ tau`) passes `bound ≥ tau` -/
theorem bound_pieces_raw (L : Lattice) (hL : L.WellFormed) (maxGap : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0)
    (tokmax : Nat → Int) (htm : ∀ f t, w f t ≤ tokmax t) (tau : Int)
    (hacc : tau ≤ alignScore w blank ps) :
    ∃ b, dpFold (L.gedges (fun e => tokmax e.tok)) node0 L.final = some b ∧ tau ≤ b := by
  have h := bound_pieces_sound L hL maxGap ps hal w blank hneg tokmax htm 0
  have hw : (fun e : Edge => tokmax e.tok - 0) = fun e => tokmax e.tok := funext fun e => Int.sub_zero _
  rw [hw, Int.mul_zero, Int.sub_zero] at h
  obtain ⟨b, hb, hle⟩ := ole_some_elim h
  exact ⟨b, hb, Int.le_trans hacc hle⟩

/-- mean / llr-mean modes: kept means `score / pieces ≥ tau`, i.e. `score ≥ pieces * tau`; then the
walk with weights `tokmax - tau` ends at or above 0 -/
theorem bound_pieces_mean (L : Lattice) (hL : L.WellFormed) (maxGap : Nat) (ps : List Piece)
    (hal : Chain L maxGap 0 ps) (w : Nat → Nat → Int) (blank : Nat) (hneg : ∀ f t, w f t ≤ 0)
    (tokmax : Nat → Int) (htm : ∀ f t, w f t ≤ tokmax t) (tau : Int)
    (hacc : ps.length * tau ≤ alignScore w blank ps) :
    ∃ b, dpFold (L.gedges (fun e => tokmax e.tok - tau)) node0 L.final = some b ∧ 0 ≤ b := by
  have h := bound_pieces_sound L hL maxGap ps hal w blank hneg tokmax htm tau
  obtain ⟨b, hb, hle⟩ := ole_some_elim h
  exact ⟨b, hb, by omega⟩

/-- the llr modes' per-frame value is ≤ 0 whenever `rowmax` is the frame's maximum -/
theorem llr_nonpos (logp : Nat → Nat → Int) (rowmax : Nat → Int) (hmax : ∀ f t, logp f t ≤ rowmax f) :
    ∀ f t, logp f t - rowmax f ≤ 0 := by
  intro f t; have := hmax f t; omega

end Kws
