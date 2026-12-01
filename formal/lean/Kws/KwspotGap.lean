import Kws.Kwspot

/-!
The waiting limit of the candidate spotter (`kwspot.rs`, `max_gap`).

The Python original the spotter was ported from has a limit of 6 frames on how long a path may wait
on one character, and counts the wait this way: a piece that can be emitted into the node resets the
counter, and a stay that then wins the node leaves it reset. `kwspot.rs` counts the frames a path
really waits (`GapRule.countStays`); with that count a limit of 6 does cut paths - a name with a
pause in it is lost - and the verifiers fitted on the port's first rows expect it
(`SpotterCfg::LEGACY`). The port's default is now no limit at all (`max_gap: None`).

Proved here, for every lattice in which each character is a piece by itself (`UnitLattice`; only
asked for when characters may be skipped), every margin matrix, every skip penalty and budget and
every number of frames:

* `reset_limit_never_cuts`: counted the original's way, no limit ever cuts a path - the search with
  a limit of `g` frames, whatever `g`, is the search without a limit, array for array;
* `nolimit_rule_irrelevant`: without a limit the two ways of counting find the same spot (this one
  needs no hypothesis on the lattice);
* `none_is_the_original`: so `max_gap: None` in `kwspot.rs` returns exactly what the original
  returns with its limit.

`limit_cuts_when_stays_count` is the other half: one small input on which `kwspot.rs` with a limit
loses the spot that it finds without one.

Why the hypothesis: a node the path can only reach by skipping a character has no piece that is
ever emitted into it, so nothing resets its counter while a token waits there. With every character
a piece, the node after any character `u >= 1` has the edge `u -> u+1` and is never such a node.
`unit_edges_needed` is an input without that edge on which the original's limit changes the answer.
-/

namespace Kws.Kwspot

/-! ### The tokens do not depend on the counters unless a limit reads them -/

theorem consume1_tok_congr {s s' : St} (h : s.tok = s'.tok) (I : Inp) (t : Nat)
    (cur : Nat → Option Tok) (e : LEdge) :
    (consume1 I t cur s e).tok = (consume1 I t cur s' e).tok := by
  unfold consume1
  cases base cur t e.src with
  | none => exact h
  | some b => exact offer_tok_congr h _ _ _ _

theorem consume_tok_congr (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s s' : St), s.tok = s'.tok →
      (consume I t cur es s).tok = (consume I t cur es s').tok
  | [], _, _, h => h
  | e :: es, s, s', h => by
    rw [consume_cons, consume_cons]
    exact consume_tok_congr I t cur es _ _ (consume1_tok_congr h I t cur e)

theorem stay_tok_congr (r r' : GapRule) (I : Inp) (t : Nat) (cur : Nat → Option Tok)
    (g0 g0' : Nat → Nat) {s s' : St} (h : s.tok = s'.tok) :
    (stay r I t cur g0 s).tok = (stay r' I t cur g0' s').tok := by
  show (fun u => stayOne I t (cur u) (s.tok u)) = (fun u => stayOne I t (cur u) (s'.tok u))
  rw [h]

theorem skip1_tok_congr (I : Inp) (p : Int) {s s' : St} (h : s.tok = s'.tok) (u : Nat) :
    (skip1 I p s u).tok = (skip1 I p s' u).tok := by
  unfold skip1
  have hu : s'.tok u = s.tok u := (congrFun h u).symm
  rw [hu]
  cases s.tok u with
  | none => exact h
  | some b =>
    show (if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s).tok
       = (if within I.budget b.ed then offer s' (u + 1) (skipTok p b) (s'.gap u) else s').tok
    by_cases hw : within I.budget b.ed = true
    · rw [ite_eq_left hw, ite_eq_left hw]; exact offer_tok_congr h _ _ _ _
    · rw [ite_eq_right hw, ite_eq_right hw]; exact h

theorem skips_tok_congr (I : Inp) (p : Int) : ∀ (n u : Nat) (s s' : St), s.tok = s'.tok →
    (skips I p u n s).tok = (skips I p u n s').tok
  | 0, _, _, _, h => h
  | n + 1, u, s, s', h => by
    show (skips I p (u + 1) n (skip1 I p s u)).tok = (skips I p (u + 1) n (skip1 I p s' u)).tok
    exact skips_tok_congr I p n (u + 1) _ _ (skip1_tok_congr I p h u)

theorem skipAll_tok_congr (I : Inp) {s s' : St} (h : s.tok = s'.tok) :
    (skipAll I s).tok = (skipAll I s').tok := by
  unfold skipAll
  cases I.skipPen with
  | none => exact h
  | some p => exact skips_tok_congr I p (I.k - 1) 1 _ _ h

/-- a frame's tokens are a function of the tokens it starts from (after the cut) -/
theorem frame_tok_congr (r r' : GapRule) (mg mg' : Option Nat) (I : Inp) (t : Nat) {C C' : St}
    (hc : cut mg C = cut mg' C') : (frame r mg I t C).tok = (frame r' mg' I t C').tok := by
  unfold frame
  rw [hc]
  apply skipAll_tok_congr
  apply stay_tok_congr
  apply consume_tok_congr
  rfl

theorem harvest_snd_congr {s s' : St} (h : s.tok = s'.tok) (k t : Nat) (best : Option Res) :
    (harvest k t s best).2 = (harvest k t s' best).2 := by
  unfold harvest
  have hk : s'.tok k = s.tok k := (congrFun h k).symm
  rw [hk]
  cases s.tok k with
  | none => rfl
  | some b => rfl

theorem run_nolimit_rule (r r' : GapRule) (I : Inp) : ∀ T,
    (run r none I T).1.tok = (run r' none I T).1.tok ∧ (run r none I T).2 = (run r' none I T).2
  | 0 => ⟨rfl, rfl⟩
  | T + 1 => by
    obtain ⟨ih1, ih2⟩ := run_nolimit_rule r r' I T
    have hf : (frame r none I T (run r none I T).1).tok = (frame r' none I T (run r' none I T).1).tok :=
      frame_tok_congr r r' none none I T ih1
    rw [run_succ, run_succ]
    refine ⟨?_, ?_⟩
    · rw [harvest_tok, harvest_tok, hf]
    · rw [ih2]; exact harvest_snd_congr hf _ _ _

/-- Without a limit the way the wait is counted does not matter: both find the same spot. -/
theorem nolimit_rule_irrelevant (r r' : GapRule) (I : Inp) (T : Nat) :
    spot r none I T = spot r' none I T :=
  (run_nolimit_rule r r' I T).2

/-! ### Counted the original's way, a token on a fed node has a count of zero -/

/-- every character is a piece by itself: what `Lattice::build` gives for a surface over a
vocabulary that holds each of its characters as a piece -/
structure UnitLattice (I : Inp) : Prop where
  /-- no edge leaves the last node (`from < to <= k`) -/
  src_lt : ∀ e ∈ I.edges, e.src < I.k
  /-- the piece of character `u`, for every character after the first (only asked for when
  characters may be skipped: without skips no node is reached any other way than by a piece) -/
  unit : I.skipPen ≠ none → ∀ u, 1 ≤ u → u < I.k → (⟨u, u + 1⟩ : LEdge) ∈ I.edges

/-- every node that holds a token has a counter of zero -/
def Zero (s : St) : Prop := ∀ w, (s.tok w).isSome = true → s.gap w = 0

/-- some edge into `v` starts at node 0 or at a node that holds a token -/
def Fed (I : Inp) (s : St) (v : Nat) : Prop :=
  ∃ e ∈ I.edges, e.dst = v ∧ (e.src = 0 ∨ (s.tok e.src).isSome = true)

/-- what holds between two frames -/
def Inv (I : Inp) (s : St) : Prop := Zero s ∧ ∀ v, (s.tok v).isSome = true → Fed I s v

theorem base_isSome (cur : Nat → Option Tok) (t u : Nat) :
    (base cur t u).isSome = true ↔ (u = 0 ∨ (cur u).isSome = true) := by
  unfold base
  by_cases h : u = 0
  · rw [ite_eq_left h]; exact ⟨fun _ => Or.inl h, fun _ => rfl⟩
  · rw [ite_eq_right h]; exact ⟨fun hc => Or.inr hc, fun hc => hc.resolve_left h⟩

theorem offer_zero {s : St} {v : Nat} {c : Tok} {g : Nat} (hz : Zero s) (hg : g = 0) :
    Zero (offer s v c g) := by
  subst hg
  unfold offer
  by_cases hb : better c (s.tok v) = true
  · rw [ite_eq_left hb]
    intro w hw
    show upd s.gap v 0 w = 0
    by_cases hwv : w = v
    · subst hwv; exact upd_same _ _ _
    · rw [upd_other _ _ hwv]
      have hw' : (upd s.tok v (some c) w).isSome = true := hw
      rw [upd_other _ _ hwv] at hw'
      exact hz w hw'
  · rw [ite_eq_right hb]; exact hz

theorem consume1_zero (I : Inp) (t : Nat) (cur : Nat → Option Tok) {s : St} (e : LEdge)
    (hz : Zero s) : Zero (consume1 I t cur s e) := by
  unfold consume1
  cases base cur t e.src with
  | none => exact hz
  | some b => exact offer_zero hz rfl

theorem consume_zero (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s : St), Zero s → Zero (consume I t cur es s)
  | [], _, hz => hz
  | e :: es, s, hz => by
    rw [consume_cons]
    exact consume_zero I t cur es _ (consume1_zero I t cur e hz)

theorem consume1_isSome_mono (I : Inp) (t : Nat) (cur : Nat → Option Tok) {s : St} (e : LEdge) {w : Nat}
    (h : (s.tok w).isSome = true) : ((consume1 I t cur s e).tok w).isSome = true := by
  unfold consume1
  cases base cur t e.src with
  | none => exact h
  | some b => exact offer_isSome_mono h

theorem consume_isSome_mono (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s : St) (w : Nat), (s.tok w).isSome = true →
      ((consume I t cur es s).tok w).isSome = true
  | [], _, _, h => h
  | e :: es, s, w, h => by
    rw [consume_cons]
    exact consume_isSome_mono I t cur es _ w (consume1_isSome_mono I t cur e h)

/-- an edge whose source holds a token leaves a token on its target -/
theorem consume_offered (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s : St) (e : LEdge), e ∈ es → (base cur t e.src).isSome = true →
      ((consume I t cur es s).tok e.dst).isSome = true
  | [], _, _, he, _ => by cases he
  | a :: es, s, e, he, hb => by
    rw [consume_cons]
    rcases List.mem_cons.1 he with h | h
    · apply consume_isSome_mono
      rw [← h]
      unfold consume1
      cases hbb : base cur t e.src with
      | none => rw [hbb] at hb; cases hb
      | some b => exact offer_isSome_dst _ _ _ _
    · exact consume_offered I t cur es _ e h hb

/-- a token on a node after the edges was there before, or an edge put it there -/
theorem consume_origin (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s : St) (w : Nat), ((consume I t cur es s).tok w).isSome = true →
      (s.tok w).isSome = true ∨ ∃ e ∈ es, e.dst = w ∧ (base cur t e.src).isSome = true
  | [], _, _, h => Or.inl h
  | a :: es, s, w, h => by
    rw [consume_cons] at h
    rcases consume_origin I t cur es _ w h with h1 | ⟨e, he, hd, hb⟩
    · unfold consume1 at h1
      cases hbb : base cur t a.src with
      | none => rw [hbb] at h1; exact Or.inl h1
      | some b =>
        rw [hbb] at h1
        rcases offer_origin h1 with h2 | h2
        · exact Or.inl h2
        · exact Or.inr ⟨a, List.mem_cons_self, h2.symm, by rw [hbb]; rfl⟩
    · exact Or.inr ⟨e, List.mem_cons_of_mem _ he, hd, hb⟩

theorem stayOne_isSome_left (I : Inp) (t : Nat) (o x : Option Tok) (h : x.isSome = true) :
    (stayOne I t o x).isSome = true := by
  cases o with
  | none => exact h
  | some b =>
    show (if better (stayTok I t b) x then some (stayTok I t b) else x).isSome = true
    by_cases hb : better (stayTok I t b) x = true
    · rw [ite_eq_left hb]; rfl
    · rw [ite_eq_right hb]; exact h

theorem stayOne_isSome_right (I : Inp) (t : Nat) (o x : Option Tok) (h : o.isSome = true) :
    (stayOne I t o x).isSome = true := by
  cases o with
  | none => cases h
  | some b =>
    show (if better (stayTok I t b) x then some (stayTok I t b) else x).isSome = true
    by_cases hb : better (stayTok I t b) x = true
    · rw [ite_eq_left hb]; rfl
    · rw [ite_eq_right hb]
      cases x with
      | none => exact absurd rfl hb
      | some y => rfl

theorem stayOne_origin (I : Inp) (t : Nat) (o x : Option Tok) (h : (stayOne I t o x).isSome = true) :
    x.isSome = true ∨ o.isSome = true := by
  cases o with
  | none => exact Or.inl h
  | some b => exact Or.inr rfl

theorem skip1_zero (I : Inp) (p : Int) {s : St} (u : Nat) (hz : Zero s) : Zero (skip1 I p s u) := by
  unfold skip1
  cases hu : s.tok u with
  | none => exact hz
  | some b =>
    show Zero (if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s)
    by_cases hw : within I.budget b.ed = true
    · rw [ite_eq_left hw]
      exact offer_zero hz (hz u (by rw [hu]; rfl))
    · rw [ite_eq_right hw]; exact hz

theorem skips_zero (I : Inp) (p : Int) : ∀ (n u : Nat) (s : St), Zero s → Zero (skips I p u n s)
  | 0, _, _, hz => hz
  | n + 1, u, s, hz => by
    show Zero (skips I p (u + 1) n (skip1 I p s u))
    exact skips_zero I p n (u + 1) _ (skip1_zero I p u hz)

theorem skip1_isSome_mono (I : Inp) (p : Int) {s : St} (u : Nat) {w : Nat} (h : (s.tok w).isSome = true) :
    ((skip1 I p s u).tok w).isSome = true := by
  unfold skip1
  cases s.tok u with
  | none => exact h
  | some b =>
    show ((if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s).tok w).isSome = true
    by_cases hw : within I.budget b.ed = true
    · rw [ite_eq_left hw]; exact offer_isSome_mono h
    · rw [ite_eq_right hw]; exact h

theorem skips_isSome_mono (I : Inp) (p : Int) : ∀ (n u : Nat) (s : St) (w : Nat),
    (s.tok w).isSome = true → ((skips I p u n s).tok w).isSome = true
  | 0, _, _, _, h => h
  | n + 1, u, s, w, h => by
    show ((skips I p (u + 1) n (skip1 I p s u)).tok w).isSome = true
    exact skips_isSome_mono I p n (u + 1) _ w (skip1_isSome_mono I p u h)

theorem skip1_origin (I : Inp) (p : Int) {s : St} {u w : Nat} (h : ((skip1 I p s u).tok w).isSome = true) :
    (s.tok w).isSome = true ∨ (w = u + 1 ∧ (s.tok u).isSome = true) := by
  unfold skip1 at h
  cases hu : s.tok u with
  | none => rw [hu] at h; exact Or.inl h
  | some b =>
    rw [hu] at h
    have h' : ((if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s).tok w).isSome = true := h
    by_cases hw : within I.budget b.ed = true
    · rw [ite_eq_left hw] at h'
      rcases offer_origin h' with h2 | h2
      · exact Or.inl h2
      · exact Or.inr ⟨h2, rfl⟩
    · rw [ite_eq_right hw] at h'; exact Or.inl h'

/-- a token on a node after the skips was there before, or was skipped in from the node before it -/
theorem skips_origin (I : Inp) (p : Int) : ∀ (n u : Nat) (s : St) (w : Nat),
    ((skips I p u n s).tok w).isSome = true →
      (s.tok w).isSome = true ∨
        ∃ x, u ≤ x ∧ x < u + n ∧ w = x + 1 ∧ ((skips I p u n s).tok x).isSome = true
  | 0, _, _, _, h => Or.inl h
  | n + 1, u, s, w, h => by
    have h' : ((skips I p (u + 1) n (skip1 I p s u)).tok w).isSome = true := h
    show (s.tok w).isSome = true ∨
      ∃ x, u ≤ x ∧ x < u + (n + 1) ∧ w = x + 1 ∧ ((skips I p (u + 1) n (skip1 I p s u)).tok x).isSome = true
    rcases skips_origin I p n (u + 1) _ w h' with h1 | ⟨x, hx1, hx2, hx3, hx4⟩
    · rcases skip1_origin I p h1 with h2 | ⟨h2, h3⟩
      · exact Or.inl h2
      · exact Or.inr ⟨u, Nat.le_refl u, by omega, h2,
          skips_isSome_mono I p n (u + 1) _ u (skip1_isSome_mono I p u h3)⟩
    · exact Or.inr ⟨x, by omega, by omega, hx3, hx4⟩

theorem skipAll_zero (I : Inp) {s : St} (hz : Zero s) : Zero (skipAll I s) := by
  unfold skipAll
  cases I.skipPen with
  | none => exact hz
  | some p => exact skips_zero I p (I.k - 1) 1 _ hz

theorem skipAll_isSome_mono (I : Inp) {s : St} {w : Nat} (h : (s.tok w).isSome = true) :
    ((skipAll I s).tok w).isSome = true := by
  unfold skipAll
  cases I.skipPen with
  | none => exact h
  | some p => exact skips_isSome_mono I p (I.k - 1) 1 _ w h

theorem skipAll_origin (I : Inp) {s : St} {w : Nat} (h : ((skipAll I s).tok w).isSome = true) :
    (s.tok w).isSome = true ∨
      (I.skipPen ≠ none ∧ ∃ x, 1 ≤ x ∧ x < I.k ∧ w = x + 1 ∧ ((skipAll I s).tok x).isSome = true) := by
  unfold skipAll at h ⊢
  cases hp : I.skipPen with
  | none => rw [hp] at h; exact Or.inl h
  | some p =>
    rw [hp] at h
    rcases skips_origin I p (I.k - 1) 1 s w h with h1 | ⟨x, hx1, hx2, hx3, hx4⟩
    · exact Or.inl h1
    · exact Or.inr ⟨(fun hn => by cases hn), x, hx1, by omega, hx3, hx4⟩

/-- with every counter of a token at zero, no limit drops anything -/
theorem cut_eq_of_zero {C : St} (hz : Zero C) (mg : Option Nat) : cut mg C = C.tok := by
  cases mg with
  | none => rfl
  | some g =>
    funext u
    show (if g < C.gap u then none else C.tok u) = C.tok u
    by_cases hg : g < C.gap u
    · rw [ite_eq_left hg]
      cases hu : C.tok u with
      | none => rfl
      | some b =>
        have := hz u (by rw [hu]; rfl)
        omega
    · rw [ite_eq_right hg]

theorem frame_limit_irrelevant (r : GapRule) (mg : Option Nat) (I : Inp) (t : Nat) {C : St} (hz : Zero C) :
    frame r mg I t C = frame r none I t C := by
  unfold frame
  rw [cut_eq_of_zero hz mg, cut_eq_of_zero hz none]

/-- one frame of the original's counting keeps the invariant -/
theorem frame_inv (I : Inp) (hU : UnitLattice I) (t : Nat) (C : St) (hC : Inv I C) (best : Option Res) :
    Inv I (harvest I.k t (frame GapRule.resetOnOffer none I t C) best).1 := by
  obtain ⟨hz, hfed⟩ := hC
  have key : ∀ (s1 s2 s3 : St),
      s1 = consume I t C.tok I.edges ⟨fun _ => none, fun u => C.gap u + 1⟩ →
      s2 = stay GapRule.resetOnOffer I t C.tok C.gap s1 → s3 = skipAll I s2 →
      Inv I (harvest I.k t s3 best).1 := by
    intro s1 s2 s3 h1 h2 h3
    -- the edges: a token only with a counter of zero, and one on every node that had one
    have hz1 : Zero s1 := by
      rw [h1]
      apply consume_zero
      intro w hw
      cases hw
    have hcov : ∀ u, (C.tok u).isSome = true → (s1.tok u).isSome = true := by
      intro u hu
      obtain ⟨e, he, hd, hsrc⟩ := hfed u hu
      rw [h1, ← hd]
      exact consume_offered I t C.tok I.edges _ e he ((base_isSome C.tok t e.src).2 hsrc)
    have h12 : ∀ u, (s2.tok u).isSome = true → (s1.tok u).isSome = true := by
      intro u hu
      rw [h2] at hu
      rcases stayOne_origin I t (C.tok u) (s1.tok u) hu with h | h
      · exact h
      · exact hcov u h
    -- the stays leave the counters alone
    have hz2 : Zero s2 := by
      intro w hw
      have hg : s2.gap w = s1.gap w := by rw [h2]; rfl
      rw [hg]
      exact hz1 w (h12 w hw)
    have hz3 : Zero s3 := by rw [h3]; exact skipAll_zero I hz2
    have hC3 : ∀ u, (C.tok u).isSome = true → (s3.tok u).isSome = true := by
      intro u hu
      rw [h3]
      apply skipAll_isSome_mono
      rw [h2]
      exact stayOne_isSome_right I t (C.tok u) (s1.tok u) hu
    have hN : ∀ u, u < I.k → (s3.tok u).isSome = true →
        ((harvest I.k t s3 best).1.tok u).isSome = true := by
      intro u hu h
      rw [harvest_tok, upd_other _ _ (by omega)]
      exact h
    have hsrc : ∀ e ∈ I.edges, (e.src = 0 ∨ (C.tok e.src).isSome = true) →
        (e.src = 0 ∨ ((harvest I.k t s3 best).1.tok e.src).isSome = true) := by
      intro e he h
      rcases h with h | h
      · exact Or.inl h
      · exact Or.inr (hN e.src (hU.src_lt e he) (hC3 e.src h))
    refine ⟨?_, ?_⟩
    · intro w hw
      rw [harvest_gap]
      apply hz3
      rw [harvest_tok] at hw
      by_cases hwk : w = I.k
      · subst hwk; rw [upd_same] at hw; cases hw
      · rw [upd_other _ _ hwk] at hw; exact hw
    · intro v hv
      have hv3 : (s3.tok v).isSome = true := by
        rw [harvest_tok] at hv
        by_cases hvk : v = I.k
        · subst hvk; rw [upd_same] at hv; cases hv
        · rw [upd_other _ _ hvk] at hv; exact hv
      rw [h3] at hv3
      rcases skipAll_origin I hv3 with hv2 | ⟨hskip, x, hx1, hx2, hx3, hx4⟩
      · -- it was there after the stays: an edge put it there, or it stayed
        have hv1 : (s1.tok v).isSome = true := h12 v hv2
        rw [h1] at hv1
        rcases consume_origin I t C.tok I.edges _ v hv1 with h0 | ⟨e, he, hd, hb⟩
        · cases h0
        · exact ⟨e, he, hd, hsrc e he ((base_isSome C.tok t e.src).1 hb)⟩
      · -- it was skipped in from `x`: the piece of character `x` is an edge into it
        refine ⟨⟨x, x + 1⟩, hU.unit hskip x hx1 hx2, hx3.symm, Or.inr ?_⟩
        rw [← h3] at hx4
        exact hN x hx2 hx4
  exact key _ _ _ rfl rfl rfl

theorem run_reset_inv (I : Inp) (hU : UnitLattice I) : ∀ T, Inv I (run GapRule.resetOnOffer none I T).1
  | 0 => by
    refine ⟨?_, ?_⟩
    · intro w hw
      have hw' : (none : Option Tok).isSome = true := hw
      cases hw'
    · intro v hv
      have hv' : (none : Option Tok).isSome = true := hv
      cases hv'
  | T + 1 => by
    rw [run_succ]
    exact frame_inv I hU T _ (run_reset_inv I hU T) _

theorem run_reset_limit (I : Inp) (hU : UnitLattice I) (g : Nat) : ∀ T,
    run GapRule.resetOnOffer (some g) I T = run GapRule.resetOnOffer none I T
  | 0 => rfl
  | T + 1 => by
    rw [run_succ, run_succ, run_reset_limit I hU g T,
      frame_limit_irrelevant _ (some g) I T (run_reset_inv I hU T).1]

/-- Counted the original's way, a limit never cuts a path: with any limit `g` the spotter returns
what it returns without one. -/
theorem reset_limit_never_cuts (I : Inp) (hU : UnitLattice I) (g T : Nat) :
    spot GapRule.resetOnOffer (some g) I T = spot GapRule.resetOnOffer none I T := by
  unfold spot
  rw [run_reset_limit I hU g T]

/-- `max_gap: None` of `kwspot.rs` is the original with its limit, whatever the limit. -/
theorem none_is_the_original (I : Inp) (hU : UnitLattice I) (g T : Nat) :
    spot GapRule.countStays none I T = spot GapRule.resetOnOffer (some g) I T := by
  rw [reset_limit_never_cuts I hU g T]
  exact nolimit_rule_irrelevant _ _ I T

/-! ### The hypothesis is needed -/

/-- Three characters of which the second is not a piece: the only way past it is the skip, so node 2
has no edge into it. Frame 0 says the first character; the third is 2 below the best on frame 0, 1
below on frame 1 and the best on frame 2. -/
def gapped : Inp where
  k := 3
  edges := [⟨0, 1⟩, ⟨2, 3⟩]
  em := fun e t => if e = ⟨0, 1⟩ then 0 else (if t = 0 then -2 else if t = 1 then -1 else 0)
  blank := fun t => if t = 1 then -2 else 0
  skipPen := some (-2)
  budget := none

/-- without a limit the token that skipped the second character waits on node 2 for the frame that
says the third: a path sum of -2 over frames 0 to 2 -/
theorem gapped_nolimit : spot GapRule.resetOnOffer none gapped 3 = some ⟨-2, 0, 2, -2⟩ := by decide

/-- with a limit of 0 that token is cut after one frame - no piece is ever emitted into node 2, so
nothing resets its counter - and the best that is left is -3 over frames 0 to 1 -/
theorem gapped_limit : spot GapRule.resetOnOffer (some 0) gapped 3 = some ⟨-3, 0, 1, -2⟩ := by decide

/-- Without the unit edges the original's limit does change the answer: `reset_limit_never_cuts`
needs its hypothesis. -/
theorem unit_edges_needed :
    spot GapRule.resetOnOffer (some 0) gapped 3 ≠ spot GapRule.resetOnOffer none gapped 3 := by decide

/-! ### The other half: counting the stays, a limit does cut -/

/-- Two characters, `a` then `b`. Frame 0 says `a`, frames 1 and 2 are silence, frame 3 says `b`;
everything else is 8 below the frame's best. -/
def pause : Inp where
  k := 2
  edges := [⟨0, 1⟩, ⟨1, 2⟩]
  em := fun e t => if e = ⟨0, 1⟩ then (if t = 0 then 0 else -8) else (if t = 3 then 0 else -8)
  blank := fun t => if t = 1 ∨ t = 2 then 0 else -8
  skipPen := none
  budget := none

theorem pause_unit : UnitLattice pause := by
  refine ⟨?_, ?_⟩
  · intro e he
    have he' : e ∈ [(⟨0, 1⟩ : LEdge), ⟨1, 2⟩] := he
    simp only [List.mem_cons, List.not_mem_nil, or_false] at he'
    show e.src < 2
    rcases he' with h | h <;> subst h <;> decide
  · intro _ u h1 h2
    have h2' : u < 2 := h2
    have hu : u = 1 := by omega
    subst hu
    show (⟨1, 2⟩ : LEdge) ∈ [(⟨0, 1⟩ : LEdge), ⟨1, 2⟩]
    exact List.mem_cons_of_mem _ List.mem_cons_self

/-- without a limit the pause costs nothing: the spot is frames 0 to 3 with a path sum of 0 -/
theorem pause_nolimit : spot GapRule.countStays none pause 4 = some ⟨0, 0, 3, 0⟩ := by decide

/-- counting the frames it waits, a limit of 1 loses that path: what is left is a spot that pays
for a `b` on a frame of silence -/
theorem pause_limit_counting : spot GapRule.countStays (some 1) pause 4 = some ⟨-8, 0, 1, -8⟩ := by decide

/-- counted the original's way the same limit changes nothing, as `reset_limit_never_cuts` says -/
theorem pause_limit_reset : spot GapRule.resetOnOffer (some 1) pause 4 = some ⟨0, 0, 3, 0⟩ := by decide

/-- A limit on the frames a path really waits does cut: the same lattice, the same margins, and the
spotter that counts stays finds another spot with the limit than without it. -/
theorem limit_cuts_when_stays_count :
    spot GapRule.countStays (some 1) pause 4 ≠ spot GapRule.countStays none pause 4 := by decide

end Kws.Kwspot
