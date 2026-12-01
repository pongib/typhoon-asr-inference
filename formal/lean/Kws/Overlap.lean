/-!
Overlap resolution (`kws.rs`, the `kept` loop of `spot_core` and `spot_all_tau`): candidates are
visited in order (sorted by score, best first) and a candidate is kept when it is disjoint from
every spot kept so far — `c.end < k.start || c.start > k.end`.

Proved: the kept spots are pairwise disjoint, they are a subsequence of the candidates (so every
kept spot is a candidate and the order is preserved), and every candidate that was dropped
overlaps a kept spot that came before it — with the candidates sorted by score, a spot of at least
its score. This is the "short entry shadows a longer one" behaviour, stated exactly.
-/
namespace Kws

structure Spot where
  start : Nat
  stop : Nat
  score : Int

/-- `c.end < k.start || c.start > k.end` -/
def disjoint (a b : Spot) : Prop := a.stop < b.start ∨ b.stop < a.start

instance (a b : Spot) : Decidable (disjoint a b) := by unfold disjoint; infer_instance

theorem disjoint_symm {a b : Spot} (h : disjoint a b) : disjoint b a := h.symm

def keepAux : List Spot → List Spot → List Spot
  | [], kept => kept
  | c :: cs, kept =>
    if kept.all (fun k => decide (disjoint c k)) then keepAux cs (kept ++ [c]) else keepAux cs kept

/-- the resolution: candidates in the order they are visited -/
def keep (cands : List Spot) : List Spot := keepAux cands []

theorem all_disjoint_of_all {c : Spot} {kept : List Spot}
    (h : kept.all (fun k => decide (disjoint c k)) = true) : ∀ k ∈ kept, disjoint c k := by
  intro k hk
  have := List.all_eq_true.1 h k hk
  exact of_decide_eq_true this

theorem keepAux_pairwise : ∀ (cs kept : List Spot), kept.Pairwise disjoint →
    (keepAux cs kept).Pairwise disjoint
  | [], kept, h => h
  | c :: cs, kept, h => by
    unfold keepAux
    by_cases hall : kept.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall]
      apply keepAux_pairwise cs
      rw [List.pairwise_append]
      refine ⟨h, List.pairwise_singleton _ _, ?_⟩
      intro a ha b hb
      rw [List.mem_singleton] at hb; subst hb
      exact disjoint_symm (all_disjoint_of_all hall a ha)
    · rw [ite_eq_right hall]
      exact keepAux_pairwise cs kept h

/-- kept spots never overlap -/
theorem keep_pairwise_disjoint (cands : List Spot) : (keep cands).Pairwise disjoint :=
  keepAux_pairwise cands [] List.Pairwise.nil

theorem keepAux_shape : ∀ (cs kept : List Spot), ∃ t, keepAux cs kept = kept ++ t ∧ t.Sublist cs
  | [], kept => ⟨[], by simp [keepAux], List.nil_sublist _⟩
  | c :: cs, kept => by
    unfold keepAux
    by_cases hall : kept.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall]
      obtain ⟨t, ht, hsub⟩ := keepAux_shape cs (kept ++ [c])
      exact ⟨c :: t, by rw [ht]; simp, hsub.cons_cons c⟩
    · rw [ite_eq_right hall]
      obtain ⟨t, ht, hsub⟩ := keepAux_shape cs kept
      exact ⟨t, ht, hsub.cons c⟩

/-- the kept spots are a subsequence of the candidates -/
theorem keep_sublist (cands : List Spot) : (keep cands).Sublist cands := by
  obtain ⟨t, ht, hsub⟩ := keepAux_shape cands []
  unfold keep; rw [ht]; simpa using hsub

theorem keep_mem {cands : List Spot} {s : Spot} (h : s ∈ keep cands) : s ∈ cands :=
  (keep_sublist cands).subset h

/-- a dropped candidate overlaps a kept spot that was already there when it was visited; with the
candidates sorted by score (best first) that spot scores at least as high -/
theorem keepAux_blocked : ∀ (cs kept : List Spot), cs.Pairwise (fun a b => b.score ≤ a.score) →
    (∀ k ∈ kept, ∀ c ∈ cs, c.score ≤ k.score) →
    ∀ c ∈ cs, c ∉ keepAux cs kept → ∃ k ∈ keepAux cs kept, ¬ disjoint c k ∧ c.score ≤ k.score
  | [], _, _, _, c, hc, _ => by cases hc
  | c :: cs, kept, hsort, hk, d, hd, hnot => by
    have hsort' : cs.Pairwise (fun a b => b.score ≤ a.score) := (List.pairwise_cons.1 hsort).2
    have hhead : ∀ b ∈ cs, b.score ≤ c.score := (List.pairwise_cons.1 hsort).1
    unfold keepAux at hnot ⊢
    by_cases hall : kept.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall] at hnot ⊢
      rcases List.mem_cons.1 hd with h | h
      · subst h
        exfalso
        obtain ⟨t, ht, _⟩ := keepAux_shape cs (kept ++ [d])
        apply hnot
        rw [ht]
        exact List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self d))
      · refine keepAux_blocked cs (kept ++ [c]) hsort' ?_ d h hnot
        intro k hkk e he
        rcases List.mem_append.1 hkk with h1 | h1
        · exact hk k h1 e (List.mem_cons_of_mem _ he)
        · rw [List.mem_singleton] at h1; subst h1; exact hhead e he
    · rw [ite_eq_right hall] at hnot ⊢
      rcases List.mem_cons.1 hd with h | h
      · subst h
        -- some kept spot overlaps `d`, and kept spots stay
        have : ∃ k ∈ kept, ¬ disjoint d k := by
          apply Classical.byContradiction
          intro hcon
          apply hall
          rw [List.all_eq_true]
          intro k hkk
          apply decide_eq_true
          apply Classical.byContradiction
          intro hdk
          exact hcon ⟨k, hkk, hdk⟩
        obtain ⟨k, hkk, hdk⟩ := this
        obtain ⟨t, ht, _⟩ := keepAux_shape cs kept
        refine ⟨k, ?_, hdk, hk k hkk d (List.mem_cons_self)⟩
        rw [ht]; exact List.mem_append_left _ hkk
      · exact keepAux_blocked cs kept hsort' (fun k hkk e he => hk k hkk e (List.mem_cons_of_mem _ he)) d h hnot

/-- every candidate that is not kept overlaps a kept spot of at least its score -/
theorem keep_blocked (cands : List Spot) (hsort : cands.Pairwise (fun a b => b.score ≤ a.score)) :
    ∀ c ∈ cands, c ∉ keep cands → ∃ k ∈ keep cands, ¬ disjoint c k ∧ c.score ≤ k.score :=
  keepAux_blocked cands [] hsort (fun _ h => by cases h)

end Kws
