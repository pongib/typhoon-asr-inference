/-!
What is written into the transcript when a verifier decides (`verify.rs`, `resolve`): the candidates
at or above their threshold - one threshold for Thai entries, one for entries with Latin letters -
are sorted best first, a candidate is taken when its frames are disjoint from everything taken so
far, and the taken ones are returned in time order.

Proved, for every list of candidates and every pair of thresholds:

* `resolve_mem`: only candidates of the request that reached their threshold are written;
* `resolve_disjoint`: no two written candidates share a frame;
* `resolve_time_order`: they come back in time order with each one ending before the next begins -
  what the splice into the text relies on;
* `resolve_blocked`: a candidate that reached its threshold and was not written overlaps a written
  one whose probability is at least as high - a candidate is only ever displaced by a better one;
* `resolve_none`: when no candidate reaches its threshold nothing is written.

The model: probabilities are integers (any order-preserving scale of the `f32`); `sort` is an
insertion sort that keeps the order of equal elements, as Rust's `sort_by` does, so it returns what
`sort_by` returns for these comparators.
-/

namespace Kws.Resolve

/-- `verify::Scored` -/
structure Cand where
  idx : Nat
  p : Int
  t0 : Nat
  t1 : Nat
  lat : Bool

/-- `c.t1 < k.t0 || c.t0 > k.t1` -/
def disjoint (a b : Cand) : Prop := a.t1 < b.t0 ∨ b.t1 < a.t0

instance (a b : Cand) : Decidable (disjoint a b) := by unfold disjoint; infer_instance

theorem disjoint_symm {a b : Cand} (h : disjoint a b) : disjoint b a := h.symm

/-- `c.p >= if c.lat { theta_latin } else { theta }` -/
def passes (θ θl : Int) (c : Cand) : Bool := decide ((if c.lat then θl else θ) ≤ c.p)

/-- `b.p.partial_cmp(&a.p).unwrap().then(a.t0.cmp(&b.t0))`: the higher probability first, of two
equal ones the earlier -/
def BestFirst (a b : Cand) : Prop := b.p < a.p ∨ (b.p = a.p ∧ a.t0 ≤ b.t0)

instance (a b : Cand) : Decidable (BestFirst a b) := by unfold BestFirst; infer_instance

/-- `sort_by_key(|c| c.t0)` -/
def ByStart (a b : Cand) : Prop := a.t0 ≤ b.t0

instance (a b : Cand) : Decidable (ByStart a b) := by unfold ByStart; infer_instance

/-! ### A stable sort -/

section Sorting
variable (le : Cand → Cand → Prop) [DecidableRel le]

def insert (a : Cand) : List Cand → List Cand
  | [] => [a]
  | b :: l => if le a b then a :: b :: l else b :: insert a l

def sort : List Cand → List Cand
  | [] => []
  | a :: l => insert le a (sort l)

theorem mem_insert (a x : Cand) : ∀ l : List Cand, x ∈ insert le a l ↔ x = a ∨ x ∈ l
  | [] => by simp [insert]
  | b :: l => by
    unfold insert
    by_cases h : le a b
    · rw [ite_eq_left h]; simp
    · rw [ite_eq_right h]
      rw [List.mem_cons, mem_insert a x l, List.mem_cons]
      constructor
      · rintro (h1 | h1 | h1)
        · exact Or.inr (Or.inl h1)
        · exact Or.inl h1
        · exact Or.inr (Or.inr h1)
      · rintro (h1 | h1 | h1)
        · exact Or.inr (Or.inl h1)
        · exact Or.inl h1
        · exact Or.inr (Or.inr h1)

theorem mem_sort (x : Cand) : ∀ l : List Cand, x ∈ sort le l ↔ x ∈ l
  | [] => Iff.rfl
  | a :: l => by
    show x ∈ insert le a (sort le l) ↔ x ∈ a :: l
    rw [mem_insert, mem_sort x l, List.mem_cons]

/-- inserting keeps a relation that holds between the new element and all the others, both ways -/
theorem insert_pairwise {R : Cand → Cand → Prop} (a : Cand) : ∀ l : List Cand,
    l.Pairwise R → (∀ x ∈ l, R a x) → (∀ x ∈ l, R x a) → (insert le a l).Pairwise R
  | [], _, _, _ => List.pairwise_singleton _ _
  | b :: l, hl, h1, h2 => by
    unfold insert
    by_cases h : le a b
    · rw [ite_eq_left h]
      exact List.pairwise_cons.2 ⟨h1, hl⟩
    · rw [ite_eq_right h]
      obtain ⟨hb, hl'⟩ := List.pairwise_cons.1 hl
      refine List.pairwise_cons.2 ⟨?_, insert_pairwise a l hl'
        (fun x hx => h1 x (List.mem_cons_of_mem _ hx)) (fun x hx => h2 x (List.mem_cons_of_mem _ hx))⟩
      intro x hx
      rcases (mem_insert le a x l).1 hx with hxa | hxl
      · rw [hxa]; exact h2 b List.mem_cons_self
      · exact hb x hxl

/-- sorting keeps a symmetric relation that held between every two elements -/
theorem sort_pairwise {R : Cand → Cand → Prop} (hsym : ∀ a b, R a b → R b a) : ∀ l : List Cand,
    l.Pairwise R → (sort le l).Pairwise R
  | [], _ => List.Pairwise.nil
  | a :: l, h => by
    obtain ⟨ha, hl⟩ := List.pairwise_cons.1 h
    show (insert le a (sort le l)).Pairwise R
    apply insert_pairwise le a _ (sort_pairwise hsym l hl)
    · intro x hx; exact ha x ((mem_sort le x l).1 hx)
    · intro x hx; exact hsym a x (ha x ((mem_sort le x l).1 hx))

/-- the output is in order, for a total and transitive comparison -/
theorem sort_sorted (htot : ∀ a b, le a b ∨ le b a) (htr : ∀ a b c, le a b → le b c → le a c) :
    ∀ l : List Cand, (sort le l).Pairwise le
  | [] => List.Pairwise.nil
  | a :: l => by
    show (insert le a (sort le l)).Pairwise le
    have ih := sort_sorted htot htr l
    generalize sort le l = s at ih
    induction s with
    | nil => exact List.pairwise_singleton _ _
    | cons b s ihs =>
      obtain ⟨hb, hs⟩ := List.pairwise_cons.1 ih
      unfold insert
      by_cases h : le a b
      · rw [ite_eq_left h]
        refine List.pairwise_cons.2 ⟨?_, ih⟩
        intro x hx
        rcases List.mem_cons.1 hx with hxb | hxs
        · rw [hxb]; exact h
        · exact htr a b x h (hb x hxs)
      · rw [ite_eq_right h]
        refine List.pairwise_cons.2 ⟨?_, ihs hs⟩
        intro x hx
        rcases (mem_insert le a x s).1 hx with hxa | hxs
        · rw [hxa]; exact (htot a b).resolve_left h
        · exact hb x hxs

end Sorting

theorem bestFirst_total (a b : Cand) : BestFirst a b ∨ BestFirst b a := by
  unfold BestFirst; omega

theorem bestFirst_trans (a b c : Cand) (h1 : BestFirst a b) (h2 : BestFirst b c) : BestFirst a c := by
  unfold BestFirst at *; omega

theorem byStart_total (a b : Cand) : ByStart a b ∨ ByStart b a := by
  unfold ByStart; omega

theorem byStart_trans (a b c : Cand) (h1 : ByStart a b) (h2 : ByStart b c) : ByStart a c := by
  unfold ByStart at *; omega

/-! ### The loop that takes disjoint candidates -/

def takeAux : List Cand → List Cand → List Cand
  | [], taken => taken
  | c :: cs, taken =>
    if taken.all (fun k => decide (disjoint c k)) then takeAux cs (taken ++ [c]) else takeAux cs taken

/-- candidates in the order they are visited -/
def take (cands : List Cand) : List Cand := takeAux cands []

theorem all_disjoint_of_all {c : Cand} {taken : List Cand}
    (h : taken.all (fun k => decide (disjoint c k)) = true) : ∀ k ∈ taken, disjoint c k := by
  intro k hk
  exact of_decide_eq_true (List.all_eq_true.1 h k hk)

theorem takeAux_pairwise : ∀ (cs taken : List Cand), taken.Pairwise disjoint →
    (takeAux cs taken).Pairwise disjoint
  | [], _, h => h
  | c :: cs, taken, h => by
    unfold takeAux
    by_cases hall : taken.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall]
      apply takeAux_pairwise cs
      rw [List.pairwise_append]
      refine ⟨h, List.pairwise_singleton _ _, ?_⟩
      intro a ha b hb
      rw [List.mem_singleton] at hb; subst hb
      exact disjoint_symm (all_disjoint_of_all hall a ha)
    · rw [ite_eq_right hall]
      exact takeAux_pairwise cs taken h

theorem takeAux_shape : ∀ (cs taken : List Cand), ∃ t, takeAux cs taken = taken ++ t ∧ t.Sublist cs
  | [], taken => ⟨[], by simp [takeAux], List.nil_sublist _⟩
  | c :: cs, taken => by
    unfold takeAux
    by_cases hall : taken.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall]
      obtain ⟨t, ht, hsub⟩ := takeAux_shape cs (taken ++ [c])
      exact ⟨c :: t, by rw [ht]; simp, hsub.cons_cons c⟩
    · rw [ite_eq_right hall]
      obtain ⟨t, ht, hsub⟩ := takeAux_shape cs taken
      exact ⟨t, ht, hsub.cons c⟩

theorem take_sublist (cands : List Cand) : (take cands).Sublist cands := by
  obtain ⟨t, ht, hsub⟩ := takeAux_shape cands []
  unfold take; rw [ht]; simpa using hsub

/-- a candidate that is passed over overlaps one that was already taken; with the candidates
visited best first that one is at least as probable -/
theorem takeAux_blocked : ∀ (cs taken : List Cand), cs.Pairwise (fun a b => b.p ≤ a.p) →
    (∀ k ∈ taken, ∀ c ∈ cs, c.p ≤ k.p) →
    ∀ c ∈ cs, c ∉ takeAux cs taken → ∃ k ∈ takeAux cs taken, ¬ disjoint c k ∧ c.p ≤ k.p
  | [], _, _, _, c, hc, _ => by cases hc
  | c :: cs, taken, hsort, hk, d, hd, hnot => by
    have hsort' : cs.Pairwise (fun a b => b.p ≤ a.p) := (List.pairwise_cons.1 hsort).2
    have hhead : ∀ b ∈ cs, b.p ≤ c.p := (List.pairwise_cons.1 hsort).1
    unfold takeAux at hnot ⊢
    by_cases hall : taken.all (fun k => decide (disjoint c k)) = true
    · rw [ite_eq_left hall] at hnot ⊢
      rcases List.mem_cons.1 hd with h | h
      · subst h
        exfalso
        obtain ⟨t, ht, _⟩ := takeAux_shape cs (taken ++ [d])
        apply hnot
        rw [ht]
        exact List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self d))
      · refine takeAux_blocked cs (taken ++ [c]) hsort' ?_ d h hnot
        intro k hkk e he
        rcases List.mem_append.1 hkk with h1 | h1
        · exact hk k h1 e (List.mem_cons_of_mem _ he)
        · rw [List.mem_singleton] at h1; subst h1; exact hhead e he
    · rw [ite_eq_right hall] at hnot ⊢
      rcases List.mem_cons.1 hd with h | h
      · subst h
        have : ∃ k ∈ taken, ¬ disjoint d k := by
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
        obtain ⟨t, ht, _⟩ := takeAux_shape cs taken
        refine ⟨k, ?_, hdk, hk k hkk d (List.mem_cons_self)⟩
        rw [ht]; exact List.mem_append_left _ hkk
      · exact takeAux_blocked cs taken hsort'
          (fun k hkk e he => hk k hkk e (List.mem_cons_of_mem _ he)) d h hnot

/-! ### `resolve` -/

/-- `verify::resolve` -/
def resolve (θ θl : Int) (cands : List Cand) : List Cand :=
  sort ByStart (take (sort BestFirst (cands.filter (passes θ θl))))

theorem mem_resolve {θ θl : Int} {cands : List Cand} {c : Cand} :
    c ∈ resolve θ θl cands ↔ c ∈ take (sort BestFirst (cands.filter (passes θ θl))) := by
  unfold resolve; exact mem_sort ByStart c _

/-- only candidates of the request that reached their threshold are written -/
theorem resolve_mem (θ θl : Int) (cands : List Cand) (c : Cand) (h : c ∈ resolve θ θl cands) :
    c ∈ cands ∧ passes θ θl c = true := by
  have h1 := (take_sublist _).subset (mem_resolve.1 h)
  have h2 := (mem_sort BestFirst c _).1 h1
  exact List.mem_filter.1 h2

/-- no two written candidates share a frame -/
theorem resolve_disjoint (θ θl : Int) (cands : List Cand) : (resolve θ θl cands).Pairwise disjoint := by
  unfold resolve
  exact sort_pairwise ByStart (fun _ _ h => disjoint_symm h) _ (takeAux_pairwise _ [] List.Pairwise.nil)

theorem pairwise_and {α : Type} {R S : α → α → Prop} : ∀ {l : List α}, l.Pairwise R → l.Pairwise S →
    l.Pairwise (fun a b => R a b ∧ S a b)
  | [], _, _ => List.Pairwise.nil
  | a :: l, hR, hS => by
    obtain ⟨hR1, hR2⟩ := List.pairwise_cons.1 hR
    obtain ⟨hS1, hS2⟩ := List.pairwise_cons.1 hS
    exact List.pairwise_cons.2 ⟨fun x hx => ⟨hR1 x hx, hS1 x hx⟩, pairwise_and hR2 hS2⟩

/-- They are returned in time order, each ending before the next begins (spans as the spotter
reports them: first frame not after the last). -/
theorem resolve_time_order (θ θl : Int) (cands : List Cand) (hwf : ∀ c ∈ cands, c.t0 ≤ c.t1) :
    (resolve θ θl cands).Pairwise (fun a b => a.t1 < b.t0) := by
  have hsorted : (resolve θ θl cands).Pairwise ByStart := by
    unfold resolve; exact sort_sorted ByStart byStart_total byStart_trans _
  refine List.Pairwise.imp_of_mem ?_ (pairwise_and hsorted (resolve_disjoint θ θl cands))
  intro a b _ hb hab
  obtain ⟨h1, h2⟩ := hab
  have hbwf := hwf b (resolve_mem θ θl cands b hb).1
  unfold ByStart at h1
  unfold disjoint at h2
  omega

/-- A candidate that reached its threshold and was not written overlaps a written one that is at
least as probable. -/
theorem resolve_blocked (θ θl : Int) (cands : List Cand) (c : Cand) (hc : c ∈ cands)
    (hp : passes θ θl c = true) (hnot : c ∉ resolve θ θl cands) :
    ∃ k ∈ resolve θ θl cands, ¬ disjoint c k ∧ c.p ≤ k.p := by
  have hsorted : (sort BestFirst (cands.filter (passes θ θl))).Pairwise (fun a b => b.p ≤ a.p) := by
    refine List.Pairwise.imp ?_ (sort_sorted BestFirst bestFirst_total bestFirst_trans _)
    intro a b hab
    unfold BestFirst at hab
    omega
  have hin : c ∈ sort BestFirst (cands.filter (passes θ θl)) :=
    (mem_sort BestFirst c _).2 (List.mem_filter.2 ⟨hc, hp⟩)
  have hnot' : c ∉ take (sort BestFirst (cands.filter (passes θ θl))) := fun h => hnot (mem_resolve.2 h)
  obtain ⟨k, hk, hdk, hle⟩ := takeAux_blocked _ [] hsorted (fun _ h => by cases h) c hin hnot'
  exact ⟨k, mem_resolve.2 hk, hdk, hle⟩

/-- When no candidate reaches its threshold nothing is written. -/
theorem resolve_none (θ θl : Int) (cands : List Cand) (h : ∀ c ∈ cands, passes θ θl c = false) :
    resolve θ θl cands = [] := by
  have hf : cands.filter (passes θ θl) = [] := by
    apply List.filter_eq_nil_iff.2
    intro c hc
    rw [h c hc]
    decide
  unfold resolve
  rw [hf]
  rfl

end Kws.Resolve
