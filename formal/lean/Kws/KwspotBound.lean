import Kws.Kwspot
import Kws.Lattice

/-!
The upper bound in front of the candidate spotter (`kwspot.rs`, `bound`; used in
`pipeline.rs::spot_entries`): every piece on its best frame anywhere, skips at their penalty, stays
free. A surface whose bound is below the gate is not spotted at all.

Proved: whatever the spotter returns for a surface - with any waiting limit, any skip budget, either
way of counting the wait - has a path sum of at most the bound (`spot_le_bound`). So a surface that
would have given a spot at or above the gate is never given up (`bound_keeps_gated`): the test only
saves time. The same theorem covers every `spotter` entry a verifier file can carry, because the
bound reads neither limit.

Also proved (`spot_wellformed`): the numbers of a spot belong together - the path sum is at most the
worst step, the worst step is at most 0, and the first frame is not after the last.

The walk of `bound` is the one-pass relaxation of `DP.lean` over the lattice edges and the skip
edges, node by node (`bwalk`); `dpFold_closed` is the fact used here: after the walk over a
topological list every edge is satisfied, `node[dst] >= node[src] + weight`.

Hypotheses (`Margins`): edges go forward and end inside the surface (`Lattice::build`), the values
are margins (`log p - max over the frame`, so at most 0, for the pieces and for the blank) and
`tmax e` is at least the edge's margin on every frame (`MarginStats::tokmax` is the maximum).
-/

namespace Kws

variable {ν : Type} [DecidableEq ν]

theorem dpFold_append (l₁ l₂ : List (GEdge ν)) (node : ν → Option Int) :
    dpFold (l₁ ++ l₂) node = dpFold l₂ (dpFold l₁ node) := by
  unfold dpFold
  rw [List.foldl_append]

/-- edges that do not end in `v` leave its value alone -/
theorem dpFold_not_dst : ∀ (l : List (GEdge ν)) (node : ν → Option Int) (v : ν),
    (∀ b ∈ l, b.dst ≠ v) → dpFold l node v = node v
  | [], _, _, _ => rfl
  | e :: es, node, v, h => by
    rw [dpFold_cons, dpFold_not_dst es _ v (fun b hb => h b (List.mem_cons_of_mem _ hb))]
    unfold relax
    rw [ite_eq_right (fun hv : v = e.dst => h e List.mem_cons_self hv.symm)]

/-- after the walk over a topological list every edge of it is satisfied -/
theorem dpFold_closed (l : List (GEdge ν)) (hl : TopoList l) (hloop : ∀ e ∈ l, e.src ≠ e.dst)
    (node : ν → Option Int) (e : GEdge ν) (he : e ∈ l) {x : Int}
    (hx : ole (some x) (dpFold l node e.src)) : ole (some (x + e.wt)) (dpFold l node e.dst) := by
  obtain ⟨l₁, l₂, hsplit⟩ := List.append_of_mem he
  subst hsplit
  have htopo := List.pairwise_append.1 hl
  have h2 : ∀ b ∈ l₂, b.dst ≠ e.src := (List.pairwise_cons.1 htopo.2.1).1
  -- nothing after `e` ends in its source: the value there is final when `e` is relaxed
  have hsrc : dpFold (l₁ ++ e :: l₂) node e.src = dpFold l₁ node e.src := by
    rw [dpFold_append, dpFold_cons, dpFold_not_dst l₂ _ e.src h2]
    unfold relax
    rw [ite_eq_right (hloop e (List.mem_append_right _ List.mem_cons_self))]
  rw [hsrc] at hx
  rw [dpFold_append, dpFold_cons]
  exact ole_trans (relax_dst (dpFold l₁ node) e hx) (dpFold_mono l₂ _ e.dst)

end Kws

namespace Kws.Kwspot

/-- the edges out of node `u`, in the order `bound` relaxes them: the lattice edges with their
pieces' best margin anywhere, then the skip of the next character (never the first) -/
def bfrom (I : Inp) (tmax : LEdge → Int) (u : Nat) : List (GEdge Nat) :=
  (I.edges.filter (fun e => decide (e.src = u))).map (fun e => ⟨e.src, e.dst, tmax e⟩) ++
    (match I.skipPen with
     | some p => if 1 ≤ u then [⟨u, u + 1, p⟩] else []
     | none => [])

/-- `for u in 0..n` -/
def bwalk (I : Inp) (tmax : LEdge → Int) : Nat → List (GEdge Nat)
  | 0 => []
  | n + 1 => bwalk I tmax n ++ bfrom I tmax n

/-- the table `bound` ends with -/
def btable (I : Inp) (tmax : LEdge → Int) : Nat → Option Int := dpFold (bwalk I tmax I.k) node0

/-- `kwspot::bound` before the division by the number of characters -/
def boundTotal (I : Inp) (tmax : LEdge → Int) : Option Int := btable I tmax I.k

structure Margins (I : Inp) (tmax : LEdge → Int) : Prop where
  /-- `from < to <= k` -/
  fwd : ∀ e ∈ I.edges, e.src < e.dst ∧ e.dst ≤ I.k
  em_nonpos : ∀ e t, I.em e t ≤ 0
  blank_nonpos : ∀ t, I.blank t ≤ 0
  /-- `tokmax` -/
  em_le : ∀ e t, I.em e t ≤ tmax e

theorem mem_bfrom {I : Inp} {tmax : LEdge → Int} {u : Nat} {g : GEdge Nat} (h : g ∈ bfrom I tmax u) :
    (∃ e ∈ I.edges, e.src = u ∧ g = ⟨e.src, e.dst, tmax e⟩) ∨
      (∃ p, I.skipPen = some p ∧ 1 ≤ u ∧ g = ⟨u, u + 1, p⟩) := by
  unfold bfrom at h
  rcases List.mem_append.1 h with h1 | h1
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 h1
    obtain ⟨he1, he2⟩ := List.mem_filter.1 he
    exact Or.inl ⟨e, he1, of_decide_eq_true he2, rfl⟩
  · cases hp : I.skipPen with
    | none => rw [hp] at h1; cases h1
    | some p =>
      rw [hp] at h1
      have h1' : g ∈ (if 1 ≤ u then [(⟨u, u + 1, p⟩ : GEdge Nat)] else []) := h1
      by_cases hu : 1 ≤ u
      · rw [ite_eq_left hu] at h1'
        exact Or.inr ⟨p, rfl, hu, List.mem_singleton.1 h1'⟩
      · rw [ite_eq_right hu] at h1'; cases h1'

theorem bfrom_src {I : Inp} {tmax : LEdge → Int} {u : Nat} {g : GEdge Nat} (h : g ∈ bfrom I tmax u) :
    g.src = u := by
  rcases mem_bfrom h with ⟨e, _, hsrc, rfl⟩ | ⟨p, _, _, rfl⟩
  · exact hsrc
  · rfl

theorem bfrom_fwd {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) {u : Nat} {g : GEdge Nat}
    (h : g ∈ bfrom I tmax u) : g.src < g.dst := by
  rcases mem_bfrom h with ⟨e, he, _, rfl⟩ | ⟨p, _, _, rfl⟩
  · exact (hM.fwd e he).1
  · exact Nat.lt_succ_self u

theorem bwalk_src_lt (I : Inp) (tmax : LEdge → Int) : ∀ (n : Nat), ∀ g ∈ bwalk I tmax n, g.src < n
  | 0, _, h => by cases h
  | n + 1, g, h => by
    rcases List.mem_append.1 h with h1 | h1
    · have := bwalk_src_lt I tmax n g h1; omega
    · have := bfrom_src h1; omega

theorem bwalk_fwd {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) :
    ∀ (n : Nat), ∀ g ∈ bwalk I tmax n, g.src < g.dst
  | 0, _, h => by cases h
  | n + 1, g, h => by
    rcases List.mem_append.1 h with h1 | h1
    · exact bwalk_fwd hM n g h1
    · exact bfrom_fwd hM h1

theorem bwalk_sorted (I : Inp) (tmax : LEdge → Int) :
    ∀ (n : Nat), (bwalk I tmax n).Pairwise (fun a b => a.src ≤ b.src)
  | 0 => List.Pairwise.nil
  | n + 1 => by
    show (bwalk I tmax n ++ bfrom I tmax n).Pairwise (fun a b => a.src ≤ b.src)
    rw [List.pairwise_append]
    refine ⟨bwalk_sorted I tmax n, ?_, ?_⟩
    · -- one node's edges all start at it
      have hall : ∀ g ∈ bfrom I tmax n, g.src = n := fun g hg => bfrom_src hg
      generalize bfrom I tmax n = l at hall
      induction l with
      | nil => exact List.Pairwise.nil
      | cons a l ih =>
        rw [List.pairwise_cons]
        refine ⟨?_, ih (fun g hg => hall g (List.mem_cons_of_mem _ hg))⟩
        intro b hb
        have h1 := hall a List.mem_cons_self
        have h2 := hall b (List.mem_cons_of_mem _ hb)
        omega
    · intro a ha b hb
      have h1 := bwalk_src_lt I tmax n a ha
      have h2 := bfrom_src hb
      omega

/-- the walk of `bound` never relaxes an edge after one it feeds -/
theorem bwalk_topo {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) (n : Nat) :
    TopoList (bwalk I tmax n) := by
  unfold TopoList
  refine List.Pairwise.imp_of_mem ?_ (bwalk_sorted I tmax n)
  intro a b _ hb hab
  have := bwalk_fwd hM n b hb
  show b.dst ≠ a.src
  omega

theorem bwalk_noloop {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) (n : Nat) :
    ∀ g ∈ bwalk I tmax n, g.src ≠ g.dst := by
  intro g hg
  have := bwalk_fwd hM n g hg
  omega

theorem mem_bwalk_of_bfrom (I : Inp) (tmax : LEdge → Int) {u : Nat} {g : GEdge Nat}
    (hg : g ∈ bfrom I tmax u) : ∀ (n : Nat), u < n → g ∈ bwalk I tmax n
  | 0, h => by omega
  | n + 1, h => by
    show g ∈ bwalk I tmax n ++ bfrom I tmax n
    by_cases hu : u = n
    · subst hu; exact List.mem_append_right _ hg
    · exact List.mem_append_left _ (mem_bwalk_of_bfrom I tmax hg n (by omega))

theorem mem_bwalk_edge {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) {e : LEdge}
    (he : e ∈ I.edges) : (⟨e.src, e.dst, tmax e⟩ : GEdge Nat) ∈ bwalk I tmax I.k := by
  apply mem_bwalk_of_bfrom I tmax (u := e.src)
  · unfold bfrom
    apply List.mem_append_left
    exact List.mem_map.2 ⟨e, List.mem_filter.2 ⟨he, decide_eq_true rfl⟩, rfl⟩
  · have := hM.fwd e he; omega

theorem mem_bwalk_skip {I : Inp} {tmax : LEdge → Int} {p : Int} (hp : I.skipPen = some p) {u : Nat}
    (h1 : 1 ≤ u) (h2 : u < I.k) : (⟨u, u + 1, p⟩ : GEdge Nat) ∈ bwalk I tmax I.k := by
  apply mem_bwalk_of_bfrom I tmax (u := u) _ I.k h2
  unfold bfrom
  apply List.mem_append_right
  rw [hp]
  show (⟨u, u + 1, p⟩ : GEdge Nat) ∈ (if 1 ≤ u then [(⟨u, u + 1, p⟩ : GEdge Nat)] else [])
  rw [ite_eq_left h1]
  exact List.mem_singleton.2 rfl

theorem btable_zero (I : Inp) (tmax : LEdge → Int) : ole (some 0) (btable I tmax 0) :=
  ole_trans node0_zero (dpFold_mono (bwalk I tmax I.k) node0 0)

/-- the table satisfies every lattice edge ... -/
theorem btable_edge {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) {e : LEdge} (he : e ∈ I.edges)
    {x : Int} (hx : ole (some x) (btable I tmax e.src)) : ole (some (x + tmax e)) (btable I tmax e.dst) :=
  dpFold_closed (bwalk I tmax I.k) (bwalk_topo hM I.k) (bwalk_noloop hM I.k) node0
    ⟨e.src, e.dst, tmax e⟩ (mem_bwalk_edge hM he) hx

/-- ... and every skip -/
theorem btable_skip {I : Inp} {tmax : LEdge → Int} (hM : Margins I tmax) {p : Int} (hp : I.skipPen = some p)
    {u : Nat} (h1 : 1 ≤ u) (h2 : u < I.k) {x : Int} (hx : ole (some x) (btable I tmax u)) :
    ole (some (x + p)) (btable I tmax (u + 1)) :=
  dpFold_closed (bwalk I tmax I.k) (bwalk_topo hM I.k) (bwalk_noloop hM I.k) node0
    ⟨u, u + 1, p⟩ (mem_bwalk_skip hp h1 h2) hx

/-- Whatever the spotter returns is at most the bound: any limit, any budget, either way of
counting the wait. -/
theorem spot_le_bound (rule : GapRule) (maxGap : Option Nat) (I : Inp) (tmax : LEdge → Int)
    (hM : Margins I tmax) (T : Nat) (r : Res) (h : spot rule maxGap I T = some r) :
    ole (some r.total) (boundTotal I tmax) := by
  have hall := run_all (fun _ v b => ole (some b.score) (btable I tmax v)) rule maxGap I
    (by
      intro t e he hsrc
      show ole (some (0 + I.em e t)) (btable I tmax e.dst)
      have h0 : ole (some 0) (btable I tmax e.src) := by rw [hsrc]; exact btable_zero I tmax
      have hle := hM.em_le e t
      exact ole_of_le (by omega) (btable_edge hM he h0))
    (by
      intro t e he _ b hb
      show ole (some (b.score + I.em e t)) (btable I tmax e.dst)
      have hle := hM.em_le e t
      exact ole_of_le (by omega) (btable_edge hM he hb))
    (by
      intro t u b hb
      show ole (some (b.score + max (I.blank t) (I.em b.last t))) (btable I tmax u)
      have h1 := hM.blank_nonpos t
      have h2 := hM.em_nonpos b.last t
      exact ole_of_le (by omega) hb)
    (by
      intro t p hp w b h1 h2 _ hb
      show ole (some (b.score + p)) (btable I tmax (w + 1))
      exact btable_skip hM hp h1 h2 hb)
    T
  obtain ⟨t, b, _, hP, hr⟩ := hall.2 r h
  rw [hr]
  exact hP

/-- A spot at or above a gate comes from a surface whose bound is at or above it: the test
`bound < gate` never gives up a surface that would have passed. (`gate` is the gate times the number
of characters; the code compares both sides divided by it.) -/
theorem bound_keeps_gated (rule : GapRule) (maxGap : Option Nat) (I : Inp) (tmax : LEdge → Int)
    (hM : Margins I tmax) (T : Nat) (r : Res) (h : spot rule maxGap I T = some r) (gate : Int)
    (hg : gate ≤ r.total) : ∃ b, boundTotal I tmax = some b ∧ gate ≤ b := by
  obtain ⟨b, hb, hle⟩ := ole_some_elim (spot_le_bound rule maxGap I tmax hM T r h)
  exact ⟨b, hb, Int.le_trans hg hle⟩

/-- The numbers of a spot belong to one path: its sum is at most its worst step, which is at most
0, and it starts no later than it ends, inside the frames given. -/
theorem spot_wellformed (rule : GapRule) (maxGap : Option Nat) (I : Inp)
    (hem : ∀ e t, I.em e t ≤ 0) (hblank : ∀ t, I.blank t ≤ 0) (hpen : ∀ p, I.skipPen = some p → p ≤ 0)
    (T : Nat) (r : Res) (h : spot rule maxGap I T = some r) :
    r.total ≤ r.mn ∧ r.mn ≤ 0 ∧ r.t0 ≤ r.t1 ∧ r.t1 < T := by
  have hall := run_all (fun T _ b => b.score ≤ b.mn ∧ b.mn ≤ 0 ∧ b.start < T) rule maxGap I
    (by
      intro t e _ _
      show 0 + I.em e t ≤ min 0 (I.em e t) ∧ min 0 (I.em e t) ≤ 0 ∧ t < t + 1
      have := hem e t
      omega)
    (by
      intro t e _ _ b hb
      show b.score + I.em e t ≤ min b.mn (I.em e t) ∧ min b.mn (I.em e t) ≤ 0 ∧ b.start < t + 1
      have := hem e t
      omega)
    (by
      intro t u b hb
      show b.score + max (I.blank t) (I.em b.last t) ≤ min b.mn (max (I.blank t) (I.em b.last t)) ∧
        min b.mn (max (I.blank t) (I.em b.last t)) ≤ 0 ∧ b.start < t + 1
      have h1 := hblank t
      have h2 := hem b.last t
      omega)
    (by
      intro t p hp w b _ _ _ hb
      show b.score + p ≤ min b.mn p ∧ min b.mn p ≤ 0 ∧ b.start < t + 1
      have := hpen p hp
      omega)
    T
  obtain ⟨t, b, ht, hP, hr⟩ := hall.2 r h
  rw [hr]
  show b.score ≤ b.mn ∧ b.mn ≤ 0 ∧ b.start ≤ t ∧ t < T
  have hP' : b.score ≤ b.mn ∧ b.mn ≤ 0 ∧ b.start < t + 1 := hP
  omega

end Kws.Kwspot
