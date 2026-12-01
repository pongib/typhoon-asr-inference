/-!
The one-pass "relaxation" DP the spotter uses for every bound: walk a list of weighted edges in
order and set `node[dst] = max(node[dst], node[src] + w)` (`kws.rs`, `bound_pieces`; the block and
frame bounds are the same walk over a larger graph). `none` stands for the `f32::NEG_INFINITY` of an
unreached node.

`dp_bounds_chain` is the fact all three bounds rest on: if the list never puts an edge after one it
feeds (`TopoList`), then for every chain of edges of the list from `u` to `v` the final value at `v`
is at least `node[u] + Σ weights`. A chain is only required to use edges *of* the list — the walk
itself finds the best order.
-/
namespace Kws

/-- `none` is −∞ -/
def omax : Option Int → Option Int → Option Int
  | none, b => b
  | some a, none => some a
  | some a, some b => some (max a b)

/-- `a ≤ b` with `none` = −∞ -/
def ole : Option Int → Option Int → Prop
  | none, _ => True
  | some _, none => False
  | some a, some b => a ≤ b

theorem ole_refl : ∀ a, ole a a
  | none => trivial
  | some a => Int.le_refl a

theorem ole_trans : ∀ {a b c : Option Int}, ole a b → ole b c → ole a c
  | none, _, _, _, _ => trivial
  | some _, none, _, h, _ => h.elim
  | some _, some _, none, _, h => h.elim
  | some _, some _, some _, h1, h2 => Int.le_trans h1 h2

theorem ole_of_le {x y : Int} {o : Option Int} (hxy : x ≤ y) (h : ole (some y) o) : ole (some x) o :=
  ole_trans (show ole (some x) (some y) from hxy) h

theorem ole_some_elim {y : Int} : ∀ {o : Option Int}, ole (some y) o → ∃ b, o = some b ∧ y ≤ b
  | none, h => h.elim
  | some b, h => ⟨b, rfl, h⟩

theorem ole_omax_left : ∀ a b, ole a (omax a b)
  | none, _ => trivial
  | some _, none => Int.le_refl _
  | some a, some b => by show a ≤ max a b; omega

theorem ole_omax_right : ∀ a b, ole b (omax a b)
  | none, b => ole_refl b
  | some _, none => trivial
  | some a, some b => by show b ≤ max a b; omega

theorem ole_map_add (w : Int) : ∀ {a : Option Int} {x : Int}, ole (some x) a →
    ole (some (x + w)) (a.map (· + w))
  | none, _, h => h.elim
  | some a, x, h => by
    show x + w ≤ a + w
    have : x ≤ a := h
    omega

/-- an edge of the relaxation graph: `node[dst] = max(node[dst], node[src] + wt)` -/
structure GEdge (ν : Type) where
  src : ν
  dst : ν
  wt : Int

variable {ν : Type} [DecidableEq ν]

def relax (node : ν → Option Int) (e : GEdge ν) : ν → Option Int :=
  fun v => if v = e.dst then omax (node v) ((node e.src).map (· + e.wt)) else node v

/-- the one-pass walk over the edge list -/
def dpFold (edges : List (GEdge ν)) (node : ν → Option Int) : ν → Option Int :=
  edges.foldl relax node

theorem dpFold_cons (e : GEdge ν) (es : List (GEdge ν)) (node : ν → Option Int) :
    dpFold (e :: es) node = dpFold es (relax node e) := rfl

theorem relax_mono (node : ν → Option Int) (e : GEdge ν) (v : ν) : ole (node v) (relax node e v) := by
  unfold relax
  by_cases h : v = e.dst
  · rw [ite_eq_left h]; exact ole_omax_left _ _
  · rw [ite_eq_right h]; exact ole_refl _

theorem dpFold_mono : ∀ (edges : List (GEdge ν)) (node : ν → Option Int) (v : ν),
    ole (node v) (dpFold edges node v)
  | [], _, _ => ole_refl _
  | e :: es, node, v => ole_trans (relax_mono node e v) (dpFold_mono es (relax node e) v)

theorem relax_dst (node : ν → Option Int) (e : GEdge ν) {x : Int} (h : ole (some x) (node e.src)) :
    ole (some (x + e.wt)) (relax node e e.dst) := by
  have hr : relax node e e.dst = omax (node e.dst) ((node e.src).map (· + e.wt)) := by
    unfold relax; rw [ite_eq_left rfl]
  rw [hr]
  exact ole_trans (ole_map_add e.wt h) (ole_omax_right _ _)

/-- a chain of edges from `u` to `v`: consecutive edges connect -/
inductive GChain : ν → List (GEdge ν) → ν → Prop
  | nil (v : ν) : GChain v [] v
  | cons (e : GEdge ν) (es : List (GEdge ν)) (v : ν) (h : GChain e.dst es v) : GChain e.src (e :: es) v

def gwsum : List (GEdge ν) → Int
  | [] => 0
  | e :: es => e.wt + gwsum es

/-- the walk dominates every chain that is a subsequence of the list -/
theorem dp_dominates : ∀ {edges es : List (GEdge ν)}, es.Sublist edges →
    ∀ (node : ν → Option Int) (u v : ν) (x : Int), GChain u es v → ole (some x) (node u) →
    ole (some (x + gwsum es)) (dpFold edges node v) := by
  intro edges es hsub
  induction hsub with
  | slnil =>
    intro node u v x hc hx
    cases hc
    show ole (some (x + 0)) _
    rw [Int.add_zero]
    exact hx
  | cons a _ ih =>
    intro node u v x hc hx
    rw [dpFold_cons]
    exact ih (relax node a) u v x hc (ole_trans hx (relax_mono node a u))
  | cons_cons a _ ih =>
    intro node u v x hc hx
    cases hc with
    | cons _ _ _ h' =>
      rw [dpFold_cons]
      have h := ih (relax node a) a.dst v (x + a.wt) h' (relax_dst node a hx)
      rw [Int.add_assoc] at h
      exact h

/-- the processing order never puts an edge after one it feeds -/
def TopoList (l : List (GEdge ν)) : Prop := l.Pairwise (fun a b => b.dst ≠ a.src)

omit [DecidableEq ν] in
/-- every edge of a chain that starts where `c` ends lies after `c` in a topological list -/
theorem chain_mem_suffix : ∀ {es : List (GEdge ν)} {u v : ν}, GChain u es v →
    ∀ (l₁ l₂ : List (GEdge ν)) (c : GEdge ν), TopoList (l₁ ++ c :: l₂) → c.dst = u →
    (∀ e ∈ es, e ∈ l₁ ++ c :: l₂) → (∀ e ∈ l₁ ++ c :: l₂, e.src ≠ e.dst) →
    ∀ e ∈ es, e ∈ l₂ := by
  intro es u v hc
  induction hc with
  | nil => intro _ _ _ _ _ _ _ e he; cases he
  | cons d es' v' _ ih =>
    intro l₁ l₂ c htopo hcd hmem hloop e he
    -- `d` itself lies in `l₂`
    have hd : d ∈ l₂ := by
      have hdl := hmem d (List.mem_cons_self)
      rcases List.mem_append.1 hdl with h1 | h2
      · exfalso
        have hp := (List.pairwise_append.1 htopo).2.2 d h1 c (List.mem_cons_self)
        exact hp hcd
      · rcases List.mem_cons.1 h2 with h3 | h3
        · exfalso
          subst h3
          exact hloop d (List.mem_append_right _ (List.mem_cons_self)) hcd.symm
        · exact h3
    rcases List.mem_cons.1 he with h | h
    · subst h; exact hd
    · obtain ⟨l₂₁, l₂₂, hsplit⟩ := List.append_of_mem hd
      have hre : l₁ ++ c :: l₂ = (l₁ ++ c :: l₂₁) ++ d :: l₂₂ := by
        rw [hsplit]; simp
      have := ih (l₁ ++ c :: l₂₁) l₂₂ d (by rw [← hre]; exact htopo) rfl
        (fun e he => by rw [← hre]; exact hmem e (List.mem_cons_of_mem _ he))
        (fun e he => hloop e (by rw [hre]; exact he)) e h
      rw [hsplit]
      exact List.mem_append_right _ (List.mem_cons_of_mem _ this)

omit [DecidableEq ν] in
/-- a chain of edges of a topological list is a subsequence of it -/
theorem chain_sublist_of_topo : ∀ {es : List (GEdge ν)} {u v : ν}, GChain u es v →
    ∀ (l : List (GEdge ν)), TopoList l → (∀ e ∈ l, e.src ≠ e.dst) → (∀ e ∈ es, e ∈ l) →
    es.Sublist l := by
  intro es u v hc
  induction hc with
  | nil => intro l _ _ _; exact List.nil_sublist l
  | cons c es' v' hc' ih =>
    intro l htopo hloop hmem
    obtain ⟨l₁, l₂, hsplit⟩ := List.append_of_mem (hmem c (List.mem_cons_self))
    subst hsplit
    have hsuf : ∀ e ∈ es', e ∈ l₂ :=
      chain_mem_suffix hc' l₁ l₂ c htopo rfl (fun e he => hmem e (List.mem_cons_of_mem _ he)) hloop
    have htopo₂ : TopoList l₂ :=
      List.Pairwise.sublist ((List.sublist_cons_self c l₂).trans (List.sublist_append_right l₁ (c :: l₂))) htopo
    have hloop₂ : ∀ e ∈ l₂, e.src ≠ e.dst :=
      fun e he => hloop e (List.mem_append_right _ (List.mem_cons_of_mem _ he))
    have hsub := ih l₂ htopo₂ hloop₂ hsuf
    exact (hsub.cons_cons c).trans (List.sublist_append_right l₁ (c :: l₂))

/-- the walk over a topological list bounds every chain of its edges -/
theorem dp_bounds_chain (l : List (GEdge ν)) (hl : TopoList l) (hloop : ∀ e ∈ l, e.src ≠ e.dst)
    (node : ν → Option Int) {es : List (GEdge ν)} {u v : ν} (hc : GChain u es v)
    (hmem : ∀ e ∈ es, e ∈ l) {x : Int} (hx : ole (some x) (node u)) :
    ole (some (x + gwsum es)) (dpFold l node v) :=
  dp_dominates (chain_sublist_of_topo hc l hl hloop hmem) node u v x hc hx

end Kws
