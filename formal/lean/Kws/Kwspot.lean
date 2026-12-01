import Kws.DP

/-!
The candidate spotter of the verified keyword pipeline (`kwspot.rs`, `spot`): token passing over the
segmentation lattice of one surface, one frame at a time.

Node `u` of the lattice is "the first `u` characters are written". A token on a node is the best
path found so far that ends there: its sum of margins, the frame it left node 0 on, the last piece
it emitted, its worst single step and the characters it skipped. Every frame, in this order:

1. a token that has waited longer than the limit is dropped (`cut`, only with a limit);
2. every edge offers `token of its source + margin of its pieces on this frame` to its target
   (`consume`; node 0 always holds a fresh token of score 0 that starts on this frame);
3. every token may stay where it is and pay `max(blank, its last piece again)` (`stay`);
4. left to right, a token may skip the next character at a flat penalty (`skips`);
5. a token on the last node is a spot: the best one so far is remembered and the node is cleared
   (`harvest`).

An offer replaces what the target holds only when it scores strictly higher (`offer`), so the order
of the loops is part of the model: edges in list order, then stays, then skips.

The waiting counter `gap` is kept beside the tokens, as the arrays of the code are, in the two ways
it has been counted: `GapRule.countStays` is `kwspot.rs` (a stay that wins counts one more frame) and
`GapRule.resetOnOffer` is the Python original the port follows (a piece offered into the node resets
the counter, a stay that wins afterwards leaves it reset). `KwspotGap.lean` proves what that
difference amounts to.

What the model drops: the margins are integers (the code has `f32`), a dead node is `none` (the
code has `-1e9` and tests `> -5e8`), the reported score is the path sum (the code divides by the
number of characters, which does not change which spot is best), and `em e t` is given (the code
takes the best margin over the edge's pieces on frame `t`). The code's loops run over the nodes
`1 ..= k`; the model treats every node alike, and on a lattice as `Lattice::build` makes it (every
edge goes forward and ends inside the surface) no other node ever holds a token.
-/

namespace Kws.Kwspot

/-- an edge of the segmentation lattice: the characters `src .. dst-1` of the surface are a piece -/
structure LEdge where
  src : Nat
  dst : Nat
  deriving DecidableEq

/-- the best path ending on a node -/
structure Tok where
  /-- sum of the margins of its steps -/
  score : Int
  /-- the frame it left node 0 on -/
  start : Nat
  /-- the edge whose piece it emitted last -/
  last : LEdge
  /-- its worst single step -/
  mn : Int
  /-- characters it skipped -/
  ed : Nat

/-- what `spot` reads: the lattice, the margins, the skip penalty and the skip budget -/
structure Inp where
  /-- characters of the surface: the nodes are `0 .. k` -/
  k : Nat
  edges : List LEdge
  /-- `em e t`: best margin of edge `e`'s pieces on frame `t` -/
  em : LEdge → Nat → Int
  /-- margin of the blank on frame `t` -/
  blank : Nat → Int
  skipPen : Option Int
  /-- most skips on one path; `none`: no limit -/
  budget : Option Nat

/-- the arrays between two frames: a token per node (`none`: no path ends there) and the counters -/
structure St where
  tok : Nat → Option Tok
  gap : Nat → Nat

inductive GapRule
  /-- `kwspot.rs`: a stay that wins counts one more waiting frame -/
  | countStays
  /-- the original: a piece offered into the node resets the count, a stay leaves it alone -/
  | resetOnOffer

def upd {α : Type} (f : Nat → α) (i : Nat) (a : α) : Nat → α := fun j => if j = i then a else f j

/-- `sc > nxt[v]` -/
def better (c : Tok) : Option Tok → Bool
  | none => true
  | some x => decide (x.score < c.score)

/-- a candidate for node `v`: it replaces the node's token, and sets the counter to `g`, only when
it scores strictly higher -/
def offer (s : St) (v : Nat) (c : Tok) (g : Nat) : St :=
  if better c (s.tok v) then ⟨upd s.tok v (some c), upd s.gap v g⟩ else s

/-- step 1: `if gap[u] > max_gap { cur[u] = NEG }` -/
def cut (maxGap : Option Nat) (s : St) : Nat → Option Tok :=
  match maxGap with
  | none => s.tok
  | some g => fun u => if g < s.gap u then none else s.tok u

/-- the token every frame finds on node 0 -/
def base0 (t : Nat) : Tok := ⟨0, t, ⟨0, 0⟩, 0, 0⟩

/-- the token an edge out of `u` extends -/
def base (cur : Nat → Option Tok) (t u : Nat) : Option Tok :=
  if u = 0 then some (base0 t) else cur u

def emitTok (I : Inp) (t : Nat) (e : LEdge) (b : Tok) : Tok :=
  ⟨b.score + I.em e t, b.start, e, min b.mn (I.em e t), b.ed⟩

def consume1 (I : Inp) (t : Nat) (cur : Nat → Option Tok) (s : St) (e : LEdge) : St :=
  match base cur t e.src with
  | none => s
  | some b => offer s e.dst (emitTok I t e b) 0

/-- step 2: the edges, in list order -/
def consume (I : Inp) (t : Nat) (cur : Nat → Option Tok) (es : List LEdge) (s : St) : St :=
  es.foldl (consume1 I t cur) s

def stayTok (I : Inp) (t : Nat) (b : Tok) : Tok :=
  ⟨b.score + max (I.blank t) (I.em b.last t), b.start, b.last,
    min b.mn (max (I.blank t) (I.em b.last t)), b.ed⟩

/-- what a node holds after its token (if it has one) was offered a stay -/
def stayOne (I : Inp) (t : Nat) : Option Tok → Option Tok → Option Tok
  | none, x => x
  | some b, x => if better (stayTok I t b) x then some (stayTok I t b) else x

/-- the node's counter after the stay: `g` is the count the frame started with, `old` the value
the edges left -/
def stayGap (I : Inp) (t : Nat) (g old : Nat) : GapRule → Option Tok → Option Tok → Nat
  | GapRule.countStays, some b, x => if better (stayTok I t b) x then g + 1 else old
  | GapRule.countStays, none, _ => old
  | GapRule.resetOnOffer, _, _ => old

/-- step 3: every node on its own (`g0` are the counters the frame started with) -/
def stay (rule : GapRule) (I : Inp) (t : Nat) (cur : Nat → Option Tok) (g0 : Nat → Nat) (s : St) : St where
  tok := fun u => stayOne I t (cur u) (s.tok u)
  gap := fun u => stayGap I t (g0 u) (s.gap u) rule (cur u) (s.tok u)

/-- `ned[u] < budget` -/
def within : Option Nat → Nat → Bool
  | none, _ => true
  | some b, ed => decide (ed < b)

def skipTok (p : Int) (b : Tok) : Tok := ⟨b.score + p, b.start, b.last, min b.mn p, b.ed + 1⟩

def skip1 (I : Inp) (p : Int) (s : St) (u : Nat) : St :=
  match s.tok u with
  | none => s
  | some b => if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s

/-- the skips out of nodes `u, u+1, .., u+n-1`, in that order -/
def skips (I : Inp) (p : Int) : Nat → Nat → St → St
  | _, 0, s => s
  | u, n + 1, s => skips I p (u + 1) n (skip1 I p s u)

/-- step 4: `for u in 1..k` (never the first character) -/
def skipAll (I : Inp) (s : St) : St :=
  match I.skipPen with
  | none => s
  | some p => skips I p 1 (I.k - 1) s

/-- steps 1 to 4 of frame `t` -/
def frame (rule : GapRule) (maxGap : Option Nat) (I : Inp) (t : Nat) (C : St) : St :=
  skipAll I (stay rule I t (cut maxGap C) C.gap
    (consume I t (cut maxGap C) I.edges ⟨fun _ => none, fun u => C.gap u + 1⟩))

/-- a spot: the path sum, the first and last frame and the worst step of one path -/
structure Res where
  total : Int
  t0 : Nat
  t1 : Nat
  mn : Int
  deriving DecidableEq

def betterRes (x : Int) : Option Res → Bool
  | none => true
  | some r => decide (r.total < x)

/-- step 5 -/
def harvest (k t : Nat) (s : St) (best : Option Res) : St × Option Res :=
  match s.tok k with
  | none => (s, best)
  | some b =>
    (⟨upd s.tok k none, s.gap⟩, if betterRes b.score best then some ⟨b.score, b.start, t, b.mn⟩ else best)

/-- the arrays and the best spot after the first `T` frames -/
def run (rule : GapRule) (maxGap : Option Nat) (I : Inp) : Nat → St × Option Res
  | 0 => (⟨fun _ => none, fun _ => 0⟩, none)
  | T + 1 => harvest I.k T (frame rule maxGap I T (run rule maxGap I T).1) (run rule maxGap I T).2

/-- `kwspot::spot` over `T` frames -/
def spot (rule : GapRule) (maxGap : Option Nat) (I : Inp) (T : Nat) : Option Res := (run rule maxGap I T).2

/-! ### What an offer does -/

theorem upd_same {α : Type} (f : Nat → α) (i : Nat) (a : α) : upd f i a i = a := by
  unfold upd; rw [ite_eq_left rfl]

theorem upd_other {α : Type} (f : Nat → α) {i j : Nat} (a : α) (h : j ≠ i) : upd f i a j = f j := by
  unfold upd; rw [ite_eq_right h]

theorem offer_tok (s : St) (v : Nat) (c : Tok) (g : Nat) :
    (offer s v c g).tok = if better c (s.tok v) then upd s.tok v (some c) else s.tok := by
  unfold offer
  by_cases h : better c (s.tok v) = true
  · rw [ite_eq_left h, ite_eq_left h]
  · rw [ite_eq_right h, ite_eq_right h]

/-- the tokens after an offer do not depend on the counters -/
theorem offer_tok_congr {s s' : St} (h : s.tok = s'.tok) (v : Nat) (c : Tok) (g g' : Nat) :
    (offer s v c g).tok = (offer s' v c g').tok := by
  rw [offer_tok, offer_tok, h]

theorem offer_isSome_mono {s : St} {v : Nat} {c : Tok} {g w : Nat} (h : (s.tok w).isSome = true) :
    ((offer s v c g).tok w).isSome = true := by
  rw [offer_tok]
  by_cases hb : better c (s.tok v) = true
  · rw [ite_eq_left hb]
    by_cases hw : w = v
    · subst hw; rw [upd_same]; rfl
    · rw [upd_other _ _ hw]; exact h
  · rw [ite_eq_right hb]; exact h

theorem offer_isSome_dst (s : St) (v : Nat) (c : Tok) (g : Nat) :
    ((offer s v c g).tok v).isSome = true := by
  rw [offer_tok]
  by_cases hb : better c (s.tok v) = true
  · rw [ite_eq_left hb, upd_same]; rfl
  · rw [ite_eq_right hb]
    cases hv : s.tok v with
    | none => rw [hv] at hb; exact absurd rfl hb
    | some x => rfl

theorem offer_origin {s : St} {v : Nat} {c : Tok} {g w : Nat}
    (h : ((offer s v c g).tok w).isSome = true) : (s.tok w).isSome = true ∨ w = v := by
  rw [offer_tok] at h
  by_cases hb : better c (s.tok v) = true
  · rw [ite_eq_left hb] at h
    by_cases hw : w = v
    · exact Or.inr hw
    · rw [upd_other _ _ hw] at h; exact Or.inl h
  · rw [ite_eq_right hb] at h; exact Or.inl h

/-! ### A property of every token: kept by a frame when each kind of step keeps it -/

/-- every token of the array has the property of its node -/
def All (P : Nat → Tok → Prop) (tk : Nat → Option Tok) : Prop := ∀ v b, tk v = some b → P v b

theorem offer_all {P : Nat → Tok → Prop} {s : St} {v : Nat} {c : Tok} {g : Nat}
    (hs : All P s.tok) (hc : P v c) : All P (offer s v c g).tok := by
  rw [offer_tok]
  by_cases hb : better c (s.tok v) = true
  · rw [ite_eq_left hb]
    intro w b hw
    by_cases hwv : w = v
    · subst hwv
      rw [upd_same] at hw
      cases hw
      exact hc
    · rw [upd_other _ _ hwv] at hw
      exact hs w b hw
  · rw [ite_eq_right hb]; exact hs

theorem cut_sub {maxGap : Option Nat} {C : St} {u : Nat} {b : Tok} (h : cut maxGap C u = some b) :
    C.tok u = some b := by
  cases maxGap with
  | none => exact h
  | some g =>
    show C.tok u = some b
    have h' : (if g < C.gap u then none else C.tok u) = some b := h
    by_cases hg : g < C.gap u
    · rw [ite_eq_left hg] at h'; cases h'
    · rw [ite_eq_right hg] at h'; exact h'

theorem consume_cons (I : Inp) (t : Nat) (cur : Nat → Option Tok) (e : LEdge) (es : List LEdge) (s : St) :
    consume I t cur (e :: es) s = consume I t cur es (consume1 I t cur s e) := rfl

theorem consume_all {P : Nat → Tok → Prop} (I : Inp) (t : Nat) (cur : Nat → Option Tok) :
    ∀ (es : List LEdge) (s : St),
      (∀ e ∈ es, e.src = 0 → P e.dst (emitTok I t e (base0 t))) →
      (∀ e ∈ es, e.src ≠ 0 → ∀ b, cur e.src = some b → P e.dst (emitTok I t e b)) →
      All P s.tok → All P (consume I t cur es s).tok
  | [], _, _, _, hs => hs
  | e :: es, s, h0, hC, hs => by
    rw [consume_cons]
    apply consume_all I t cur es _
      (fun a ha => h0 a (List.mem_cons_of_mem _ ha)) (fun a ha => hC a (List.mem_cons_of_mem _ ha))
    unfold consume1
    cases hb : base cur t e.src with
    | none => exact hs
    | some b =>
      apply offer_all hs
      unfold base at hb
      by_cases hsrc : e.src = 0
      · rw [ite_eq_left hsrc] at hb
        cases hb
        exact h0 e List.mem_cons_self hsrc
      · rw [ite_eq_right hsrc] at hb
        exact hC e List.mem_cons_self hsrc b hb

theorem stay_all {P : Nat → Tok → Prop} (rule : GapRule) (I : Inp) (t : Nat) (cur : Nat → Option Tok)
    (g0 : Nat → Nat) (s : St) (hS : ∀ u b, cur u = some b → P u (stayTok I t b)) (hs : All P s.tok) :
    All P (stay rule I t cur g0 s).tok := by
  intro u c hc
  have hc' : stayOne I t (cur u) (s.tok u) = some c := hc
  cases hcu : cur u with
  | none => rw [hcu] at hc'; exact hs u c hc'
  | some b =>
    rw [hcu] at hc'
    have hc'' : (if better (stayTok I t b) (s.tok u) then some (stayTok I t b) else s.tok u) = some c := hc'
    by_cases hb : better (stayTok I t b) (s.tok u) = true
    · rw [ite_eq_left hb] at hc''
      cases hc''
      exact hS u b hcu
    · rw [ite_eq_right hb] at hc''
      exact hs u c hc''

theorem skips_all {P : Nat → Tok → Prop} (I : Inp) (p : Int) :
    ∀ (n u : Nat) (s : St),
      (∀ w b, u ≤ w → w < u + n → within I.budget b.ed = true → P w b → P (w + 1) (skipTok p b)) →
      All P s.tok → All P (skips I p u n s).tok
  | 0, _, _, _, hs => hs
  | n + 1, u, s, hK, hs => by
    show All P (skips I p (u + 1) n (skip1 I p s u)).tok
    apply skips_all I p n (u + 1) _ (fun w b h1 h2 => hK w b (by omega) (by omega))
    unfold skip1
    cases hu : s.tok u with
    | none => exact hs
    | some b =>
      show All P (if within I.budget b.ed then offer s (u + 1) (skipTok p b) (s.gap u) else s).tok
      by_cases hw : within I.budget b.ed = true
      · rw [ite_eq_left hw]
        exact offer_all hs (hK u b (Nat.le_refl u) (by omega) hw (hs u b hu))
      · rw [ite_eq_right hw]; exact hs

/-- one frame: `Pc` holds of the tokens before it, `P` of the tokens after it -/
theorem frame_all {Pc P : Nat → Tok → Prop} (rule : GapRule) (maxGap : Option Nat) (I : Inp) (t : Nat) (C : St)
    (h0 : ∀ e ∈ I.edges, e.src = 0 → P e.dst (emitTok I t e (base0 t)))
    (hC : ∀ e ∈ I.edges, e.src ≠ 0 → ∀ b, Pc e.src b → P e.dst (emitTok I t e b))
    (hS : ∀ u b, Pc u b → P u (stayTok I t b))
    (hK : ∀ p, I.skipPen = some p → ∀ w b, 1 ≤ w → w < I.k → within I.budget b.ed = true →
      P w b → P (w + 1) (skipTok p b))
    (hc : All Pc C.tok) : All P (frame rule maxGap I t C).tok := by
  unfold frame
  have h2 : All P (stay rule I t (cut maxGap C) C.gap
      (consume I t (cut maxGap C) I.edges ⟨fun _ => none, fun u => C.gap u + 1⟩)).tok := by
    apply stay_all
    · intro u b hb; exact hS u b (hc u b (cut_sub hb))
    · apply consume_all I t (cut maxGap C) I.edges _ h0
      · intro e he hsrc b hb; exact hC e he hsrc b (hc e.src b (cut_sub hb))
      · intro v b hb; cases hb
  unfold skipAll
  cases hp : I.skipPen with
  | none => exact h2
  | some p =>
    show All P (skips I p 1 (I.k - 1) _).tok
    apply skips_all I p (I.k - 1) 1 _ _ h2
    intro w b h1 hlt hw hP
    exact hK p hp w b h1 (by omega) hw hP

theorem harvest_tok (k t : Nat) (s : St) (best : Option Res) :
    (harvest k t s best).1.tok = upd s.tok k none := by
  unfold harvest
  cases hk : s.tok k with
  | none =>
    show s.tok = upd s.tok k none
    funext w
    by_cases hw : w = k
    · subst hw; rw [upd_same]; exact hk
    · rw [upd_other _ _ hw]
  | some b => rfl

theorem harvest_gap (k t : Nat) (s : St) (best : Option Res) : (harvest k t s best).1.gap = s.gap := by
  unfold harvest
  cases s.tok k with
  | none => rfl
  | some b => rfl

/-- the best spot after a frame is the one before it, or the token the frame left on the last node -/
theorem harvest_best (k t : Nat) (s : St) (best : Option Res) (r : Res)
    (h : (harvest k t s best).2 = some r) :
    best = some r ∨ ∃ b, s.tok k = some b ∧ r = ⟨b.score, b.start, t, b.mn⟩ := by
  unfold harvest at h
  cases hk : s.tok k with
  | none => rw [hk] at h; exact Or.inl h
  | some b =>
    rw [hk] at h
    have h' : (if betterRes b.score best then some (⟨b.score, b.start, t, b.mn⟩ : Res) else best) = some r := h
    by_cases hb : betterRes b.score best = true
    · rw [ite_eq_left hb] at h'
      cases h'
      exact Or.inr ⟨b, rfl, rfl⟩
    · rw [ite_eq_right hb] at h'; exact Or.inl h'

theorem run_succ (rule : GapRule) (maxGap : Option Nat) (I : Inp) (T : Nat) :
    run rule maxGap I (T + 1)
      = harvest I.k T (frame rule maxGap I T (run rule maxGap I T).1) (run rule maxGap I T).2 := rfl

/-- A property `P T v b` ("after `T` frames, a token `b` on node `v`") that the first token has and
every kind of step keeps holds of every token, and every reported spot is the token of some frame's
last node that has it. Any limit, either way of counting. -/
theorem run_all (P : Nat → Nat → Tok → Prop) (rule : GapRule) (maxGap : Option Nat) (I : Inp)
    (h0 : ∀ t, ∀ e ∈ I.edges, e.src = 0 → P (t + 1) e.dst (emitTok I t e (base0 t)))
    (hC : ∀ t, ∀ e ∈ I.edges, e.src ≠ 0 → ∀ b, P t e.src b → P (t + 1) e.dst (emitTok I t e b))
    (hS : ∀ t u b, P t u b → P (t + 1) u (stayTok I t b))
    (hK : ∀ t p, I.skipPen = some p → ∀ w b, 1 ≤ w → w < I.k → within I.budget b.ed = true →
      P (t + 1) w b → P (t + 1) (w + 1) (skipTok p b)) :
    ∀ T, All (P T) (run rule maxGap I T).1.tok ∧
      ∀ r, (run rule maxGap I T).2 = some r →
        ∃ t b, t < T ∧ P (t + 1) I.k b ∧ r = ⟨b.score, b.start, t, b.mn⟩
  | 0 => by
    refine ⟨?_, ?_⟩
    · intro v b h
      have h' : (none : Option Tok) = some b := h
      cases h'
    · intro r h
      have h' : (none : Option Res) = some r := h
      cases h'
  | T + 1 => by
    obtain ⟨ih1, ih2⟩ := run_all P rule maxGap I h0 hC hS hK T
    have hf : All (P (T + 1)) (frame rule maxGap I T (run rule maxGap I T).1).tok :=
      frame_all rule maxGap I T _ (h0 T) (hC T) (hS T) (hK T) ih1
    rw [run_succ]
    refine ⟨?_, ?_⟩
    · rw [harvest_tok]
      intro v b hv
      by_cases hvk : v = I.k
      · subst hvk; rw [upd_same] at hv; cases hv
      · rw [upd_other _ _ hvk] at hv; exact hf v b hv
    · intro r hr
      rcases harvest_best _ _ _ _ r hr with h | ⟨b, hb, hrb⟩
      · obtain ⟨t, b, ht, hP, hrb⟩ := ih2 r h
        exact ⟨t, b, by omega, hP, hrb⟩
      · exact ⟨T, b, by omega, hf I.k b hb, hrb⟩

end Kws.Kwspot
