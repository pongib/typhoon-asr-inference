/-!
Sums of frame values: `sumFrom g a len = g a + g (a+1) + ... + g (a+len-1)`.
The log-probs the spotter works with are non-positive, so a sum over any frames is ≤ 0 and a sum
over a non-empty range is ≤ its first term — the two facts every bound rests on.
-/
namespace Kws

def sumFrom (g : Nat → Int) (a : Nat) : Nat → Int
  | 0 => 0
  | len + 1 => g a + sumFrom g (a + 1) len

@[simp] theorem sumFrom_zero (g : Nat → Int) (a : Nat) : sumFrom g a 0 = 0 := rfl

theorem sumFrom_succ (g : Nat → Int) (a len : Nat) :
    sumFrom g a (len + 1) = g a + sumFrom g (a + 1) len := rfl

theorem sumFrom_nonpos (g : Nat → Int) (hg : ∀ f, g f ≤ 0) : ∀ (len a : Nat), sumFrom g a len ≤ 0
  | 0, _ => by simp
  | len + 1, a => by
    rw [sumFrom_succ]
    have h1 := hg a
    have h2 := sumFrom_nonpos g hg len (a + 1)
    omega

theorem sumFrom_le_head (g : Nat → Int) (hg : ∀ f, g f ≤ 0) (a len : Nat) (hlen : 0 < len) :
    sumFrom g a len ≤ g a := by
  cases len with
  | zero => omega
  | succ n =>
    rw [sumFrom_succ]
    have := sumFrom_nonpos g hg n (a + 1)
    omega

/-- splitting a range: the first `m` frames and the `n` after them -/
theorem sumFrom_add (g : Nat → Int) : ∀ (m n a : Nat),
    sumFrom g a (m + n) = sumFrom g a m + sumFrom g (a + m) n
  | 0, n, a => by simp
  | m + 1, n, a => by
    have h : m + 1 + n = (m + n) + 1 := by omega
    rw [h, sumFrom_succ, sumFrom_succ, sumFrom_add g m n (a + 1)]
    have h2 : a + 1 + m = a + (m + 1) := by omega
    rw [h2]
    omega

/-- the last frame of a non-empty range -/
theorem sumFrom_succ_last (g : Nat → Int) (a len : Nat) :
    sumFrom g a (len + 1) = sumFrom g a len + g (a + len) := by
  rw [sumFrom_add g len 1 a]
  simp [sumFrom_succ]

/-- pointwise domination carries over to sums of equal length -/
theorem sumFrom_mono (g h : Nat → Int) (hgh : ∀ f, g f ≤ h f) : ∀ (len a : Nat),
    sumFrom g a len ≤ sumFrom h a len
  | 0, _ => by simp
  | len + 1, a => by
    rw [sumFrom_succ, sumFrom_succ]
    have h1 := hgh a
    have h2 := sumFrom_mono g h hgh len (a + 1)
    omega

end Kws
