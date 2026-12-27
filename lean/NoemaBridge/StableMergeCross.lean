import NoemaBridge.StableMergeOrder

namespace NoemaBridge.StableMerge

/-- Strict comparisons only: equal keys never create a cross inversion. -/
def smaller (key : Nat) : List Item → Nat
  | [] => 0
  | y :: ys => (if y.1 < key then 1 else 0) + smaller key ys

def greater (key : Nat) : List Item → Nat
  | [] => 0
  | x :: xs => (if key < x.1 then 1 else 0) + greater key xs

/-- Literal cross pairs with the right key strictly smaller than the left. -/
def crossCount : List Item → List Item → Nat
  | [], _ => 0
  | x :: xs, ys => smaller x.1 ys + crossCount xs ys

/-- Accumulate the exact number of remaining left labels whenever a smaller
    right head is emitted. The public operation supplies sufficient fuel. -/
def mergeCrossFuel : Nat → List Item → List Item → Nat
  | 0, _, _ => 0
  | Nat.succ _, [], _ => 0
  | Nat.succ _, _ :: _, [] => 0
  | Nat.succ k, x :: xs, y :: ys =>
      if x.1 ≤ y.1 then mergeCrossFuel k xs (y :: ys)
      else (x :: xs).length + mergeCrossFuel k (x :: xs) ys

def mergeCross (xs ys : List Item) : Nat :=
  mergeCrossFuel (xs.length + ys.length) xs ys

theorem smaller_zero (key : Nat) (ys : List Item) (hy : LowerBound key ys) :
    smaller key ys = 0 := by
  induction ys with
  | nil => rfl
  | cons y ys ih =>
    have hn : ¬ y.1 < key := by
      have hle := hy.1
      omega
    simp only [smaller, if_neg hn, Nat.zero_add]
    exact ih hy.2

theorem greater_length (key bound : Nat) (xs : List Item) (h : key < bound)
    (hx : LowerBound bound xs) : greater key xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hlt : key < x.1 := Nat.lt_of_lt_of_le h hx.1
    simp only [greater, if_pos hlt, List.length_cons]
    rw [ih hx.2] <;> omega

theorem crossCount_nil (xs : List Item) : crossCount xs [] = 0 := by
  induction xs with
  | nil => rfl
  | cons x xs ih => simp [crossCount, smaller, ih]

/-- Adding one right label partitions the cross pairs by that label. -/
theorem crossCount_right_cons (xs : List Item) (y : Item) (ys : List Item) :
    crossCount xs (y :: ys) = greater y.1 xs + crossCount xs ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change ((if y.1 < x.1 then 1 else 0) + smaller x.1 ys) +
      crossCount xs (y :: ys) =
      ((if y.1 < x.1 then 1 else 0) + greater y.1 xs) +
      (smaller x.1 ys + crossCount xs ys)
    rw [ih] <;> omega

/-- A merge step accumulates exactly the literal cross inversions when the
    two inputs are ordered and the budget covers all remaining labels. -/
theorem mergeCrossFuel_exact (fuel : Nat) (xs ys : List Item)
    (hf : xs.length + ys.length ≤ fuel) (hx : Ordered xs) (hy : Ordered ys) :
    mergeCrossFuel fuel xs ys = crossCount xs ys := by
  induction fuel generalizing xs ys with
  | zero =>
    cases xs with
    | nil => rfl
    | cons x xs =>
      simp only [List.length_cons] at hf
      omega
  | succ k ih =>
    cases xs with
    | nil => rfl
    | cons x xs =>
      cases ys with
      | nil => simp [mergeCrossFuel, crossCount_nil]
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · have hf' : xs.length + (y :: ys).length ≤ k := by
            simp only [List.length_cons] at hf ⊢
            omega
          have lowerY : LowerBound x.1 (y :: ys) :=
            ⟨h, lowerBound_mono x.1 y.1 ys h hy.1⟩
          have hz := smaller_zero x.1 (y :: ys) lowerY
          simp only [mergeCrossFuel, if_pos h, crossCount, hz, Nat.zero_add]
          exact ih xs (y :: ys) hf' hx.2 hy
        · have hlt : y.1 < x.1 := by omega
          have hf' : (x :: xs).length + ys.length ≤ k := by
            simp only [List.length_cons] at hf ⊢
            omega
          have lowerX : LowerBound x.1 (x :: xs) := ⟨Nat.le_refl _, hx.1⟩
          have hc := greater_length y.1 x.1 (x :: xs) hlt lowerX
          rw [crossCount_right_cons (x :: xs) y ys, hc]
          simp only [mergeCrossFuel, if_neg h]
          rw [ih (x :: xs) ys hf' hx hy.2]

theorem mergeCross_exact (xs ys : List Item) (hx : Ordered xs) (hy : Ordered ys) :
    mergeCross xs ys = crossCount xs ys :=
  mergeCrossFuel_exact _ xs ys (Nat.le_refl _) hx hy

example : mergeCross [(2, 1), (4, 2)] [(1, 3), (2, 4), (3, 5)] = 4 := by decide
example : mergeCross [(2, 7), (2, 8)] [(2, 9)] = 0 := by decide
example : mergeCross [(5, 1), (5, 2)] [(0, 3), (1, 4), (2, 5)] = 6 := by decide

end NoemaBridge.StableMerge
