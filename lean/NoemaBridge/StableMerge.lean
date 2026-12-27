import NoemaBridge.Order

namespace NoemaBridge.StableMerge

/-- Keys carry independent labels so equal keys remain distinguishable. -/
abbrev Item := Nat × Nat

/-- A finite merge with explicit structural fuel. When fuel is exhausted the
    residual lists are appended, preserving their contents even for an
    insufficient budget. The public entry point supplies the total length. -/
def mergeFuel : Nat → List Item → List Item → List Item
  | 0, xs, ys => xs ++ ys
  | Nat.succ _, [], ys => ys
  | Nat.succ _, x :: xs, [] => x :: xs
  | Nat.succ k, x :: xs, y :: ys =>
      if x.1 ≤ y.1 then x :: mergeFuel k xs (y :: ys)
      else y :: mergeFuel k (x :: xs) ys

def merge (xs ys : List Item) : List Item :=
  mergeFuel (xs.length + ys.length) xs ys

def occurrences (a : Item) : List Item → Nat
  | [] => 0
  | x :: xs => (if x = a then 1 else 0) + occurrences a xs

theorem occurrences_append (a : Item) (xs ys : List Item) :
    occurrences a (xs ++ ys) = occurrences a xs + occurrences a ys := by
  induction xs with
  | nil => simp [occurrences]
  | cons x xs ih =>
    change (if x = a then 1 else 0) + occurrences a (xs ++ ys) =
      ((if x = a then 1 else 0) + occurrences a xs) + occurrences a ys
    rw [ih] <;> omega

/-- Exact length conservation for every fuel budget, including zero. -/
theorem mergeFuel_length (fuel : Nat) (xs ys : List Item) :
    (mergeFuel fuel xs ys).length = xs.length + ys.length := by
  induction fuel generalizing xs ys with
  | zero => simp [mergeFuel]
  | succ k ih =>
    cases xs with
    | nil => simp [mergeFuel]
    | cons x xs =>
      cases ys with
      | nil => simp [mergeFuel]
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · simp [mergeFuel, h, ih] <;> omega
        · simp [mergeFuel, h, ih] <;> omega

/-- The complete item, not just its key, has conserved multiplicity. -/
theorem mergeFuel_occurrences (a : Item) (fuel : Nat) (xs ys : List Item) :
    occurrences a (mergeFuel fuel xs ys) =
      occurrences a xs + occurrences a ys := by
  induction fuel generalizing xs ys with
  | zero => simp only [mergeFuel, occurrences_append]
  | succ k ih =>
    cases xs with
    | nil => simp [mergeFuel, occurrences]
    | cons x xs =>
      cases ys with
      | nil => simp [mergeFuel, occurrences]
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · simp [mergeFuel, h, occurrences, ih] <;> omega
        · simp [mergeFuel, h, occurrences, ih] <;> omega

theorem merge_length (xs ys : List Item) :
    (merge xs ys).length = xs.length + ys.length :=
  mergeFuel_length _ xs ys

theorem merge_occurrences (a : Item) (xs ys : List Item) :
    occurrences a (merge xs ys) = occurrences a xs + occurrences a ys :=
  mergeFuel_occurrences a _ xs ys

/-- Equal keys select the left head, regardless of the independent labels. -/
theorem equal_head_left (k : Nat) (x y : Item) (xs ys : List Item)
    (h : x.1 = y.1) :
    mergeFuel (Nat.succ k) (x :: xs) (y :: ys) = x :: mergeFuel k xs (y :: ys) := by
  have hle : x.1 ≤ y.1 := by omega
  simp [mergeFuel, hle]

example : merge [(1, 11), (2, 12), (2, 13)] [(2, 21), (2, 22), (3, 23)] =
    [(1, 11), (2, 12), (2, 13), (2, 21), (2, 22), (3, 23)] := by decide

example : merge [(2, 1), (4, 2)] [(1, 3), (2, 4), (3, 5)] =
    [(1, 3), (2, 1), (2, 4), (3, 5), (4, 2)] := by decide

example : occurrences (2, 7) (merge [(2, 7), (2, 7)] [(2, 7)]) = 3 := by decide

example : mergeFuel 0 [(4, 2)] [(1, 3)] = [(4, 2), (1, 3)] := by decide

end NoemaBridge.StableMerge
