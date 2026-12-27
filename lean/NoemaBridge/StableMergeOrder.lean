import NoemaBridge.StableMerge

namespace NoemaBridge.StableMerge

/-- Lower bound and nondecreasing order of the keys, independent of labels. -/
def LowerBound (a : Nat) : List Item → Prop
  | [] => True
  | x :: xs => a ≤ x.1 ∧ LowerBound a xs

def Ordered : List Item → Prop
  | [] => True
  | x :: xs => LowerBound x.1 xs ∧ Ordered xs

theorem lowerBound_mono (a b : Nat) (xs : List Item) (hab : a ≤ b)
    (hx : LowerBound b xs) : LowerBound a xs := by
  induction xs with
  | nil => trivial
  | cons x xs ih =>
    exact ⟨Nat.le_trans hab hx.1, ih hx.2⟩

theorem lowerBound_append (a : Nat) (xs ys : List Item)
    (hx : LowerBound a xs) (hy : LowerBound a ys) :
    LowerBound a (xs ++ ys) := by
  induction xs with
  | nil => exact hy
  | cons x xs ih => exact ⟨hx.1, ih hx.2⟩

theorem mergeFuel_lowerBound (a : Nat) (fuel : Nat) (xs ys : List Item)
    (hx : LowerBound a xs) (hy : LowerBound a ys) :
    LowerBound a (mergeFuel fuel xs ys) := by
  induction fuel generalizing xs ys with
  | zero => exact lowerBound_append a xs ys hx hy
  | succ k ih =>
    cases xs with
    | nil => exact hy
    | cons x xs =>
      cases ys with
      | nil => exact hx
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · simp only [mergeFuel, if_pos h, LowerBound]
          exact ⟨hx.1, ih xs (y :: ys) hx.2 hy⟩
        · simp only [mergeFuel, if_neg h, LowerBound]
          exact ⟨hy.1, ih (x :: xs) ys hx hy.2⟩

/-- Sufficient fuel makes the merge of two ordered lists ordered. The zero
    fuel concatenation is deliberately not claimed ordered for arbitrary inputs. -/
theorem mergeFuel_ordered (fuel : Nat) (xs ys : List Item)
    (hf : xs.length + ys.length ≤ fuel) (hx : Ordered xs) (hy : Ordered ys) :
    Ordered (mergeFuel fuel xs ys) := by
  induction fuel generalizing xs ys with
  | zero =>
    cases xs with
    | nil => exact hy
    | cons x xs =>
      simp only [List.length_cons] at hf
      omega
  | succ k ih =>
    cases xs with
    | nil => exact hy
    | cons x xs =>
      cases ys with
      | nil => exact hx
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · have hf' : xs.length + (y :: ys).length ≤ k := by
            simp only [List.length_cons] at hf ⊢
            omega
          have lowerY : LowerBound x.1 (y :: ys) :=
            ⟨h, lowerBound_mono x.1 y.1 ys h hy.1⟩
          simp only [mergeFuel, if_pos h, Ordered]
          exact ⟨mergeFuel_lowerBound x.1 k xs (y :: ys) hx.1 lowerY,
                 ih xs (y :: ys) hf' hx.2 hy⟩
        · have hle : y.1 ≤ x.1 := by omega
          have hf' : (x :: xs).length + ys.length ≤ k := by
            simp only [List.length_cons] at hf ⊢
            omega
          have lowerX : LowerBound y.1 (x :: xs) :=
            ⟨hle, lowerBound_mono y.1 x.1 xs hle hx.1⟩
          simp only [mergeFuel, if_neg h, Ordered]
          exact ⟨mergeFuel_lowerBound y.1 k (x :: xs) ys lowerX hy.1,
                 ih (x :: xs) ys hf' hx hy.2⟩

theorem merge_ordered (xs ys : List Item) (hx : Ordered xs) (hy : Ordered ys) :
    Ordered (merge xs ys) :=
  mergeFuel_ordered _ xs ys (Nat.le_refl _) hx hy

/-- Preserve all labels in the fibre of an exact key. -/
def fiber (key : Nat) : List Item → List Item
  | [] => []
  | x :: xs => if x.1 = key then x :: fiber key xs else fiber key xs

theorem fiber_append (key : Nat) (xs ys : List Item) :
    fiber key (xs ++ ys) = fiber key xs ++ fiber key ys := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    change (if x.1 = key then x :: fiber key (xs ++ ys) else fiber key (xs ++ ys)) =
      (if x.1 = key then x :: fiber key xs else fiber key xs) ++ fiber key ys
    rw [ih]
    by_cases h : x.1 = key <;> simp [h]

theorem fiber_empty_of_lower (key bound : Nat) (xs : List Item)
    (hk : key < bound) (hx : LowerBound bound xs) : fiber key xs = [] := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    have hne : x.1 ≠ key := by
      have hle := hx.1
      omega
    simp only [fiber, if_neg hne]
    exact ih hx.2

/-- Equal-key projection is exactly the left fibre followed by the right
    fibre. This proves global stable label order, including duplicates and
    ties between lists, for ordered inputs and even for insufficient fuel. -/
theorem mergeFuel_fiber (key fuel : Nat) (xs ys : List Item)
    (hx : Ordered xs) (hy : Ordered ys) :
    fiber key (mergeFuel fuel xs ys) = fiber key xs ++ fiber key ys := by
  induction fuel generalizing xs ys with
  | zero => exact fiber_append key xs ys
  | succ k ih =>
    cases xs with
    | nil => rfl
    | cons x xs =>
      cases ys with
      | nil => simp [mergeFuel, fiber]
      | cons y ys =>
        by_cases h : x.1 ≤ y.1
        · simp only [mergeFuel, if_pos h]
          change (if x.1 = key then x :: fiber key (mergeFuel k xs (y :: ys))
                   else fiber key (mergeFuel k xs (y :: ys))) =
            (if x.1 = key then x :: fiber key xs else fiber key xs) ++ fiber key (y :: ys)
          rw [ih xs (y :: ys) hx.2 hy]
          by_cases heq : x.1 = key <;> simp [heq]
        · simp only [mergeFuel, if_neg h]
          change (if y.1 = key then y :: fiber key (mergeFuel k (x :: xs) ys)
                   else fiber key (mergeFuel k (x :: xs) ys)) =
            fiber key (x :: xs) ++ (if y.1 = key then y :: fiber key ys else fiber key ys)
          rw [ih (x :: xs) ys hx hy.2]
          by_cases heq : y.1 = key
          · have hkey : key < x.1 := by omega
            have hleft : fiber key (x :: xs) = [] :=
              fiber_empty_of_lower key x.1 (x :: xs) hkey ⟨Nat.le_refl _, hx.1⟩
            simp [heq, hleft]
          · simp [heq]

theorem merge_fiber (key : Nat) (xs ys : List Item) (hx : Ordered xs) (hy : Ordered ys) :
    fiber key (merge xs ys) = fiber key xs ++ fiber key ys :=
  mergeFuel_fiber key _ xs ys hx hy

example : fiber 2 (merge [(1, 11), (2, 12), (2, 13)] [(2, 21), (2, 22), (3, 23)]) =
    [(2, 12), (2, 13), (2, 21), (2, 22)] := by decide

end NoemaBridge.StableMerge
