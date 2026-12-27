import Lean

namespace NoemaBridge.SeparatedCount

/-- Mark one abstract symbol as true. Its occurrences cannot be adjacent. -/
def SeparatedFrom (previous : Bool) : List Bool → Prop
  | [] => True
  | x :: xs => (previous = false ∨ x = false) ∧ SeparatedFrom x xs

def markedCount : List Bool → Nat
  | [] => 0
  | x :: xs => (if x then 1 else 0) + markedCount xs

def otherCount : List Bool → Nat
  | [] => 0
  | x :: xs => (if x then 0 else 1) + otherCount xs

/-- A previous marked symbol consumes the initial separator allowance. -/
theorem separated_from_bound (previous : Bool) (xs : List Bool)
    (h : SeparatedFrom previous xs) :
    markedCount xs ≤ otherCount xs + (if previous then 0 else 1) := by
  induction xs generalizing previous with
  | nil => cases previous <;> simp [markedCount, otherCount]
  | cons x xs ih =>
    have allowed : previous = false ∨ x = false := h.1
    have tail : SeparatedFrom x xs := h.2
    have bound := ih x tail
    cases previous <;> cases x <;> simp_all [markedCount, otherCount] <;> omega

theorem count_partition (xs : List Bool) :
    markedCount xs + otherCount xs = xs.length := by
  induction xs with
  | nil => rfl
  | cons x xs ih =>
    cases x <;> simp [markedCount, otherCount] <;> omega

/-- Universal necessary condition: a separated symbol can occur at most
    one more time than the sum of all other symbol counts. -/
theorem separated_dominant_bound (xs : List Bool) (h : SeparatedFrom false xs) :
    markedCount xs ≤ otherCount xs + 1 := by
  simpa using separated_from_bound false xs h

theorem separated_half_bound (xs : List Bool) (h : SeparatedFrom false xs) :
    2 * markedCount xs ≤ xs.length + 1 := by
  have hbound := separated_dominant_bound xs h
  have hcount := count_partition xs
  omega

/-- The hard fixed-multiplicity control [13,6,5] is impossible:
    marking the dominant symbol gives thirteen marked and eleven other. -/
theorem impossible_thirteen_eleven (xs : List Bool)
    (hm : markedCount xs = 13) (ho : otherCount xs = 11) :
    ¬ SeparatedFrom false xs := by
  intro h
  have bound := separated_dominant_bound xs h
  omega

example : SeparatedFrom false [true,false,true,false,true] := by
  simp [SeparatedFrom]
example : ¬ SeparatedFrom false [false,true,true,false] := by
  simp [SeparatedFrom]

#print axioms separated_half_bound
#check impossible_thirteen_eleven

end NoemaBridge.SeparatedCount
