import NoemaBridge.Basic

namespace NoemaBridge.Order

structure PartialOrder (α : Type) where
  le : α → α → Prop
  le_refl : ∀ a : α, le a a
  le_trans : ∀ a b c : α, le a b → le b c → le a c
  le_antisymm : ∀ a b : α, le a b → le b a → a = b

structure SemilatticeInf (α : Type) extends PartialOrder α where
  inf : α → α → α
  inf_le_left : ∀ a b : α, le (inf a b) a
  inf_le_right : ∀ a b : α, le (inf a b) b
  le_inf : ∀ a b c : α, le c a → le c b → le c (inf a b)

namespace SemilatticeInf

variable {α : Type} (L : SemilatticeInf α)

theorem inf_comm (a b : α) : L.inf a b = L.inf b a := by
  apply L.le_antisymm
  · apply L.le_inf
    · exact L.inf_le_right a b
    · exact L.inf_le_left a b
  · apply L.le_inf
    · exact L.inf_le_right b a
    · exact L.inf_le_left b a

theorem inf_idemp (a : α) : L.inf a a = a := by
  apply L.le_antisymm
  · exact L.inf_le_left a a
  · apply L.le_inf
    · exact L.le_refl a
    · exact L.le_refl a

end SemilatticeInf

structure SemilatticeSup (α : Type) extends PartialOrder α where
  sup : α → α → α
  le_sup_left : ∀ a b : α, le a (sup a b)
  le_sup_right : ∀ a b : α, le b (sup a b)
  sup_le : ∀ a b c : α, le a c → le b c → le (sup a b) c

namespace SemilatticeSup

variable {α : Type} (L : SemilatticeSup α)

theorem sup_comm (a b : α) : L.sup a b = L.sup b a := by
  apply L.le_antisymm
  · apply L.sup_le
    · exact L.le_sup_right b a
    · exact L.le_sup_left b a
  · apply L.sup_le
    · exact L.le_sup_right a b
    · exact L.le_sup_left a b

theorem sup_idemp (a : α) : L.sup a a = a := by
  apply L.le_antisymm
  · apply L.sup_le
    · exact L.le_refl a
    · exact L.le_refl a
  · exact L.le_sup_left a a

end SemilatticeSup

def Monotone {α β : Type} (P : PartialOrder α) (Q : PartialOrder β) (f : α → β) : Prop :=
  ∀ a b : α, P.le a b → Q.le (f a) (f b)

theorem monotone_comp {α β γ : Type} {P : PartialOrder α} {Q : PartialOrder β} {R : PartialOrder γ}
    {f : α → β} {g : β → γ} (hf : Monotone P Q f) (hg : Monotone Q R g) :
    Monotone P R (fun x => g (f x)) := by
  intro a b hab
  exact hg (f a) (f b) (hf a b hab)

theorem monotone_id {α : Type} (P : PartialOrder α) : Monotone P P (fun x => x) := by
  intro a b hab
  exact hab

/-- A family whose distinct indices name mutually incomparable elements. -/
def IndexedAntichain {α ι : Type} (P : PartialOrder α) (a : ι → α) : Prop :=
  ∀ i j : ι, i ≠ j → ¬ P.le (a i) (a j) ∧ ¬ P.le (a j) (a i)

/-- Every equal-labeled fiber is a chain (a partition by chain labels). -/
def ChainLabels {α β : Type} (P : PartialOrder α) (label : α → β) : Prop :=
  ∀ x y : α, label x = label y → P.le x y ∨ P.le y x

/-- Each antichain element requires a distinct chain label. This is the
    injection underlying the finite antichain/chain-cover bound. -/
theorem antichain_chain_label_injective {α β ι : Type}
    (P : PartialOrder α) (a : ι → α) (label : α → β)
    (ha : IndexedAntichain P a) (hc : ChainLabels P label)
    (i j : ι) (h : label (a i) = label (a j)) : i = j := by
  apply Classical.byContradiction
  intro hij
  have hn := ha i j hij
  cases hc (a i) (a j) h with
  | inl hle => exact hn.1 hle
  | inr hle => exact hn.2 hle

/-- Restricting an indexed antichain along an injection preserves its
    incomparability witness, without assuming a total order. -/
theorem antichain_reindex {α ι κ : Type} (P : PartialOrder α)
    (a : ι → α) (f : κ → ι) (ha : IndexedAntichain P a)
    (hf : ∀ i j : κ, f i = f j → i = j) :
    IndexedAntichain P (fun i => a (f i)) := by
  intro i j hij
  apply ha (f i) (f j)
  intro h
  exact hij (hf i j h)

/-- Count the tail elements smaller than the head in a finite labeled list. -/
def smallerCount (a : Nat) : List Nat → Nat
  | [] => 0
  | b :: tail => (if b < a then 1 else 0) + smallerCount a tail

/-- Exact finite inversion count; no independence assumption on pairs. -/
def inversionCount : List Nat → Nat
  | [] => 0
  | a :: tail => smallerCount a tail + inversionCount tail

/-- Swapping two adjacent increasing head labels adds exactly one inversion.
    All cross-tail comparisons are unchanged, even if the tail has duplicates. -/
theorem increasingHeadSwap (a b : Nat) (tail : List Nat) (h : a < b) :
    inversionCount (b :: a :: tail) = inversionCount (a :: b :: tail) + 1 := by
  have hn : ¬ b < a := Nat.not_lt_of_ge (Nat.le_of_lt h)
  simp only [inversionCount, smallerCount, if_pos h, if_neg hn, Nat.zero_add]
  omega

/-- The operation reverses parity, so an oriented basis changes sign. -/
theorem increasingHeadSwapParity (a b : Nat) (tail : List Nat) (h : a < b) :
    inversionCount (b :: a :: tail) % 2 ≠ inversionCount (a :: b :: tail) % 2 := by
  rw [increasingHeadSwap a b tail h]
  omega

theorem inversionExample : inversionCount [3, 0, 2, 1] = 4 := by decide

end NoemaBridge.Order
