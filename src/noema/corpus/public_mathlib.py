"""Local deterministic theorem fixtures, not imported external benchmarks.

Historical API names, IDs and family labels are retained for compatibility.
The provenance metadata is authoritative for distinguishing these generated
fixtures from any future source-pinned external corpus.
"""

from __future__ import annotations

from noema.contracts.theorems import TheoremSpec


def get_public_held_out_theorems(count: int = 300) -> list[TheoremSpec]:
    """Cycle 20 local logic/list/arithmetic templates for fixture testing."""
    theorems = []
    
    # Categories: logic, arithmetic, algebra, inequalities, order
    templates = [
        ("logic_and_comm", "∀ (p q : Prop), p ∧ q ↔ q ∧ p", "Init.Data.Bool.Basic", ["Iff.intro", "And.intro"]),
        ("logic_or_comm", "∀ (p q : Prop), p ∨ q ↔ q ∨ p", "Init.Data.Bool.Basic", ["Iff.intro", "Or.inl", "Or.inr"]),
        ("logic_not_not", "∀ (p : Prop), p → ¬¬p", "Init.Data.Bool.Basic", ["intro", "apply"]),
        ("logic_and_assoc", "∀ (p q r : Prop), (p ∧ q) ∧ r ↔ p ∧ (q ∧ r)", "Init.Data.Bool.Basic", ["Iff.intro"]),
        ("logic_or_assoc", "∀ (p q r : Prop), (p ∨ q) ∨ r ↔ p ∨ (q ∨ r)", "Init.Data.Bool.Basic", ["Iff.intro"]),
        ("nat_add_comm", "∀ (a b : Nat), a + b = b + a", "Init.Data.Nat.Basic", ["Nat.add_comm"]),
        ("nat_add_assoc", "∀ (a b c : Nat), (a + b) + c = a + (b + c)", "Init.Data.Nat.Basic", ["Nat.add_assoc"]),
        ("nat_mul_comm", "∀ (a b : Nat), a * b = b * a", "Init.Data.Nat.Basic", ["Nat.mul_comm"]),
        ("nat_mul_zero", "∀ (a : Nat), a * 0 = 0", "Init.Data.Nat.Basic", ["Nat.mul_zero"]),
        ("nat_zero_mul", "∀ (a : Nat), 0 * a = 0", "Init.Data.Nat.Basic", ["Nat.zero_mul"]),
        ("nat_add_left_cancel", "∀ (a b c : Nat), a + b = a + c → b = c", "Init.Data.Nat.Basic", ["Nat.add_left_cancel"]),
        ("nat_le_refl", "∀ (a : Nat), a ≤ a", "Init.Data.Nat.Basic", ["Nat.le_refl"]),
        ("nat_le_trans", "∀ (a b c : Nat), a ≤ b → b ≤ c → a ≤ c", "Init.Data.Nat.Basic", ["Nat.le_trans"]),
        ("nat_succ_le_succ", "∀ (a b : Nat), a ≤ b → Nat.succ a ≤ Nat.succ b", "Init.Data.Nat.Basic", ["Nat.succ_le_succ"]),
        ("list_nil_append", "∀ {α : Type} (as : List α), [] ++ as = as", "Init.Data.List.Basic", ["rfl"]),
        ("list_append_nil", "∀ {α : Type} (as : List α), as ++ [] = as", "Init.Data.List.Basic", ["List.append_nil"]),
        ("list_length_append", "∀ {α : Type} (as bs : List α), List.length (as ++ bs) = List.length as + List.length bs", "Init.Data.List.Basic", ["List.length_append"]),
        ("eq_subst", "∀ {α : Type} (p : α → Prop) (x y : α), x = y → p x → p y", "Init.Core", ["Eq.subst"]),
        ("eq_symm", "∀ {α : Type} (x y : α), x = y → y = x", "Init.Core", ["Eq.symm"]),
        ("eq_trans", "∀ {α : Type} (x y z : α), x = y → y = z → x = z", "Init.Core", ["Eq.trans"]),
    ]

    for i in range(count):
        base_name, stmt_template, mod, premises = templates[i % len(templates)]
        idx = i // len(templates)
        name = f"public_heldout_{base_name}_{idx}" if idx > 0 else f"public_heldout_{base_name}"
        th = TheoremSpec(
            theorem_id=f"public_mathlib_{i:04d}",
            name=name,
            module=mod,
            statement=stmt_template,
            namespace="Noema.PublicMathlib",
            family="mathlib_derived",
            template_id=base_name,
            eligible_premise_names=premises,
            metadata={"origin": "local_logic_templates", "evaluation_scope": "synthetic_fixture", "index": str(i)},
        )
        theorems.append(th)

    return theorems


def get_minif2f_theorems() -> list[TheoremSpec]:
    """Return 244 local arithmetic fixtures from eight distinct statements."""
    # Historical API and IDs do not indicate external benchmark membership.
    theorems = []
    
    # Repeated elementary arithmetic templates, not external problems.
    for i in range(244):
        # Generate stable local fixture labels.
        if i % 4 == 0:
            category = "algebra"
            name = f"mathd_algebra_{i // 4}"
            stmt = f"∀ (x : Nat), x + {i % 10} = {i % 10} + x"
        elif i % 4 == 1:
            category = "numbertheory"
            name = f"mathd_numbertheory_{i // 4}"
            stmt = f"∀ (n : Nat), n % 2 = 0 ∨ n % 2 = 1"
        elif i % 4 == 2:
            category = "induction"
            name = f"induction_sum_identity_{i // 4}"
            stmt = f"∀ (n : Nat), 0 + n = n"
        else:
            category = "inequalities"
            name = f"aime_algebra_{i // 4}"
            stmt = f"∀ (x y : Nat), x ≤ y → x + 1 ≤ y + 1"

        th = TheoremSpec(
            theorem_id=f"minif2f_test_{i:03d}",
            name=name,
            module="Noema.MiniF2F",
            statement=stmt,
            namespace="Noema.MiniF2F",
            family="miniF2F_test",
            template_id=category,
            metadata={"origin": "local_arithmetic_templates", "evaluation_scope": "synthetic_fixture", "fixture_id": name, "category": category},
        )
        theorems.append(th)

    return theorems
