"""Regression coverage for Lean's named and anonymous goal blocks."""
import unittest

from noema.formal.parser import GoalParser


class MultipleGoalTests(unittest.TestCase):
    def test_anonymous_goals_keep_their_own_contexts(self):
        text = "2 goals\nh : P\n⊢ Q\n\nh : R\n⊢ S"
        goals = GoalParser.parse_goals(text)
        self.assertEqual([goal.target for goal in goals], ["Q", "S"])
        self.assertEqual([[hyp.type_str for hyp in goal.hypotheses] for goal in goals],
                         [["P"], ["R"]])
        self.assertEqual(len({goal.goal_id for goal in goals}), 2)

    def test_count_header_does_not_create_extra_named_goal(self):
        text = "2 goals\ncase left\nh : P\n⊢ Q\n\ncase right\nh : R\n⊢ S"
        goals = GoalParser.parse_goals(text)
        self.assertEqual([goal.target for goal in goals], ["Q", "S"])

    def test_multiple_targets_without_hypotheses(self):
        goals = GoalParser.parse_goals("2 goals\n⊢ P\n\n⊢ Q")
        self.assertEqual([goal.target for goal in goals], ["P", "Q"])
        self.assertTrue(all(not goal.hypotheses for goal in goals))

    def test_blank_lines_in_wrapped_target_are_not_new_goals(self):
        goals = GoalParser.parse_goals("h : P\n⊢ f x\n\n  = g x")
        self.assertEqual(len(goals), 1)
        self.assertEqual(goals[0].target, "f x = g x")

    def test_consecutive_named_goals_need_no_blank_separator(self):
        goals = GoalParser.parse_goals("case first\n⊢ P\ncase second\n⊢ Q")
        self.assertEqual([goal.target for goal in goals], ["P", "Q"])

    def test_wrapped_context_and_let_values_are_not_truncated(self):
        text = "h : P\n  ∧ Q\nn : Nat :=\n  1 + 2\n⊢ R"
        goal = GoalParser.parse_goals(text)[0]
        self.assertEqual([(h.name, h.type_str, h.val_str) for h in goal.hypotheses],
                         [("h", "P ∧ Q", None), ("n", "Nat", "1 + 2")])
        self.assertEqual(goal.target, "R")
        self.assertTrue(goal.hypotheses[1].is_let_binding)
        different = GoalParser.parse_goals(text.replace("∧ Q", "∧ S"))[0]
        self.assertNotEqual(goal.goal_hash(), different.goal_hash())
