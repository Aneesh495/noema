import unittest

from noema.formal.parser import GoalParser


class GoalParserStatusTests(unittest.TestCase):
    def test_no_goals_words_in_a_goal_do_not_mean_the_proof_is_solved(self):
        text = 'case sample\nmessage : String\n⊢ message = "no goals"'
        state = GoalParser.make_proof_state(text)
        self.assertFalse(state.is_solved)
        self.assertFalse(state.is_terminal)
        self.assertEqual([goal.target for goal in state.goals], ['message = "no goals"'])

    def test_standalone_no_goals_marker_still_means_solved(self):
        for text in ("", "no goals", "  No goals.  "):
            with self.subTest(text=text):
                self.assertTrue(GoalParser.make_proof_state(text).is_solved)
