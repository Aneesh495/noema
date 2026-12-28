import unittest
from noema.contracts.theorems import TheoremSpec

from noema.evaluation.generalization import ProofHorizonExtrapolator, CombinatorialTransferEvaluator


class HorizonInputSupportTests(unittest.TestCase):
    def test_empty_or_invalid_horizon_does_not_become_zero_accuracy(self):
        for depths in ([], [0], [-1], [True], [2.0], [2, 2]):
            with self.subTest(depths=depths):
                with self.assertRaises(ValueError):
                    ProofHorizonExtrapolator(None, depths)
        evaluator = ProofHorizonExtrapolator(None, [2, 3])
        for count in (0, -1, True, 2.0):
            with self.subTest(count=count):
                with self.assertRaises(ValueError):
                    evaluator.evaluate_depth_scaling(lambda t: (True, 1, 1.0), count)
        for depth in (0, -1, True, 2.0):
            with self.subTest(depth=depth):
                with self.assertRaises(ValueError):
                    evaluator.generate_depth_chain_theorem(depth)
        with self.assertRaises(ValueError):
            CombinatorialTransferEvaluator([], []).evaluate_transfer(lambda t: True)

    def test_reordering_depths_preserves_per_depth_results(self):
        def prover(t):
            d = int(t.parameters["depth"])
            return d % 2 == 0, d, d / 10
        first = ProofHorizonExtrapolator(None, [2, 3]).evaluate_depth_scaling(prover, 4)
        second = ProofHorizonExtrapolator(None, [3, 2]).evaluate_depth_scaling(prover, 4)
        self.assertEqual(first, second[::-1])
        self.assertEqual([p.num_problems for p in first], [4, 4])

    def test_reject_invalid_prover_measurements(self):
        evaluator = ProofHorizonExtrapolator(None, [2])
        for sample in (("false", 1, 0.1), (True, -1, 0.1), (True, True, 0.1),
                       (True, 1.5, 0.1), (True, 1, float("nan")),
                       (True, 1, float("inf")), (True, 1, -0.1), (True, 1, True)):
            with self.subTest(sample=sample):
                with self.assertRaises(ValueError):
                    evaluator.evaluate_depth_scaling(lambda t: sample, 1)

    def test_transfer_refuses_overlapping_domains_and_truthy_nonboolean(self):
        same = TheoremSpec(theorem_id="train", name="a", module="Init.Core",
                           statement="P → P", family="train")
        alias = TheoremSpec(theorem_id="eval", name="b", module="Init.Core",
                            statement="P → P", family="eval")
        distinct = TheoremSpec(theorem_id="eval2", name="c", module="Init.Core",
                               statement="Q ∧ R → Q", family="eval")
        calls = []
        with self.assertRaises(ValueError):
            CombinatorialTransferEvaluator([same], [alias]).evaluate_transfer(
                lambda t: calls.append(t) or True)
        self.assertEqual(calls, [])
        with self.assertRaises(ValueError):
            CombinatorialTransferEvaluator([same], [distinct]).evaluate_transfer(lambda t: "false")
