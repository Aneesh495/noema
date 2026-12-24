"""Exact held-out rank oracle for bounded classification nonconformity."""
from fractions import Fraction
import math
import unittest

from noema.conformal_rank import bounded_conformal_threshold


class BoundedRankTests(unittest.TestCase):
    def test_insufficient_calibration_support_returns_full_set_threshold(self):
        for n in (0,1,4,9,18):
            with self.subTest(n=n):
                self.assertEqual(bounded_conformal_threshold([.1]*n,.05),1.)

    def test_exact_supported_order_statistic_matches_independent_ranks(self):
        for n in (9,19,39,99):
            scores = [i/(n+1) for i in range(n,0,-1)]
            for alpha in (Fraction(1,20),Fraction(1,10),Fraction(1,5)):
                k=math.ceil((n+1)*(1-alpha))
                expected=1. if k>n else k/(n+1)
                self.assertEqual(bounded_conformal_threshold(scores,float(alpha)),expected)

    def test_invalid_scores_and_alpha_rejected(self):
        for alpha in (0.,1.,float("nan")):
            with self.assertRaises(ValueError):
                bounded_conformal_threshold([.5],alpha)
        for score in (-.1,1.1,float("inf")):
            with self.assertRaises(ValueError):
                bounded_conformal_threshold([score],.1)
