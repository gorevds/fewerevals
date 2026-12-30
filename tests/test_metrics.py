"""Finite checks for fixed-sample summaries and the family decision."""

import itertools
import json
import math
import unittest

from fewerevals.metrics import (
    compare,
    holm,
    mcnemar,
    pass_at_k,
    pass_power_k,
    resource_ratio,
    wilson,
)


class ReliabilityTests(unittest.TestCase):
    def test_subsets_by_enumeration(self):
        for n in range(1, 8):
            for c in range(n + 1):
                values = [1] * c + [0] * (n - c)
                for k in range(1, n + 1):
                    subsets = list(itertools.combinations(values, k))
                    self.assertEqual(
                        pass_at_k(n, c, k), sum(map(any, subsets)) / len(subsets)
                    )
                    self.assertEqual(
                        pass_power_k(n, c, k), sum(map(all, subsets)) / len(subsets)
                    )

    def test_wilson(self):
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2365930905)
        self.assertAlmostEqual(hi, 1 - lo)
        self.assertEqual(wilson(0, 10)[0], 0.0)
        self.assertEqual(wilson(10, 10)[1], 1.0)
        self.assertAlmostEqual(wilson(0, 10)[1], 0.2775327999)
        self.assertLess(wilson(2, 4, 0.01)[0], wilson(2, 4)[0])

    def test_count_validation(self):
        bad = (
            (0, 0, 1),
            (2, -1, 1),
            (1, 2, 1),
            (2, 1, 3),
            (2, 1, 0),
            (2, True, 1),
            (2.0, 1, 1),
            (2, 1, False),
        )
        for args in bad:
            for fn in (pass_at_k, pass_power_k):
                with self.subTest(fn=fn, args=args), self.assertRaises(ValueError):
                    fn(*args)
        for level in (0, 1, -0.5, 2, float("nan"), True, "0.05", 5e-324):
            with self.assertRaises(ValueError):
                wilson(1, 2, level)

    def test_resource_units(self):
        self.assertEqual(
            resource_ratio([1, 3], [0, 1]),
            {"old": 4.0, "new": 1.0, "ratio": 0.25, "delta": -3.0},
        )
        self.assertIsNone(resource_ratio([0], [1])["ratio"])
        for bad in (None, {}, [1, 2], [True], [-1], [float("inf")], ["1"]):
            with self.assertRaises(ValueError):
                resource_ratio([1], bad)
        with self.assertRaises(ValueError):
            resource_ratio([5e-324], [1e300])
        with self.assertRaises(ValueError):
            resource_ratio([1, 2], [1e308, 1e308])


class MatchedTests(unittest.TestCase):
    def test_mcnemar_by_enumeration_including_ties(self):
        for d in range(9):
            counts = list(map(sum, itertools.product((0, 1), repeat=d)))
            for losses in range(d + 1):
                old = [1] * losses + [0] * (d - losses)
                new = [1 - x for x in old]
                record = mcnemar(old + [1, 0], new + [1, 0])
                left = sum(x <= losses for x in counts) / len(counts)
                right = sum(x >= losses for x in counts) / len(counts)
                self.assertEqual(record["p_regression"], right)
                self.assertEqual(record["p_improvement"], left)
                self.assertEqual(record["p_two_sided"], min(1, 2 * min(left, right)))
                self.assertEqual(record["ties"], 2)
                self.assertEqual(record["delta"], (d - 2 * losses) / (d + 2))

    def test_tiny_p_value_never_prints_zero(self):
        record = mcnemar([1] * 1100, [0] * 1100)
        self.assertEqual(record["p_regression"], math.ulp(0.0))

    def test_holm_step_down_ties_and_clipping(self):
        adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.02})
        self.assertEqual(adjusted, {"a": 0.03, "b": 0.04, "c": 0.04})
        self.assertEqual(
            holm({"x": 0.5, "y": 0.5, "z": 0.0}), {"x": 1.0, "y": 1.0, "z": 0.0}
        )
        self.assertEqual(holm({"a": 0.02, "b": 0.021}), {"a": 0.04, "b": 0.04})
        for bad in ({}, {"a": float("nan")}, {"a": -1e-3}, {"a": True}, {"a": 1.1}):
            with self.assertRaises(ValueError):
                holm(bad)

    def test_gate_compares_both_directions_in_one_family(self):
        for n, outcome in ((6, "INCONCLUSIVE"), (7, "FAIL")):
            old = {"lost": [1] * n, "gained": [0] * n}
            new = {"lost": [0] * n, "gained": [1] * n}
            result = compare(old, new)
            self.assertEqual(result["hypotheses"], 4)
            self.assertEqual(result["decision"], outcome)
            self.assertEqual(result["delta"], 0)
            self.assertEqual(result["tasks"]["lost"]["holm_regression"], 4 * 2**-n)
            if n == 7:
                self.assertEqual(result["regressions"], ["lost"])
                self.assertEqual(result["improvements"], ["gained"])
            else:
                self.assertEqual(result["regressions"], [])
                self.assertEqual(result["improvements"], [])

    def test_gate_does_not_pass_for_absence_of_evidence(self):
        old = {"a": [0] * 10, "b": [0] * 9}
        new = {"a": [1] * 10, "b": [1] * 9}
        self.assertEqual(compare(old, new)["decision"], "PASS")
        self.assertEqual(compare(old, old)["decision"], "INCONCLUSIVE")
        new["a"] = [0] * 10
        self.assertEqual(compare(old, new)["decision"], "INCONCLUSIVE")
        self.assertEqual(compare(new, old)["decision"], "FAIL")

    def test_macro_micro_and_paired_bootstrap(self):
        old = {"a": [0, 0], "b": [1] * 10}
        new = {"a": [1, 1], "b": [0] * 10}
        report = compare(old, new, k=2, seed=7, bootstrap=200)
        self.assertEqual(report["old"]["micro_accuracy"], 10 / 12)
        self.assertEqual(report["old"]["accuracy"], 0.5)
        self.assertEqual(report["new"]["pass_power_k"], 0.5)
        self.assertEqual(report["delta"], 0.0)
        self.assertEqual(report["bootstrap"]["interval"], [-1.0, 1.0])
        reverse = dict(reversed(list(old.items())))
        self.assertEqual(report, compare(reverse, new, k=2, seed=7, bootstrap=200))
        identical = compare(old, old, bootstrap=100)
        self.assertEqual(identical["bootstrap"]["interval"], [0.0, 0.0])
        self.assertIsNone(compare(old, old)["bootstrap"])
        json.dumps(report, allow_nan=False)

    def test_complete_pairs_required(self):
        good = {"a": [0, 1]}
        bad = (
            {},
            {"b": [0, 1]},
            {"a": []},
            {"a": [0]},
            {"a": [True, 1]},
            {"a": [1.0, 1]},
            {"a": [2, 1]},
            {"a": [None, 1]},
            {"a": "01"},
        )
        for table in bad:
            with self.assertRaises(ValueError):
                compare(good, table)
            with self.assertRaises(ValueError):
                compare(table, good)
        for args in (
            {"k": 3},
            {"k": False},
            {"alpha": 0},
            {"bootstrap": 2},
            {"bootstrap": -1},
            {"seed": "0"},
        ):
            with self.assertRaises(ValueError):
                compare(good, good, **args)
        for invalid in ("", " ", " padded", "task\n1", 0, None):
            with self.assertRaises(ValueError):
                compare({invalid: [0]}, {invalid: [0]})


if __name__ == "__main__":
    unittest.main()
