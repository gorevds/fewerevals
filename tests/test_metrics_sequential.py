"""Path enumeration, boundary checks and stream validation."""

import itertools
import json
import math
import unittest

from fewerevals.sequential import Monitor, decide


class SequentialTests(unittest.TestCase):
    def test_sprt_first_crossing_and_cap(self):
        wins = decide("sprt", [], [1] * 12 + [0] * 50)
        self.assertEqual(
            (wins["decision"], wins["pairs"], wins["unused"]), ("PASS", 12, 50)
        )
        self.assertAlmostEqual(wins["log_lr"], 12 * math.log(0.9 / 0.7))
        losses = decide("sprt", [1] * 10, [0] * 10, max_pairs=3)
        self.assertEqual((losses["decision"], losses["pairs"]), ("FAIL", 3))
        cap = decide("sprt", [], [0] * 20, max_pairs=2)
        self.assertEqual(cap["decision"], "INCONCLUSIVE")
        self.assertEqual(cap["reason"], "max_pairs")
        self.assertTrue(cap["stop"])
        self.assertEqual(cap["unused"], 18)
        pending = decide("sprt", [], [0] * 2)
        self.assertFalse(pending["stop"])
        self.assertEqual(pending["decision"], "INCONCLUSIVE")

    def test_paired_crossings_margin_and_ties(self):
        for bit, status in ((1, "PASS"), (0, "FAIL")):
            result = decide("paired", [1 - bit] * 20, [bit] * 20)
            self.assertEqual(result["pairs"], 10)
            self.assertEqual(result["decision"], status)
            self.assertEqual(result["delta"], 2 * bit - 1)
        tied = decide("paired", [1] * 80, [1] * 80, max_pairs=80)
        self.assertEqual(tied["log_e_pass"], 0.0)
        self.assertEqual(tied["log_e_fail"], 0.0)
        self.assertEqual(tied["decision"], "INCONCLUSIVE")
        safe = decide("paired", [0] * 80, [0] * 80, margin=0.25)
        self.assertEqual(safe["decision"], "PASS")
        self.assertAlmostEqual(safe["log_e_pass"], safe["pairs"] * math.log(1.1))
        mixed = decide("paired", [0, 0, 1, 0], [1, 0, 0, 1], margin=0.2, bet=0.4)
        scale = 0.4 / 1.2
        expected = math.prod(1 + scale * x for x in (1.2, 0.2, -0.8, 1.2))
        self.assertAlmostEqual(math.exp(mixed["log_e_pass"]), expected)

    def test_precision_inversion_and_straddling(self):
        high = decide("precision", [], [1] * 100)
        self.assertEqual(high["pairs"], 29)
        self.assertEqual(high["decision"], "PASS")
        lo, hi = high["interval"]
        self.assertEqual(hi, 1.0)
        self.assertAlmostEqual(lo, (0.05 / 30) ** (1 / 29), places=10)
        low = decide("precision", [], [0] * 100)
        self.assertEqual(low["decision"], "FAIL")
        self.assertAlmostEqual(low["interval"][1], 1 - lo)
        mixed = decide("precision", [], [1, 0] * 200, target=0.5)
        self.assertEqual(mixed["decision"], "INCONCLUSIVE")
        self.assertEqual(mixed["reason"], "precision")
        self.assertTrue(mixed["stop"])
        self.assertLessEqual(mixed["half_width"], 0.1)
        n, s = mixed["pairs"], mixed["successes"]
        for p in mixed["interval"]:
            likelihood = p**s * (1 - p) ** (n - s)
            e = 1 / ((n + 1) * math.comb(n, s) * likelihood)
            self.assertAlmostEqual(e, 1 / 0.05, places=7)
        limited = decide("precision", [], [1] * 100, max_pairs=28)
        self.assertEqual(limited["reason"], "max_pairs")
        self.assertEqual(limited["decision"], "INCONCLUSIVE")
        self.assertGreater(limited["half_width"], 0.1)

    def test_monitor_agrees_with_replay_and_locks_at_stop(self):
        for method in ("sprt", "paired", "precision"):
            monitor = Monitor(method)
            first = monitor.report()
            self.assertEqual(first["decision"], "INCONCLUSIVE")
            self.assertEqual(first["pairs"], 0)
            self.assertFalse(first["stop"])
            self.assertIsNone(first["accuracy"])
            first["parameters"].clear()
            if "interval" in first:
                first["interval"].clear()
            for n in range(1, 51):
                reading = monitor.add(0, 1)
                replay = decide(method, [0] * n, [1] * n)
                self.assertEqual(replay.pop("unused"), 0)
                self.assertEqual(reading, replay)
                json.dumps(reading, allow_nan=False)
                if reading["stop"]:
                    break
            self.assertTrue(reading["stop"])
            with self.assertRaises(ValueError):
                monitor.add(1, 0)
            self.assertEqual(monitor.report(), reading)

    def test_options_and_inputs(self):
        for kwargs in (
            {"method": "unknown"},
            {"method": "paired", "beta": 0.2},
            {"method": "paired", "bet": 1},
            {"method": "paired", "bet": float("nan")},
            {"method": "paired", "margin": -0.2},
            {"method": "paired", "margin": 1},
            {"method": "paired", "max_pairs": 0},
            {"method": "paired", "max_pairs": True},
            {"method": "sprt", "p_bad": 0.8, "p_good": 0.8},
            {"method": "sprt", "p_good": 1.0},
            {"method": "sprt", "alpha": 0},
            {"method": "sprt", "beta": float("inf")},
            {"method": "precision", "precision": 0},
            {"method": "precision", "precision": 0.5},
            {"method": "precision", "target": "0.5"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                decide(old=[], new=[], **kwargs)
        for method in ("paired", "sprt", "precision"):
            with self.assertRaises(ValueError):
                decide(method, [0], [0, 1])
            with self.assertRaises(ValueError):
                decide(method, [0, 0], [1, False], max_pairs=1)
        with self.assertRaises(ValueError):
            decide("paired", [], [1])
        monitor = Monitor("paired")
        with self.assertRaises(ValueError):
            monitor.add(None, 1)
        self.assertEqual(monitor.report()["pairs"], 0)
        self.assertEqual(Monitor("sprt").add(None, 1)["pairs"], 1)


class FiniteRiskTests(unittest.TestCase):
    def test_sprt_risk_over_all_binary_paths(self):
        for p in (0.15, 0.3, 0.7, 0.85):
            risk = 0.0
            false_decision = "PASS" if p <= 0.3 else "FAIL"
            for bits in itertools.product((0, 1), repeat=8):
                out = decide(
                    "sprt",
                    [],
                    bits,
                    alpha=0.2,
                    beta=0.1,
                    p_bad=0.3,
                    p_good=0.7,
                    max_pairs=8,
                )
                if out["decision"] == false_decision:
                    risk += p ** sum(bits) * (1 - p) ** (8 - sum(bits))
            self.assertGreater(risk, 0.0)
            self.assertLessEqual(risk, 0.2 if p <= 0.3 else 0.1)

    def test_paired_risk_on_margin_with_ties(self):
        # Gain, tie and loss probabilities 0.3, 0.2, 0.5 give E[D] = -0.2.
        support = [(0, 1, 0.3), (0, 0, 0.2), (1, 0, 0.5)]
        risks = {"PASS": 0.0, "FAIL": 0.0}
        for path in itertools.product(support, repeat=6):
            old, new, probs = zip(*path)
            out = decide(
                "paired", old, new, margin=0.2, bet=0.8, alpha=0.3, max_pairs=6
            )
            if out["decision"] in risks:
                risks[out["decision"]] += math.prod(probs)
        for risk in risks.values():
            self.assertGreater(risk, 0.0)
            self.assertLessEqual(risk, 0.3 / 2)

    def test_precision_simultaneous_coverage_over_all_prefixes(self):
        for p in (0.2, 0.5, 0.8):
            risk = 0.0
            for path in itertools.product((0, 1), repeat=7):
                monitor = Monitor("precision", alpha=0.2, precision=0.001)
                for bit in path:
                    lo, hi = monitor.add(None, bit)["interval"]
                    if not lo <= p <= hi:
                        risk += p ** sum(path) * (1 - p) ** (7 - sum(path))
                        break
            self.assertGreater(risk, 0.0)
            self.assertLessEqual(risk, 0.2)


if __name__ == "__main__":
    unittest.main()
