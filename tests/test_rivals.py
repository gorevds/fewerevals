"""Optional package integration and synthetic decision comparisons."""

import importlib.util
import json
from pathlib import Path
import runpy
import unittest

from fewerevals.connectors import agentassay, reliagate
from fewerevals.metrics import compare
from fewerevals.sequential import decide


HAS_AGENTASSAY = importlib.util.find_spec("agentassay") is not None
HAS_RELIAGATE = importlib.util.find_spec("reliagate") is not None


def records(task, old, new):
    return [
        {"task": task, "id": f"slot-{i}", "old": a, "candidate": b}
        for i, (a, b) in enumerate(zip(old, new))
    ]


class BridgeValidationTests(unittest.TestCase):
    def test_bad_rosters_fail_before_import(self):
        row = records("a", [1], [1])[0]
        for bridge in (agentassay, reliagate):
            for bad in (
                [],
                [row, row],
                [dict(row, candidate=None)],
                [dict(row, candidate=True)],
            ):
                with self.assertRaises(ValueError):
                    bridge.evaluate(bad)
            with self.assertRaises(ValueError):
                bridge.evaluate([row], alpha=0)
        for kwargs in ({"p_bad": 0.9}, {"alpha": 0.9, "beta": 0.1}, {"max_pairs": 0}):
            with self.assertRaises(ValueError):
                agentassay.evaluate([row], **kwargs)
        for kwargs in ({"k": 2}, {"max_regression": 1.1}):
            with self.assertRaises(ValueError):
                reliagate.evaluate([row], **kwargs)
        with self.assertRaises(ValueError):
            reliagate.evaluate([dict(row, old=None)])


@unittest.skipUnless(HAS_AGENTASSAY, "requires optional agentassay")
class NativeAgentAssayTests(unittest.TestCase):
    def test_native_decision_mapping_and_limits(self):
        rows = records("wins", [0] * 40, [1] * 40) + records(
            "losses", [1] * 40, [0] * 40
        )
        report = agentassay.evaluate(rows)
        self.assertEqual(report["decision"], "FAIL")
        self.assertEqual(report["regressions"], ["losses"])
        self.assertEqual(report["tasks"]["wins"]["native"]["decision"], "accept_h0")
        self.assertEqual(report["tasks"]["losses"]["native"]["decision"], "accept_h1")
        self.assertEqual(report["alpha_per_task"], 0.025)
        self.assertTrue(report["complete"])
        self.assertLess(report["calls"], len(rows))
        json.dumps(report, allow_nan=False)
        limited = agentassay.evaluate(rows, max_pairs=1)
        self.assertEqual(limited["calls"], 2)
        self.assertEqual(limited["decision"], "INCONCLUSIVE")
        self.assertEqual(limited["tasks"]["wins"]["native"]["decision"], "continue")
        self.assertFalse(limited["complete"])

    def test_wald_and_reciprocal_boundaries_differ(self):
        # The likelihood ratio after two passes is 9.61, between 9 and 10.
        options = dict(alpha=0.1, beta=0.1, p_bad=0.3, p_good=0.93)
        native = agentassay.evaluate(records("task", [1, 1], [1, 1]), **options)
        direct = decide("sprt", [], [1, 1], max_pairs=2, **options)
        self.assertEqual(native["decision"], "PASS")
        self.assertEqual(direct["decision"], "INCONCLUSIVE")


@unittest.skipUnless(HAS_RELIAGATE, "requires optional reliagate")
class NativeReliagateTests(unittest.TestCase):
    def test_native_reliability_metrics(self):
        old = {"x": [1, 0, 0], "y": [1, 1, 1, 1]}
        new = {"x": [0, 0, 0], "y": [1, 0, 1, 1]}
        table = records("x", old["x"], new["x"]) + records("y", old["y"], new["y"])
        for k in (1, 2, 3):
            native = reliagate.evaluate(table, k=k)
            ours = compare(old, new, k=k)
            for side in ("old", "new"):
                for key in ("pass_at_k", "pass_power_k"):
                    self.assertAlmostEqual(native[side][key], ours[side][key])
            json.dumps(native, allow_nan=False)
            self.assertEqual(native["decision"], "INCONCLUSIVE")
            self.assertEqual(native["native"]["exit_code"], 4)

    def test_native_gate_all_successes(self):
        rows = [r for i in range(8) for r in records(str(i), [1, 1], [1, 0])]
        report = reliagate.evaluate(rows)
        self.assertEqual(report["decision"], "FAIL")
        self.assertEqual(report["native"]["exit_code"], 2)
        self.assertAlmostEqual(report["native"]["comparison"]["p_value"], 2 / 256)
        same = reliagate.evaluate([dict(row, candidate=1) for row in rows])
        self.assertEqual(same["decision"], "PASS")
        self.assertEqual(same["native"]["exit_code"], 0)


@unittest.skipUnless(
    HAS_AGENTASSAY and HAS_RELIAGATE, "requires both comparison packages"
)
class BenchmarkTests(unittest.TestCase):
    def test_distinct_objectives(self):
        path = Path(__file__).resolve().parents[1] / "benchmarks" / "competitors.py"
        replay = runpy.run_path(str(path))["replay"]
        local = replay("localized", 20261230)
        broad = replay("widespread", 20261230)
        self.assertEqual(local["reliagate"]["decision"], "PASS")
        self.assertEqual(local["fewerevals_exact"]["regressions"], ["T09", "T10"])
        self.assertEqual(local["fewerevals_fixed"]["decision"], "FAIL")
        self.assertEqual(broad["reliagate"]["decision"], "FAIL")
        self.assertEqual(broad["fewerevals_exact"]["regressions"], [])
        self.assertEqual(broad["fewerevals_fixed"]["decision"], "INCONCLUSIVE")
        for record in (local, broad):
            self.assertAlmostEqual(
                record["fewerevals_consistency_p"], record["reliagate"]["p_value"]
            )
            self.assertLess(record["fewerevals_exact"]["calls"], 600)
            self.assertLess(record["fewerevals_adaptive"]["calls"], 600)
            self.assertEqual(record["fewerevals_full"]["calls"], 600)


if __name__ == "__main__":
    unittest.main()
