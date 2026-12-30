"""Rebuild the public demo with python3 -B demo/generate.py. No network access."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from fewerevals import __version__, demo, run
from fewerevals.runtime import EXACT

DROPS = (1, 5, 10, 15, 20)
DISCOUNTS = (0, 25, 50, 75)
RULES = ("full", "adaptive", "static", "minimax", "one-look")
OPTIONS = dict(mode="repeated", seed=7, orders=5)
BETA = 0.01


def generate():
    data = demo()
    bank = {}
    for row in data:
        entry = bank.setdefault(row["task"], dict(old=0, candidate=0, trials=0))
        entry["old"] += row["old"]
        entry["candidate"] += row["candidate"]
        entry["trials"] += 1
    assert len(bank) == 42 and all(t["trials"] == t["old"] == 50 for t in bank.values())
    scenarios = {}
    for drop in DROPS:
        truth = {key for key, t in bank.items() if t["old"] - t["candidate"] >= drop}
        for discount in DISCOUNTS:
            rules = {}
            scenarios[f"{drop}/{discount}"] = rules
            for rule in RULES:
                result = run(data, rule=rule, drop=drop, first_rate=1-discount/100,
                             beta=None if rule in EXACT else BETA, **OPTIONS)
                found = set(result["regressions"])
                assert result["complete"] and not result["new_requests"]
                assert found <= truth and (found == truth or rule not in EXACT)
                assert result["rounds"] <= OPTIONS["orders"]
                assert sum(result["waves"]) == result["calls"]
                assert result["flat_units"] == result["calls"] - result["waves"][0]*discount/100
                audit = {k: result[k] for k in ("decision", "calls", "waves", "flat_units", "regressions")}
                audit["missed"] = sorted(truth - found)
                audit["excluded"] = [k for k, t in result["tasks"].items() if t["status"] == "EXCLUDED"]
                audit["observed"] = [[result["tasks"][key][k] for k in ("observed", "failures")] for key in bank]
                rules[rule] = audit
    default = scenarios["15/50"]
    assert default["adaptive"]["calls"] == 1666
    assert default["adaptive"]["flat_units"] == 910 and default["full"]["flat_units"] == 1050
    assert default["adaptive"]["regressions"] == ["case-41", "case-42"]
    return dict(version=__version__, **OPTIONS, beta=BETA, bank=bank, scenarios=scenarios)


if __name__ == "__main__":
    output = json.dumps(generate(), separators=(",", ":"), allow_nan=False)
    (HERE / "data.js").write_text(f"const replay = {output};\n", encoding="utf-8")
