"""Rebuild the public demo and standalone Demo.html with python3 -B demo/generate.py."""
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from fewerevals import __version__, demo, run
from fewerevals.runtime import EXACT

DROPS = (1, 5, 10, 15, 20)
DISCOUNTS = (0, 25, 50, 75)
UNCAPPED = ("fixed", "hochberg", "cal-hochberg", "pooled", "cal-pooled")
RULES = ("full", "adaptive", "static", "minimax", "one-look") + UNCAPPED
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
                if rule not in UNCAPPED:
                    assert result["rounds"] <= OPTIONS["orders"]
                assert result["rounds"] == len(result["waves"])
                assert sum(result["waves"]) == result["calls"]
                assert result["flat_units"] == result["calls"] - result["waves"][0]*discount/100
                audit = {k: result[k] for k in ("decision", "calls", "waves", "flat_units", "regressions")}
                audit["missed"] = sorted(truth - found)
                audit["excluded"] = [k for k, t in result["tasks"].items() if t["status"] == "EXCLUDED"]
                audit["observed"] = [[result["tasks"][key][k] for k in ("observed", "failures")] for key in bank]
                assert sum(n for n, _ in audit["observed"]) == audit["calls"]
                rules[rule] = audit
            for key, base in (("pooled", "hochberg"), ("pooled", "fixed"), ("cal-pooled", "cal-hochberg")):
                # On the same order, every pooled prefix fits inside its comparator.
                assert all(a[0] <= b[0] for a, b in zip(rules[key]["observed"], rules[base]["observed"]))
            # All tasks in this example share a trial count and a failure threshold.
            assert rules["pooled"] == rules["cal-pooled"] == rules["cal-hochberg"]
    default = scenarios["15/50"]
    assert default["adaptive"]["calls"] == 1666
    assert default["adaptive"]["flat_units"] == 910 and default["full"]["flat_units"] == 1050
    assert default["adaptive"]["regressions"] == ["case-41", "case-42"]
    return dict(version=__version__, **OPTIONS, beta=BETA, bank=bank, scenarios=scenarios)


def standalone(data_js):
    """Keep the offline copy in sync with the web demo, with scripts after the DOM."""
    html = (HERE / "index.html").read_text(encoding="utf-8")
    css = (HERE / "demo.css").read_text(encoding="utf-8")
    app = (HERE / "demo.js").read_text(encoding="utf-8")
    if "</script" in app.lower() or "</style" in css.lower():
        raise ValueError("Unsafe closing tag in inline demo assets")
    replacements = {
        '<link rel="stylesheet" href="demo.css">': f"<style>\n{css}</style>",
        '  <script defer src="data.js"></script>\n': "",
        '  <script defer src="demo.js"></script>\n': "",
        '</body>': f"<script>\n{data_js}</script>\n<script>\n{app}</script>\n</body>",
    }
    for tag, replacement in replacements.items():
        if html.count(tag) != 1:
            raise ValueError(f"Expected one {tag} in demo/index.html")
        html = html.replace(tag, replacement)
    return html


if __name__ == "__main__":
    output = json.dumps(generate(), separators=(",", ":"), allow_nan=False)
    data_js = "const replay = " + output.replace("<", "\\u003c") + ";\n"
    offline = standalone(data_js)
    (HERE / "data.js").write_text(data_js, encoding="utf-8")
    (HERE.parent / "Demo.html").write_text(offline, encoding="utf-8")
