"""Compare batch replay with the serial audit from the paper, offline."""

import argparse
import csv
import sys
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path
from random import Random
from runpy import run_path

SRC = Path(__file__).resolve().parents[1] / "src"
RULES = ("exact", "fixed", "hochberg", "cal-hochberg", "pooled", "cal-pooled")
MODES = ("independent", "marginal", "marginal-grid")
# SHA-256 after normalizing line endings. From v13.0 the appendices J and L are A and B,
# which changed four comments in the serial audit.
FILES = {
    "checks/online.py": {
        "8cf5bdeaea0c7742492d2428bf680484967045c59fba0e71cddf815db70aa77d": "v12.2",
        "6b8237571ecc461c62319c9db225ebcc4b944caf9420dd25cf96a8031b0eb009": "v13.0",
    },
    "reproduction/groups.csv": {
        "d4d3a0557edb98972dfe33e11b2ed1de777d3f00c06d98ad11bd7e3db18dea79": "v12.2",
    },
}


def checked_file(paper, name):
    path = paper / name
    if not path.is_file():
        raise SystemExit(
            f"Missing {path}. Supply the paper directory containing checks/."
        )
    digest = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest not in FILES[name]:
        known = " or ".join(FILES[name].values())
        raise SystemExit(f"Expected {path} from manuscript {known}.")
    return path, FILES[name][digest]


def cases():
    # All binary continuations and all pairs of thresholds for unequal lengths.
    for pair in product(range(1, 3), range(1, 4)):
        for bits in product("SF", repeat=5):
            tapes = ("".join(bits[:2]), "".join(bits[2:]))
            for beta in (Q(1, 3), Q(1, 2), Q(2, 3)):
                yield "unequal", pair, tapes, beta
    for h in range(1, 4):
        for bits in product("SF", repeat=6):
            tapes = ("".join(bits[:3]), "".join(bits[3:]))
            yield "common", (h, h), tapes, Q(2, 3)

    # Table 1, including a temporarily paused row that has to resume.
    for a, b in product(("S" * 18, "S" * 11 + "F" * 5 + "SS"), repeat=2):
        yield "Table 1", (5, 5, 5), (a, b, "F" * 18), Q(1, 100)

    # Section 4.2. Testing only the largest raw score would stop too soon.
    for step in (-1, 1):
        for offset in (-1, 0, 1):
            beta = Q(1, 10) + Q(offset, 10**30)
            yield "ties", (1, 2)[::step], ("S" * 8 + "F", "SSSFF")[::step], beta

    # Appendix A.6. Both rows are heavy, with uniform but coupled failure ranks.
    for i in range(1, 41):
        ranks = (i, {1: 3, 3: 1}.get(i, i))
        tapes = tuple("S" * (40 - r) + "F" + "S" * (r - 1) for r in ranks)
        yield "coupled", (1, 1), tapes, Q(1, 20)


def triples():
    # All words for the heterogeneous bank in the paper's online.run_examples.
    for bits in product("SF", repeat=11):
        tapes = ("".join(bits[:3]), "".join(bits[3:7]), "".join(bits[7:]))
        yield "three rows", (1, 2, 3), tapes, Q(2, 5)


def banks(paper):
    # Groups retain counts only. Generate fresh example orders with a fixed seed.
    path, _ = checked_file(paper, "reproduction/groups.csv")
    with path.open(encoding="utf-8", newline="") as stream:
        groups = list(csv.DictReader(stream))
    rng = Random(712)
    for bank in ("1", "2", "3"):
        thresholds, tapes = [], []
        for row in groups:
            if row["bank"] != bank:
                continue
            failures = int(row["failures"])
            grades = "F" * failures + "S" * (50 - failures)
            for _ in range(int(row["rows"])):
                thresholds.append(int(row["threshold"]))
                tapes.append("".join(rng.sample(grades, 50)))
        yield "bank " + bank, thresholds, tapes, Q(1, 2000)


def compare(api, reference, sample, modes, widths, counts, verify):
    label, thresholds, tapes, beta = sample
    designs = [(len(t), h) for t, h in zip(tapes, thresholds, strict=True)]
    rows = {
        str(i): api.Row(tuple(map(str, range(n))), h)
        for i, (n, h) in enumerate(designs)
    }

    batches = []
    purchased = {}

    def grade(requests):
        batches.append(tuple(requests))
        response = {(i, j): int(tapes[int(i)][int(j)] == "S") for i, j in requests}
        if verify:
            purchased.update(response)
        return response

    def read(i, position):
        return tapes[i][position - 1]

    answers = {}
    for mode in modes:
        if mode == "marginal-grid" and len(set(designs)) > 1:
            continue
        for rule in RULES:
            if mode != "independent" and rule in ("exact", "fixed"):
                continue
            level = beta
            if mode == "marginal":
                level = reference["marginal_level"](len(rows), beta, rule)
            if mode == "marginal-grid":
                level = reference["grid_level"](designs[0], len(rows), beta, rule)
            expected = reference["audit"](designs, beta, read, rule, orders=mode)
            answers[mode, rule] = expected
            for width in widths:
                batches.clear()
                purchased.clear()
                report = api.replay(
                    rows, grade, rule=rule, beta=beta, width=width, dependence=mode
                )
                context = (label, rule, mode, beta, width)
                if len(rows) <= 3:
                    context += (thresholds, tapes)
                assert report.status == "COMPLETE", (context, report.reason)
                assert report.dependence == mode, context
                assert report.effective_beta == level, context
                indices = tuple(map(int, report.listed))
                depths = tuple(len(r.observed) for r in report.records)
                assert (indices, depths) == expected, (
                    context,
                    expected,
                    indices,
                    depths,
                )
                assert report.submitted == sum(depths), context
                # Count the actual requests too, to catch duplicate or skipped slots.
                assert tuple(batches) == report.waves, context
                paid = [0] * len(tapes)
                for wave in batches:
                    assert wave and (width is None or len(wave) <= width), context
                    for row, slot in wave:
                        i = int(row)
                        assert int(slot) == paid[i], (context, row, slot)
                        paid[i] += 1
                assert tuple(paid) == depths, context
                if verify:
                    assert verify(
                        report,
                        rows,
                        rule=rule,
                        beta=beta,
                        dependence=mode,
                        mode="REPLAY",
                        grades=purchased,
                        width=width,
                    ), context
                counts[label] += 1

    # Theorem 4 compares the same nominal level before dependence corrections.
    pooled = answers["independent", "pooled"][1]
    for rival in ("fixed", "hochberg"):
        other = answers["independent", rival][1]
        assert all(a <= b for a, b in zip(pooled, other, strict=True)), sample
    return answers


def main(paper, include_banks, certificates):
    sys.path.insert(0, str(SRC))
    from fewerevals import certificate, core

    assert Path(core.__file__).resolve() == SRC / "fewerevals/core.py"
    source, edition = checked_file(paper, "checks/online.py")
    reference = run_path(str(source))
    verify = certificate.verify if certificates else None
    counts, misses = Counter(), Counter()
    for sample in cases():
        answers = compare(core, reference, sample, MODES, (None, 1, 3), counts, verify)
        if sample[0] == "coupled":
            for key, (listed, _) in answers.items():
                misses[key] += len(listed) != 2
    for rule in ("hochberg", "cal-hochberg", "pooled", "cal-pooled"):
        assert misses["independent", rule] == 3 and misses["marginal", rule] == 0
    for sample in triples():
        compare(core, reference, sample, ("independent",), (None,), counts, verify)
    if include_banks:
        for sample in banks(paper):
            compare(
                core, reference, sample, ("independent",), (None, 64), counts, verify
            )
    for label, count in counts.items():
        print(f"{count:>6,} batch replays ({label})")
    print(
        f"PASS {sum(counts.values()):,} lists and per-row prefix vectors against "
        f"{edition}"
    )
    if certificates:
        print(f"PASS {sum(counts.values()):,} certificates against submitted grades")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable the comparison assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paper", type=Path, help="directory containing checks/online.py"
    )
    parser.add_argument(
        "--banks", action="store_true", help="include three 50-trial banks"
    )
    parser.add_argument(
        "--certificates",
        action="store_true",
        help="also verify each report against submitted grades",
    )
    args = parser.parse_args()
    main(args.paper.resolve(), args.banks, args.certificates)
