"""Stage local CSV requests for a single frozen finite audit."""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import re
import secrets

from . import core as fewerevals
from .certificate import verify

SCHEMA = "requestcsv-1"
IDS = {"paired": ["row", "item"], "repeated": ["row", "item", "trial"]}


class Invalid(Exception):
    """No file paths, IDs or grade values in diagnostic messages."""


def require(condition, message="Inconsistent run files or audit evidence"):
    if not condition:
        raise Invalid(message)


def encode(value):
    return (
        json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()


def table(header, records):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(records)
    return stream.getvalue().encode()


def read_csv(path, mode, old=False):
    fields = IDS[mode] + (["old"] if old else ["request", "new"])
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        require(next(reader, None) == fields, "Expected header " + ",".join(fields))
        for row in reader:
            if not row:
                # Python's csv module on Windows leaves blank lines in a file
                # opened without newline="". Missing records are still caught.
                continue
            key = tuple(row[:-1])
            line = f"CSV line {reader.line_num}"
            require(
                len(row) == len(fields),
                f"{line} has {len(row)} fields instead of {len(fields)}",
            )
            require(row[-1] in ("0", "1"), f"{line} needs {fields[-1]} equal to 0 or 1")
            require(
                all(
                    x and x.isprintable() and x.strip() == x and x[0] not in "=+-@"
                    for x in key
                ),
                f"{line} has an identifier that is empty, has outer spaces or "
                "unprintable characters, or starts with =, +, - or @",
            )
            require(key not in result, f"{line} repeats an earlier record")
            result[key] = int(row[-1])
    require(result, "Empty CSV")
    return result


def freeze(args):
    require(1 <= args.percent <= 100 and args.width > 0, "Invalid percent or width")
    require(
        len(args.beta) <= 80 and re.fullmatch(r"[0-9]+/[0-9]+|0?\.[0-9]+", args.beta),
        "Use a decimal or fraction for beta",
    )
    beta = Fraction(args.beta)
    require(0 < beta < 1, "Beta must be strictly between zero and one")
    groups = {}
    for key, grade in read_csv(args.old, args.mode, old=True).items():
        groups.setdefault(key[:-1], {})[key[-1]] = grade
    if args.mode == "repeated":
        trials = next(iter(groups.values())).keys()
        require(
            len(trials) >= 2 and all(g.keys() == trials for g in groups.values()),
            "Every task needs the same set of at least two trials",
        )
    rng = random.SystemRandom()
    units = []
    for key, old in groups.items():
        order = [s for s in old if args.mode == "repeated" or old[s]]
        rng.shuffle(order)
        units.append(dict(zip(IDS[args.mode], key), old=old, order=order))
    return dict(
        schema=SCHEMA,
        nonce=secrets.token_hex(16),
        mode=args.mode,
        percent=args.percent,
        width=args.width,
        rule=args.rule,
        dependence=getattr(args, "dependence", "independent"),
        beta=str(beta),
        units=units,
    )


def summarize(plan, digest, report, names):
    units = [
        dict(
            names[r.row],
            status=r.status,
            eligible=len(r.order),
            needed=r.failures_needed,
            grades=len(r.observed),
            p=fewerevals.fraction_text(r.p),
            witness=list(r.witness),
        )
        for r in report.records
    ]
    result = {
        k: plan[k] for k in ("schema", "mode", "rule", "percent", "width", "beta")
    }
    if result["rule"] == "exact":
        result["beta"] = None
    if "dependence" in plan and result["beta"] is not None:
        result.update(
            dependence=report.dependence,
            effective_beta=fewerevals.fraction_text(report.effective_beta),
        )
        if report.cutoff is not None:
            result["raw_cutoff"] = fewerevals.fraction_text(report.cutoff)
        else:
            for unit, rec in zip(units, report.records):
                unit["raw_cutoff"] = (
                    None if rec.cutoff is None else fewerevals.fraction_text(rec.cutoff)
                )
    return dict(
        result,
        status="COMPLETE",
        plan_sha256=digest,
        units=units,
        old_grades=sum(len(u["old"]) for u in plan["units"]),
        grades=report.submitted,
        rounds=len(report.waves),
        listed=[names[i] for i in report.listed],
        omission_status="POSSIBLE"
        if any(u["status"] == "PAUSED" for u in units)
        else "EXACT",
    )


def render(plan, answers):
    """Derive every file from the plan and all supplied responses in order."""
    mode = plan["mode"]
    require(plan["schema"] == SCHEMA)
    build = fewerevals.paired if mode == "paired" else fewerevals.repeated
    rows, names = {}, {}
    for j, unit in enumerate(plan["units"]):
        old = unit["old"]
        spec = build(old, (len(old) * plan["percent"] + 99) // 100)
        # Derive the target independently from the old labels and the plan.
        eligible = {s for s, g in old.items() if mode == "repeated" or g == 1}
        need = -(-len(old) * plan["percent"] // 100)
        if mode == "repeated":
            need += sum(g == 0 for g in old.values())
        require(
            sorted(unit["order"]) == sorted(eligible) == sorted(spec.slots)
            and spec.failures == need,
            "Incorrect thresholds or eligibility",
        )
        rows[str(j)] = fewerevals.Row(tuple(unit["order"]), spec.failures)
        names[str(j)] = {k: unit[k] for k in IDS[mode][:-1]}

    files = {"plan.json": encode(plan)}
    chain = sha256(files["plan.json"])
    digest = chain.hexdigest()
    files["seal-0000.sha256"] = (digest + "\n").encode()
    header = IDS[mode] + ["request", "new"]
    grades = {}
    pending = None
    count = 0
    fault = "Answers must match exactly the outstanding request"

    def submit(batch):
        nonlocal pending, count, fault
        index = f"{count + 1:04d}"
        token = chain.hexdigest()
        keys = [(*names[i].values(), slot, token) for i, slot in batch]
        request = f"request-{index}.csv"
        files[request] = table(header, [(*k, "") for k in keys])
        if count == len(answers):
            # Replay only. This intentional missing response stops at the next wave.
            pending = (request, len(keys))
            return {}
        answer = answers[count]
        if set(answer) != set(keys):
            absent = len(set(keys) - set(answer))
            extra = len(set(answer) - set(keys))
            fault = (
                f"The answer does not match {request}. "
                f"Missing records: {absent}. Unexpected records: {extra}"
            )
            return {}
        body = table(header, [(*k, answer[k]) for k in keys])
        files[f"answer-{index}.csv"] = body
        chain.update(body)
        files[f"seal-{index}.sha256"] = (chain.hexdigest() + "\n").encode()
        response = {pair: answer[key] for pair, key in zip(batch, keys)}
        grades.update(response)
        count += 1
        return response

    options = dict(
        rule=plan["rule"],
        width=plan["width"],
        beta=Fraction(plan["beta"]),
        dependence=plan.get("dependence", "independent"),
    )
    report = fewerevals.replay(rows, submit, **options)
    require(count == len(answers), fault)
    if pending:
        require(
            report.status == "DEFER"
            and len(report.waves) == count + 1
            and report.submitted == len(grades) + pending[1]
        )
    else:
        require(report.status == "COMPLETE")
        require(verify(report, rows, mode="REPLAY", grades=grades, **options) is True)
        files["report.json"] = encode(summarize(plan, digest, report, names))
    return files, pending, len(grades), count


def load(folder):
    require(folder.is_dir() and not folder.is_symlink())
    paths = list(folder.iterdir())
    require(all(p.is_file() and not p.is_symlink() for p in paths))
    plan = json.loads((folder / "plan.json").read_bytes())
    require(
        (folder / "seal-0000.sha256").read_bytes()
        == (sha256(encode(plan)).hexdigest() + "\n").encode()
    )
    answers = [
        read_csv(folder / f"answer-{j + 1:04d}.csv", plan["mode"])
        for j in range(sum(p.name.startswith("answer-") for p in paths))
    ]
    replay = render(plan, answers)
    files = replay[0]
    require(
        set(files) == {p.name for p in paths}
        and all(p.read_bytes() == files[p.name] for p in paths)
    )
    return plan, answers, replay


def execute(args):
    folder = args.folder
    previous = {}
    if args.action == "init":
        require(not folder.exists(), "Use a new private run directory")
        replay = render(freeze(args), [])
        folder.mkdir(mode=0o700)
    else:
        plan, answers, replay = load(folder)
        previous = replay[0]
        if args.action == "advance":
            require(replay[1], "Run already complete")
            answers.append(read_csv(args.answer, plan["mode"]))
            replay = render(plan, answers)
    files, pending, grades, rounds = replay
    require(all(files.get(k) == v for k, v in previous.items()))
    for name in files:
        if name in previous:
            continue
        with (folder / name).open("xb") as stream:
            stream.write(files[name])
    if args.action == "init":
        print("Plan SHA256", sha256(files["plan.json"]).hexdigest())
    print(f"Accepted {grades} grades in {rounds} rounds.")
    if pending:
        print(
            f"PENDING {pending[0]} ({pending[1]} grades). Check dispatch records before use."
        )
    else:
        print(
            "COMPLETE report.json", json.loads(files["report.json"])["omission_status"]
        )


def main(argv=None):
    cmd = argparse.ArgumentParser(description=__doc__)
    sub = cmd.add_subparsers(dest="action", required=True)
    init = sub.add_parser("init")
    init.add_argument("mode", choices=IDS)
    init.add_argument("old", type=Path)
    init.add_argument("folder", type=Path)
    init.add_argument("--percent", type=int, required=True)
    init.add_argument("--rule", choices=fewerevals.PREFIX_RULES, default="exact")
    init.add_argument("--beta", default="1/100")
    init.add_argument(
        "--dependence", choices=fewerevals.DEPENDENCE, default="independent"
    )
    init.add_argument("--width", type=int, default=32)
    advance = sub.add_parser("advance")
    advance.add_argument("folder", type=Path)
    advance.add_argument("answer", type=Path)
    sub.add_parser("verify").add_argument("folder", type=Path)
    try:
        execute(cmd.parse_args(argv))
    except Invalid as exc:
        cmd.error(f"STOP. {exc}. Reconcile before continuing.")
    except (OSError, ValueError, ZeroDivisionError, csv.Error, KeyError, TypeError):
        cmd.error(
            "STOP. Check files, settings and evidence. Reconcile before continuing."
        )


if __name__ == "__main__":
    main()
