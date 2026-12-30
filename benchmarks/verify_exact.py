"""Independent finite checks of the local fewerevals package. No third-party code."""

import argparse
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, product
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
RULES = ("closed", "hochberg", "fixed", "exact")


def package(root):
    sys.path.insert(0, str(root))
    try:
        import fewerevals
    finally:
        sys.path.pop(0)
    if (
        Path(fewerevals.__file__).resolve()
        != (root / "fewerevals" / "__init__.py").resolve()
    ):
        raise RuntimeError("Unexpected fewerevals import")
    return fewerevals


@lru_cache(None)
def strings(n):
    return tuple(product((0, 1), repeat=n))


@lru_cache(None)
def prob(n, b, w):
    # Independent finite likelihood via enumeration. Zero is a failed response.
    pool = [z for z in strings(n) if z.count(0) == b]
    return F(sum(z[: len(w)] == w for z in pool), len(pool))


@lru_cache(None)
def pvalue(n, h, bits):
    p = F(1)
    for t in range(1, len(bits) + 1):
        w = bits[:t]
        if w.count(0) == h:
            break
        if sum(w) > n - h:
            return F(0)
        alt = sum(prob(n, h * r // 10, w) for r in (0, 0, 0, 0, 1, 1, 3, 3, 6, 9)) / 10
        if alt:
            p = min(p, prob(n, h, w) / alt)
    return p


@lru_cache(None)
def answer(p, beta, rule):
    m = len(p)
    if rule == "closed":
        survivors = set()
        for d in range(1, m + 1):
            for subset in combinations(range(m), d):
                vals = sorted(p[i] for i in subset)
                if all(x * d > j * beta for j, x in enumerate(vals, 1)):
                    survivors.update(subset)
        return tuple(sorted(survivors))
    if rule == "hochberg":
        cut = max(
            (x for j, x in enumerate(sorted(p)) if x * (m - j) <= beta), default=F(0)
        )
    else:
        cut = beta / m if rule == "fixed" else F(0)
    return tuple(i for i, x in enumerate(p) if x > cut)


def bank_test(api, spec, beta, rule):
    keys = [str(i) for i in range(len(spec))]
    rows = {
        name: api.Row(tuple(map(str, range(n))), h) for name, (n, h) in zip(keys, spec)
    }
    truth = {}
    for z in product(*(strings(n) for n, h in spec)):
        ps = tuple(pvalue(n, h, w) for (n, h), w in zip(spec, z))
        truth[z] = answer(ps, beta, rule)

    # With all other rows bought in full, how many bits of coordinate i
    # are still necessary to determine the exact answer?
    def need(z, i):
        for d in range(len(z[i]) + 1):
            start = z[i][:d]
            if all(
                truth[z[:i] + (start + v,) + z[i + 1 :]] == truth[z]
                for v in strings(len(z[i]) - d)
            ):
                return d
        raise AssertionError

    least = {z: tuple(need(z, i) for i in range(len(spec))) for z in truth}

    @lru_cache(None)
    def compulsory(state):
        completions = product(
            *(
                tuple(w + v for v in strings(n - len(w)))
                for w, (n, h) in zip(state, spec)
            )
        )
        return tuple(map(min, zip(*(least[c] for c in completions))))

    def run(z, width):
        state = [() for _ in spec]
        log = []

        def submit(batch):
            mandatory = compulsory(tuple(state))
            permitted = {
                (keys[i], str(j))
                for i, w in enumerate(state)
                for j in range(len(w), mandatory[i])
            }
            # Callback exceptions may be turned into DEFER. Check after replay too.
            assert len(batch) == len(set(batch)) and set(batch) <= permitted
            if width is None:
                assert set(batch) == permitted
            else:
                assert 0 < len(batch) <= width
            result = {}
            for name, key in batch:
                i, j = int(name), int(key)
                assert len(state[i]) == j
                result[name, key] = z[i][j]
                state[i] += (z[i][j],)
            log.append(batch)
            return dict(reversed(list(result.items())))

        report = api.replay(rows, submit, rule=rule, beta=beta, width=width)
        assert report.status == "COMPLETE" and report.waves == tuple(log)
        assert report.submitted == sum(map(len, log)) == sum(least[z])
        assert tuple(map(len, state)) == least[z]
        assert set(report.listed) == {keys[i] for i in truth[z]}
        assert len(report.records) == len(rows)
        for rec in report.records:
            i = int(rec.row)
            assert rec.observed == state[i] and rec.order == rows[rec.row].slots
            expect = pvalue(*spec[i], state[i])
            if rule == "exact":
                assert rec.p == int(state[i].count(1) <= spec[i][0] - spec[i][1])
            else:
                assert rec.p == expect
            if rec.row not in report.listed:
                assert not rec.witness
            if rec.row in report.listed:
                assert len(rec.witness) == spec[i][1]
                assert all(z[i][int(key)] == 0 for key in rec.witness)
        return len(log)

    total = 0
    for z in truth:
        waves = run(z, None)
        assert run(z, 1) == sum(least[z])
        assert run(z, 2) >= waves
        total += waves
    return len(truth), total


def reject(exception, call):
    try:
        call()
    except exception:
        return
    raise AssertionError("Expected " + exception.__name__)


def api_checks(api):
    old = dict(a=1, b=1, c=0, d=1)
    assert api.paired(old, 2) == api.Row(("a", "b", "d"), 2)
    assert api.repeated(old, 2) == api.Row(tuple(old), 3)
    r = api.Row(tuple(old), 2)

    def forbidden(keys):
        raise AssertionError("No call permitted")

    empty = api.replay({}, forbidden)
    assert empty.listed == () and empty.submitted == 0
    skipped = api.audit(dict(a=api.paired(old, 4), b=api.repeated(old, 4)), forbidden)
    assert skipped.listed == () and all(
        s.status == "INELIGIBLE" for s in skipped.records
    )
    for values in (dict(a=True), dict(a=0.0), dict(a=2), {" a": 1}, {}):
        for f in (api.repeated, api.paired):
            reject(ValueError, lambda: f(values, 1))
    for bad in (api.Row(("a", "a"), 1), api.Row((" ",), 1), api.Row(("a",), True)):
        reject(ValueError, lambda: api.audit({"r": bad}, forbidden))
    for opts in (
        dict(width=False),
        dict(width=0),
        dict(budget=-1),
        dict(budget=True),
        dict(beta=0.1),
        dict(beta=F(1)),
        dict(rule="unknown"),
    ):
        reject(ValueError, lambda: api.replay({"r": r}, forbidden, **opts))
    for budget in (0, 1, 2):
        report = api.replay({"r": r}, lambda req: dict.fromkeys(req, 0), budget=budget)
        assert report.submitted == budget
        if budget < 2:
            assert report.status == "DEFER"
            reject(RuntimeError, lambda: report.listed)
        else:
            assert report.listed == ("r",)

    def outage(req):
        raise TimeoutError

    bad = [
        outage,
        lambda req: None,
        lambda req: {},
        lambda req: dict.fromkeys(req[:-1], 0),
        lambda req: dict.fromkeys(req + (("r", "extra"),), 0),
    ]
    bad += [
        lambda req, x=x: dict.fromkeys(req, x) for x in (None, True, 0.0, -1, 2, "1")
    ]
    for invalid in bad:

        def reply(req):
            return dict.fromkeys(req, 1) if req[0][1] == "a" else invalid(req)

        report = api.replay({"r": r}, reply)
        assert report.status == "DEFER" and report.submitted == 3
        assert report.records[0].observed == (1, 1) and len(report.waves) == 2
        reject(RuntimeError, lambda: report.listed)
    for shift in (-1, 0, 1):
        report = api.replay(
            {"r": r},
            lambda req: {k: int(k[1] == "a") for k in req},
            rule="closed",
            beta=F(10, 19) + F(shift, 10**130),
        )
        assert report.records[0].p == F(10, 19)
        assert report.listed == (("r",) if shift < 0 else ())
        assert report.submitted == (3 if shift < 0 else 1)

    def grade(req):
        return {key: int(key[0] == "steady") for key in req}

    random = api.audit({"lost": r, "steady": r}, grade, rule="closed")
    assert random.listed == ("lost",) and random.mode == "RANDOMIZED"
    fixed = {rec.row: api.Row(rec.order, rec.failures_needed) for rec in random.records}
    replay = api.replay(fixed, grade, rule="closed")
    assert replay.waves == random.waves and replay.records == random.records


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=HERE.parent / "src")
    api = package(parser.parse_args().root.resolve())
    api_checks(api)
    for rule in RULES:
        count = rounds = 0
        for spec, beta in [
            (((2, 1), (4, 1), (3, 1)), F(3, 4)),
            (((3, 2), (4, 2), (2, 1)), F(1, 2)),
            (((5, 3), (3, 1), (2, 2)), F(2, 3)),
            (((2, 1),) * 4, F(1, 2)),
            (((1, 1), (2, 2), (3, 3)), F(1, 20)),
        ]:
            n, waves = bank_test(api, spec, beta, rule)
            count += n
            rounds += waves
        print(rule, count, "tapes", rounds, "unlimited-width rounds")
    print("PASS exact lists, mandatory probes, wave limits and API checks")
