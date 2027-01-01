"""One execution path for a fixed archive, an application callback and a provider."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
import copy
import json
import math
import os
import random
import stat
import tempfile
import time

from . import core, calendar, firstlook, planner, certificate
from .data import ProviderError, bit, grade, index, strict_json

RANK = core.PREFIX_RULES
EXACT = ("guard", "dual", "full", "exact", "minimax", "adaptive", "static")
SEQUENTIAL = ("sprt", "paired", "precision")
RULES = EXACT + ("one-look",) + RANK[1:] + SEQUENTIAL


def _num(v, name="Each measurement"):
    if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
        raise ValueError(f"{name} must be a finite nonnegative number")
    return v


def _digest(obj):
    return sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def save(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    file = tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=p.parent, delete=False
    )
    try:
        with file:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
        os.replace(file.name, p)
    finally:
        Path(file.name).unlink(missing_ok=True)


class CheckpointError(RuntimeError):
    """A checkpoint needs manual reconciliation before any further request."""


def _check_checkpoint(path):
    # Atomic replacement would split aliases into independent ledgers.
    # lstat also catches dangling symlinks before the first submission.
    try:
        info = path.lstat()
    except FileNotFoundError:
        return
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise CheckpointError(
            "Use a regular checkpoint file without symbolic links or hard links. "
            "Reconcile pending requests before recovery."
        )


@contextmanager
def _lock(path):
    if path is None:
        yield
        return
    p = Path(str(path) + ".lock")
    p.parent.mkdir(parents=True, exist_ok=True)
    try:
        p.mkdir()
    except FileExistsError:
        raise CheckpointError(
            "Checkpoint is locked. Reconcile any pending requests before recovery. "
            f"If no other run uses it, remove the empty folder {p.name}."
        ) from None
    try:
        _check_checkpoint(path)
        yield
    finally:
        p.rmdir()


class Deferred(Exception):
    pass


def _observation(answer):
    if type(answer) is int:
        return {"score": bit(answer)}
    result = {"score": bit(answer["score"])}
    for field in ("input_tokens", "output_tokens", "cost", "latency_ms"):
        if answer.get(field) is not None:
            v = _num(answer[field])
            if field.endswith("_tokens") and type(v) is not int:
                raise ValueError("Require integer token counts")
            result[field] = v
    return result


class _Journal:
    """Persist the enrollment hash and observations, never prompts or API responses."""

    def __init__(
        self, path, digest, orders, case_map, fn, budget, workers, resend=False
    ):
        self.path, self.digest, self.orders = path, digest, orders
        self.cases, self.fn, self.budget, self.workers = case_map, fn, budget, workers
        self.events = []
        # Grades of an order that stopped early, and requests sent more than once.
        self.received = {}
        self.progress = None
        self.unconfirmed = set()
        self.resent = 0
        self.current = 0
        self.consumed = 0
        self.rounds = 0
        self.started = 0
        if path and Path(path).exists():
            doc = strict_json(Path(path).read_text(encoding="utf-8"))
            fields = {"digest", "orders", "events", "pending", "checksum"}
            if not isinstance(doc, dict) or not fields <= doc.keys():
                raise ValueError("Not a FewerEvals checkpoint file")
            body = [digest, doc["orders"], doc["events"], doc["pending"]]
            if "received" in doc:
                body += [doc["received"], doc.get("resent")]
            if doc["digest"] != digest or doc["checksum"] != _digest(body):
                raise ValueError("Checkpoint, settings, or enrollment changed")
            if doc["pending"] and not resend:
                raise CheckpointError(
                    "Unconfirmed submission. Check charges and results before starting "
                    f"a new audit. Requests without a grade: {len(doc['pending'])}. "
                    "To send them again use --resend, or resend=True in Python."
                )
            if set(doc["orders"]) != set(orders) or any(
                sorted(doc["orders"][k]) != sorted(v) for k, v in orders.items()
            ):
                raise ValueError("Bad checkpoint roster")
            self.orders = doc["orders"]
            self.events = doc["events"]
            for e in self.events:
                for r in e:
                    _observation(r)
            for r in doc.get("received", ()):
                _observation(r)
                self.received[r["task"], r["id"]] = r
            self.unconfirmed = set(map(tuple, doc["pending"]))
            self.resent = doc.get("resent", 0)
        known = sum(map(len, self.events)) + len(self.received)
        if budget is not None and known > budget:
            raise ValueError("Budget below prior purchases")

    def write(self, pending):
        if self.path:
            _check_checkpoint(self.path)
            doc = dict(
                digest=self.digest,
                orders=self.orders,
                events=self.events,
                pending=pending,
            )
            # An uninterrupted run keeps the format of earlier versions.
            if self.received or self.resent:
                doc.update(received=list(self.received.values()), resent=self.resent)
            doc["checksum"] = _digest(list(doc.values()))
            save(self.path, json.dumps(doc, allow_nan=False))

    def one(self, k):
        row = self.cases[k]
        if self.fn is None:
            return _observation(dict(row, score=row["candidate"]))
        public = copy.deepcopy(
            {
                a: b
                for a, b in row.items()
                if a
                not in (
                    "old",
                    "candidate",
                    "score",
                    "cost",
                    "latency_ms",
                    "input_tokens",
                    "output_tokens",
                )
            }
        )
        start = time.monotonic()
        result = _observation(self.fn(public))
        result.setdefault("latency_ms", round(1000 * (time.monotonic() - start), 3))
        return result

    def submit(self, keys):
        """Fill self.received for one order. Stop after the first failure."""
        if not self.received.keys() | self.unconfirmed <= set(keys):
            raise ValueError("Inconsistent checkpoint wave")
        todo = [k for k in keys if k not in self.received]
        self.resent += len(self.unconfirmed)
        self.unconfirmed = set()
        # A crash leaves every request of this call unconfirmed.
        self.write(todo)
        failed, error = [], None
        ready = len(keys) - len(todo)
        report = self.progress or (lambda *_: None)
        report(len(self.events) + 1, ready, len(keys))

        def keep(k, grade):
            self.received[k] = dict(task=k[0], id=k[1], **grade)

        if self.workers == 1:
            for k in todo:
                try:
                    keep(k, self.one(k))
                except BaseException as e:
                    failed, error = [k], e
                    break
                ready += 1
                report(len(self.events) + 1, ready, len(keys))
        else:
            with ThreadPoolExecutor(self.workers) as pool:
                jobs = {k: pool.submit(self.one, k) for k in todo}
                try:
                    for job in as_completed(jobs.values()):
                        job.result()
                        ready += 1
                        report(len(self.events) + 1, ready, len(keys))
                except BaseException as e:
                    error = e
                    for job in jobs.values():
                        job.cancel()
            for k, job in jobs.items():
                if job.cancelled():
                    continue
                if job.exception() is None:
                    keep(k, job.result())
                else:
                    failed.append(k)
        self.started += len(failed) + sum(k in self.received for k in todo)
        if error is None:
            return
        # Requests that were never sent need no reconciliation.
        self.write(failed)
        if not isinstance(error, Exception):
            raise error
        cause = f" Cause: {error}." if isinstance(error, ProviderError) else ""
        kept = (
            f"The checkpoint keeps {len(self.received)} received grades of this order"
            if self.path
            else "Received grades of this order are lost without a checkpoint"
        )
        raise Deferred(
            f"Missing or invalid grade for {len(failed)} of {len(keys)} requests.{cause} "
            f"Verify the provider and its charges. {kept}"
        ) from None

    def ask(self, keys):
        keys = list(keys)
        if not keys or len(set(keys)) != len(keys):
            raise ValueError("Invalid batch")
        if self.budget is not None and self.consumed + len(keys) > self.budget:
            raise Deferred("Call limit reached before next complete batch")
        if self.current < len(self.events):
            batch = self.events[self.current]
            if [(r["task"], r["id"]) for r in batch] != keys:
                raise ValueError("Inconsistent checkpoint wave")
        else:
            self.submit(keys)
            batch = [self.received[k] for k in keys]
            self.received = {}
            self.events.append(batch)
            self.write([])
        self.current += 1
        self.consumed += len(keys)
        return {k: r["score"] for k, r in zip(keys, batch)}


def run(
    cases,
    candidate=None,
    *,
    rule="adaptive",
    drop=1,
    orders=3,
    mode="repeated",
    beta=None,
    dependence="independent",
    seed=None,
    workers=1,
    max_calls=None,
    checkpoint=None,
    resend=False,
    progress=None,
    version=None,
    forecast="beta",
    first_rate=1.0,
    input_price=None,
    output_price=None,
    sequential=None,
    width=None,
):
    """Run a case bank. A callback receives one dict and returns a grade or a dict containing score.

    first_rate is the billed fraction for the first wave. Prices are per million tokens.
    A seeded run is a controlled replay without a random-order risk claim.
    """
    if candidate is not None and not callable(candidate):
        raise ValueError("Invalid candidate")
    if (
        mode not in ("paired", "repeated")
        or rule not in RULES
        or forecast not in planner.MODELS
    ):
        raise ValueError("Unknown rule, mode, or forecast")
    if mode == "paired" and rule in SEQUENTIAL:
        raise ValueError("Use repeated mode for sequential monitors")
    if width is not None and rule not in RANK:
        raise ValueError("width applies to uncapped prefix rules")
    if dependence not in core.DEPENDENCE or (
        dependence != "independent" and rule not in RANK[1:]
    ):
        raise ValueError("Choose a dependence setting for a statistical prefix rule")
    for name, v, minimum, optional in [
        ("orders", orders, 1, False),
        ("drop", drop, 1, False),
        ("workers", workers, 1, False),
        ("max_calls", max_calls, 0, True),
        ("width", width, 1, True),
    ]:
        if v is None and optional:
            continue
        if type(v) is not int or v < minimum:
            raise ValueError(f"{name} must be an integer of at least {minimum}")
    if orders > 20 and rule in ("static", "adaptive", "one-look", "dual", "guard"):
        raise ValueError("Use up to 20 waves for dynamic plans")
    if workers > 64:
        raise ValueError("workers must be at most 64")
    if seed is not None and type(seed) is not int:
        raise ValueError("seed must be an integer")
    if _num(first_rate, "first_rate") > 1:
        raise ValueError("first_rate must be in [0,1]")
    if (input_price is None) != (output_price is None):
        raise ValueError("Set input_price and output_price together")
    if input_price is not None:
        _num(input_price, "input_price")
        _num(output_price, "output_price")
    if beta is None and rule not in EXACT:
        raise ValueError("Specify a risk allowance for statistical rules")
    if beta is not None and rule in EXACT:
        raise ValueError("Exact policies do not use beta")
    try:
        level = Fraction(str(beta)) if beta is not None else Fraction(1, 100)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("Require 0 < beta < 1") from exc
    if not 0 < level < 1:
        raise ValueError("Require 0 < beta < 1")
    if checkpoint is not None:
        if (
            not isinstance(checkpoint, (str, os.PathLike))
            or not str(checkpoint).strip()
        ):
            raise ValueError("Provide a nonempty checkpoint path")
        # A callback may change the working directory. Anchor both the
        # ledger and its lock now, without resolving symlinks.
        checkpoint = Path(checkpoint).absolute()
        _check_checkpoint(checkpoint)
    if checkpoint and candidate is not None and not version:
        raise ValueError(
            "Specify a frozen model, prompt and grader version for live checkpoints"
        )
    if sequential is not None and (
        not isinstance(sequential, dict)
        or {"alpha", "beta", "max_pairs"} & sequential.keys()
    ):
        raise ValueError("Use the top-level risk allowance and the fixed trial count")
    if sequential is not None and rule not in SEQUENTIAL:
        raise ValueError("Sequential parameters require a monitor")
    price = Fraction(str(first_rate))
    table = index(cases)
    roster = defaultdict(dict)
    for (name, slot), v in table.items():
        roster[name][slot] = grade(v, "old")
        if candidate is None:
            _observation(dict(v, score=grade(v, "candidate")))
    settings = dict(
        api=2,
        rule=rule,
        drop=drop,
        orders=orders,
        mode=mode,
        beta=str(level),
        seed=seed,
        version=version,
        first_rate=str(price),
        live=candidate is not None,
        forecast=forecast,
        sequential=sequential,
        width=width,
    )
    # Keep the identity of independent checkpoints made before this option.
    if dependence != "independent":
        settings["dependence"] = dependence
    digest = _digest([settings, list(table.values())])
    specs = {}
    for name, row in roster.items():
        if rule in SEQUENTIAL:
            specs[name] = core.Row(tuple(row), 1)
        elif rule == "guard" and all(row.values()):
            specs[name] = core.Row(tuple(row), 1)
        elif drop > len(row):
            specs[name] = core.Row(
                tuple(k for k in row if mode != "paired" or row[k]), drop
            )
        else:
            specs[name] = getattr(core, mode)(row, drop)
    eligible = sum(len(r.slots) >= r.failures for r in specs.values())
    if rule == "dual":
        eligible += sum(
            len(s.slots) < s.failures and all(roster[t].values())
            for t, s in specs.items()
        )
    if not eligible and rule not in SEQUENTIAL:
        raise ValueError(
            "No eligible tasks. Check loss count and historical grade counts."
        )
    rng = random.SystemRandom() if seed is None else random.Random(seed)
    perm = {k: list(s.slots) for k, s in specs.items()}
    for v in perm.values():
        rng.shuffle(v)
    with _lock(checkpoint):
        log = _Journal(
            checkpoint, digest, perm, table, candidate, max_calls, workers, resend
        )
        # Called in this thread as progress(order, received, requested).
        log.progress = progress if candidate is not None else None
        specs = {
            t: core.Row(tuple(log.orders[t]), v.failures) for t, v in specs.items()
        }
        state = {name: "UNRESOLVED" for name in specs}
        reason = ""
        details = {}
        start = time.monotonic()
        try:
            if rule in RANK:
                seen = {}
                failure = []

                def submit(batch):
                    try:
                        ans = log.ask(batch)
                    except Exception as e:
                        failure.append(e)
                        raise
                    seen.update(ans)
                    return ans

                options = dict(
                    rule=rule, beta=level, width=width, dependence=dependence
                )
                raw = core.replay(specs, submit, **options)
                if rule != "exact":
                    settings["effective_allowance"] = core.fraction_text(
                        raw.effective_beta
                    )
                if raw.status != "COMPLETE":
                    # The core reports any callback error as a deferral. Restore ours.
                    raise failure[0] if failure else Deferred(raw.reason)
                certificate.verify(raw, specs, mode="REPLAY", grades=seen, **options)
                if rule != "exact":
                    if raw.cutoff is not None:
                        settings["raw_cutoff"] = core.fraction_text(raw.cutoff)
                    for z in raw.records:
                        details[z.row] = {"raw_p": core.fraction_text(z.p)}
                        if raw.cutoff is None:
                            details[z.row]["raw_cutoff"] = (
                                None
                                if z.cutoff is None
                                else core.fraction_text(z.cutoff)
                            )
                state.update(
                    {
                        z.row: ("EXCLUDED" if z.status == "PAUSED" else z.status)
                        for z in raw.records
                    }
                )
            elif rule in SEQUENTIAL:
                _monitors(log, roster, level, rule, sequential or {}, state, details)
            else:
                _plan(
                    log,
                    roster,
                    specs,
                    drop,
                    orders,
                    eligible,
                    rule,
                    forecast,
                    level,
                    state,
                    mode,
                    price,
                )
            if log.current != len(log.events) or log.received:
                raise ValueError("Unused checkpoint grades")
        except Deferred as e:
            reason = str(e)
        return _report(
            log,
            state,
            specs,
            roster,
            details,
            reason,
            settings,
            first_rate,
            input_price,
            output_price,
            start,
        )


def _plan(
    log,
    roster,
    specs,
    drop,
    orders,
    eligible,
    rule,
    forecast,
    level,
    state,
    mode,
    price,
):
    counts = {t: [0, 0] for t in specs}
    for wave in range(orders):
        pending = []
        looks = {}
        for t, r in specs.items():
            if state[t] != "UNRESOLVED":
                continue
            n = len(r.slots)
            x, y = counts[t]
            h = r.failures
            cap = min(n, orders)
            old = sum(roster[t].values()) if mode == "repeated" else n
            if rule == "full":
                pending.extend((t, k) for k in r.slots)
                if n == 0:
                    state[t] = "INELIGIBLE"
                continue
            guard = rule == "dual" and all(roster[t].values())
            if h > n and guard:
                h = 1
            if h > n:
                state[t] = "INELIGIBLE"
                continue
            if rule in ("guard", "dual", "adaptive", "static", "one-look") and n > 200:
                raise ValueError(
                    "Dynamic forecasts are limited to 200 slots per task. Use minimax or exact on larger rows."
                )
            left = cap - wave
            if rule == "minimax":
                size = calendar.capped(n, h, cap, price)[wave] - x - y
            elif rule == "static":
                size = (
                    planner.static_plan(n, h, old, cap, forecast, price)[wave] - x - y
                )
            elif rule == "one-look" and wave == 0:
                size, looks[t] = firstlook.first(
                    n, old, h - n + old, cap, eligible, level, price
                )
            else:
                size = planner.next_batch(
                    n,
                    h,
                    old,
                    x,
                    y,
                    left,
                    "plugin" if rule == "one-look" else forecast,
                    price,
                    guard=guard,
                )
            if size <= 0:
                raise ValueError("Invalid request size")
            pending.extend((t, k) for k in r.slots[x + y : x + y + size])
        if not pending:
            break
        replies = log.ask(pending)
        for (t, _), v in replies.items():
            counts[t][v] += 1
        for t, (x, y) in counts.items():
            if state[t] != "UNRESOLVED":
                continue
            spec = specs[t]
            if x >= spec.failures:
                state[t] = "VERIFIED"
            elif y > len(spec.slots) - spec.failures:
                if (
                    rule != "dual"
                    or not all(roster[t].values())
                    or x
                    or y == len(spec.slots)
                ):
                    state[t] = "REFUTED"
            elif t in looks and x <= looks[t]:
                state[t] = "EXCLUDED"
        if rule == "full":
            break
    if "UNRESOLVED" in state.values():
        raise Deferred("Order limit reached")


def _monitors(log, roster, level, rule, params, state, details):
    if rule == "sprt":
        params = {**params, "beta": float(level / len(roster))}
    from .sequential import Monitor

    monitors = {
        name: Monitor(
            rule, alpha=float(level / len(roster)), max_pairs=len(slots), **params
        )
        for name, slots in roster.items()
    }
    for i in range(max(map(len, roster.values()))):
        due = [
            (t, ids[i])
            for t, ids in log.orders.items()
            if state[t] == "UNRESOLVED" and i < len(ids)
        ]
        if not due:
            break
        for (t, k), bit_new in log.ask(due).items():
            info = monitors[t].add(roster[t][k], bit_new)
            details[t] = info
            if info["stop"]:
                state[t] = info["decision"]
    for t, s in state.items():
        if s == "UNRESOLVED":
            state[t] = "INCONCLUSIVE"


def _report(log, state, specs, roster, details, reason, settings, rate, ip, op, start):
    events = log.events[: log.current]
    observed = defaultdict(list)
    charges = []
    for j, wave in enumerate(events):
        for rec in wave:
            observed[rec["task"]].append(rec)
            price = rec.get("cost")
            if ip is not None:
                price = (
                    None
                    if any(
                        rec.get(k) is None for k in ("input_tokens", "output_tokens")
                    )
                    else (rec["input_tokens"] * ip + rec["output_tokens"] * op) / 1e6
                )
            charges.append(None if price is None else price * (1 if j else rate))
    tasks = {}
    rule = settings["rule"]
    for t, row in roster.items():
        a = observed[t]
        wins = sum(r["score"] for r in a)
        if reason and rule not in SEQUENTIAL:
            if len(a) - wins >= specs[t].failures:
                state[t] = "VERIFIED"
            elif rule == "dual" and all(row.values()) and len(a) == wins < len(row):
                state[t] = "UNRESOLVED"
            elif wins > len(specs[t].slots) - specs[t].failures:
                state[t] = "REFUTED"
        tasks[t] = dict(
            status=state[t],
            old=sum(row.values()),
            n=len(row),
            observed=len(a),
            successes=wins,
            failures=len(a) - wins,
            threshold=None if rule in SEQUENTIAL else specs[t].failures,
        )
        if t in details and rule in RANK:
            tasks[t].update(details[t])
        elif t in details:
            tasks[t]["monitor"] = details[t]
    losses = [t for t, s in state.items() if s in ("VERIFIED", "FAIL")]
    unresolved = any(s in ("INCONCLUSIVE", "UNRESOLVED") for s in state.values())
    calls = sum(map(len, events))
    units = calls - (1 - rate) * (len(events[0]) if events else 0)
    if rule in EXACT and not reason:
        for t, r in tasks.items():
            yes = r["failures"] >= r["threshold"]
            no = r["successes"] > len(specs[t].slots) - r["threshold"]
            if yes == no or yes != (t in losses):
                raise RuntimeError("Exact evidence mismatch")
    extra = {}
    if rule in RANK[1:]:
        extra.update(
            dependence=settings.get("dependence", "independent"),
            effective_allowance=settings["effective_allowance"],
            raw_cutoff=settings.get("raw_cutoff"),
        )
    if rule == "dual":
        guard = [
            t for t, z in tasks.items() if z["old"] == z["n"] and z["failures"] > 0
        ]
        if not reason and any(
            z["old"] == z["n"] and not z["failures"] and z["observed"] != z["n"]
            for z in tasks.values()
        ):
            raise RuntimeError("Missing consistency evidence")
        extra = dict(
            threshold_regressions=None if reason else losses,
            consistency_losses=None if reason else guard,
        )
        for t in guard:
            if t not in losses:
                tasks[t]["status"] = "CONSISTENCY_LOSS"
        losses = [t for t in tasks if t in losses or t in guard]
    decision = (
        "INCONCLUSIVE"
        if reason
        else "FAIL"
        if losses
        else "INCONCLUSIVE"
        if unresolved
        else "PASS"
    )

    def total(k):
        vals = [x.get(k) for batch in events for x in batch]
        return sum(vals) if None not in vals else None

    latency = total("latency_ms")
    return dict(
        schema="fewerevals/v2",
        decision=decision,
        reason=reason,
        **extra,
        verified_so_far=losses,
        complete=not (reason or unresolved),
        regressions=None if reason else losses,
        rule=rule,
        mode=settings["mode"],
        drop=None if rule in SEQUENTIAL else settings["drop"],
        replay=log.fn is None,
        order="random" if settings["seed"] is None else "replay",
        target=rule
        if rule in ("guard", "dual")
        else "monitor"
        if rule in SEQUENTIAL
        else "finite-list"
        if rule in EXACT
        else "statistical-list",
        allowance=None if rule in EXACT else settings["beta"],
        enrolled=len(log.cases),
        eligible=sum(
            len(z.slots)
            for t, z in specs.items()
            if len(z.slots) >= z.failures or rule == "dual" and all(roster[t].values())
        ),
        latency_sum_ms=latency,
        calls=calls,
        new_requests=log.started if log.fn else 0,
        resent_requests=log.resent if log.fn else 0,
        flat_census=rate * sum(len(z.slots) for z in specs.values()),
        rounds=len(events),
        waves=list(map(len, events)),
        flat_units=units,
        first_rate=rate,
        cost=None if reason or None in charges else sum(charges),
        input_tokens=total("input_tokens"),
        output_tokens=total("output_tokens"),
        elapsed_ms=round(1000 * (time.monotonic() - start), 3),
        tasks=tasks,
        enrollment=log.digest,
    )
