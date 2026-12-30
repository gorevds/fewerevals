"""Optional sequential tests for independent trials or matched pairs.

Choose a single design before observing its stream. These decisions concern
sampling models and do not certify completeness on a frozen table.
"""

from __future__ import annotations

import math

from .metrics import _bit, _bits, _integer, _number, _probability


_DEFAULTS = {
    "sprt": {"p_bad": 0.7, "p_good": 0.9, "beta": 0.05},
    "paired": {"margin": 0.0, "bet": 0.5},
    "precision": {"target": 0.8, "precision": 0.1},
}


def _parameters(method: str, supplied: dict) -> dict:
    if not isinstance(method, str) or method not in _DEFAULTS:
        raise ValueError("method must be sprt, paired or precision")
    extras = supplied.keys() - _DEFAULTS[method].keys()
    if extras:
        raise ValueError(f"unknown options for {method} {sorted(extras)}")
    values = {**_DEFAULTS[method], **supplied}
    for key, x in values.items():
        if key == "margin":
            values[key] = _number(key, x)
            if not 0 <= values[key] < 1:
                raise ValueError("margin must be in [0, 1)")
        else:
            values[key] = _probability(key, x)
    if method == "sprt" and values["p_bad"] >= values["p_good"]:
        raise ValueError("require p_bad < p_good")
    if method == "precision" and values["precision"] >= 0.5:
        raise ValueError("precision must be less than 0.5")
    return values


def _interval(n: int, s: int, log_mixture: float, log_alpha: float) -> list[float]:
    """Invert the uniform mixture likelihood ratio around the Bernoulli MLE."""
    if not n:
        return [0.0, 1.0]
    # Keep the outer bisection endpoint and allow for floating-point roundoff.
    cutoff = log_mixture + log_alpha - (n + 1) * 1e-12
    mode = s / n

    def edge(outside: float) -> float:
        inside = mode
        for _ in range(54):
            p = (inside + outside) / 2
            if p == inside or p == outside:
                break
            if s * math.log(p) + (n - s) * math.log1p(-p) < cutoff:
                outside = p
            else:
                inside = p
        return outside

    return [edge(0.0) if s else 0.0, edge(1.0) if s < n else 1.0]


class Monitor:
    """One append-only trial stream. Call add once per observed pair.

    Pass None for the baseline in a candidate-only design. The monitor locks
    after the first boundary, precision stop or cap. Reports are snapshots.
    """

    def __init__(
        self, method: str, *, alpha: float = 0.05, max_pairs: int = 1000, **kwargs
    ) -> None:
        self._options = _parameters(method, kwargs)
        self._method = method
        self._alpha = _probability("alpha", alpha)
        self._log_alpha = math.log(self._alpha)
        self._cap = _integer("max_pairs", max_pairs, 1)
        self._n = self._s = self._gains = self._losses = 0
        self._log_mixture = self._compensation = 0.0
        self._decision = "INCONCLUSIVE"
        self._reason = "continue"
        self._evidence: dict = {}
        if method == "sprt":
            self._sprt()
        elif method == "paired":
            self._paired()
        else:
            self._precision()

    def report(self) -> dict:
        """Return the current decision and evidence without taking another look."""
        result = {
            "method": self._method,
            "alpha": self._alpha,
            "max_pairs": self._cap,
            "parameters": self._options.copy(),
            "pairs": self._n,
            "successes": self._s,
            "accuracy": self._s / self._n if self._n else None,
            "decision": self._decision,
            "reason": self._reason,
            "stop": self._reason != "continue",
            **self._evidence,
        }
        if "interval" in result:
            result["interval"] = result["interval"].copy()
        return result

    def add(self, old: int | None, new: int) -> dict:
        """Append one complete observation and enforce the first stop."""
        if self._reason != "continue":
            raise ValueError("the monitor has already stopped")
        _bit(new)
        if self._method == "paired" or old is not None:
            _bit(old)
        if self._method == "paired":
            self._gains += int(new > old)
            self._losses += int(old > new)
        elif self._method == "precision":
            # Product of predictive probabilities for a Beta(1,1) mixture.
            count = self._s if new else self._n - self._s
            term = math.log((count + 1) / (self._n + 2)) - self._compensation
            updated = self._log_mixture + term
            self._compensation = (updated - self._log_mixture) - term
            self._log_mixture = updated
        self._n += 1
        self._s += new
        if self._method == "sprt":
            self._sprt()
        elif self._method == "paired":
            self._paired()
        else:
            self._precision()
        if self._n >= self._cap and self._reason == "continue":
            self._reason = "max_pairs"
        return self.report()

    def _sprt(self) -> None:
        good, bad = self._options["p_good"], self._options["p_bad"]
        llr = self._s * (math.log(good) - math.log(bad))
        llr += (self._n - self._s) * (math.log1p(-good) - math.log1p(-bad))
        upper = -self._log_alpha
        lower = math.log(self._options["beta"])
        self._evidence = {"log_lr": llr, "upper": upper, "lower": lower}
        if llr >= upper:
            self._decision, self._reason = "PASS", "above_bad"
        elif llr <= lower:
            self._decision, self._reason = "FAIL", "below_good"

    def _paired(self) -> None:
        margin, bet = self._options["margin"], self._options["bet"]
        ties = self._n - self._gains - self._losses

        def log_e(direction: int) -> float:
            def increment(change: int) -> float:
                x = (change + margin) / (1 + margin)
                return math.log1p(direction * bet * x)

            return math.fsum(
                (
                    self._gains * increment(1),
                    self._losses * increment(-1),
                    ties * increment(0),
                )
            )

        positive, negative = log_e(1), log_e(-1)
        bound = math.log(2) - self._log_alpha
        self._evidence = {
            "gains": self._gains,
            "losses": self._losses,
            "ties": ties,
            "delta": (self._gains - self._losses) / self._n if self._n else None,
            "log_e_pass": positive,
            "log_e_fail": negative,
            "boundary": bound,
        }
        if positive >= bound:
            self._decision, self._reason = "PASS", "above_margin"
        elif negative >= bound:
            self._decision, self._reason = "FAIL", "below_margin"

    def _precision(self) -> None:
        interval = _interval(self._n, self._s, self._log_mixture, self._log_alpha)
        lo, hi = interval
        half_width = (hi - lo) / 2
        self._evidence = {
            "interval": interval,
            "midpoint": (lo + hi) / 2,
            "half_width": half_width,
        }
        if self._n and half_width <= self._options["precision"]:
            self._reason = "precision"
            if lo >= self._options["target"]:
                self._decision = "PASS"
            elif hi < self._options["target"]:
                self._decision = "FAIL"


def decide(
    method: str,
    old: list[int],
    new: list[int],
    *,
    alpha: float = 0.05,
    max_pairs: int = 1000,
    **kwargs,
) -> dict:
    """Replay a stream through the first stop and count any unused suffix.

    For sprt and precision old can be empty. For paired each candidate trial
    must have a baseline at the same index. Invalid inputs always raise.
    """
    monitor = Monitor(method, alpha=alpha, max_pairs=max_pairs, **kwargs)
    _bits(old)
    _bits(new)
    if (method == "paired" or old) and len(old) != len(new):
        raise ValueError("expected complete matched observations")
    report = monitor.report()
    for i, value in enumerate(new):
        report = monitor.add(old[i] if old else None, value)
        if report["stop"]:
            break
    report["unused"] = len(new) - report["pairs"]
    return report
