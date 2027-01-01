"""Finite null distributions and order corrections for prefix audits.

See Section 4 and Appendices B.7–8 of the regression audit paper, version 13.0.
Every calculation uses only eligible row designs and the predeclared level.
"""

from bisect import bisect_right
from fractions import Fraction as Q
from functools import lru_cache
from math import ceil, comb, lcm

_ORDER_RULES = ("hochberg", "cal-hochberg", "pooled", "cal-pooled")
_RULES = ("exact", "fixed", "closed") + _ORDER_RULES
DEPENDENCE = ("independent", "marginal", "marginal-grid")
MAX_TRIALS = 200
MAX_GRID_ROWS = 2000
MAX_GRID_CUTS = 250000


def _design(design):
    if not isinstance(design, (tuple, list)) or len(design) != 2:
        raise ValueError("Use a pair (n, h) for each row design")
    n, h = design
    if type(n) is not int or type(h) is not int or not 1 <= h <= n:
        raise ValueError("Eligible rows require integer 1 <= h <= n")
    return n, h


def _check_level(beta, rule):
    if rule not in _RULES:
        raise ValueError("Unknown prefix rule")
    if type(beta) is not Q or not 0 < beta < 1:
        raise ValueError("Use a Fraction strictly between zero and one")


def _check_trials(n):
    if n > MAX_TRIALS:
        raise ValueError(
            f"Boundary distributions support up to {MAX_TRIALS} trials per row. "
            "Use exact, fixed, or ordinary Hochberg without grid calibration."
        )


def boundary(design):
    """Return (scores, cumulative probabilities) at exactly h failures.

    Both tuples start with zero for CDF lookups below the first positive atom.
    Every remaining entry is attainable by a uniform permutation at H=h.
    """
    n, h = _design(design)
    _check_trials(n)
    return _boundary(n, h)


@lru_cache(maxsize=64)
def _boundary(n, h):
    # Avoid a module import cycle when the core calls this during an audit.
    from .core import evidence

    # A running minimum is either 1 or the score of a success prefix.
    # Integer keys at this scale preserve order and equality of the fractions.
    points = [[evidence(n, h, x + y, x) for y in range(1, n - h + 1)] for x in range(h)]
    shift = 2 * max(
        (p.denominator.bit_length() for row in points for p in row), default=1
    )
    keys = [[(p.numerator << shift) // p.denominator for p in row] for row in points]
    table = {1 << shift: Q(1)}
    for row, scale in zip(points, keys):
        table.update(zip(scale, row))
    order = sorted(table)
    scores = [table[k] for k in order]
    rank = {k: i for i, k in enumerate(order)}

    # One integer stores a whole column. Its field j counts the prefixes whose
    # minimum has rank at least j, and field 0 counts all of them. Each count
    # is at most C(n, h), so fields of this width never overflow. Meeting a
    # score of rank r clears every field above r.
    denominator = comb(n, h)
    size = (denominator.bit_length() + 7) // 8
    width = 8 * size
    # At (x,y) the counts already in column y arrive from one fewer failure
    # and keep their minima. A new success comes from the updated column y-1.
    columns = [((1 << width * len(scores)) - 1) // ((1 << width) - 1)]
    columns += [0] * (n - h)
    for row in keys:
        for y, key in enumerate(row, start=1):
            kept = (1 << width * (rank[key] + 1)) - 1
            columns[y] += columns[y - 1] & kept

    # At h-1 failures the next failure verifies the row without changing its
    # score. Each such prefix has exactly one continuation at H=h.
    packed = sum(columns).to_bytes(size * len(scores), "little")
    above = [
        int.from_bytes(packed[i : i + size], "little")
        for i in range(0, len(packed), size)
    ]
    above.append(0)
    if above[0] != denominator or any(a <= b for a, b in zip(above, above[1:])):
        raise ArithmeticError("Incomplete boundary distribution")
    cumulative = [Q(denominator - count, denominator) for count in above]
    return (Q(0), *scores), tuple(cumulative)


def lookup(grid, z, calibrated=False):
    """Evaluate the CDF of P or F(P) at z on a grid returned by boundary()."""
    if type(z) not in (int, Q) or not 0 <= z <= 1 or type(calibrated) is not bool:
        raise ValueError("Use an exact score in [0,1] and a Boolean scale flag")
    raw, cdf = grid
    return cdf[bisect_right(cdf if calibrated else raw, z) - 1]


def mass(design, z, calibrated=False):
    """Return the boundary probability of a score at most z on the chosen scale."""
    return lookup(boundary(design), z, calibrated)


def _harmonic(first, last):
    # Balanced addition also handles large closed-Simes rosters.
    if first == last:
        return Q(1, first)
    mid = (first + last) // 2
    return _harmonic(first, mid) + _harmonic(mid + 1, last)


def marginal_level(m, beta, rule):
    """A sufficient level for uniform, possibly dependent orders (B.7)."""
    _check_level(beta, rule)
    if type(m) is not int or m < 0:
        raise ValueError("Require a nonnegative integer count of eligible rows")
    if m <= 1 or rule in ("fixed", "exact"):
        return beta
    if rule == "closed":
        return beta / _harmonic(1, m)
    if rule in ("hochberg", "cal-hochberg"):
        t = min(m, 17)
        divisor = 2 * t * (t + 1 + _harmonic(1, t)) / ((t + 1) * (t + 2))
        return beta / divisor
    return beta / min(_harmonic(1, min(m, 8)), Q(8, 3))


def _grid_args(design, m, beta, rule):
    _check_level(beta, rule)
    if rule not in _ORDER_RULES:
        raise ValueError("Grid risks require a Hochberg or pooled rule")
    if type(m) is not int or not 1 <= m <= MAX_GRID_ROWS:
        raise ValueError(
            f"Use 1 to {MAX_GRID_ROWS} rows for marginal-grid or select marginal"
        )
    n, h = _design(design)
    _check_trials(n)
    # On a common design both pooled gates use k F(P), even on the raw scale.
    return (n, h), rule != "hochberg"


@lru_cache(maxsize=8)
def _multipliers(m):
    common = lcm(*range(1, m + 1))
    return (0, *(common // j for j in range(1, m + 1)))


def _charges(design, m, level, calibrated):
    grid = boundary(design)
    denominator = comb(*design)
    factors = _multipliers(m)
    common = factors[1]
    scale = common * denominator
    jumps = []
    previous = 0
    for t in range(1, m + 1):
        # With c_k the number of paths scoring <= level/k, the charge
        # numerator is t * [c_t + sum_{k<t} (c_k - c_{k+1})/(t-k+1)].
        # Accumulate nonzero jumps using one common integer denominator.
        p = lookup(grid, level / t, calibrated)
        count = denominator * p.numerator // p.denominator
        if t > 1 and previous != count:
            jumps.append((t - 1, previous - count))
        total = common * count + sum(delta * factors[t - k + 1] for k, delta in jumps)
        yield t * total, scale
        previous = count


def grid_risks(design, m, level, rule):
    """Exact worst risks for 1 through m heavy rows on a common design (B.8)."""
    design, calibrated = _grid_args(design, m, level, rule)
    return tuple(
        Q(min(num, den), den) for num, den in _charges(design, m, level, calibrated)
    )


def grid_level(design, m, beta, rule):
    """Select the least-work safe decision region up to beta on a common design."""
    design, calibrated = _grid_args(design, m, beta, rule)
    return _grid_level(design, m, beta, calibrated)


@lru_cache(maxsize=128)
def _grid_level(design, m, beta, calibrated):
    def safe(level):
        # No clipping or reduction needed to compare against beta < 1.
        return all(
            num * beta.denominator <= den * beta.numerator
            for num, den in _charges(design, m, level, calibrated)
        )

    if safe(beta):
        return beta
    raw, cdf = boundary(design)
    scores = cdf if calibrated else raw
    spans = [(z, 1, min(m, beta // z)) for z in scores[1:] if z <= beta]
    if sum(hi for _, _, hi in spans) > MAX_GRID_CUTS:
        raise ValueError(
            f"Grid search exceeds {MAX_GRID_CUTS} candidate levels. Select marginal."
        )

    # A span represents breakpoints k*z, lo <= k <= hi. Taking the weighted
    # median of their midpoints removes at least one quarter of all remaining
    # candidates per step, without storing or sorting the entire grid.
    best = None
    while spans:
        midpoints = sorted((z * ((lo + hi) // 2), hi - lo + 1) for z, lo, hi in spans)
        balance = sum(weight for _, weight in midpoints)
        for pivot, weight in midpoints:
            balance -= 2 * weight
            if balance <= 0:
                break
        if safe(pivot):
            best = pivot
            spans = [(z, max(lo, pivot // z + 1), hi) for z, lo, hi in spans]
        else:
            spans = [(z, lo, min(hi, ceil(pivot / z) - 1)) for z, lo, hi in spans]
        spans = [s for s in spans if s[1] <= s[2]]
    # Ties count as exclusions. If even the first atom is unsafe, a level
    # strictly below it realizes the only safe decision region.
    return best if best is not None else scores[1] / 2


def effective_level(designs, beta, rule, dependence="independent"):
    """Predeclare a level using eligible (length, failure threshold) pairs only.

    The caller must enforce uniform orders. Independent mode additionally
    assumes independent permutations for all rows.
    """
    _check_level(beta, rule)
    if dependence not in DEPENDENCE:
        raise ValueError("Unknown row-order dependence")
    designs = tuple(_design(d) for d in designs)
    if rule in ("cal-hochberg", "pooled", "cal-pooled"):
        for n, _ in designs:
            _check_trials(n)
    if dependence == "independent":
        return beta
    if dependence == "marginal":
        return marginal_level(len(designs), beta, rule)
    if rule == "closed":
        raise ValueError("Use marginal for closed Simes with dependent orders")
    if not designs:
        return beta
    if any(d != designs[0] for d in designs):
        raise ValueError("Marginal-grid requires a common design. Select marginal.")
    if rule in ("exact", "fixed"):
        return beta
    return grid_level(designs[0], len(designs), beta, rule)
