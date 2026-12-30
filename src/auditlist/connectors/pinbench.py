"""Run Pinbench's own batch-boundary test on complete paired attempts."""

from collections import defaultdict
from ..data import bit, index


def evaluate(cases, *, alpha=0.05, alternative="less", max_batches=None):
    """IDs denote common attempt indices. Input order of batches is fixed before scoring."""
    from pinbench.stats import Pair, SequentialState

    if alternative not in ("less", "greater", "two-sided") or not 0 < alpha < 1:
        raise ValueError("Invalid Pinbench design")
    if max_batches is not None and (type(max_batches) is not int or max_batches < 1):
        raise ValueError("Invalid batch cap")
    waves = defaultdict(list)
    for (name, k), case in index(cases).items():
        waves[k].append(
            Pair(
                batch=0,
                task=name,
                baseline_pass=bool(bit(case["old"])),
                candidate_pass=bool(bit(case["candidate"])),
            )
        )
    groups = [{p.task for p in batch} for batch in waves.values()]
    if any(v != groups[0] for v in groups):
        raise ValueError("Pinbench needs complete task waves with shared attempt IDs")
    state = SequentialState()
    for i, wave in enumerate(waves.values(), 1):
        if max_batches is not None and i > max_batches:
            break
        state = state.update(
            [Pair(i, p.task, p.baseline_pass, p.candidate_pass) for p in wave],
            alternative,
        )
        if state.max_e >= 1 / alpha:
            break
    return dict(
        signal=state.max_e >= 1 / alpha,
        alternative=alternative,
        alpha=alpha,
        max_e=state.max_e,
        pairs=state.n_pairs,
        losses=state.n_regress,
        gains=state.n_improve,
    )
