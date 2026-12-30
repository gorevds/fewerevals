"""Optional post-hoc adapter for the AI Security Institute's OptStop package."""

from ..data import index, bit


def evaluate(cases, *, params=None, **options):
    """Treat tasks as items and the appearances of each task as ordered epochs."""
    import pandas as pd
    from optstop import optimal_stopping_posthoc

    counts = {}
    rows = []
    for (task, _), row in index(cases).items():
        counts[task] = counts.get(task, 0) + 1
        rows.append(
            dict(
                group="candidate",
                task=task,
                epoch=counts[task],
                score=bit(row["candidate"]),
            )
        )
    if len(set(counts.values())) != 1:
        raise ValueError("Use a rectangular experiment for OptStop")
    kw = dict(display_progress=False, max_workers=1)
    kw.update(options)
    return optimal_stopping_posthoc(
        pd.DataFrame(rows),
        params={} if params is None else params,
        grouping_columns=["group"],
        sample_id_column="task",
        epoch_column="epoch",
        score_column="score",
        **kw,
    )
