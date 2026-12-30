"""Optional replay through the installed AgentAssay SPRTRunner."""

from collections import defaultdict
from importlib.metadata import version

from ..data import bit, index
from ..metrics import _integer, _probability


def evaluate(cases, *, p_bad=0.7, p_good=0.9, alpha=0.05, beta=0.05, max_pairs=None):
    """Run AgentAssay on each task's candidate stream in input order.

    Here alpha and beta follow AgentAssay's error directions, false failure
    and false pass respectively. Divide each suite allowance among tasks.
    """
    bad = _probability("p_bad", p_bad)
    good = _probability("p_good", p_good)
    alpha = _probability("alpha", alpha)
    beta = _probability("beta", beta)
    if bad >= good or alpha + beta >= 1:
        raise ValueError("require p_bad < p_good and alpha + beta < 1")
    if max_pairs is not None:
        _integer("max_pairs", max_pairs, 1)
    groups = defaultdict(list)
    for (name, _), row in index(cases).items():
        groups[name].append(bit(row.get("candidate")))

    from agentassay.statistics.sprt import SPRTRunner

    tasks = {}
    failed = []
    statuses = {"accept_h0": "PASS", "accept_h1": "FAIL", "continue": "INCONCLUSIVE"}
    for task, grades in groups.items():
        runner = SPRTRunner(
            p0=good, p1=bad, alpha=alpha / len(groups), beta=beta / len(groups)
        )
        for grade in grades[:max_pairs]:
            result = runner.update(passed=bool(grade))
            if runner.is_decided:
                break
        decision = statuses[result.decision]
        if decision == "FAIL":
            failed.append(task)
        tasks[task] = {
            "decision": decision,
            "pairs": result.trials_used,
            "native": result.model_dump(mode="json"),
        }
    complete = all(t["decision"] != "INCONCLUSIVE" for t in tasks.values())
    return {
        "package": "agentassay",
        "version": version("agentassay"),
        "decision": "FAIL" if failed else "PASS" if complete else "INCONCLUSIVE",
        "complete": complete,
        "regressions": failed,
        "alpha_per_task": alpha / len(groups),
        "beta_per_task": beta / len(groups),
        "calls": sum(t["pairs"] for t in tasks.values()),
        "tasks": tasks,
    }
