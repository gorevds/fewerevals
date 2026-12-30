"""Direct optional dependency checks, each in its own isolated environment."""

import json
import sys
from random import Random
from fewerevals import run
from importlib.metadata import version


def cases():
    rng = Random(661)
    return [
        dict(
            task=f"task{t}",
            id=str(j),
            old=int(rng.random() < 0.9),
            candidate=int(rng.random() < (0.4 if t < 5 else 0.9)),
        )
        for t in range(12)
        for j in range(20)
    ]


def main(name):
    bank = cases()
    direct = run(bank, rule="full", drop=6, seed=10)
    ours = run(bank, rule="adaptive", orders=3, drop=6, seed=10, first_rate=0.5)
    assert direct["regressions"] == ours["regressions"]
    result = {
        "version": version(name),
        "direct": direct["calls"],
        "exact_adaptive": ours["calls"],
        "finite_declines": ours["regressions"],
    }
    if name == "pinbench":
        from fewerevals.connectors.pinbench import evaluate

        result.update(evaluate(bank))
    elif name == "optstop":
        from fewerevals.connectors.optstop import evaluate

        kept, detail = evaluate(
            bank,
            params={"draws": 100, "tune": 100},
            processing_order="epoch_interleaved",
            reanalysis_interval=120,
        )
        if not detail or any(r.get("error") for r in detail):
            raise RuntimeError(str(detail)[:500])
        assert 0 < len(kept) <= len(bank)
        result.update(
            used=len(kept),
            groups=len(detail),
            processing_order="epoch_interleaved",
            reanalysis_interval=120,
            draws=100,
            tune=100,
        )
    else:
        raise ValueError("Choose pinbench or optstop")
    print(json.dumps(result, default=str))


if __name__ == "__main__":
    main(sys.argv[1])
