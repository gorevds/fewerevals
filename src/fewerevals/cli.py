"""Find AI regressions with few new grades. Only `run --live`, `fetch`, `publish --upload` and a live panel use the network."""

import argparse
from collections import Counter
from fractions import Fraction
from importlib import import_module
from importlib.util import find_spec
from importlib.resources import files
from inspect import signature
from pathlib import Path
from contextlib import contextmanager
import json
import shutil
import signal
import sys
import time
from threading import current_thread, main_thread
from . import __version__, load, pair, demo, run
from .core import DEPENDENCE
from .runtime import (
    RULES,
    EXACT,
    RANK,
    SEQUENTIAL,
    CheckpointError,
    save,
    _digest,
)
from .data import FORMATS, strict_json
from .evaluate import model_callback, analyze, benchmark, sensitivity

COMMANDS = {
    "run": "Find regressions with few new grades",
    "compare": "Compare two complete result sets",
    "demo": "Compare the rules on synthetic grades",
    "benchmark": "Compare the rules on your saved grades",
}


def parse():
    cli = argparse.ArgumentParser(prog="fewerevals", description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="action")
    for cmd, text in COMMANDS.items():
        p = commands.add_parser(cmd, help=text, description=text + ".")
        # A fixed-sample comparison rejects these options, so its help omits them.
        audit = argparse.SUPPRESS if cmd == "compare" else None
        p.add_argument(
            "file", nargs="?", type=Path, help="Case bank, or the old results"
        )
        p.add_argument(
            "--new", type=Path, help="Candidate export with matching task IDs"
        )
        p.add_argument("--format", choices=FORMATS, default="auto", help="Input format")
        p.add_argument("--score-key", help="Name of the score in a platform export")
        p.add_argument(
            "-o", "--output", type=Path, help="Save the JSON report instead of printing"
        )
        p.add_argument("--html", type=Path, help="Save a readable page")
        p.add_argument("--junit", type=Path, help="Save a JUnit file for CI")
        p.add_argument(
            "--seed",
            type=int,
            help="Repeatable order for a replay of saved grades"
            if audit is None
            else "Seed of the bootstrap intervals (default 0)",
        )
        p.add_argument(
            "--drop",
            type=int,
            help=audit or "Lost successes that make a task a regression (default 1)",
        )
        p.add_argument(
            "--mode",
            choices=("paired", "repeated"),
            help=audit
            or "repeated compares success counts (default). "
            "paired counts previous successes that now fail",
        )
        p.add_argument(
            "--beta",
            help="Error allowance of a statistical rule, such as 1/100"
            if audit is None
            else "Significance level (default 0.05)",
        )
        if cmd != "compare":
            p.add_argument(
                "--dependence",
                choices=DEPENDENCE,
                help="How the random orders of different tasks are related",
            )
        if cmd in ("demo", "benchmark"):
            p.add_argument(
                "--paper",
                action="store_true",
                help="Include the three discrete prefix rules from the paper",
            )
        p.add_argument(
            "--first-rate",
            type=float,
            help=audit
            or "Price of a grade in the first order, such as 0.5 (default 1)",
        )
        p.add_argument(
            "--orders",
            type=int,
            help=audit
            or "Most batches to request (default 3). Only for minimax, adaptive, "
            "static, dual, guard and one-look",
        )
        p.add_argument(
            "--input-price", type=float, help=audit or "Price per million input tokens"
        )
        p.add_argument(
            "--output-price",
            type=float,
            help=audit or "Price per million output tokens",
        )
        if cmd == "run":
            p.add_argument("--config", type=Path, help="JSON file with these settings")
            p.add_argument(
                "--live",
                action="store_true",
                help="Call the configured model. Without it only saved grades are read",
            )
            p.add_argument(
                "--checkpoint", type=Path, help="Ledger for resuming a live run"
            )
            p.add_argument(
                "--resend",
                action="store_true",
                default=None,
                help="Send requests again that failed or were interrupted. "
                "Check their charges first",
            )
            p.add_argument(
                "--rule",
                choices=RULES,
                metavar="RULE",
                help="Decision rule (default adaptive). Exact: "
                + ", ".join(EXACT)
                + ". May omit a loss: "
                + ", ".join(("one-look",) + RANK[1:])
                + ". Sequential monitors: "
                + ", ".join(SEQUENTIAL),
            )
            p.add_argument(
                "--max-calls", type=int, help="Stop before exceeding this many cases"
            )
            p.add_argument("--workers", type=int, help="Parallel calls (default 1)")
            p.add_argument(
                "--width",
                type=int,
                help="Most grades per task in one order of a prefix rule",
            )
        if cmd == "compare":
            p.add_argument(
                "-k", type=int, default=1, help="Attempts for pass@k (default 1)"
            )
            p.add_argument(
                "--bootstrap",
                type=int,
                default=0,
                metavar="DRAWS",
                help="Add an interval for the mean change from this many draws of tasks",
            )
    ahead = commands.add_parser(
        "plan",
        help="Forecast grades and false alarms from old results only",
        description="Forecast grades and false alarms from old results only. "
        "Simulated audits assume that no success rate changed.",
    )
    ahead.add_argument("file", type=Path, help="Old results")
    ahead.add_argument("--format", choices=FORMATS, default="auto", help="Input format")
    ahead.add_argument("--score-key", help="Name of the score in a platform export")
    ahead.add_argument(
        "--drop",
        type=int,
        default=1,
        help="Lost successes that make a task a regression (default 1)",
    )
    ahead.add_argument(
        "--mode",
        choices=("paired", "repeated"),
        default="repeated",
        help="repeated compares success counts (default). "
        "paired counts previous successes that now fail",
    )
    ahead.add_argument(
        "--rule",
        action="append",
        dest="rules",
        choices=EXACT + ("one-look",) + RANK[1:],
        metavar="RULE",
        help="Rule to include. Repeat the option for several rules",
    )
    ahead.add_argument(
        "--orders", type=int, default=3, help="Most batches to request (default 3)"
    )
    ahead.add_argument(
        "--beta",
        default="0.01",
        help="Error allowance of the statistical rules (default 0.01)",
    )
    ahead.add_argument(
        "--dependence",
        choices=DEPENDENCE,
        default="independent",
        help="How the random orders of different tasks are related",
    )
    ahead.add_argument(
        "--first-rate",
        type=float,
        default=1.0,
        help="Price of a grade in the first order (default 1)",
    )
    ahead.add_argument(
        "--repeats", type=int, default=20, help="Simulated audits (default 20)"
    )
    ahead.add_argument("--seed", type=int, default=7, help="First seed (default 7)")
    ahead.add_argument(
        "--target",
        type=float,
        default=0.05,
        help="Largest acceptable chance of a false alarm (default 0.05)",
    )
    ahead.add_argument(
        "-o", "--output", type=Path, help="Save the JSON forecast instead of printing"
    )
    ui = commands.add_parser("ui", help="Local interactive comparison")
    ui.add_argument("--no-browser", action="store_true", help="Print the address only")
    ui.add_argument("--config", type=Path, help="Settings shown in the panel")
    ui.add_argument(
        "--live", action="store_true", help="Enable a configured provider button"
    )
    init = commands.add_parser("init", help="Create a runnable evaluation project")
    init.add_argument(
        "folder",
        nargs="?",
        type=Path,
        default=Path("evals"),
        help="New folder (default evals)",
    )
    init.add_argument(
        "--provider",
        help="Model service for live runs (default ollama)",
        choices=[
            "ollama",
            "openai",
            "openai-compatible",
            "vllm",
            "anthropic",
            "gemini",
        ],
        default="ollama",
    )
    init.add_argument("--model", help="Model name for live runs")
    init.add_argument("--base-url", help="Address of a compatible API")
    init.add_argument(
        "--ci", action="store_true", help="Add a local GitHub Actions workflow"
    )
    commands.add_parser("doctor", help="Check local package availability")
    check = commands.add_parser(
        "sensitivity", help="Repeat archived comparisons in matched orders"
    )
    check.add_argument("file", type=Path, help="Saved grades of both versions")
    check.add_argument(
        "--rule",
        help="Decision rule (default adaptive)",
        choices=EXACT + RANK[1:] + ("one-look",),
        default="adaptive",
    )
    check.add_argument(
        "--mode",
        choices=("paired", "repeated"),
        default="repeated",
        help="repeated compares success counts, paired counts previous successes that now fail",
    )
    check.add_argument(
        "--orders", type=int, default=3, help="Most batches to request (default 3)"
    )
    check.add_argument(
        "--drop",
        type=int,
        default=1,
        help="Lost successes that make a task a regression (default 1)",
    )
    check.add_argument(
        "--repeats", type=int, default=20, help="Number of random orders (default 20)"
    )
    check.add_argument("--seed", type=int, default=7, help="First seed (default 7)")
    check.add_argument(
        "--first-rate",
        type=float,
        default=1,
        help="Price of a grade in the first order (default 1)",
    )
    check.add_argument(
        "--beta", help="Error allowance of a statistical rule, such as 1/100"
    )
    check.add_argument(
        "--dependence",
        choices=DEPENDENCE,
        default="independent",
        help="How the random orders of different tasks are related",
    )
    native = commands.add_parser(
        "rival", help="Run an optional native package on matched trials"
    )
    native.add_argument(
        "package",
        help="Package to run",
        choices=["reliagate", "agentassay", "pinbench", "optstop"],
    )
    native.add_argument("file", type=Path, help="Saved grades of both versions")
    native.add_argument(
        "--settings",
        type=Path,
        help="Local JSON keyword arguments for the package adapter",
    )
    pull = commands.add_parser(
        "fetch", help="Read a hosted experiment with the installed SDK"
    )
    pull.add_argument(
        "platform", choices=["langsmith", "braintrust"], help="Source of the experiment"
    )
    pull.add_argument("project", help="Experiment or project name")
    pull.add_argument("--run-name", help="Experiment name, required for Braintrust")
    pull.add_argument("--score-key", required=True, help="Name of the score to read")
    pull.add_argument("--output", type=Path, required=True, help="New JSON file")
    pub = commands.add_parser(
        "publish", help="Publish aggregate counts only, or save an Inspect log"
    )
    pub.add_argument(
        "platform", choices=["inspect", "langsmith", "braintrust"], help="Destination"
    )
    pub.add_argument("report", type=Path, help="JSON report of a run")
    pub.add_argument("--project", required=True, help="Project name")
    pub.add_argument("--run-name", required=True, help="Name of the new experiment")
    pub.add_argument(
        "--upload",
        action="store_true",
        help="Send the counts. Required for LangSmith and Braintrust",
    )
    return cli


def init(folder, ci, provider="ollama", model=None, base_url=None):
    if not model and provider != "ollama":
        raise ValueError("Provide the deployed --model name")
    if provider == "openai-compatible" and not base_url:
        raise ValueError("Supply the API --base-url")
    config = {
        "provider": provider,
        "model": model or "llama3.2",
        "system": "Reply with the number only.",
    }
    if base_url:
        from .connectors.models import _endpoint

        _endpoint(base_url)
        config["base_url"] = base_url
    root = folder.resolve()
    data = {
        root / "cases.csv": "task,id,input,expected,old,candidate\n"
        + "".join(
            f"addition,{i},What is {i}+1?,{i + 1},1,{int(i != 1)}\n"
            for i in range(1, 11)
        ),
        root / "fewerevals.json": json.dumps(
            {"file": "cases.csv", "rule": "adaptive", "orders": 3, "drop": 2}, indent=2
        ),
        root / "provider.json": json.dumps(
            {
                "file": "cases.csv",
                "rule": "adaptive",
                "drop": 2,
                "orders": 3,
                "model": config,
                "grader": "exact",
                "max_calls": 10,
                "workers": 1,
                "checkpoint": "provider.state",
                "version": "math-v1",
            },
            indent=2,
        ),
    }
    if ci:
        where = Path.cwd().resolve()
        try:
            rel = root.relative_to(where).as_posix()
        except ValueError:
            raise ValueError(
                "Create the CI project under the current repository"
            ) from None
        if not all(c.isalnum() or c in "-_./" for c in rel):
            raise ValueError("Use a simple relative project folder for CI")
        workflow = (
            files("fewerevals").joinpath("workflow.yml").read_text(encoding="utf-8")
        )
        wheel_name = f"fewerevals-{__version__}-py3-none-any.whl"
        here = Path(__file__).resolve().parents[2]
        wheel = here / "dist" / wheel_name
        if not wheel.is_file():
            wheel = where / "dist" / wheel_name
        if not wheel.is_file():
            raise ValueError(f"Run init --ci with {wheel_name} in dist/")
        data[where / ".github/workflows/fewerevals.yml"] = workflow.replace(
            "__WHEEL__", wheel_name
        ).replace("__ROOT__", rel)
        dst = root / "vendor" / wheel_name
        if dst.exists():
            raise FileExistsError("Refusing to overwrite an existing wheel")
    if any(p.exists() for p in data):
        raise FileExistsError("Project file exists, choose another folder")
    for p, v in data.items():
        save(p, v)
    if ci:
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(wheel, dst)
    print(
        "Created", folder, "\nRun: fewerevals run --config", folder / "fewerevals.json"
    )


def readconfig(path):
    if not path:
        return {}
    obj = strict_json(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(obj, dict):
        raise ValueError("Require one configuration object")
    for key in ("file", "new", "checkpoint", "promptfoo"):
        if obj.get(key) is not None:
            if not isinstance(obj[key], str) or not obj[key].strip():
                raise ValueError(f"Configure {key} as a path")
            obj[key] = Path(path).parent / obj[key]
    return obj


def execute(settings, *, live=False, progress=None):
    """Only trusted control-plane settings enter here. Input records cannot select a provider."""
    cfg = dict(settings)
    if cfg.get("rule") in RANK + SEQUENTIAL + ("full",) and "orders" in cfg:
        raise ValueError("Order caps apply to batched policies only")
    history = cfg.pop("file", None)
    if not history:
        raise ValueError("Choose a case file or a config with file")
    fmt = cfg.pop("format", "auto")
    field = cfg.pop("score_key", None)
    rows = load(history, fmt, score_key=field)
    after = cfg.pop("new", None)
    if after:
        rows = pair(rows, load(after, fmt, score_key=field))
    model = cfg.pop("model", None)
    judge = cfg.pop("judge", None)
    promptfoo = cfg.pop("promptfoo", None)
    fn = None
    if promptfoo and judge is not None:
        raise ValueError("Choose Promptfoo assertions or a model grader")
    if live and cfg.get("checkpoint") and not str(cfg.get("version") or "").strip():
        raise ValueError("Supply the frozen model, prompt and grader version")
    if cfg.get("checkpoint"):
        _paths([history, after, promptfoo], [cfg.get("checkpoint")])
    if live != bool(model or promptfoo):
        raise ValueError(
            "Running a trusted provider or Promptfoo configuration requires --live"
        )
    if live:
        if bool(model) == bool(promptfoo) or after:
            raise ValueError("Select exactly one candidate source")
        if "max_calls" not in cfg or type(cfg["max_calls"]) is not int:
            raise ValueError(
                "Configure a maximum number of graded slots with max_calls"
            )
        if any("old" not in r and "score" in r for r in rows):
            rows = [dict(r, old=r["score"]) if "old" not in r else r for r in rows]
        if any("input" not in r or r.get("expected") is None for r in rows):
            raise ValueError(
                "Live evaluation requires input and expected on every case"
            )
        if promptfoo:
            from .connectors.promptfoo import runner

            fn = runner(
                promptfoo, env_names=tuple(cfg.pop("env_names", ())), with_metrics=True
            )
            provider_id = Path(promptfoo).read_text(encoding="utf-8")
        else:
            grader = cfg.pop("grader", "exact")
            if grader not in ("exact", "contains", "json"):
                raise ValueError("Invalid grader")
            unfinished = cfg.pop("unfinished", "stop")
            if (
                not isinstance(model, dict)
                or judge is not None
                and not isinstance(judge, dict)
            ):
                raise ValueError("Models must be JSON objects")
            from .connectors.models import validate
            from .evaluate import score

            for name, options in (("model", model), ("judge", judge)):
                if options is not None:
                    try:
                        validate(**options)
                    except ValueError as exc:
                        raise ValueError(f"Invalid {name} settings. {exc}") from exc
            if judge is None:
                for r in rows:
                    score("", r["expected"], grader)
            fn = model_callback(
                model, grader=grader, judge=judge, unfinished=unfinished
            )
            # Retries cannot change a grade, so a checkpoint may add them later.
            provider_id = [
                part
                if part is None
                else {k: v for k, v in part.items() if k != "retries"}
                for part in (model, judge)
            ]
            provider_id.insert(1, grader)
            # Keep the identity of checkpoints made before this option.
            if unfinished != "stop":
                provider_id.append({"unfinished": unfinished})
        cfg["version"] = _digest([provider_id, cfg.get("version")])
    elif judge:
        raise ValueError("A judge requires a candidate model")
    known = signature(run).parameters.keys() - {"cases", "candidate", "progress"}
    unused = cfg.keys() - known
    if unused:
        raise ValueError("Unknown or unused settings: " + ", ".join(sorted(unused)))
    try:
        return run(rows, fn, progress=progress, **cfg)
    except OSError as exc:
        if cfg.get("checkpoint") is None:
            raise
        # Provider exceptions are handled in the runtime. Never print raw
        # storage exceptions or paths in the CLI or dashboard.
        raise CheckpointError(
            "Checkpoint storage failed. Check free space and permissions. "
            "Reconcile pending requests before retrying."
        ) from exc


def _progress(pause=3):
    """Print the state of a live run on standard error every few seconds."""
    last = None

    def show(order, received, requested):
        nonlocal last
        now = time.monotonic()
        if last is not None and now - last < pause:
            return
        last = now
        print(
            f"Order {order}: {received} of {requested} grades received.",
            file=sys.stderr,
            flush=True,
        )

    return show


@contextmanager
def _graceful_stop(live):
    """Treat a termination request like Ctrl-C, so received grades are saved."""
    if not live or current_thread() is not main_thread():
        yield
        return
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)


def publish(platform, report, project, run_name, upload):
    if platform != "inspect" and not upload:
        raise ValueError("Specify --upload to send aggregate counts")
    module = import_module(
        ".connectors." + ("inspect_ai" if platform == "inspect" else platform),
        __package__,
    )
    return module.publish(report, project=project, run_name=run_name)


def _paths(read, write):
    sources = [Path(p).resolve() for p in read if p is not None]
    dest = [Path(p).resolve() for p in write if p is not None]
    if (
        len(set(dest)) != len(dest)
        or set(dest) & set(sources)
        or any(p.is_dir() for p in dest)
    ):
        raise ValueError(
            "Keep inputs, config, checkpoint and results in distinct paths"
        )


def command(a):
    if a.action is None or a.action == "ui":
        from .web import serve

        return serve(
            getattr(a, "config", None),
            getattr(a, "live", False),
            not getattr(a, "no_browser", False),
        )
    if a.action == "init":
        return init(a.folder, a.ci, a.provider, a.model, a.base_url)
    if a.action == "doctor":
        print(
            f"FewerEvals {__version__} / Python {sys.version.split()[0]} / core ready"
        )
        for pkg in (
            "langsmith",
            "braintrust",
            "inspect_ai",
            "pinbench",
            "optstop",
            "agentassay",
            "reliagate",
        ):
            print(pkg, "available" if find_spec(pkg) else "optional, absent")
        print("promptfoo", shutil.which("promptfoo") or "optional, absent")
        return 0
    if a.action == "plan":
        from .preview import plan
        from .summary import outlook

        _paths([a.file], [a.output])
        skip = ("action", "file", "format", "score_key", "output")
        rows = load(a.file, a.format, score_key=a.score_key)
        longest = max(Counter(row["task"] for row in rows).values())
        if 100 < longest <= 200 and a.rules != ["exact"]:
            print(
                "Planning tasks of more than 100 attempts can take a few minutes.",
                file=sys.stderr,
                flush=True,
            )
        res = plan(
            rows,
            **{k: v for k, v in vars(a).items() if k not in skip},
        )
        data = json.dumps(res, indent=2, allow_nan=False)
        if a.output:
            save(a.output, data + "\n")
        else:
            print(data)
        print(outlook(res), file=sys.stderr)
        return 0
    if a.action == "sensitivity":
        from .summary import spread

        report = sensitivity(
            load(a.file),
            **{k: v for k, v in vars(a).items() if k not in ("action", "file")},
        )
        print(json.dumps(report, indent=2))
        print(spread(report), file=sys.stderr)
        return 0
    if a.action == "rival":
        fn = import_module(".connectors." + a.package, __package__).evaluate
        settings = (
            strict_json(a.settings.read_text(encoding="utf-8")) if a.settings else {}
        )
        try:
            res = fn(load(a.file), **settings)
        except ModuleNotFoundError as exc:
            raise ImportError(
                f"{a.package} needs the optional package {exc.name}. See docs/rivals.md"
            ) from exc
        if a.package == "optstop":
            selected, detail = res
            res = dict(selected=len(selected), diagnostics=detail)
        print(json.dumps(res, allow_nan=False, default=str))
        return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}.get(res.get("decision"), 0)
    if a.action == "fetch":
        if a.output.exists() or a.output.suffix.lower() != ".json":
            raise ValueError("Choose a new JSON file")
        if (a.platform == "braintrust") != bool(a.run_name):
            raise ValueError("Only Braintrust requires --run-name")
        module = import_module(".connectors." + a.platform, __package__)
        names = [a.project] + ([a.run_name] if a.run_name else [])
        records = module.fetch(*names, score_key=a.score_key)
        save(
            a.output, json.dumps(records, ensure_ascii=False, allow_nan=False, indent=2)
        )
        return 0
    if a.action == "publish":
        data = strict_json(a.report.read_text(encoding="utf-8"))
        print(
            json.dumps(
                publish(a.platform, data, a.project, a.run_name, a.upload), default=str
            )
        )
        return 0
    if a.junit and a.action not in ("run", "compare"):
        raise ValueError("JUnit requires run or compare")
    outputs = [a.output, a.html, a.junit]
    _paths([a.file, a.new, getattr(a, "config", None)], outputs)
    options = {
        k: v
        for k, v in vars(a).items()
        if v is not None
        and k
        not in (
            "action",
            "config",
            "file",
            "new",
            "format",
            "score_key",
            "output",
            "html",
            "junit",
            "live",
            "k",
            "bootstrap",
        )
    }
    if a.action == "run":
        cfg = readconfig(a.config)
        if a.file:
            cfg["file"] = a.file
        if a.new:
            cfg["new"] = a.new
        if a.format != "auto":
            cfg["format"] = a.format
        if a.score_key:
            cfg["score_key"] = a.score_key
        cfg.update(options)
        _paths(
            [a.config, cfg.get("file"), cfg.get("new"), cfg.get("promptfoo")],
            outputs + [cfg.get("checkpoint")],
        )
        with _graceful_stop(a.live):
            report = execute(cfg, live=a.live, progress=_progress())
    else:
        if not a.file and (a.new or a.action == "compare"):
            raise ValueError("Provide input data")
        rows = load(a.file, a.format, score_key=a.score_key) if a.file else demo()
        if a.new:
            rows = pair(rows, load(a.new, a.format, score_key=a.score_key))
        if a.action == "compare":
            if set(options) - {"seed", "beta"}:
                raise ValueError(
                    "Use -k, --bootstrap, --seed and --beta for fixed-sample comparison"
                )
            try:
                alpha = Fraction("0.05" if a.beta is None else a.beta)
                if not 0 < alpha < 1:
                    raise ValueError
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError("Require 0 < beta < 1") from exc
            report = analyze(
                rows, k=a.k, seed=a.seed or 0, alpha=alpha, bootstrap=a.bootstrap
            )
        else:
            if not a.file:
                options = {"drop": 15, "first_rate": 0.5, "orders": 5, **options}
            report = {"comparison": benchmark(rows, **options)}
    data = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if a.output:
        save(a.output, data + "\n")
    else:
        print(data)
    if a.html or a.junit:
        from .web import export_html, junit

        if a.html:
            save(a.html, export_html(report))
        if a.junit:
            save(a.junit, junit(report))
    # Keep standard output machine readable.
    from .summary import summarize, table

    text = table(report["comparison"]) if "comparison" in report else summarize(report)
    print(text, file=sys.stderr)
    return {"PASS": 0, "FAIL": 1, "INCONCLUSIVE": 2}.get(report.get("decision"), 0)


def main(argv=None):
    try:
        return command(parse().parse_args(argv)) or 0
    except BrokenPipeError:
        return 2
    except KeyboardInterrupt:
        print("FewerEvals interrupted.", file=sys.stderr)
        return 2
    except Exception as e:
        msg = (
            str(e)
            if isinstance(
                e,
                (
                    ValueError,
                    FileNotFoundError,
                    FileExistsError,
                    ImportError,
                    CheckpointError,
                ),
            )
            else type(e).__name__
        )
        print("FewerEvals stopped:", msg, file=sys.stderr)
        return 2
