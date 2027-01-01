"""FewerEvals command line. Local runs never submit network requests."""

import argparse
from fractions import Fraction
from importlib import import_module
from importlib.util import find_spec
from importlib.resources import files
from inspect import signature
from pathlib import Path
import json
import shutil
import sys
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


def parse():
    cli = argparse.ArgumentParser(prog="fewerevals", description=__doc__)
    cli.add_argument("--version", action="version", version=__version__)
    commands = cli.add_subparsers(dest="action")
    ui = commands.add_parser("ui", help="Local interactive comparison")
    ui.add_argument("--no-browser", action="store_true")
    ui.add_argument("--config", type=Path)
    ui.add_argument(
        "--live", action="store_true", help="Enable a configured provider button"
    )
    init = commands.add_parser("init", help="Create a runnable evaluation project")
    init.add_argument("folder", nargs="?", type=Path, default=Path("evals"))
    init.add_argument(
        "--provider",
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
    init.add_argument("--model")
    init.add_argument("--base-url")
    init.add_argument(
        "--ci", action="store_true", help="Add a local GitHub Actions workflow"
    )
    commands.add_parser("doctor", help="Check local package availability")
    check = commands.add_parser(
        "sensitivity", help="Repeat archived comparisons in matched orders"
    )
    check.add_argument("file", type=Path)
    check.add_argument(
        "--rule",
        choices=EXACT + RANK[1:] + ("one-look",),
        default="adaptive",
    )
    check.add_argument("--mode", choices=("paired", "repeated"), default="repeated")
    check.add_argument("--orders", type=int, default=3)
    check.add_argument("--drop", type=int, default=1)
    check.add_argument("--repeats", type=int, default=20)
    check.add_argument("--seed", type=int, default=7)
    check.add_argument("--first-rate", type=float, default=1)
    check.add_argument("--beta")
    check.add_argument("--dependence", choices=DEPENDENCE, default="independent")
    native = commands.add_parser(
        "rival", help="Run an optional native package on matched trials"
    )
    native.add_argument(
        "package", choices=["reliagate", "agentassay", "pinbench", "optstop"]
    )
    native.add_argument("file", type=Path)
    native.add_argument(
        "--settings",
        type=Path,
        help="Local JSON keyword arguments for the package adapter",
    )
    pull = commands.add_parser(
        "fetch", help="Read a hosted experiment with the installed SDK"
    )
    pull.add_argument("platform", choices=["langsmith", "braintrust"])
    pull.add_argument("project")
    pull.add_argument("--run-name")
    pull.add_argument("--score-key", required=True)
    pull.add_argument("--output", type=Path, required=True)
    pub = commands.add_parser(
        "publish", help="Publish aggregate counts only, or save an Inspect log"
    )
    pub.add_argument("platform", choices=["inspect", "langsmith", "braintrust"])
    pub.add_argument("report", type=Path)
    pub.add_argument("--project", required=True)
    pub.add_argument("--run-name", required=True)
    pub.add_argument("--upload", action="store_true")
    for cmd in ("demo", "run", "compare", "benchmark"):
        p = commands.add_parser(cmd)
        p.add_argument("file", nargs="?", type=Path)
        p.add_argument(
            "--new", type=Path, help="Candidate export with matching task IDs"
        )
        p.add_argument("--format", choices=FORMATS, default="auto")
        p.add_argument("--score-key")
        p.add_argument("-o", "--output", type=Path)
        p.add_argument("--html", type=Path)
        p.add_argument("--junit", type=Path)
        p.add_argument("--seed", type=int)
        p.add_argument("--drop", type=int)
        p.add_argument("--mode", choices=("paired", "repeated"))
        p.add_argument("--beta")
        if cmd != "compare":
            p.add_argument("--dependence", choices=DEPENDENCE)
        if cmd in ("demo", "benchmark"):
            p.add_argument(
                "--paper",
                action="store_true",
                help="Include the three discrete prefix rules from the paper",
            )
        p.add_argument("--first-rate", type=float)
        p.add_argument(
            "--orders",
            type=int,
            help="Only for minimax, adaptive, static, dual, guard and one-look",
        )
        p.add_argument("--input-price", type=float)
        p.add_argument("--output-price", type=float)
        if cmd == "run":
            p.add_argument("--config", type=Path)
            p.add_argument("--live", action="store_true")
            p.add_argument("--checkpoint", type=Path)
            p.add_argument("--rule", choices=RULES)
            p.add_argument("--max-calls", type=int)
            p.add_argument("--workers", type=int)
            p.add_argument("--width", type=int)
        if cmd == "compare":
            p.add_argument("-k", type=int, default=1)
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


def execute(settings, *, live=False):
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
            fn = model_callback(model, grader=grader, judge=judge)
            provider_id = [model, grader, judge]
        cfg["version"] = _digest([provider_id, cfg.get("version")])
    elif judge:
        raise ValueError("A judge requires a candidate model")
    unused = cfg.keys() - (signature(run).parameters.keys() - {"cases", "candidate"})
    if unused:
        raise ValueError("Unknown or unused settings: " + ", ".join(sorted(unused)))
    try:
        return run(rows, fn, **cfg)
    except OSError as exc:
        if cfg.get("checkpoint") is None:
            raise
        # Provider exceptions are handled in the runtime. Never print raw
        # storage exceptions or paths in the CLI or dashboard.
        raise CheckpointError(
            "Checkpoint storage failed. Check free space and permissions. "
            "Reconcile pending requests before retrying."
        ) from exc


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
    if a.action == "sensitivity":
        print(
            json.dumps(
                sensitivity(
                    load(a.file),
                    **{k: v for k, v in vars(a).items() if k not in ("action", "file")},
                ),
                indent=2,
            )
        )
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
        report = execute(cfg, live=a.live)
    else:
        if not a.file and (a.new or a.action == "compare"):
            raise ValueError("Provide input data")
        rows = load(a.file, a.format, score_key=a.score_key) if a.file else demo()
        if a.new:
            rows = pair(rows, load(a.new, a.format, score_key=a.score_key))
        if a.action == "compare":
            if set(options) - {"seed", "beta"}:
                raise ValueError(
                    "Use -k, --seed and --beta for fixed-sample comparison"
                )
            try:
                alpha = Fraction("0.05" if a.beta is None else a.beta)
                if not 0 < alpha < 1:
                    raise ValueError
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError("Require 0 < beta < 1") from exc
            report = analyze(rows, k=a.k, seed=a.seed or 0, alpha=alpha)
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
    except (KeyboardInterrupt, BrokenPipeError):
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
