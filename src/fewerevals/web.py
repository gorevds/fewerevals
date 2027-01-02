"""Private local controls and portable reports. No remote assets."""

from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory
import base64
import json
import secrets
import socket
import time
import webbrowser
import xml.etree.ElementTree as ET
from .data import load, pair, demo
from .evaluate import benchmark, sensitivity
from .runtime import run, EXACT, CheckpointError


def junit(report):
    """Treat pending and infrastructure errors as non-passing test outcomes."""
    top = ET.Element("testsuite", name="FewerEvals")

    def add(name, outcome):
        el = ET.SubElement(top, "testcase", classname="audit", name=name)
        if outcome in ("FAIL", "VERIFIED", "CONSISTENCY_LOSS"):
            ET.SubElement(el, "failure", message=outcome)
        if outcome in ("INCONCLUSIVE", "UNRESOLVED"):
            ET.SubElement(el, "error", message=outcome)

    add("release", report.get("decision", "INCONCLUSIVE"))
    for name, r in report.get("tasks", {}).items():
        if "status" in r:
            add(name, r["status"])
        elif name in report.get("regressions", []):
            add(name, "FAIL")
        elif name in report.get("improvements", []):
            add(name, "PASS")
        else:
            add(name, "INCONCLUSIVE")
    top.set("tests", str(len(top)))
    for k in ("failure", "error"):
        top.set(k + "s", str(len(top.findall(".//" + k))))
    return ET.tostring(top, encoding="unicode")


def export_html(report=None, *, enabled=False, live=False):
    data = json.dumps(
        json.dumps(
            dict(report=report, configured=enabled, live=live),
            ensure_ascii=True,
            allow_nan=False,
        )
    )
    return (
        files("fewerevals")
        .joinpath("panel.html")
        .read_text(encoding="utf-8")
        .replace("__INIT__", data.replace("<", "\\u003c"))
    )


def evaluate_upload(payload):
    fmt = payload["format"]
    if fmt not in (
        "demo",
        "csv",
        "json",
        "jsonl",
        "promptfoo",
        "braintrust",
        "langsmith",
        "inspect",
        "reliagate",
    ):
        raise ValueError("Unsupported format")
    if fmt == "demo":
        rows = demo()
    else:
        with TemporaryDirectory() as d:

            def read(name):
                raw = base64.b64decode(payload[name], validate=True)
                path = Path(d) / (
                    name
                    + (
                        ".csv"
                        if fmt == "csv"
                        else ".jsonl"
                        if fmt in ("jsonl", "reliagate")
                        else ".json"
                    )
                )
                path.write_bytes(raw)
                return load(path, fmt, score_key=payload.get("score_key") or None)

            rows = read("before")
            if payload.get("after"):
                rows = pair(rows, read("after"))
    rule = payload["rule"]
    args = {k: payload[k] for k in ("drop", "orders", "first_rate", "mode", "seed")}
    if not (1 <= args["orders"] <= 10) or len(rows) > 150000:
        raise ValueError(
            "Panel limit is 10 orders and 150,000 rows. Use the CLI for larger jobs"
        )
    if rule not in EXACT:
        args["beta"] = payload["beta"]
    args["dependence"] = payload.get("dependence", "independent")
    result = run(rows, rule=rule, **args)
    if payload.get("sensitivity"):
        if len(rows) > 15000:
            raise ValueError("Use the CLI for order checks above 15,000 grades")
        result["sensitivity"] = sensitivity(rows, rule=rule, repeats=20, **args)
    if payload.get("compare"):
        try:
            result["comparison"] = benchmark(
                rows,
                paper=payload.get("paper", False),
                **{**args, "beta": payload["beta"]},
            )
        except ValueError as exc:
            result["comparison_warning"] = str(exc)
    return result


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, data, code=200, kind="application/json"):
        raw = data.encode()
        self.send_response(code)
        for k, v in [
            ("Content-Type", kind + "; charset=utf-8"),
            ("Content-Length", str(len(raw))),
            ("Cache-Control", "no-store"),
            ("Referrer-Policy", "no-referrer"),
            ("X-Frame-Options", "DENY"),
            ("X-Content-Type-Options", "nosniff"),
            (
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src data:",
            ),
        ]:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(raw)

    def matches(self, path):
        return (
            self.headers.get("Host") == self.server.local
            and self.path == self.server.token + path
        )

    def do_GET(self):
        if not self.matches("/"):
            return self.send("{}", 404)
        self.send(
            export_html(enabled=bool(self.server.config), live=self.server.live),
            kind="text/html",
        )

    def refuse(self, body, code):
        """Answer without using the request body, then discard it briefly.

        Closing a socket with unread data can reset the connection before the
        browser sees the answer, notably on Windows.
        """
        self.send(body, code)
        self.close_connection = True
        deadline = time.monotonic() + 2
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            self.connection.settimeout(0.5)
            while time.monotonic() < deadline and self.rfile.read1(65536):
                pass
        except OSError:
            pass

    def do_POST(self):
        if (
            not self.matches("/run")
            or self.headers.get("Origin") != "http://" + self.server.local
            or self.headers.get_content_type() != "application/json"
        ):
            return self.refuse("{}", 403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            n = 0
        if not 0 < n <= 16000000:
            error = "Send a request body of at most 16 MB"
            return self.refuse(json.dumps(dict(error=error)), 400)
        try:
            payload = json.loads(self.rfile.read(n))
            if payload.get("configured"):
                from .cli import execute

                if not self.server.config:
                    raise ValueError("No config selected")
                if self.server.live:
                    if not payload.get("confirm") or self.server.submitted:
                        raise ValueError(
                            "Restart the local panel before a second live run"
                        )
                    self.server.submitted = True
                result = execute(self.server.config, live=self.server.live)
            else:
                result = evaluate_upload(payload)
            body = json.dumps(result, allow_nan=False)
        except Exception as exc:
            detail = (
                str(exc)
                if isinstance(exc, (ValueError, CheckpointError))
                else "Check your files and configuration"
            )
            return self.send(json.dumps(dict(error=detail[:250])), 400)
        self.send(body)


def serve(config=None, live=False, open_browser=True):
    from .cli import readconfig

    if live and not config:
        raise ValueError("Use a trusted --config for live evaluations")
    settings = readconfig(config)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.token = "/" + secrets.token_urlsafe(24)
        server.local = f"127.0.0.1:{server.server_port}"
        server.config, server.live, server.submitted = settings, live, False
        url = f"http://{server.local}{server.token}/"
        print(url, flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            return 0
