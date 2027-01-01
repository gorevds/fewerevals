"""Talk to the local panel over HTTP."""

from base64 import b64encode
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread
import json

import pytest

from fewerevals import demo
from fewerevals.web import Handler, evaluate_upload, junit

BASE = dict(
    format="demo",
    rule="exact",
    drop=15,
    orders=3,
    first_rate=0.5,
    mode="repeated",
    seed=7,
)
CSV = "task,id,old,candidate\n" + "".join(
    f"t,{i},1,{int(i > 2)}\n" for i in range(1, 9)
)


def csv(text):
    return b64encode(text.encode()).decode()


@pytest.fixture
def panel():
    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.token, server.local = "/secret", f"127.0.0.1:{server.server_port}"
    server.config, server.live, server.submitted = {}, False, False
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def ask(method="POST", path="/secret/run", body=None, **headers):
        connection = HTTPConnection(server.local, timeout=20)
        head = {"Origin": f"http://{server.local}", "Content-Type": "application/json"}
        head.update({k.replace("_", "-"): v for k, v in headers.items()})
        raw = (
            body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        )
        connection.request(method, path, raw, head)
        response = connection.getresponse()
        text = response.read().decode()
        connection.close()
        return response, text

    ask.server = server
    yield ask
    server.shutdown()
    server.server_close()
    thread.join(5)


def test_page_needs_the_token_and_the_local_host(panel):
    response, text = panel("GET", "/secret/")
    assert response.status == 200 and "FewerEvals" in text and "__INIT__" not in text
    assert "default-src 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["Cache-Control"] == "no-store"
    for path in ("/", "/other/", "/secret/run", "/secret/../secret/"):
        assert panel("GET", path)[0].status == 404
    assert panel("GET", "/secret/", Host="example.org")[0].status == 404


def test_post_rejects_other_origins(panel):
    for change in (
        dict(Origin="https://example.org"),
        dict(Origin="null"),
        dict(Host="example.org"),
        dict(Content_Type="text/plain"),
    ):
        response, text = panel(body=BASE, **change)
        assert response.status == 403 and text == "{}"
    assert panel(path="/wrong/run", body=BASE)[0].status == 403


def test_uploads(panel):
    response, text = panel(body=BASE)
    report = json.loads(text)
    assert response.status == 200
    assert report["decision"] == "FAIL" and report["regressions"] == [
        "case-41",
        "case-42",
    ]

    body = {**BASE, "format": "csv", "before": csv(CSV), "drop": 2}
    assert json.loads(panel(body=body)[1])["regressions"] == ["t"]
    body["drop"] = 3
    assert json.loads(panel(body=body)[1])["decision"] == "PASS"

    old = "task,id,score\n" + "".join(f"t,{i},1\n" for i in range(4))
    new = "task,id,score\n" + "".join(f"t,{i},{i % 2}\n" for i in range(4))
    body = {**BASE, "format": "csv", "before": csv(old), "after": csv(new), "drop": 2}
    assert json.loads(panel(body=body)[1])["regressions"] == ["t"]


def test_comparison_and_order_check():
    result = evaluate_upload(
        {
            **BASE,
            "rule": "pooled",
            "beta": "1/100",
            "compare": True,
            "paper": True,
            "sensitivity": True,
        }
    )
    assert len(result["comparison"]) == 12
    assert result["sensitivity"]["repeats"] == 20


@pytest.mark.parametrize(
    "change,message",
    [
        (dict(format="zip"), "Unsupported format"),
        (dict(orders=11), "Panel limit"),
        (dict(drop=0), "drop must be an integer"),
        (dict(format="csv", before=csv("task,id\na,1\n")), ""),
        (dict(format="csv", before="%%%"), ""),
        (dict(format="csv"), "Check your files and configuration"),
        (dict(orders="3"), "Check your files and configuration"),
        (dict(configured=True), "No config selected"),
    ],
)
def test_errors_reach_the_panel_without_paths(panel, change, message):
    response, text = panel(body={**BASE, **change})
    error = json.loads(text)["error"]
    assert response.status == 400 and message in error
    assert "/tmp" not in error and "Traceback" not in error


def test_malformed_requests(panel):
    assert panel(body=b"{")[0].status == 400
    assert panel(body=b"")[0].status == 400
    assert panel(body=b"{}", Content_Length="many")[0].status == 400
    response, text = panel(body=b"{}", Content_Length="16000001")
    assert response.status == 400 and "16 MB" in text


def test_configured_replay_and_single_live_run(panel, tmp_path, monkeypatch):
    path = tmp_path / "cases.csv"
    path.write_text(CSV)
    panel.server.config = {"file": path, "drop": 2}
    response, text = panel(body={"configured": True})
    assert response.status == 200 and json.loads(text)["decision"] == "FAIL"

    calls = []
    monkeypatch.setattr(
        "fewerevals.cli.execute",
        lambda config, live: calls.append(live) or {"ok": live},
    )
    panel.server.live = True
    assert panel(body={"configured": True})[0].status == 400
    assert panel(body={"configured": True, "confirm": True})[0].status == 200
    response, text = panel(body={"configured": True, "confirm": True})
    assert response.status == 400 and "Restart the local panel" in text
    assert calls == [True]


def test_junit_outcomes():
    text = junit(
        {"decision": "INCONCLUSIVE", "tasks": {"a<b": {"status": "UNRESOLVED"}}}
    )
    assert 'errors="2"' in text and "a&lt;b" in text
    text = junit(
        {
            "decision": "FAIL",
            "tasks": {"x": {}, "y": {}, "z": {}},
            "regressions": ["x"],
            "improvements": ["y"],
        }
    )
    assert 'tests="4"' in text and 'failures="2"' in text and 'errors="1"' in text


def test_demo_is_stable():
    assert demo() == demo()


def test_refusal_arrives_before_a_large_body_is_read(panel):
    body = b" " * 20_000_000
    response, text = panel(body=body)
    assert response.status == 400 and "16 MB" in text
    assert panel(body=body[:5_000_000], Origin="https://example.org")[0].status == 403
    assert panel("GET", "/secret/")[0].status == 200


def test_only_the_task_table_scrolls():
    # A limit on every table once hid rules below the tenth row.
    from importlib.resources import files

    page = files("fewerevals").joinpath("panel.html").read_text(encoding="utf-8")
    assert ".scroll{overflow:auto;margin-top:10px}" in page
    assert ".long .scroll{max-height:430px}" in page
    # The run report and the paired comparison each have one.
    assert page.count("classList.add('long')") == 2
