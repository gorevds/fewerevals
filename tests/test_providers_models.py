"""Model protocol checks use a loopback server and throwaway credentials."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time

import pytest

from fewerevals.connectors import models


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("TEST_MODEL_KEY", "synthetic-only")
    monkeypatch.setenv("OPENAI_API_KEY", "do-not-forward")
    requests = []
    replies = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            data = self.rfile.read(int(self.headers["Content-Length"]))
            requests.append((self.path, self.headers, json.loads(data)))
            status, body, *extra = replies.pop(0)
            if status == 408:
                time.sleep(0.1)
            self.send_response(status)
            if status == 307:
                self.send_header("Location", "/another-request")
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            try:
                self.wfile.write(
                    body if isinstance(body, bytes) else json.dumps(body).encode()
                )
            except BrokenPipeError:
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(
            target=server.serve_forever, args=(0.01,), daemon=True
        )
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", requests, replies
        finally:
            server.shutdown()
            thread.join()


def chat(text="content"):
    return {
        "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4},
    }


@pytest.mark.parametrize("provider", ["openai", "openai-compatible", "vllm"])
def test_openai_protocol(endpoint, provider):
    url, requests, replies = endpoint
    replies.extend([(200, chat("réponse")), (200, {"choices": chat()["choices"]})])
    values = dict(provider=provider, model="a/model", base_url=url + "/v1/")
    answer = models.generate(
        "α",
        system="s",
        api_key_env="TEST_MODEL_KEY",
        max_tokens=8,
        temperature=0,
        **values,
    )
    assert answer == {"text": "réponse", "input_tokens": 9, "output_tokens": 4}
    path, headers, body = requests[0]
    assert headers["Authorization"] == "Bearer synthetic-only"
    assert path == "/v1/chat/completions"
    length = "max_completion_tokens" if provider == "openai" else "max_tokens"
    assert body == {
        "model": "a/model",
        "stream": False,
        "temperature": 0,
        length: 8,
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "α"},
        ],
    }
    assert models.generate("next", **values) == {
        "text": "content",
        "input_tokens": None,
        "output_tokens": None,
    }
    assert "Authorization" not in requests[1][1]


def test_anthropic(endpoint):
    url, requests, replies = endpoint
    replies.append(
        (
            200,
            {
                "content": [
                    {"type": "thinking", "thinking": "private"},
                    {"type": "text", "text": "x"},
                    {"type": "text", "text": "y"},
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 3,
                    "output_tokens": 2,
                    "cache_creation_input_tokens": 4,
                    "cache_read_input_tokens": 1,
                },
            },
        )
    )
    result = models.generate(
        "q",
        system="s",
        model="model",
        provider="anthropic",
        api_key_env="TEST_MODEL_KEY",
        base_url=url + "/v1",
    )
    assert result == {"text": "xy", "input_tokens": 8, "output_tokens": 2}
    path, headers, data = requests[0]
    assert path == "/v1/messages" and headers["x-api-key"] == "synthetic-only"
    assert headers["anthropic-version"] == "2023-06-01"
    assert data == {
        "model": "model",
        "system": "s",
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": "q"}],
    }


def test_gemini(endpoint):
    url, requests, replies = endpoint
    replies.append(
        (
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "private", "thought": True},
                                {"text": "answer"},
                            ]
                        },
                        "finishReason": "STOP",
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 13,
                    "candidatesTokenCount": 2,
                    "thoughtsTokenCount": 6,
                },
            },
        )
    )
    result = models.generate(
        "q",
        provider="gemini",
        model="models/test-1.0",
        system="s",
        max_tokens=20,
        api_key_env="TEST_MODEL_KEY",
        base_url=url + "/v1beta",
    )
    assert result == {"text": "answer", "input_tokens": 13, "output_tokens": 8}
    path, headers, data = requests[0]
    assert headers["x-goog-api-key"] == "synthetic-only"
    assert path == "/v1beta/models/test-1.0:generateContent"
    assert data["systemInstruction"] == {"parts": [{"text": "s"}]}
    assert data["generationConfig"] == {"maxOutputTokens": 20}
    assert data["contents"] == [{"role": "user", "parts": [{"text": "q"}]}]


def test_ollama_and_judge(endpoint):
    url, requests, replies = endpoint

    def reply(content):
        return 200, {
            "done": True,
            "message": {"content": content},
            "prompt_eval_count": 8,
            "eval_count": 2,
        }

    replies.extend([reply("answer"), reply(" 0\n"), reply("1"), reply("1 because")])
    options = dict(provider="ollama", model="model", base_url=url)
    answer = models.generate("q", max_tokens=200, **options)
    assert answer == {"text": "answer", "input_tokens": 8, "output_tokens": 2}
    path, headers, data = requests[0]
    assert path == "/api/chat" and "Authorization" not in headers
    assert data["stream"] is False and data["options"] == {"num_predict": 200}
    assert (
        models.grade("q", expected="x", output=answer["text"], **options)["score"] == 0
    )
    assert json.loads(requests[1][2]["messages"][-1]["content"]) == {
        "answer": "answer",
        "reference": "x",
        "question": "q",
    }
    assert models.grade("q", expected="x", output="x", **options)["score"] == 1
    with pytest.raises(RuntimeError, match="binary"):
        models.grade("q", expected="x", output="x", **options)


@pytest.mark.parametrize(
    "status,body",
    [
        (307, {}),
        (429, {"message": "synthetic-only"}),
        (503, b"private"),
        (200, b'{"choices":[],"choices":[{"message":{"content":"1"}}]}'),
        (200, b"private"),
        (200, {"error": "private"}),
        (200, {}),
        (200, {**chat(), "usage": {"prompt_tokens": True}}),
        (200, {**chat(), "usage": {"completion_tokens": -1}}),
        (
            200,
            {"choices": [{"message": {"content": "part"}, "finish_reason": "length"}]},
        ),
        (200, {"choices": [{"message": {"content": None}}]}),
        (200, {"choices": chat()["choices"] * 2}),
    ],
)
def test_bad_request_no_redirect_retry_or_leaks(endpoint, status, body):
    url, requests, replies = endpoint
    replies.append((status, body))
    with pytest.raises(RuntimeError) as err:
        models.generate(
            "private",
            provider="openai",
            model="test",
            base_url=url,
            api_key_env="TEST_MODEL_KEY",
        )
    assert "synthetic-only" not in str(err.value)
    assert "private" not in str(err.value)
    assert len(requests) == 1


CUT, REFUSED, EMPTY = "cut off at a token limit", "refused", "returned no text"


@pytest.mark.parametrize(
    "provider, body, message, tokens",
    [
        (
            "openai",
            {
                "choices": [{"message": {"content": "pa"}, "finish_reason": "length"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 9},
            },
            CUT,
            (3, 9),
        ),
        (
            "openai",
            {"choices": [{"message": {"content": None, "refusal": "private"}}]},
            REFUSED,
            (None, None),
        ),
        ("vllm", chat(""), EMPTY, None),
        (
            "anthropic",
            {
                "content": [{"type": "thinking", "thinking": "private"}],
                "stop_reason": "max_tokens",
                "usage": {"input_tokens": 4, "output_tokens": 1024},
            },
            CUT,
            (4, 1024),
        ),
        (
            "anthropic",
            {"content": [], "stop_reason": "refusal", "usage": {"input_tokens": 4}},
            REFUSED,
            (4, None),
        ),
        (
            "gemini",
            {"candidates": [{"finishReason": "MAX_TOKENS", "content": {}}]},
            CUT,
            (None, None),
        ),
        (
            "gemini",
            {"promptFeedback": {"blockReason": "SAFETY"}},
            REFUSED,
            (None, None),
        ),
        (
            "ollama",
            {"done": True, "done_reason": "length", "message": {"content": "pa"}},
            CUT,
            (None, None),
        ),
    ],
)
def test_unfinished_answers_stop_or_fail(endpoint, provider, body, message, tokens):
    from fewerevals import run
    from fewerevals.data import UnfinishedAnswer
    from fewerevals.evaluate import model_callback

    url, requests, replies = endpoint
    options = dict(
        provider=provider, model="test", base_url=url, api_key_env="TEST_MODEL_KEY"
    )
    replies.extend([(200, body)] * 3)
    with pytest.raises(UnfinishedAnswer, match=message) as err:
        models.generate("q", **options)
    assert "private" not in str(err.value)
    bank = [dict(task="t", id="1", input="q", expected="x", old=1)]
    stopped = run(bank, model_callback(options), mode="paired")
    assert stopped["decision"] == "INCONCLUSIVE" and message in stopped["reason"]
    failed = run(bank, model_callback(options, unfinished="fail"), mode="paired")
    assert failed["regressions"] == ["t"] and len(requests) == 3
    if tokens:
        assert (failed["input_tokens"], failed["output_tokens"]) == tokens


@pytest.mark.parametrize(
    "provider, body",
    [
        ("ollama", {"done": True, "done_reason": "load", "message": {"content": ""}}),
        ("openai", {"choices": [{"message": {"content": "1"}, "finish_reason": None}]}),
        ("openai", {"choices": [{"message": {"content": None}}]}),
        ("anthropic", {"content": [], "stop_reason": "private prompt"}),
        ("gemini", {"candidates": [{"finishReason": "OTHER", "content": {}}]}),
        ("gemini", {"candidates": []}),
    ],
)
def test_unclear_responses_never_count_as_failures(endpoint, provider, body):
    from fewerevals import run
    from fewerevals.evaluate import model_callback

    url, _, replies = endpoint
    replies.append((200, body))
    options = dict(
        provider=provider, model="test", base_url=url, api_key_env="TEST_MODEL_KEY"
    )
    bank = [dict(task="t", id="1", input="q", expected="x", old=1)]
    report = run(bank, model_callback(options, unfinished="fail"), mode="paired")
    assert report["decision"] == "INCONCLUSIVE"
    assert "private" not in str(report)


def test_unfinished_verdict_always_stops(endpoint):
    from fewerevals import run
    from fewerevals.evaluate import model_callback

    url, _, replies = endpoint
    replies.extend([(200, chat("answer")), (200, chat(""))])
    options = dict(provider="vllm", model="test", base_url=url)
    callback = model_callback(options, judge=options, unfinished="fail")
    bank = [dict(task="t", id="1", input="q", expected="x", old=1)]
    assert run(bank, callback, mode="paired")["decision"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="unfinished must be stop or fail"):
        model_callback(options, unfinished="retry")


def test_retries_only_for_declined_requests(endpoint, monkeypatch):
    url, requests, replies = endpoint
    waits = []
    monkeypatch.setattr(models.time, "sleep", waits.append)
    options = dict(provider="vllm", model="test", base_url=url)
    replies.extend([(429, {}, ("Retry-After", "7")), (529, {}), (200, chat("4"))])
    assert models.generate("q", retries=2, **options)["text"] == "4"
    assert waits == [7, 2] and len(requests) == 3
    assert requests[0][2] == requests[1][2] == requests[2][2]

    replies.extend([(429, {})] * 3)
    with pytest.raises(RuntimeError, match="HTTP 429"):
        models.generate("q", retries=2, **options)
    assert waits == [7, 2, 1, 2] and not replies

    # Without the setting, after a long wait or another error nothing repeats.
    for status, extra, retries in (
        (429, [], 0),
        (429, [("Retry-After", "3600")], 5),
        (500, [], 5),
        (503, [("Retry-After", "1")], 5),
    ):
        replies.append((status, {}, *extra))
        with pytest.raises(RuntimeError, match=f"HTTP {status}"):
            models.generate("q", retries=retries, **options)
        assert not replies and len(waits) == 4
    for bad in (-1, 21, True, 1.0, "2"):
        with pytest.raises(ValueError, match="retries must be an integer"):
            models.validate(retries=bad, **options)


def test_timeout(endpoint):
    url, requests, replies = endpoint
    replies.append((408, {}))
    with pytest.raises(RuntimeError):
        models.generate(
            "q", model="local", provider="ollama", base_url=url, timeout=0.01
        )
    assert len(requests) <= 1


@pytest.mark.parametrize(
    "bad",
    [
        {"provider": "missing"},
        {"model": ""},
        {"api_key_env": "bad value"},
        {"api_key_env": "TEST_UNDEFINED_KEY"},
        {"max_tokens": True},
        {"timeout": 0},
        {"temperature": float("nan")},
        {"provider": "gemini", "model": "../path"},
        {"base_url": "https://user:pass@example.org"},
        {"base_url": "http://example.org"},
        {"base_url": "http://127.0.0.1?key=value"},
        {"base_url": "http://127.0.0.1#foo"},
        {"base_url": "file:///tmp"},
        {"base_url": "https://example.org:90000"},
    ],
)
def test_invalid_config_never_submits(monkeypatch, bad):
    monkeypatch.delenv("TEST_UNDEFINED_KEY", raising=False)
    monkeypatch.setattr(
        models, "_post", lambda *args: pytest.fail("unexpected request")
    )
    values = {"provider": "ollama", "model": "test", **bad}
    with pytest.raises(ValueError):
        models.generate("input", **values)


def test_historical_and_live_costs(endpoint):
    from fewerevals import run
    from fewerevals.evaluate import model_callback

    url, requests, replies = endpoint
    replies.extend([(200, chat("2")), (200, chat("1"))])
    options = dict(provider="vllm", base_url=url, model="test")
    evaluate = model_callback(options, judge=options)
    cases = [
        {"task": "arithmetic", "id": "1", "old": 1, "input": "1+1?", "expected": "2"}
    ]
    result = run(cases, candidate=evaluate, max_calls=1, input_price=1, output_price=2)
    assert result["decision"] == "PASS"
    assert result["calls"] == 1 and len(requests) == 2
    assert result["input_tokens"] == 18 and result["output_tokens"] == 8
    assert result["cost"] == pytest.approx((18 + 2 * 8) / 1e6)
    replay = run(
        [{**cases[0], "candidate": 1, "input_tokens": 18, "output_tokens": 8}],
        input_price=1,
        output_price=2,
    )
    assert replay["cost"] == result["cost"] and len(requests) == 2


def test_transport_error_cannot_be_a_grade(endpoint):
    from fewerevals import run
    from fewerevals.evaluate import model_callback

    url, requests, replies = endpoint
    replies.append((500, {"error": "failed"}))
    case = {"task": "arithmetic", "id": "1", "old": 1, "input": "1+1?", "expected": "2"}
    callback = model_callback(
        dict(provider="openai-compatible", base_url=url, model="test")
    )
    result = run([case], candidate=callback)
    assert result["decision"] == "INCONCLUSIVE"
    assert (
        result["regressions"] is None and result["cost"] is None and len(requests) == 1
    )


@pytest.mark.parametrize(
    "provider,env_name,header,expected",
    [
        ("openai", "OPENAI_API_KEY", "Authorization", "Bearer synthetic"),
        ("anthropic", "ANTHROPIC_API_KEY", "x-api-key", "synthetic"),
        ("gemini", "GEMINI_API_KEY", "x-goog-api-key", "synthetic"),
    ],
)
def test_default_key_bound_to_default_base(
    monkeypatch, provider, env_name, header, expected
):
    calls = []

    def no_network(endpoint, suffix, headers, body, timeout):
        calls.append((endpoint.scheme, headers))
        raise RuntimeError("no network")

    monkeypatch.setattr(models, "_post", no_network)
    monkeypatch.setenv(env_name, "synthetic")
    for base_url in (None, "https://example.test/other"):
        with pytest.raises(RuntimeError, match="no network"):
            models.generate("q", model="model", provider=provider, base_url=base_url)
    assert calls[0][0] == "https" and calls[0][1][header] == expected
    assert header not in calls[1][1]
