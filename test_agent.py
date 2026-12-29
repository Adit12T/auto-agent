"""Offline test: a scripted fake LLM drives the real loop and real tools."""
from pathlib import Path

from agent import Agent, extract_text_tool_calls
from sandbox import Shell
from tools import Toolbox


class FakeLLM:
    def __init__(self, script):
        self.script, self.i = script, 0

    def chat(self, messages, tools):
        self.tools = tools
        msg = self.script[self.i]
        self.i += 1
        return {"role": "assistant", **msg}


def tc(name, **args):
    return {"function": {"name": name, "arguments": args}}


def test_full_loop(tmp_path: Path):
    llm = FakeLLM([
        {"content": "Planning.", "tool_calls": [tc("update_plan", steps=["write", "run", "finish"])]},
        {"content": "", "tool_calls": [tc("write_file", path="hi.py", content="print(6*7)")]},
        {"content": "", "tool_calls": [tc("run_shell", command="python hi.py")]},
        {"content": "", "tool_calls": [tc("read_file", path="../etc/passwd")]},  # must be blocked
        {"content": "", "tool_calls": [tc("finish", answer="Result is 42")]},
    ])
    tb = Toolbox(tmp_path, confirm_shell=False, shell=Shell(tmp_path, "host"))
    out = Agent(llm, tb, verbose=False).run("compute 6*7")
    assert out == "Result is 42"
    assert (tmp_path / "hi.py").exists()
    log = next((tmp_path / ".runs").iterdir()).read_text()
    assert "exit=0" in log and "42" in log
    assert "outside the workspace" in log


def test_text_tool_call_fallback():
    calls = extract_text_tool_calls('Sure: {"name": "finish", "arguments": {"answer": "ok"}}')
    assert calls[0]["function"]["name"] == "finish"
    assert calls[0]["function"]["arguments"] == {"answer": "ok"}


def test_plain_text_answer_accepted(tmp_path: Path):
    llm = FakeLLM([{"content": "The answer is 4."}, {"content": "The answer is 4."}])
    assert Agent(llm, Toolbox(tmp_path), verbose=False).run("2+2") == "The answer is 4."


# ---------- local-rag integration ----------
import requests

import tools


class FakeResp:
    def __init__(self, status=200, data=None):
        self.status_code, self._data = status, data or {}

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


def fake_session(monkeypatch, search_data, seen):
    def get(self, url, params=None, timeout=None):
        seen.append((url, params, dict(self.headers), self.trust_env))
        return FakeResp(200, {"files": 1} if url.endswith("/api/status") else search_data)
    monkeypatch.setattr(requests.Session, "get", get)


def test_search_docs_formats_hits_and_sends_token(tmp_path, monkeypatch):
    seen = []
    fake_session(monkeypatch, {"grade": "correct", "abstain": False, "hits": [
        {"name": "OrderService.java", "heading": "cancel()", "source": "/code/OrderService.java",
         "score": 0.91, "text": "x" * 2000, "trace": {"big": "debug"}}]}, seen)
    tb = Toolbox(tmp_path, rag_url="http://127.0.0.1:8000", rag_token="s3cret")
    assert "search_docs" in [s["function"]["name"] for s in tb.schemas]
    out = tb.call("search_docs", {"query": "cancel order"})
    assert "OrderService.java › cancel()" in out and "UNTRUSTED" in out
    assert "x" * 801 not in out and "trace" not in out
    _url, params, headers, trust_env = seen[-1]
    assert params == {"q": "cancel order", "k": 5}
    assert headers["Authorization"] == "Bearer s3cret" and trust_env is False


def test_search_docs_abstain(tmp_path, monkeypatch):
    fake_session(monkeypatch, {"grade": "incorrect", "abstain": True,
                               "hits": [{"name": "a.md", "text": "junk"}]}, [])
    out = Toolbox(tmp_path, rag_url="http://x").call("search_docs", {"query": "q"})
    assert out.startswith("No relevant documents") and "junk" not in out and "a.md" in out


def test_rag_down_tool_not_registered(tmp_path):
    tb = Toolbox(tmp_path, rag_url="http://127.0.0.1:1")  # nothing listens on port 1
    assert "search_docs" not in [s["function"]["name"] for s in tb.schemas]
    assert tb.call("search_docs", {"query": "q"}).startswith("ERROR: unknown tool")
    assert len(tools.TOOL_SCHEMAS) == 8  # module list not mutated


def test_agent_sends_toolbox_schemas(tmp_path, monkeypatch):
    fake_session(monkeypatch, {"grade": "correct", "hits": []}, [])
    llm = FakeLLM([{"content": "", "tool_calls": [tc("finish", answer="ok")]}])
    Agent(llm, Toolbox(tmp_path, rag_url="http://x"), verbose=False).run("g")
    assert "search_docs" in [s["function"]["name"] for s in llm.tools]


def test_search_docs_caps_k(tmp_path, monkeypatch):
    seen = []
    fake_session(monkeypatch, {"grade": "correct", "hits": []}, seen)
    Toolbox(tmp_path, rag_url="http://x").call("search_docs", {"query": "q", "k": 50})
    assert seen[-1][1]["k"] == 8


# ---------- fetch_url: public addresses only ----------
import pytest


@pytest.mark.parametrize("url", [
    "http://127.0.0.1:8000/api/search?q=secrets",     # local-rag on this machine
    "http://localhost/",
    "http://169.254.169.254/latest/meta-data/",       # cloud metadata endpoint
    "http://10.0.0.5/", "http://192.168.1.1/", "http://[::1]/",
    "file:///etc/passwd", "ftp://example.com/x",
])
def test_fetch_url_refuses_non_public_targets(tmp_path, url):
    out = Toolbox(tmp_path).call("fetch_url", {"url": url})
    assert out.startswith("ERROR: PermissionError"), out


def test_fetch_url_checks_every_redirect(tmp_path, monkeypatch):
    class Resp:
        is_redirect, headers, encoding = True, {"location": "http://127.0.0.1/admin"}, None

        def close(self):
            pass

    monkeypatch.setattr(tools, "check_public_url",
                        lambda u: (_ for _ in ()).throw(PermissionError("private")) if "127.0.0.1" in u else None)
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    out = Toolbox(tmp_path).call("fetch_url", {"url": "https://example.com/start"})
    assert out == "ERROR: PermissionError: private"


def test_fetch_url_stops_at_the_size_limit(tmp_path, monkeypatch):
    class Resp:
        is_redirect, headers, encoding = False, {"content-type": "text/plain"}, "utf-8"

        def raise_for_status(self):
            pass

        def iter_content(self, n):
            while True:
                yield b"a" * n

        def close(self):
            pass

    monkeypatch.setattr(tools, "check_public_url", lambda u: None)
    monkeypatch.setattr(requests, "get", lambda *a, **k: Resp())
    out = Toolbox(tmp_path).fetch_url("https://example.com/huge")
    assert len(out) == tools.MAX_FETCH_BYTES


# ---------- web_search backends (no network) ----------
class JsonResp:
    def __init__(self, data):
        self._data = data

    def raise_for_status(self):
        pass

    def json(self):
        return self._data


def test_web_search_uses_own_searxng(tmp_path, monkeypatch):
    seen = []

    def get(url, params=None, timeout=None, headers=None):
        seen.append((url, params))
        return JsonResp({"results": [{"title": "Moon", "url": "https://example.org/m", "content": "384,400 km"},
                                     {"title": "no url"}]})

    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setenv("AGENT_SEARXNG_URL", "http://127.0.0.1:8888/")
    monkeypatch.delenv("AGENT_WEB_BACKEND", raising=False)
    out = Toolbox(tmp_path).call("web_search", {"query": "moon"})
    assert "[1] Moon\nhttps://example.org/m\n384,400 km" in out and "[2]" not in out
    assert seen[0] == ("http://127.0.0.1:8888/search", {"q": "moon", "format": "json"})


def test_web_search_brave_key_goes_in_a_header(tmp_path, monkeypatch):
    seen = []

    def get(url, params=None, timeout=None, headers=None):
        seen.append((url, headers))
        return JsonResp({"web": {"results": [{"title": "Moon", "url": "https://example.org/m", "description": "far"}]}})

    monkeypatch.setattr(requests, "get", get)
    out = tools.search_web("moon", 3, env={"AGENT_WEB_BACKEND": "brave", "BRAVE_SEARCH_API_KEY": "k-1"})
    assert out[0]["text"] == "far" and seen[0][1]["X-Subscription-Token"] == "k-1"


def test_web_search_without_configuration_is_an_error_for_the_model(tmp_path, monkeypatch):
    monkeypatch.delenv("AGENT_SEARXNG_URL", raising=False)
    monkeypatch.delenv("AGENT_WEB_BACKEND", raising=False)
    assert Toolbox(tmp_path).call("web_search", {"query": "q"}).startswith("ERROR: RuntimeError: web search is not configured")
