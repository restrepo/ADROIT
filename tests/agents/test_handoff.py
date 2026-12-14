"""Model requests handed to the person's own assistant through ADROIT's MCP server (``agents.handoff``,
``adroit.mcp_server``). The assistant is stood in for by a thread that answers the requests written to the folder:
no assistant is started and no request is sent anywhere."""
from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from adroit import mcp_server
from adroit.agents import handoff, subscription
from adroit.agents.llm import LLMClient, OpenAIClient
from adroit.core.config import get_settings


class Weather(BaseModel):
    city: str
    temp_c: float


ANSWER = '{"city": "Nice", "temp_c": 20.0}'


@pytest.fixture
def handed(monkeypatch, tmp_path):
    """Every request of this process handed off to a folder of the test's."""
    where = tmp_path / "requests"
    monkeypatch.setattr(get_settings(), "handoff", str(where))
    return where


class Assistant:
    """Answers each request written to ``where`` with the next of ``answers``, recording what it was asked."""

    def __init__(self, where, answers):
        self.where, self.answers, self.asked = where, list(answers), []
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        deadline = time.monotonic() + 20
        while self.answers and time.monotonic() < deadline:
            if self.where.is_dir():
                for request in handoff.pending(self.where):
                    self.asked.append(request)
                    handoff.answer(self.where, request["id"], self.answers.pop(0), "a stand-in")
            time.sleep(0.05)


def test_the_hand_off_is_chosen_by_its_folder_and_is_never_a_plan(handed, monkeypatch) -> None:
    assert subscription.route_for("anthropic") == subscription.route_for("openai") == subscription.HANDOFF
    assert isinstance(subscription.transport_for("anthropic"), handoff.HandOff)
    assert subscription.HANDOFF not in subscription.ENABLED and subscription.offered("anthropic") is None
    assert subscription.route_words("handoff") == "your own assistant, through ADROIT's MCP hand-off"
    monkeypatch.setattr(get_settings(), "handoff", "")
    assert subscription.route_for("anthropic") == subscription.API


def test_a_request_is_handed_off_whole_and_its_answer_validated(handed) -> None:
    assistant = Assistant(handed, [ANSWER])
    client = LLMClient(model="claude-sonnet-5", api_key="")
    assert client.route == "handoff" and not client.missing_credentials
    got = client.complete_structured("You report the weather.", [{"role": "user", "content": "Weather in Nice?"}],
                                     Weather)
    assert got == Weather(city="Nice", temp_c=20.0)
    (asked,) = assistant.asked
    assert asked["model"] == "claude-sonnet-5" and asked["provider"] == "anthropic"
    assert asked["system"].startswith("You report the weather.") and '"temp_c"' in asked["system"]   # the schema
    assert asked["prompt"] == "Weather in Nice?"
    assert list(handed.iterdir()) == []                 # the request and its answer are removed


def test_an_invalid_answer_is_asked_again_as_on_an_api_key(handed) -> None:
    assistant = Assistant(handed, ["not json", ANSWER])
    got = LLMClient(model="claude-sonnet-5", api_key="").complete_structured(
        "You report the weather.", [{"role": "user", "content": "Weather in Nice?"}], Weather)
    assert got.city == "Nice" and len(assistant.asked) == 2
    assert "That was not valid" in assistant.asked[1]["prompt"] and "not json" in assistant.asked[1]["prompt"]


def test_openai_s_request_form_is_handed_off_too(handed) -> None:
    assistant = Assistant(handed, [ANSWER])
    got = OpenAIClient(model="gpt-6.2-astra", api_key="").complete_structured(
        "You report the weather.", [{"role": "user", "content": "Weather in Nice?"}], Weather)
    assert got.temp_c == 20.0 and assistant.asked[0]["provider"] == "openai"


def test_the_answer_is_counted_from_estimated_tokens_and_recorded(handed) -> None:
    Assistant(handed, [ANSWER])
    response = handoff.HandOff().messages.create(model="claude-sonnet-5", max_tokens=100, system="s" * 400,
                                                 messages=[{"role": "user", "content": "p" * 400}])
    assert response.usage.input_tokens == 200 and response.usage.output_tokens == len(ANSWER) // 4
    record = response.model_dump()
    assert record["route"] == "handoff" and record["usage_estimated"] and record["answered_by"] == "a stand-in"


def test_an_image_is_refused_before_anything_is_written(handed) -> None:
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}
    with pytest.raises(subscription.SubscriptionRefused, match="text only"):
        handoff.HandOff().messages.create(model="claude-sonnet-5", max_tokens=10,
                                          messages=[{"role": "user", "content": [image]}])
    assert not handed.exists() or list(handed.iterdir()) == []


def test_a_cancelled_or_unanswered_request_stops_the_run(handed, monkeypatch) -> None:
    def cancel():
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            for request in handoff.pending(handed) if handed.is_dir() else []:
                (handed / f"{request['id']}{handoff.CANCEL}").touch()
                return
            time.sleep(0.05)
    threading.Thread(target=cancel, daemon=True).start()
    with pytest.raises(subscription.SubscriptionRefused, match="cancelled"):
        handoff.HandOff().messages.create(model="claude-sonnet-5", max_tokens=10,
                                          messages=[{"role": "user", "content": "hi"}])
    monkeypatch.setenv("ADROIT_HANDOFF_TIMEOUT", "0.3")
    with pytest.raises(RuntimeError, match="no answer"):
        handoff.HandOff().messages.create(model="claude-sonnet-5", max_tokens=10,
                                          messages=[{"role": "user", "content": "hi"}])
    assert list(handed.iterdir()) == []


def test_an_answer_needs_a_pending_request(tmp_path) -> None:
    with pytest.raises(ValueError, match="not a request id"):
        handoff.answer(tmp_path, "../x", "text")
    with pytest.raises(ValueError, match="no pending request"):
        handoff.answer(tmp_path, "abcd", "text")


# --- the MCP server -----------------------------------------------------------------------------------------------

def _call(name, **arguments):
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 7, "method": "tools/call",
                               "params": {"name": name, "arguments": arguments}})
    return json.loads(reply["result"]["content"][0]["text"]), reply["result"]["isError"]


def test_the_server_speaks_mcp(monkeypatch) -> None:
    hello = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                               "params": {"protocolVersion": "2025-06-18", "capabilities": {},
                                          "clientInfo": {"name": "test", "version": "0"}}})
    assert hello["result"]["protocolVersion"] == "2025-06-18" and "tools" in hello["result"]["capabilities"]
    assert mcp_server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    names = [t["name"] for t in mcp_server.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]]
    assert names == ["adroit_run", "adroit_next_request", "adroit_submit_answer", "adroit_status", "adroit_runs",
                     "adroit_stop"]
    assert mcp_server.handle({"jsonrpc": "2.0", "id": 3, "method": "nothing"})["error"]["code"] == -32601
    said, failed = _call("adroit_status", run_id="../../etc")
    assert failed and "not a run id" in said["error"]


def test_a_run_is_started_without_api_keys_and_its_requests_answered(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(get_settings(), "runs_dir", tmp_path)
    started = {}

    class Process(SimpleNamespace):
        def poll(self):
            return None if started.get("running", True) else 0

    def popen(command, **kw):
        started.update(command=command, env=kw["env"], cwd=kw["cwd"])
        return Process(pid=2 ** 22 + 1)
    monkeypatch.setattr(mcp_server.subprocess, "Popen", popen)
    run, failed = _call("adroit_run", args=["idea", "--text", "a scalar singlet", "--budget", "1.00"])
    assert not failed and started["command"][-5:] == ["idea", "--text", "a scalar singlet", "--budget", "1.00"]
    assert started["env"]["ANTHROPIC_API_KEY"] == started["env"]["OPENAI_API_KEY"] == ""
    where = started["env"]["ADROIT_HANDOFF"]
    assert where == str(tmp_path / "handoff" / run["run_id"] / "requests")
    asked = {"id": "00ff", "provider": "anthropic", "model": "claude-sonnet-5", "max_tokens": 9, "system": "S",
             "prompt": "P", "created": 0, "pid": 1}
    handoff.write_json(tmp_path / "handoff" / run["run_id"] / "requests" / "00ff.request.json", asked)
    request, failed = _call("adroit_next_request", run_id=run["run_id"], wait_s=0)
    assert not failed and (request["request_id"], request["system"], request["prompt"]) == ("00ff", "S", "P")
    said, failed = _call("adroit_submit_answer", run_id=run["run_id"], request_id="00ff", text=ANSWER,
                         answered_by="claude-sonnet-5")
    assert not failed and said["accepted"]
    said, failed = _call("adroit_submit_answer", run_id=run["run_id"], request_id="00ff", text=ANSWER)
    assert failed and "already been answered" in said["error"]
    started["running"] = False
    request, _ = _call("adroit_next_request", run_id=run["run_id"], wait_s=5)
    assert request["request_id"] is None and request["state"] == "exited" and request["exit_code"] == 0
    assert [r["run_id"] for r in _call("adroit_runs")[0]["runs"]] == [run["run_id"]]


def test_the_server_runs_over_stdio(tmp_path) -> None:
    import subprocess
    import sys
    lines = [{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2024-11-05"}},
             {"jsonrpc": "2.0", "method": "notifications/initialized"},
             {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}]
    done = subprocess.run([sys.executable, "-m", "adroit.mcp_server"], input="\n".join(map(json.dumps, lines)) + "\n",
                          capture_output=True, text=True, timeout=60, env={**__import__("os").environ,
                                                                           "ADROIT_RUNS_DIR": str(tmp_path)})
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2] and replies[0]["result"]["protocolVersion"] == "2024-11-05"


def test_a_run_records_its_own_exit_code(monkeypatch, tmp_path) -> None:
    """A run's end is known from its own record, also to a server that did not start it."""
    monkeypatch.setattr(get_settings(), "runs_dir", tmp_path)
    run = mcp_server.run(["no-such-command"])
    mcp_server._RUNS.clear()                           # as a restarted server, which holds no process
    deadline = time.monotonic() + 120
    while (said := mcp_server.status(run["run_id"]))["state"] == "running" and time.monotonic() < deadline:
        time.sleep(0.2)
    assert said["state"] == "exited" and said["exit_code"] == 2


def test_a_hand_off_request_says_what_it_is() -> None:
    from adroit.agents.llm import preflight_line
    said = preflight_line("claude-opus-5-5", 0.05, 0.0, 1.0, route="handoff")
    assert said.startswith("hand-off request: claude-opus-5-5, answered by your own assistant, through ADROIT's MCP")
    assert "plan" not in said and "billed to no API key" not in said and "not billed to an API key" in said
