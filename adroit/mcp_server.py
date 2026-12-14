"""ADROIT's MCP server: the person's own assistant starts ADROIT runs and answers their model requests.

An MCP client (Claude Code, or any other assistant that speaks the Model Context Protocol) starts this server over
stdio (``adroit-mcp``; for Claude Code, ``claude mcp add adroit -- uv run --project /path/to/ADROIT adroit-mcp``).
Its tools:

- ``adroit_run``: start an ``adroit`` command (the arguments of the command line) in the background, with every model
  request handed off (``agents.handoff``) and no API key: the run cannot spend on one;
- ``adroit_next_request``: the run's next model request, the same system prompt and conversation an API key would
  send; ``adroit_submit_answer``: the assistant's answer to it, which ADROIT validates as it would an API answer;
- ``adroit_status``, ``adroit_runs``, ``adroit_stop``: a run's state and log, the runs, and stopping one.

ADROIT starts no assistant and holds no sign-in: the person runs their own assistant, which calls these tools. The
protocol is JSON-RPC 2.0, one message a line, on stdin and stdout (MCP's stdio transport); nothing else is written to
stdout. Runs live under ``<runs_dir>/handoff/<run id>``: ``requests/`` (the hand-off folder), ``log.txt`` and
``run.json``.
"""
from __future__ import annotations

import json
import os
import secrets
import signal
import subprocess
import sys
import time
from pathlib import Path

PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
# the command a run is: ``adroit``'s own, which then writes its exit code to the file named first, so that a run's end
# is known to a server that did not start it (one restarted by the assistant)
CHILD = """import pathlib, sys
out = pathlib.Path(sys.argv.pop(1))
code = 1
try:
    from adroit.orchestrator.cli import app
    app()
    code = 0
except SystemExit as stop:
    code = stop.code if isinstance(stop.code, int) else (0 if stop.code is None else 1)
finally:
    out.write_text(str(code))
sys.exit(code)
"""
_RUNS: dict[str, subprocess.Popen] = {}

ANSWERING = ("Answer as the requested model would, from this system prompt and conversation alone: nothing else in "
             "your context (this conversation, files, earlier runs) may shape the answer. Reply with only what the "
             "system prompt asks for, usually one JSON object matching its schema, and return it with "
             "adroit_submit_answer. For the answer closest to one made on an API key, have it written by a fresh "
             "subagent with no tools, given only `system` and `prompt`, on the requested model where you can "
             "choose it. ADROIT validates the answer as it would an API answer, and asks again if it is not valid.")


def _root() -> Path:
    from adroit.core.config import get_settings
    return Path(get_settings().runs_dir) / "handoff"


def _run_folder(run_id: str) -> Path:
    if not run_id or any(c not in "0123456789abcdef" for c in run_id):
        raise ValueError("not a run id")
    where = _root() / run_id
    if not (where / "run.json").is_file():
        raise ValueError(f"no run {run_id}")
    return where


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _state(where: Path) -> dict:
    """A run's record, with its state brought up to date: running, or exited with its code (where known)."""
    record = json.loads((where / "run.json").read_text())
    if record.get("state") == "running":
        process = _RUNS.get(record["run_id"])
        written = where / "exit_code"                          # the command's own, written as it ends
        code = process.poll() if process is not None else None
        if written.is_file():
            code = int(written.read_text().strip() or 1)
        elif code is None and process is None and not _alive(record["pid"]):
            code = "unknown"                                   # ended without saying: killed, say
        if code is not None:
            record.update(state="exited", exit_code=code, ended=time.time())
            from adroit.agents.handoff import write_json
            write_json(where / "run.json", record)
    return record


def _tail(path: Path, lines: int) -> str:
    try:
        return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    except OSError:
        return ""


def run(args: list[str], label: str = "") -> dict:
    """Start ``adroit <args>`` in the background with its model requests handed off, and no API key."""
    from adroit.agents.handoff import write_json
    from adroit.core.config import PROJECT_ROOT, child_environment
    if not isinstance(args, list) or not args or not all(isinstance(a, str) for a in args):
        raise ValueError("args must be the adroit command's arguments, as a list of strings")
    run_id = secrets.token_hex(6)
    where = _root() / run_id
    (where / "requests").mkdir(parents=True)
    env = {**child_environment(), "ADROIT_HANDOFF": str(where / "requests"),
           "ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": "", "PYTHONUNBUFFERED": "1"}
    with open(where / "log.txt", "wb") as log:
        process = subprocess.Popen([sys.executable, "-c", CHILD, str(where / "exit_code"), *args],
                                   cwd=PROJECT_ROOT, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    _RUNS[run_id] = process
    record = {"run_id": run_id, "args": args, "label": label[:200], "pid": process.pid, "started": time.time(),
              "state": "running", "folder": str(where)}
    write_json(where / "run.json", record)
    return {**record, "next": "call adroit_next_request with this run_id to answer its model requests"}


def status(run_id: str, log_lines: int = 40) -> dict:
    from adroit.agents.handoff import pending
    where = _run_folder(run_id)
    record = _state(where)
    asked = pending(where / "requests")
    return {**record, "pending_requests": [r["id"] for r in asked],
            "log_tail": _tail(where / "log.txt", max(1, min(int(log_lines), 400)))}


def runs() -> dict:
    found = []
    if _root().is_dir():
        for where in sorted(_root().iterdir(), key=lambda p: p.stat().st_mtime):
            if (where / "run.json").is_file():
                record = _state(where)
                found.append({k: record.get(k) for k in ("run_id", "label", "args", "state", "exit_code")})
    return {"runs": found}


def next_request(run_id: str, wait_s: float = 60.0) -> dict:
    """The run's oldest unanswered request, waiting up to ``wait_s`` seconds for one."""
    from adroit.agents.handoff import pending
    where = _run_folder(run_id)
    deadline = time.monotonic() + max(0.0, min(float(wait_s), 600.0))
    while True:
        asked = pending(where / "requests")
        if asked:
            r = asked[0]
            return {"run_id": run_id, "request_id": r["id"], "model": r["model"], "max_tokens": r["max_tokens"],
                    "system": r["system"], "prompt": r["prompt"], "how_to_answer": ANSWERING,
                    "more_pending": len(asked) - 1}
        record = _state(where)
        if record["state"] != "running" or time.monotonic() >= deadline:
            return {"run_id": run_id, "request_id": None, "state": record["state"],
                    "exit_code": record.get("exit_code"),
                    "note": "no request is waiting" + ("; the run has ended (see adroit_status)"
                                                       if record["state"] != "running" else "; ask again later"),
                    "log_tail": _tail(where / "log.txt", 15)}
        time.sleep(0.5)


def submit_answer(run_id: str, request_id: str, text: str, answered_by: str = "") -> dict:
    from adroit.agents.handoff import answer
    where = _run_folder(run_id)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("the answer is empty")
    answer(where / "requests", request_id, text, answered_by)
    return {"run_id": run_id, "request_id": request_id, "accepted": True,
            "next": "ADROIT validates it; call adroit_next_request for the next request (a retry, if it was invalid)"}


def stop(run_id: str) -> dict:
    where = _run_folder(run_id)
    record = _state(where)
    if record["state"] == "running":
        try:
            os.killpg(record["pid"], signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
        process = _RUNS.get(run_id)
        if process is not None:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(record["pid"], signal.SIGKILL)
    return status(run_id, 15)


def _schema(properties: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": properties, "required": required, "additionalProperties": False}


RUN_ID = {"type": "string", "description": "the run id adroit_run returned"}
TOOLS = [
    {"name": "adroit_run", "function": run,
     "description": "Start an ADROIT command in the background, with every model request handed to you (answer them "
                    "with adroit_next_request and adroit_submit_answer) and no API key, so the run cannot spend on "
                    "one. `args` are the command line's arguments after `adroit`, e.g. [\"idea\", \"--text\", "
                    "\"a scalar singlet with a Z2 symmetry\", \"--budget\", \"1.00\"]. A paid command's --budget still "
                    "caps the work, counted at the requested model's API price from estimated tokens.",
     "inputSchema": _schema({"args": {"type": "array", "items": {"type": "string"}},
                             "label": {"type": "string", "description": "a short name for the run"}}, ["args"])},
    {"name": "adroit_next_request", "function": next_request,
     "description": "The run's next model request: the system prompt (with the answer's JSON schema) and the "
                    "conversation that ADROIT would send to the model on an API key. Waits up to wait_s seconds "
                    "(default 60, at most 600) for one; says so when the run has ended.",
     "inputSchema": _schema({"run_id": RUN_ID, "wait_s": {"type": "number"}}, ["run_id"])},
    {"name": "adroit_submit_answer", "function": submit_answer,
     "description": "Return the answer to a model request: only the text the system prompt asks for (usually one "
                    "JSON object). `answered_by` names the model that wrote it, for the run's record.",
     "inputSchema": _schema({"run_id": RUN_ID, "request_id": {"type": "string"}, "text": {"type": "string"},
                             "answered_by": {"type": "string"}}, ["run_id", "request_id", "text"])},
    {"name": "adroit_status", "function": status,
     "description": "A run's state (running or exited, with its exit code), its pending requests and the end of its "
                    "log.",
     "inputSchema": _schema({"run_id": RUN_ID, "log_lines": {"type": "integer"}}, ["run_id"])},
    {"name": "adroit_runs", "function": runs, "description": "The runs started through this server, oldest first.",
     "inputSchema": _schema({}, [])},
    {"name": "adroit_stop", "function": stop, "description": "Stop a run and everything it started.",
     "inputSchema": _schema({"run_id": RUN_ID}, ["run_id"])},
]
_BY_NAME = {t["name"]: t for t in TOOLS}


def handle(message: dict) -> dict | None:
    """One JSON-RPC message in, its response out (None for a notification)."""
    method, mid = message.get("method"), message.get("id")
    if mid is None:
        return None                                    # notifications/initialized and the like
    params = message.get("params") or {}
    if method == "initialize":
        from adroit import __version__
        asked = params.get("protocolVersion")
        result = {"protocolVersion": asked if asked in PROTOCOLS else PROTOCOLS[0],
                  "capabilities": {"tools": {}},
                  "serverInfo": {"name": "adroit", "version": __version__},
                  "instructions": "ADROIT runs whose model requests you answer yourself. " + ANSWERING}
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": [{k: v for k, v in t.items() if k != "function"} for t in TOOLS]}
    elif method == "tools/call":
        tool = _BY_NAME.get(params.get("name"))
        if tool is None:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "unknown tool"}}
        try:
            said, failed = tool["function"](**(params.get("arguments") or {})), False
        except (ValueError, TypeError, OSError) as error:
            said, failed = {"error": str(error)}, True
        result = {"content": [{"type": "text", "text": json.dumps(said, indent=1)}], "isError": failed}
    else:
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"no method {method}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


def main() -> None:
    """Serve MCP over stdio until stdin closes."""
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            message = json.loads(line)
        except ValueError:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        else:
            reply = handle(message) if isinstance(message, dict) else None
        if reply is not None:
            sys.stdout.write(json.dumps(reply) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
