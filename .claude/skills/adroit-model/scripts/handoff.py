"""Drive an ADROIT run through the MCP hand-off without an MCP client: the same tools as ``adroit-mcp``
(``adroit.mcp_server``), called in process. Use it where the ``adroit`` MCP server is not registered in the session;
where it is, call its tools (adroit_run, adroit_next_request, adroit_submit_answer, adroit_status, adroit_stop) instead.

Run from the ADROIT checkout with its environment:

    .venv/bin/python <skill>/scripts/handoff.py run --label NAME -- idea --text "..." --models 1 --budget 1.00 --out runs/x
    .venv/bin/python <skill>/scripts/handoff.py next RUN_ID [--wait 300] [--save request.json]
    .venv/bin/python <skill>/scripts/handoff.py submit RUN_ID REQUEST_ID answer.json [--by "claude-opus-5-5 (subagent)"]
    .venv/bin/python <skill>/scripts/handoff.py status RUN_ID [--lines 30]
    .venv/bin/python <skill>/scripts/handoff.py stop RUN_ID

``next`` prints the request (its system prompt and prompt in full) and, with --save, writes it as JSON. ``submit``
sends the answer file's text unchanged: ADROIT validates it as an API answer and asks again if it is invalid.
"""
from __future__ import annotations

import argparse
import json
import sys

from adroit import mcp_server


def call(name: str, **arguments) -> dict:
    reply = mcp_server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                               "params": {"name": name, "arguments": arguments}})
    said = json.loads(reply["result"]["content"][0]["text"])
    if reply["result"]["isError"]:
        sys.exit(f"{name}: {said.get('error', said)}")
    return said


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--label", default="")
    run.add_argument("args", nargs=argparse.REMAINDER)
    nxt = sub.add_parser("next")
    nxt.add_argument("run_id")
    nxt.add_argument("--wait", type=int, default=300)
    nxt.add_argument("--save", default="")
    sub_ = sub.add_parser("submit")
    sub_.add_argument("run_id")
    sub_.add_argument("request_id")
    sub_.add_argument("answer")
    sub_.add_argument("--by", default="")
    st = sub.add_parser("status")
    st.add_argument("run_id")
    st.add_argument("--lines", type=int, default=30)
    sp = sub.add_parser("stop")
    sp.add_argument("run_id")
    a = ap.parse_args()
    if a.action == "run":
        args = a.args[1:] if a.args[:1] == ["--"] else a.args
        said = call("adroit_run", args=args, label=a.label)
    elif a.action == "next":
        said = call("adroit_next_request", run_id=a.run_id, wait_s=a.wait)
        if a.save and said.get("request_id"):
            with open(a.save, "w") as out:
                json.dump(said, out, indent=1)
    elif a.action == "submit":
        with open(a.answer) as source:
            said = call("adroit_submit_answer", run_id=a.run_id, request_id=a.request_id, text=source.read(),
                        answered_by=a.by)
    elif a.action == "status":
        said = call("adroit_status", run_id=a.run_id, log_lines=a.lines)
    else:
        said = call("adroit_stop", run_id=a.run_id)
    print(json.dumps(said, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
