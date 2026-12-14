"""Model requests handed to the person's own assistant, through ADROIT's MCP server (``adroit.mcp_server``).

With ``ADROIT_HANDOFF`` set to a folder, a run makes no request to a provider. Each request, the same one an API key
would send (its system prompt, with the answer's JSON schema, and its conversation), is written to that folder as
``<id>.request.json``; the run then waits for ``<id>.answer.json``. The person's own assistant (Claude Code, or any
other that speaks MCP) reads the request with the server's ``adroit_next_request`` and returns its answer with
``adroit_submit_answer``. ADROIT parses, validates and retries the answer with the same code as an API answer
(``llm.LLMClient.complete_structured``), so a model built this way goes through the same checks as one built on a key.

ADROIT starts no assistant, holds no sign-in and sends nothing anywhere: the assistant is the person's own, run by
them, under its own terms. A hand-off is a transport, as a plan's tool is (``agents.subscription.Transport``): it
stands where the provider's SDK client stands, for either provider's request form. The tokens of a handed-off request
are not reported by anyone, so they are estimated (four characters a token) and counted against the run's cap at the
asked model's API price, so that a cap still bounds the work a run asks for; nothing is billed to an API key.

Text only: a request with an image or a document is refused before it is written, as on a plan's route.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from pathlib import Path

from adroit.agents import subscription
from adroit.agents.subscription import HANDOFF, ROUTES, SubscriptionRefused

POLL_S = 0.5
DEFAULT_TIMEOUT_S = 6 * 3600.0     # a person may take a while to answer; ``ADROIT_HANDOFF_TIMEOUT`` (seconds)
MAX_ANSWER_CHARS = subscription.MAX_ANSWER_CHARS
REQUEST, ANSWER, CANCEL = ".request.json", ".answer.json", ".cancel"


def folder() -> Path | None:
    """The hand-off folder of this process (``config.Settings.handoff``), or None where requests go to a provider."""
    from adroit.core.config import get_settings
    chosen = getattr(get_settings(), "handoff", "") or ""
    return Path(chosen) if chosen else None


def timeout_s() -> float:
    """How long a run waits for one answer (``ADROIT_HANDOFF_TIMEOUT``, seconds; default six hours)."""
    from adroit.core.config import env
    value = env("HANDOFF_TIMEOUT", "").strip()
    try:
        return float(value) if value and float(value) > 0 else DEFAULT_TIMEOUT_S
    except ValueError:
        return DEFAULT_TIMEOUT_S


def write_json(path: Path, data: dict) -> None:
    """Write ``data`` whole or not at all: a reader never sees half a file."""
    part = path.with_name(f".{path.name}.{secrets.token_hex(4)}.part")
    part.write_text(json.dumps(data, indent=1))
    os.replace(part, path)


def pending(where: Path) -> list[dict]:
    """The requests in ``where`` with no answer yet, oldest first."""
    found = []
    for path in sorted(where.glob(f"*{REQUEST}"), key=lambda p: p.stat().st_mtime):
        rid = path.name[:-len(REQUEST)]
        if (where / f"{rid}{ANSWER}").exists() or (where / f"{rid}{CANCEL}").exists():
            continue
        try:
            found.append(json.loads(path.read_text()))
        except (OSError, ValueError):
            continue                       # being written or removed
    return found


def answer(where: Path, request_id: str, text: str, answered_by: str = "") -> None:
    """Return ``text`` as the answer to request ``request_id`` (the MCP server's ``adroit_submit_answer``)."""
    if not request_id or any(c not in "0123456789abcdef" for c in request_id):
        raise ValueError("not a request id")
    if not (where / f"{request_id}{REQUEST}").exists():
        raise ValueError(f"no pending request {request_id} in this run")
    if (where / f"{request_id}{ANSWER}").exists():
        raise ValueError(f"request {request_id} has already been answered")
    write_json(where / f"{request_id}{ANSWER}", {"text": text[:MAX_ANSWER_CHARS], "answered_by": answered_by[:200]})


def _tokens(text: str) -> int:
    return max(1, len(text) // 4)


class HandOff:
    """The hand-off as the provider's client: ``messages.create`` (Anthropic's form) or ``responses.create``
    (OpenAI's) writes one request to the folder and returns the answer written back."""

    def __init__(self, where: Path | None = None):
        self.route = ROUTES[HANDOFF]
        self.folder = where or folder()
        if self.folder is None:
            raise ValueError("ADROIT_HANDOFF names no folder")
        self.messages = type("Messages", (), {"create": staticmethod(self._anthropic)})()
        self.responses = type("Responses", (), {"create": staticmethod(self._openai)})()

    def _anthropic(self, *, model: str, max_tokens: int, messages: list[dict], system: object = "", **_: object):
        instructions = subscription._text(system, self.route) if system else ""
        prompt = subscription._prompt(messages, self.route)
        text, by = self._ask("anthropic", model, max_tokens, instructions, prompt)
        counts = {"input_tokens": _tokens(instructions + prompt), "output_tokens": _tokens(text),
                  "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0, "ephemeral_1h_input_tokens": 0}
        return subscription._Response(text, counts, self._record(model, counts, text, by), anthropic=True)

    def _openai(self, *, model: str, input: list[dict], instructions: str = "",            # noqa: A002
                max_output_tokens: int = 0, **_: object):
        prompt = subscription._prompt(input, self.route)
        text, by = self._ask("openai", model, max_output_tokens, instructions or "", prompt)
        counts = {"input_tokens": _tokens((instructions or "") + prompt), "output_tokens": _tokens(text),
                  "cached_tokens": 0}
        return subscription._Response(text, counts, self._record(model, counts, text, by), anthropic=False)

    def _record(self, model: str, counts: dict, text: str, by: str) -> dict:
        return {"route": HANDOFF, "model": model, "usage": counts, "usage_estimated": True, "text": text,
                "answered_by": by}

    def _ask(self, provider: str, model: str, max_tokens: int, system: str, prompt: str) -> tuple[str, str]:
        """Write the request, wait for its answer, and remove both: (the answer's text, who answered, as said)."""
        self.folder.mkdir(parents=True, exist_ok=True)
        rid = secrets.token_hex(8)
        asked, answered, cancelled = (self.folder / f"{rid}{x}" for x in (REQUEST, ANSWER, CANCEL))
        write_json(asked, {"id": rid, "provider": provider, "model": model, "max_tokens": max_tokens,
                           "system": system, "prompt": prompt, "created": time.time(), "pid": os.getpid()})
        deadline = time.monotonic() + timeout_s()
        try:
            while not answered.exists():
                if cancelled.exists():
                    raise SubscriptionRefused(f"hand-off request {rid} was cancelled. Nothing was sent", 400)
                if time.monotonic() > deadline:
                    raise RuntimeError(f"no answer to hand-off request {rid} within {timeout_s():.0f} s "
                                       "(ADROIT_HANDOFF_TIMEOUT); resume the run to ask again")
                time.sleep(POLL_S)
            said = json.loads(answered.read_text())
        finally:
            for path in (asked, answered, cancelled):
                path.unlink(missing_ok=True)
        text = said.get("text") if isinstance(said, dict) and isinstance(said.get("text"), str) else ""
        by = said.get("answered_by") if isinstance(said, dict) and isinstance(said.get("answered_by"), str) else ""
        return text, by
