"""Model calls on a person's own ChatGPT plan, through Codex, the provider's own tool they have signed in to (OR-05,
1.0.3).

ADROIT's model calls are made with API keys, billed per token. A researcher with a ChatGPT plan and no API account
can instead have OpenAI's models run by **Codex** (``codex exec``), installed and signed in on their own machine.
ADROIT starts the tool as a child process for one request and reads its answer; it never sees, stores or forwards a
sign-in, and offers none of its own. Each person uses their own plan, under its own terms and limits. OpenAI documents
running Codex from scripts and other programs on a ChatGPT sign-in, and plan use by open-source, locally run
applications (its pages as read on 2026-12-09; the deferred list, OR-05).

A route is a transport, not another client: ``Transport`` stands where the provider's SDK client stands in
``agents.llm`` (``OpenAIClient`` takes it as its ``client``), so the request's schema, its validation and retries,
its reservation, journal and settlement are the same code as an API-key request's. A request on a plan is counted
against the run's cap at the model's API price, so a cap means the same amount of model use on either route, and it is
recorded as plan usage (``route`` on its ledger line), never as money billed to an API key.

A route is used only when asked for (``config.Settings.openai_account``); nothing switches to it, or from it to an API
key, by itself. The tool is run with the credentials-free environment every child gets
(``config.child_environment``), so an API key in ADROIT's environment never reaches it, and in a new empty folder.

Codex is an agent: its model can run commands. It is therefore run under a permission profile of ADROIT's
(``_codex_permissions``) that lets those commands read the system's own files and Codex's program, and nothing
else, with no network; and before any request ADROIT asks Codex itself to show that the profile holds
(``codex_restricted``), refusing the route where it does not. Codex takes no limit on its answer's length, so one
request can count for more than was reserved: on a plan that does not freeze the provider (``llm``), and the run's cap
applies to what follows. A tool stopped at its time limit is stopped with everything it started.

``ROUTES`` holds one more transport than a release offers (``ENABLED``): it is switched off, ``route_for`` never
returns it, and nothing in the command line, the workbench or the documentation leads to it (the owner's decision,
2026-12-09; the deferred list, OR-05). Its tests switch it on, so that the code kept is code that works.
"""
from __future__ import annotations

import atexit
import contextlib
import fnmatch
import json
import os
import re
import secrets
import shlex
import shutil
import signal
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

API = "api"
CLAUDE_CODE, CODEX = "claude-code", "codex"
HANDOFF = "handoff"      # not a plan's tool: requests handed to the person's own assistant (``agents.handoff``)
TIMEOUT_S = 1800.0                 # one request: a reasoning model may think for many minutes
STATUS_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class Route:
    """One provider's tool: its command, the provider whose models it runs, and what people call it."""
    key: str
    command: str
    provider: str
    name: str            # "Codex", "Claude Code": plain names, as the providers allow them written
    plan: str            # the plan it draws on, in words
    sign_in: str         # how a person signs in to it
    sign_out: str = ""   # and out of it


ROUTES = {
    CLAUDE_CODE: Route(CLAUDE_CODE, "claude", "anthropic", "Claude Code", "your Claude plan", "claude auth login"),
    CODEX: Route(CODEX, "codex", "openai", "Codex", "your ChatGPT plan", "codex login", "codex logout"),
    # either provider's requests, where ``ADROIT_HANDOFF`` names a folder; never offered as a plan (``ENABLED``)
    HANDOFF: Route(HANDOFF, "", "any", "ADROIT's MCP hand-off", "your own assistant", ""),
}
BY_PROVIDER = {r.provider: r for r in ROUTES.values()}
# the routes a release offers (module docstring): OpenAI's, through Codex. The other is written and switched off.
ENABLED: tuple[str, ...] = (CODEX,)


def offered(provider: str) -> Route | None:
    """The tool a provider's requests may go through on a plan; None where none is offered."""
    return next((r for r in ROUTES.values() if r.provider == provider and r.key in ENABLED), None)


def offered_providers() -> list[str]:
    """The providers a plan's tool is offered for, in ``ROUTES``' order."""
    return [r.provider for r in ROUTES.values() if r.key in ENABLED]


class SubscriptionRefused(RuntimeError):
    """The tool, or its provider, refused the request before any answer: nothing was used of the plan for it.
    ``status_code`` is read by ``llm.unbilled_refusal`` (400: the request cannot go by this route; 401: the tool is
    not installed or not signed in to a plan; 429: the plan's limit is reached), so the request is settled at
    nothing and its reservation released, as an API refusal is."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


class SubscriptionLimit(SubscriptionRefused):
    """The plan's usage limit is reached: a stop the run can be resumed from once the limit resets, never a reason
    to use an API key instead."""

    def __init__(self, route: Route, said: str):
        super().__init__(f"{route.plan} has reached its usage limit ({said.strip()[:200]}): nothing more is sent by "
                         f"{route.name}. Resume this run when the limit resets; ADROIT does not switch to an API key "
                         "by itself", 429)


@dataclass(frozen=True)
class Status:
    """What a route's tool says of itself: whether it is installed, signed in, and to a plan (not an API key)."""
    route: str
    installed: bool = False
    version: str = ""
    signed_in: bool = False
    plan: bool = False
    detail: str = ""           # the plan's kind where the tool names it ("max", "ChatGPT"), never an account

    @property
    def usable(self) -> bool:
        return self.installed and self.signed_in and self.plan

    def words(self) -> str:
        r = ROUTES[self.route]
        if not self.installed:
            return f"{r.name}: not installed (the `{r.command}` command is not on this machine's PATH)"
        if not self.signed_in:
            return f"{r.name} {self.version}: not signed in (run `{r.sign_in}` in a terminal)"
        if not self.plan:
            return (f"{r.name} {self.version}: signed in with an API key, not a plan; ADROIT's own API-key route "
                    "covers that")
        return f"{r.name} {self.version}: signed in to {r.plan}" + (f" ({self.detail})" if self.detail else "")


def _environment() -> dict[str, str]:
    """The tool's environment: ADROIT's without any credential or provider endpoint (``config.child_environment``),
    so it runs on its own sign-in, never on a key ADROIT holds."""
    from adroit.core.config import child_environment
    return child_environment()


STOP_GRACE_S = 5.0                 # between asking a timed-out tool's processes to end and ending them


def _run(command: list[str], *, stdin: str = "", timeout: float, cwd: str | None = None,
         env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Run a tool's command in a process group of its own, and at its time limit stop the whole group: the tool and
    every process it started (the auditor's T3-04, 2026-12-09: only the tool itself had been stopped, and what it had
    started ran on). ``subprocess.TimeoutExpired`` is raised then, as ``subprocess.run`` raises it."""
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace",          # bytes that are not UTF-8
                               cwd=cwd, env=env if env is not None else _environment(), start_new_session=True)
    try:
        out, err = process.communicate(stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        _stop_group(process)
        raise
    except BaseException:
        _stop_group(process)
        raise
    return subprocess.CompletedProcess(command, process.returncode, out, err)


def _stop_group(process: subprocess.Popen) -> None:
    """End a tool's whole process group: asked first, then ended; the tool itself reaped."""
    for sign in (signal.SIGTERM, signal.SIGKILL):
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(process.pid, sign)
        try:
            process.communicate(timeout=STOP_GRACE_S)
            if sign == signal.SIGTERM:
                continue                              # the tool ended: what it started may not have, so end the group
            return
        except subprocess.TimeoutExpired:
            continue
        except (OSError, ValueError):
            return


def status(route: str) -> Status:
    """A route's tool as it reports itself now (its version and sign-in commands; no model request is made). A tool
    that cannot be run or read is reported as it failed, never assumed usable."""
    r = ROUTES[route]
    if shutil.which(r.command) is None:
        return Status(route)
    try:
        said = _run([r.command, "--version"], timeout=STATUS_TIMEOUT_S).stdout
        version = re.search(r"\d+(?:\.\d+)+", said)                 # "2.1.336 (Claude Code)", "codex-cli 0.172.0"
        found = Status(route, installed=True, version=version.group(0) if version else "")
        return _claude_status(found) if route == CLAUDE_CODE else _codex_status(found)
    except (OSError, subprocess.SubprocessError):
        return Status(route, installed=True, detail="its status could not be read")


# --- the tool's own sign-in, started for the person (the workbench's button; the owner, 2026-12-10) -----------------

SIGN_IN_TIMEOUT_S = 300                     # how long a sign-in is waited for before it is stopped
_SIGN_INS: dict[str, subprocess.Popen] = {}


def _spawn(command: list[str]) -> subprocess.Popen:
    """A tool's sign-in, started in a process group of its own: nothing is given to it and nothing it prints is
    read (the address of its sign-in among it), and it has the credentials-free environment every tool gets."""
    return subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            env=_environment(), start_new_session=True)


def begin_sign_in(route: str) -> tuple[str, object]:
    """Start an offered tool's own sign-in (``codex login``) for the person, as they would in a terminal: the tool
    opens its provider's sign-in in their browser and keeps what it is given. It is the tool's sign-in, not
    ADROIT's: ADROIT gives it nothing, reads nothing from it and keeps nothing, and learns whether it worked only
    from the tool's status afterwards (``status``). (Why it could not be started, or ""; the sign-in started, for
    ``signing_in`` and ``stop_sign_in``: its starter follows and ends its own, never another's.)"""
    if route not in ENABLED:
        raise ValueError("no sign-in is offered for this route")
    tool = ROUTES[route]
    if shutil.which(tool.command) is None:
        return Status(route).words(), None
    stop_sign_in(route)                                       # one at a time: an earlier one, still waiting, is ended
    try:
        _SIGN_INS[route] = started = _spawn(shlex.split(tool.sign_in))
    except OSError as error:
        return (f"{tool.name}'s sign-in could not be started ({type(error).__name__}); run `{tool.sign_in}` in a "
                "terminal"), None
    return "", started


def start_sign_in(route: str) -> str:
    """``begin_sign_in``'s first answer: why the sign-in could not be started, or ""."""
    return begin_sign_in(route)[0]


def signing_in(route: str, started: object = None) -> bool:
    """Whether a sign-in started here is still waiting for the person; with ``started``, whether that one is (one
    replaced by a later sign-in is not: the auditor's W1-02, 2026-12-10)."""
    process = _SIGN_INS.get(route)
    if started is not None and process is not started:
        return False
    return process is not None and process.poll() is None


def stop_sign_in(route: str, started: object = None) -> None:
    """End a sign-in started here, with whatever it started; nothing where there is none. With ``started``, only
    that one: a page that waited on a sign-in since replaced never ends the one that replaced it (W1-02)."""
    if started is not None and _SIGN_INS.get(route) is not started:
        return
    process = _SIGN_INS.pop(route, None)
    if process is not None and process.poll() is None:
        _stop_group(process)


def sign_out(route: str) -> str:
    """Sign an offered tool out, by its own command (``codex logout``), as the person would in a terminal: the tool
    removes the sign-in it keeps, for everything on this machine that uses it, not only ADROIT. Nothing it prints is
    shown. Why it did not, or ""."""
    if route not in ENABLED:
        raise ValueError("no sign-out is offered for this route")
    tool = ROUTES[route]
    if shutil.which(tool.command) is None:
        return Status(route).words()
    stop_sign_in(route)
    try:
        done = _run(shlex.split(tool.sign_out), timeout=STATUS_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as error:
        return f"{tool.name} could not be signed out ({type(error).__name__}); run `{tool.sign_out}` in a terminal"
    return "" if done.returncode == 0 else f"{tool.name} did not sign out; run `{tool.sign_out}` in a terminal"


@atexit.register
def _stop_sign_ins() -> None:
    for route in list(_SIGN_INS):
        stop_sign_in(route)


def _claude_status(found: Status) -> Status:
    done = _run(["claude", "auth", "status"], timeout=STATUS_TIMEOUT_S)
    try:
        said = json.loads(done.stdout)
    except ValueError:
        said = {}
    if not isinstance(said, dict) or said.get("loggedIn") is not True:
        return found
    plan = said.get("authMethod") == "claude.ai"
    kind = said.get("subscriptionType")
    return Status(found.route, True, found.version, True, plan, kind if plan and isinstance(kind, str) else "")


def _codex_status(found: Status) -> Status:
    done = _run(["codex", "login", "status"], timeout=STATUS_TIMEOUT_S)
    said = (done.stdout + done.stderr).strip()
    if done.returncode != 0 or not said.lower().startswith("logged in"):
        return found
    plan = "chatgpt" in said.lower()
    return Status(found.route, True, found.version, True, plan)


PROFILE = "adroit"                 # the name of the permission profile Codex is run under
PROBE = "adroit-sandbox-probe"


def _program_roots(command: str) -> list[str]:
    """The folders that hold a tool's own program, which it must read to run: where its command is on the PATH; where
    that is a link, each folder the link leads through; and the folder of the program itself. Each as it is, never
    the folder above it (the auditor's T4-02, 2026-12-10: the folder above a program's ``bin`` had been granted, which
    for a program in ``~/.cargo/bin``, a project's ``bin`` or beside its own ``CODEX_HOME`` held credentials, the
    project's ``.env`` or the tool's sign-in). Never the root, the home folder or a folder above it. ``unsafe_root``
    says where even these hold something of the person's."""
    found = shutil.which(command)
    if found is None:
        return []
    roots, seen, path = [], set(), Path(os.path.abspath(found))
    for _ in range(16):                                   # a chain of links, bounded
        roots.append(path.parent)
        parts = path.parts
        for k in range(2, len(parts)):                    # a folder on the way that is itself a link
            prefix = Path(*parts[:k])
            if prefix.is_symlink():
                roots.append(prefix.parent)
        if not path.is_symlink() or path in seen:
            break
        seen.add(path)
        path = Path(os.path.abspath(path.parent / os.readlink(path)))
    roots.append(Path(os.path.realpath(found)).parent)
    home = Path.home()
    return list(dict.fromkeys(str(r) for r in roots if r != Path(r.anchor) and r != home and r not in home.parents))


WALK_LIMIT = 50_000                # entries looked at under a program folder before it is called too large to check
# names of files that hold credentials, wherever they are (the auditor's T5-01, 2026-12-10: only the first two and
# ``.env.*`` had been known)
SECRET_FILES = ("auth.json", ".env", ".env.*", ".npmrc", ".netrc", ".pypirc", ".git-credentials", "credentials*",
                "*.pem", "*.key", "id_*")


def unsafe_root(root: str) -> str:
    """Why a program folder cannot be given to the tool's commands to read, or "": it is, or holds at any depth, or
    lies above, the tool's own home (``CODEX_HOME``, else ``~/.codex``), where its sign-in is; or it holds, at any
    depth, a file named as credentials are (``SECRET_FILES``: a sign-in, a ``.env``, a key); or it is too large to
    look through. A folder granted is readable to its bottom, so each is looked through whole (T4-02)."""
    folder = Path(os.path.realpath(root))
    tool_home = Path(os.path.realpath(os.environ.get("CODEX_HOME") or Path.home() / ".codex"))
    if folder == tool_home or folder in tool_home.parents:
        return f"{root} holds the tool's own home, where its sign-in is"
    seen = 0
    for here, folders, files in os.walk(folder, followlinks=False):
        seen += len(folders) + len(files)
        if seen > WALK_LIMIT:
            return f"{root} is too large to look through for credentials"
        for name in files:
            if any(fnmatch.fnmatchcase(name, pattern) for pattern in SECRET_FILES):
                return f"{root} holds {name} ({os.path.relpath(os.path.join(here, name), folder)})"
    return ""


# places any program may write to, which ``:minimal`` leaves readable: closed, so that nothing a person or another
# program left there is read (the auditor's T4-01, 2026-12-10: all of ``/tmp`` had stayed readable, a scratch
# checkout's ``.env`` with it; the person's own ``$TMPDIR`` was already refused)
SHARED_TEMPORARY = ("/tmp", "/private/tmp", "/var/tmp", "/private/var/tmp", "/dev/shm")


def profile_options() -> list[str]:
    """The permission profile Codex is run under, and its selection, as ``-c`` options: the commands its model runs
    can read the system's own files (``:minimal``) and Codex's program folders, and nothing else: not the working
    folder, not the person's home, not Codex's sign-in, not the shared temporary folders; with no network (the
    profile's default). The same two options are given to the request (``_codex_permissions``) and to the check
    made before it (``codex_restricted``). The auditor's T3-01 (2026-12-09): Codex's ``read-only`` sandbox stops
    writes, not reads, so a model steered by a prompt's text (a paper's, say) could read ``.env``, Codex's own
    sign-in, or any file the person can, into its answer."""
    entries = {":minimal": "read", **{root: "read" for root in _program_roots("codex")},
               **{place: "deny" for place in SHARED_TEMPORARY}}
    table = ", ".join(f"{json.dumps(path)} = {json.dumps(access)}" for path, access in entries.items())
    return ["-c", f"permissions.{PROFILE}.filesystem={{{table}}}", "-c", f'default_permissions="{PROFILE}"']


def _codex_permissions() -> list[str]:
    """Codex's configuration for one request: the profile (``profile_options``), no web search, and none of its
    skills' instructions or project documents."""
    return [*profile_options(), "-c", 'web_search="disabled"', "-c", "project_doc_max_bytes=0",
            "-c", "skills.include_instructions=false", "-c", "skills.bundled.enabled=false"]


def codex_identity() -> tuple:
    """The Codex program as it is now (its path, size and time of change), for ``Transport._ready``: one changed
    since it was checked (updated during a long run) is checked again (T4-06)."""
    found = shutil.which("codex")
    if found is None:
        return ()
    try:
        stat = os.stat(os.path.realpath(found))
    except OSError:
        return (found,)
    return (os.path.realpath(found), stat.st_size, stat.st_mtime_ns)


def codex_restricted() -> str:
    """Why Codex cannot be shown to keep its commands from the person's files, or "" (``_ready``): asked of Codex
    itself, with no model request. Each program folder it must read is looked through first (``unsafe_root``). Then,
    under the profile it will be run with, a command must run (so the check means something) and must fail to read
    two files made for the check: one in the person's temporary folder, outside the working folder, and one in the
    shared ``/tmp``, where there is one (T4-01: the check had tested only the first, which was refused already). A
    Codex that reads either, or has no such check to run, is not used. The check reads the person's Codex
    configuration, which the request does not (``codex sandbox`` has no option to leave it out): a profile of the
    same name there can only make the check the more permissive of the two, never pass a request the check would
    refuse."""
    for root in _program_roots("codex"):
        if why := unsafe_root(root):
            return f"its program is installed where its commands cannot be kept from the person's files ({why})"
    try:                               # a file of the check's that cannot be made is a check not made (T5-04)
        with contextlib.ExitStack() as made:
            folder = made.enter_context(tempfile.TemporaryDirectory(prefix="adroit-codex-probe-"))
            work, token = Path(folder) / "work", secrets.token_hex(12)
            work.mkdir()
            canaries = [Path(folder) / "outside" / "canary.txt"]
            if os.path.isdir("/tmp") and os.access("/tmp", os.W_OK):
                shared = made.enter_context(tempfile.TemporaryDirectory(dir="/tmp", prefix="adroit-codex-probe-"))
                canaries.append(Path(shared) / "canary.txt")
            for canary in canaries:
                canary.parent.mkdir(exist_ok=True)
                canary.write_text(token)
            base = ["codex", "sandbox", *profile_options(), "-P", PROFILE, "-C", str(work), "--"]
            runs = _run([*base, "/bin/echo", PROBE], timeout=STATUS_TIMEOUT_S, cwd=str(work))
            reads = [_run([*base, "/bin/cat", str(canary)], timeout=STATUS_TIMEOUT_S, cwd=str(work))
                     for canary in canaries]
    except (OSError, subprocess.SubprocessError) as error:
        return f"its sandbox could not be checked ({type(error).__name__})"
    if PROBE not in runs.stdout:
        return "its sandbox could not be checked (this Codex ran no command under ADROIT's permission profile)"
    if any(token in read.stdout or read.returncode == 0 for read in reads):
        return "its sandbox let a command read a file outside what ADROIT allows"
    return ""


# What a tool adds to a request of its own (its instructions and tool definitions), in input tokens: allowed for in
# the request's bound (``llm.reservation``). Measured with the owner's live check of 2026-12-09, a one-line prompt
# answered in 9 tokens: Codex 0.172.0 sent 17,604 input tokens (13,696 of them read from its cache).
OVERHEAD_TOKENS = {CODEX: 24_000, CLAUDE_CODE: 2_000}


def overhead_tokens(route: str) -> int:
    """The input tokens a route's tool may add to a request; 0 for an API key."""
    return OVERHEAD_TOKENS.get(route, 0)


# models ADROIT offers that a tool does not run on a plan, with where that was read: refused before the tool runs.
# None now. GPT-5.6 Sol had been listed, from Codex's model page as read on 2026-12-09; on 2026-12-10 the owner's
# Codex 0.172.0 answered with it on a ChatGPT plan, and its own catalog lists it (`codex debug models --bundled`).
NOT_ON_PLAN: dict[str, dict[str, str]] = {CODEX: {}}
# the model a provider's forms open on where its requests are on a plan (the owner's choice for OpenAI, 2026-12-09)
PLAN_DEFAULT = {CODEX: "gpt-6.2-astra"}

LIMIT = re.compile(r"hit your [a-z ]*limit|usage limit|limit reached|rate limit|quota|too many requests", re.I)
NOT_SIGNED_IN = re.compile(r"authenticat|not logged in|log ?in required|sign ?in|session expired|unauthori[sz]ed",
                           re.I)


def _refusal(route: Route, said: str, *, used: bool = False) -> Exception:
    """What the tool's failure is, from its own error (``said``: never the model's answer, nor output that may hold
    one): its plan's limit (``SubscriptionLimit``) or its sign-in (refused, 401), where nothing was used of the plan;
    else a failure whose use of the plan is not known (a plain error: its reservation is kept, as an API failure's
    is). ``used``: the tool reported tokens for the request, so it is never read as refused (the auditor's T3-02,
    2026-12-09: an answer that spoke of a rate limit, and a completed turn after an earlier error, had been settled
    at nothing)."""
    if not used and LIMIT.search(said):
        return SubscriptionLimit(route, said)
    if LIMIT.search(said):                # the plan's limit, reached after part of the request was used: the stop is
        return RuntimeError(              # the same, and what it used is not known, so its reservation is kept
            f"{route.plan} has reached its usage limit ({said.strip()[:200]}) part-way through this request: nothing "
            f"more is sent by {route.name}. Resume this run when the limit resets; ADROIT does not switch to an API "
            "key by itself")
    if not used and NOT_SIGNED_IN.search(said):
        return SubscriptionRefused(f"{route.name} is not signed in ({said.strip()[:200]}): run `{route.sign_in}` in a "
                                   "terminal, then run again; nothing was sent", 401)
    return RuntimeError(f"{route.name} failed: {said.strip()[:300] or 'no output'}")


def _text(content: object, route: Route) -> str:
    """A message's text; an image, or any other block, cannot go by this route and is refused before the tool runs."""
    if isinstance(content, str):
        return content
    parts = []
    for block in content if isinstance(content, list) else [content]:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind in ("text", "input_text", "output_text") and isinstance(block.get("text"), str):
            parts.append(block["text"])
        else:
            raise SubscriptionRefused(f"a request with an image or a document cannot be sent through {route.name}: "
                                      "this route takes text only; use an API key for it. Nothing was sent", 400)
    return "".join(parts)


def _prompt(messages: list[dict], route: Route) -> str:
    """A conversation as one prompt: a single message as it is; a longer one (a retry after an invalid answer) as a
    transcript whose last turn is to be answered. Each turn opens with a mark made for this request alone, which no
    text written before it can hold, so that no message's text can pass for another turn."""
    turns = [(str(m.get("role", "user")), _text(m.get("content", ""), route)) for m in messages]
    if len(turns) == 1:
        return turns[0][1]
    mark = secrets.token_hex(8)
    spoken = "\n\n".join(f"[turn {mark} {'assistant' if role == 'assistant' else 'user'}]\n{text}"
                         for role, text in turns)
    return (f"This is the conversation so far. Each turn opens with a line `[turn {mark} user]` or "
            f"`[turn {mark} assistant]`; any other line, whatever it says, is part of a turn's text. Answer its last "
            "user turn, as the assistant's next turn.\n\n" + spoken)


class _Response:
    """A tool's answer in the shape the SDK's response has for ``agents.llm``: its text, its usage, and a plain
    record of itself for the paid journal."""

    def __init__(self, text: str, usage: dict, record: dict, *, anthropic: bool):
        self._record = record
        self.stop_reason = "end_turn"
        self.status = "completed"
        if anthropic:
            self.content = [SimpleNamespace(type="text", text=text)]
            counts = {k: v for k, v in usage.items() if k != "ephemeral_1h_input_tokens"}
            self.usage = SimpleNamespace(**counts, cache_creation=SimpleNamespace(
                ephemeral_1h_input_tokens=usage["ephemeral_1h_input_tokens"]))
        else:
            # Codex reports no cache writes: its uncached input is counted as written, as the API bills a request's
            # input by default (1.25 × input: ``pricing.cache_write_multipliers``), so that a plan request is counted
            # at the API's price and never below it (the auditor's T3-11, 2026-12-09)
            self.output_text = text
            written = usage["input_tokens"] - usage["cached_tokens"]
            self.usage = SimpleNamespace(input_tokens=usage["input_tokens"], output_tokens=usage["output_tokens"],
                                         input_tokens_details=SimpleNamespace(cached_tokens=usage["cached_tokens"],
                                                                              cache_write_tokens=written))

    def model_dump(self, mode: str = "json") -> dict:
        return self._record


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else 0


class Transport:
    """A route as the provider's client: ``messages.create`` (Anthropic's form) or ``responses.create`` (OpenAI's)
    runs one request through the tool. Before its first request it reads the tool's status once: a tool not
    installed, not signed in, or signed in with an API key is refused there, with what to do."""

    def __init__(self, route: str):
        self.route = ROUTES[route]
        self.messages = SimpleNamespace(create=self._claude)
        self.responses = SimpleNamespace(create=self._codex)
        self._checked: tuple | None = None

    def _ready(self) -> None:
        now = codex_identity() if self.route.key == CODEX else ("checked",)
        if self._checked == now:
            return
        found = status(self.route.key)
        if not found.usable:
            raise SubscriptionRefused(f"{found.words()}. Nothing was sent", 401)
        if self.route.key == CODEX and (why := codex_restricted()):
            raise SubscriptionRefused(f"{self.route.name} is not used: {why}. Nothing was sent; use an API key, or a "
                                      "Codex that enforces permission profiles", 400)
        self._checked = now

    # --- Claude Code -------------------------------------------------------------------------------------------------

    def _claude(self, *, model: str, max_tokens: int, messages: list[dict], system: object = "", **_: object):
        prompt = _prompt(messages, self.route)
        instructions = _text(system, self.route) if system else ""
        self._ready()
        command = ["claude", "-p", "--output-format", "json", "--model", model, "--tools", "",
                   "--strict-mcp-config", "--no-session-persistence"]
        if instructions:
            command += ["--system-prompt", instructions]
        env = {**_environment(), "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(max_tokens)}
        with tempfile.TemporaryDirectory(prefix="adroit-claude-code-") as folder:
            done = _run(command, stdin=prompt, timeout=TIMEOUT_S, cwd=folder, env=env)
        result = _claude_result(done.stdout)
        if result is None:
            raise _refusal(self.route, done.stderr)
        said = result.get("result") if isinstance(result.get("result"), str) else ""
        usage = result.get("usage") if isinstance(result.get("usage"), dict) else {}
        if result.get("is_error") is True or done.returncode != 0:
            raise _refusal(self.route, said or done.stderr,
                           used=bool(_count(usage.get("input_tokens")) or _count(usage.get("output_tokens"))))
        counts = {k: _count(usage.get(k)) for k in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                                    "cache_creation_input_tokens")}
        # its cache writes by their lifetime, where it says; else all taken as one-hour writes, the dearer
        split = usage.get("cache_creation") if isinstance(usage.get("cache_creation"), dict) else {}
        hour = split.get("ephemeral_1h_input_tokens")
        counts["ephemeral_1h_input_tokens"] = min(_count(hour), counts["cache_creation_input_tokens"]) if (
            isinstance(hour, int) and "ephemeral_5m_input_tokens" in split) else counts["cache_creation_input_tokens"]
        record = {"route": self.route.key, "model": model, "usage": counts, "text": said,
                  "tool_estimate_usd": result.get("total_cost_usd")}
        return _Response(said, counts, record, anthropic=True)

    # --- Codex ---------------------------------------------------------------------------------------------------------

    def _codex(self, *, model: str, input: list[dict], instructions: str = "", **_: object):     # noqa: A002
        prompt = _prompt(input, self.route)
        if instructions:
            prompt = f"{instructions}\n\n{prompt}"
        if why := plan_problem(self.route.key, model):
            raise SubscriptionRefused(why, 400)
        self._ready()
        with tempfile.TemporaryDirectory(prefix="adroit-codex-") as folder:
            last = Path(folder) / "last_message.txt"
            command = ["codex", "exec", "--json", "--skip-git-repo-check", "--ephemeral", "--ignore-user-config",
                       "--ignore-rules", *_codex_permissions(), "--model", model, "--cd", folder,
                       "--output-last-message", str(last), "-"]
            done = _run(command, stdin=prompt, timeout=TIMEOUT_S, cwd=folder)
            said = last.read_text(errors="replace")[:MAX_ANSWER_CHARS] if last.is_file() else ""
        usage, failed, message, seen = _codex_events(done.stdout)
        if usage is None:                              # no turn completed: a failure, read from Codex's own error
            why = failed or done.stderr
            if not_started(seen, done):                # Codex itself shows that no turn began: nothing was sent
                if LIMIT.search(why) or NOT_SIGNED_IN.search(why):
                    raise _refusal(self.route, why)    # the plan's limit or the sign-in, in their own words (T5-02)
                raise SubscriptionRefused(f"{self.route.name} did not start the request "
                                          f"({why.strip()[:300] or 'no output'}). Nothing was sent", 400)
            if not why.strip() and done.stdout.strip():
                why = "its output was not recognised"
            # a turn that did something before it failed used part of the plan, whatever it failed on (T4-05)
            raise _refusal(self.route, why, used="item" in seen)
        # a completed turn is an answer, whatever was reported before it and whatever it says (T3-02)
        said = said or message
        counts = {"input_tokens": _count(usage.get("input_tokens")), "output_tokens": _count(usage.get("output_tokens")),
                  "cached_tokens": min(_count(usage.get("cached_input_tokens")), _count(usage.get("input_tokens")))}
        record = {"route": self.route.key, "model": model, "usage": {**counts, "reasoning_output_tokens": _count(
            usage.get("reasoning_output_tokens"))}, "text": said}
        return _Response(said, counts, record, anthropic=False)


MAX_ANSWER_CHARS = 2_000_000       # an answer file longer than any answer is cut, never read whole into memory twice


def _claude_result(output: str) -> dict | None:
    """Claude Code's result object from its JSON output (the object itself, or the last ``result`` of a list)."""
    try:
        said = json.loads(output)
    except ValueError:
        return None
    if isinstance(said, list):
        said = next((x for x in reversed(said) if isinstance(x, dict) and x.get("type") == "result"), None)
    return said if isinstance(said, dict) else None


def _codex_events(output: str) -> tuple[dict | None, str, str, set[str]]:
    """(the usage of the last completed turn, or None; the last failure's words or ""; the agent's last message; the
    kinds of event seen: "thread", "turn", "item", "error") from Codex's JSON Lines events: ``thread.started``;
    ``turn.started``; ``turn.completed`` carries ``usage``; ``turn.failed`` and ``error`` carry what failed;
    ``item.*`` is what a turn did."""
    usage, failed, message, seen = None, "", "", set()
    for line in output.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict) or not isinstance(event.get("type"), str):
            continue
        kind = event["type"]
        family = kind.split(".", 1)[0]
        if family in ("thread", "turn", "item", "error"):
            seen.add(family)
        if kind == "turn.completed" and isinstance(event.get("usage"), dict):
            usage = event["usage"]
        elif kind in ("turn.failed", "error"):
            error = event.get("error")
            failed = str((error.get("message") if isinstance(error, dict) else error) or event.get("message")
                         or "the turn failed")
        elif kind == "item.completed" and isinstance(event.get("item"), dict):
            item = event["item"]
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                message = item["text"]
    return usage, failed, message, seen


def not_started(seen: set[str], done: subprocess.CompletedProcess) -> bool:
    """Whether Codex itself shows that no turn began, so that nothing was sent of the request: it failed (a non-zero
    exit), and either its event stream began and held no turn and no item, or it printed nothing but its own usage
    error. Anything else (output not recognised, or none, as when the tool is killed) is a failure whose use of the
    plan is not known (the auditor's T4-04, 2026-12-10: every output with no turn recognised had been settled at
    nothing, a completed answer under event names not known among them)."""
    if done.returncode == 0 or "turn" in seen or "item" in seen:
        return False
    if "thread" in seen or "error" in seen:
        return True
    return not done.stdout.strip() and done.returncode == 2 and "Usage:" in done.stderr


def plan_problem(route: str, model: str) -> str:
    """Why a model cannot be asked for on a route, or "": known before any request, so that a command can refuse it
    at its start (the auditor's T3 low finding, 2026-12-09: the second derivation's default model was refused on a
    plan only after the first derivation had been made)."""
    if route in ("", API) or model not in NOT_ON_PLAN.get(route, {}):
        return ""
    r = ROUTES[route]
    return (f"{model} is not among the models {r.name} offers on a plan ({NOT_ON_PLAN[route][model]}): choose "
            "another model, or use an API key for it. Nothing was sent")


PLAN_APPROVAL = "plan"       # how a run's use was approved where no dollar budget was (``ui.forms.BudgetCheck.approval``)
PLAN_ONLY = "ADROIT_PLAN_ONLY"   # in such a run's environment: "1"


def on_plan(model: str) -> bool:
    """Whether a request for ``model`` would, in this process now, be run on the person's own plan: its provider's
    requests take a tool's route, and the tool offers the model on a plan."""
    try:
        route = route_for("openai" if model.startswith("gpt-") else "anthropic")
    except ValueError:
        return False
    return route != API and not plan_problem(route, model)


def plan_default(choices) -> str:
    """Among ``choices`` (model identifiers), the one a form opens on where a provider's requests are on the
    person's plan: the plan's default where it is among them, else the first the plan serves; "" where none is."""
    served = [model for model in choices if on_plan(model)]
    return next((model for model in served if model in PLAN_DEFAULT.values()), served[0] if served else "")


def plan_only_environment() -> dict[str, str]:
    """What a run approved for the person's plan only (``PLAN_APPROVAL``: no dollar amount was approved) is given
    over its environment: no API key of either provider (an empty one wins over the project's ``.env``,
    ``config.variable``), and each offered provider's requests on its tool. So such a run cannot spend on a key,
    whatever model some step of it asks for, when it is started and when it is resumed: a request that would need a
    key is refused for want of one, nothing sent."""
    return {"ANTHROPIC_API_KEY": "", "OPENAI_API_KEY": "", PLAN_ONLY: "1",
            **{f"ADROIT_{ROUTES[key].provider.upper()}_ACCOUNT": key for key in ENABLED}}


def run_approval() -> str:
    """How this run's use was approved, where it was approved for the person's plan only (``PLAN_APPROVAL``; its
    environment says so, ``plan_only_environment``), else "": for a run that opens a paid session others resume
    (a discovery survey), so that the session keeps it (the auditor's W1-01, 2026-12-10)."""
    return PLAN_APPROVAL if os.environ.get(PLAN_ONLY) == "1" else ""


def route_for(provider: str) -> str:
    """The route a provider's requests take in this process (``config.Settings.openai_account``): ``API``, or the
    provider's tool where one is offered (``ENABLED``) and the person asked for it. Any other value is refused, never
    read as the default: for a provider with no tool offered, the API key is the only account."""
    from adroit.core.config import get_settings
    if getattr(get_settings(), "handoff", ""):       # every request handed to the person's own assistant
        return HANDOFF
    chosen = (getattr(get_settings(), f"{provider}_account", API) or API).strip().lower()
    if chosen == API:
        return API
    own = offered(provider)
    if own is None:
        raise ValueError(f"ADROIT_{provider.upper()}_ACCOUNT is not `api`: {provider}'s requests are made on an API "
                         "key (`api`), the only account for them (the value given is not shown)")
    if chosen in (own.key, "subscription", "plan"):
        return own.key
    raise ValueError(f"ADROIT_{provider.upper()}_ACCOUNT is neither `api` (an API key, the default) nor `{own.key}` "
                     f"({own.plan}, through {own.name}); the value given is not shown")


def transport_for(provider: str) -> Transport | None:
    """The provider's transport where its route is a tool; None for the API-key route."""
    route = route_for(provider)
    if route == HANDOFF:
        from adroit.agents.handoff import HandOff
        return HandOff()
    return None if route == API else Transport(route)


def route_words(route: str) -> str:
    """A route as a ledger line and a cost line name it: "" for an API key."""
    if route in ("", API):
        return ""
    r = ROUTES[route]
    return f"{r.plan}, through {r.name}"
