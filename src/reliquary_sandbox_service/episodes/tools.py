"""The `bash`, `edit` and `step` tools, executed in the agent's box.

`step` (tools version reliquary-tools/2, an OpenEnv task's only tool) sends its arguments as one action to the
env server through the bridge the task started at prepare (`customer_openenv`); its output is the server's
answer as canonical JSON, its exit code 1 for an action the server refused (the episode goes on), 2 or more
when the server or the bridge failed.

Versioned by TOOLS_VERSION (copied into record 0). Semantics follow the
verifiers bash harness (`bash` returns stdout followed by stderr; `edit`
replaces a string that must occur exactly once) with two documented
differences: output beyond the cap is cut and flagged, and `edit` works on
bytes decoded as UTF-8 without newline translation.

Deliberate differences from the verifiers harness, which a miner-side runtime must match:
- a blank or whitespace-only `command` is rejected (exit 2), not executed;
- `edit` reads and writes raw bytes decoded as UTF-8: CRLF is kept, never translated to LF;
- any string argument that cannot be encoded as UTF-8 (a lone surrogate) is a bad-arguments error.

A reliquary-tools/3 session runs each function by its route (`run_function`): `exec` (bash/edit as above),
`step` (its arguments are the action) or `mcp` (an MCP `call_tool` action). A `step` action calling one of the
task's control tools (`SandboxTask.control_tools`, e.g. `start_task`) is refused, exit 127, before it reaches the
env, in every tools version; under /3 a control tool is not in the env spec, so it is an unknown tool. A `step`/`mcp` answer's images
come out of its text (`split_output_images`) and are signed apart; the text cap applies to the text alone.
"""

from __future__ import annotations

import json
import posixpath
import re
import shlex
import time
import uuid
from dataclasses import dataclass
from typing import Any

from reliquary_sandbox.control_tools import DEFAULT_CONTROL_TOOLS, control_call
from reliquary_sandbox.env_spec import is_data_uri
from reliquary_sandbox.episode_task import SandboxTask

from ..task_runtime import HelperBudgetTimeout

TOOLS_VERSION = "reliquary-tools/1"
TOOLS_VERSIONS = ("reliquary-tools/1", "reliquary-tools/2", "reliquary-tools/3")
"""Every tools version this machine opens a session with (`TOOLS_VERSION` is the base one)."""
EDIT_MIN_TIME_S = 2.0
"""An edit with less time than this left is a timed-out call, run nothing."""


@dataclass(frozen=True)
class ToolOutcome:
    output: str
    exit_code: int
    truncated: bool
    timed_out: bool


def assemble_output(stdout: bytes, stderr: bytes, cap: int, already_truncated: bool) -> tuple[str, bool]:
    combined = stdout + stderr
    return combined[:cap].decode("utf-8", "replace"), already_truncated or len(combined) > cap


def _error(message: str, exit_code: int = 2) -> ToolOutcome:
    return ToolOutcome(message, exit_code, False, False)


def _control_refusal(task: SandboxTask, action: Any) -> str | None:
    """The signed error for a `step` action that calls a control tool (it would switch the graded task)."""
    name = control_call(action, getattr(task, "control_tools", DEFAULT_CONTROL_TOOLS))
    return None if name is None else f"error: {name!r} is a control tool: it is never run"


def _strings(arguments: dict[str, Any], names: tuple[str, ...]) -> str | None:
    if not isinstance(arguments, dict):
        return "error: arguments must be an object"
    extra = sorted(set(arguments) - set(names))
    if extra:
        return f"error: unexpected arguments: {', '.join(extra)}"
    for name in names:
        if not isinstance(arguments.get(name), str):
            return f"error: '{name}' must be a string"
        try:
            arguments[name].encode("utf-8")
        except UnicodeEncodeError:
            return f"error: '{name}' is not valid UTF-8 text"
    return None


def run_tool(boxes: Any, box_id: str, task: SandboxTask, tool: str, arguments: dict[str, Any], *,
             timeout_s: float, output_cap: int, edit_max_bytes: int) -> ToolOutcome:
    if tool not in task.tools:
        return _error(f"error: unknown tool {tool!r}", 127)
    if tool != "step":
        return _exec(boxes, box_id, task, tool, arguments, timeout_s=timeout_s, output_cap=output_cap,
                     edit_max_bytes=edit_max_bytes)
    from reliquary_sandbox_verifiers.customer_openenv import step_command

    if not isinstance(arguments, dict):
        return _error("error: arguments must be an object")
    refusal = _control_refusal(task, arguments)
    if refusal is not None:
        return _error(refusal, 127)
    result = boxes.bash(box_id, uuid.uuid4().hex, step_command(arguments), timeout_s=timeout_s,
                        output_limit=output_cap, env={}, workdir=task.workdir, user=task.user)
    output, truncated = assemble_output(result.stdout, result.stderr, output_cap, result.truncated)
    return ToolOutcome(output, result.exit_code, truncated, result.timed_out)


def _exec(boxes: Any, box_id: str, task: SandboxTask, tool: str, arguments: dict[str, Any], *,
          timeout_s: float, output_cap: int, edit_max_bytes: int) -> ToolOutcome:
    """`bash` or `edit` in the box; any other name is an unknown tool."""
    if tool == "bash":
        problem = _strings(arguments, ("command",))
        if problem:
            return _error(problem)
        if not arguments["command"].strip() or "\x00" in arguments["command"]:
            return _error("error: 'command' must be a non-empty string without NUL bytes")
        result = boxes.bash(box_id, uuid.uuid4().hex, arguments["command"], timeout_s=timeout_s,
                            output_limit=output_cap, env=dict(task.env), workdir=task.workdir,
                            user=task.user)
        output, truncated = assemble_output(result.stdout, result.stderr, output_cap, result.truncated)
        return ToolOutcome(output, result.exit_code, truncated, result.timed_out)
    if tool == "edit":
        return _edit(boxes, box_id, task, arguments, edit_max_bytes, timeout_s)
    return _error(f"error: unknown tool {tool!r}", 127)


# -- reliquary-tools/3 ------------------------------------------------------------------------------


@dataclass(frozen=True)
class FunctionOutcome:
    output: str
    images: tuple[str, ...]
    """Data URIs (png, jpeg, webp, gif), signed apart from `output`."""
    exit_code: int
    truncated: bool
    timed_out: bool


OVER_LIMIT = "<image {} omitted: over the per-call image limit>"
OTHER_FORMAT = "<image omitted: not a png, jpeg, webp or gif image>"
_IMAGE_STRING = re.compile(r"data:image/[^;,]*;base64,")
_WHITESPACE = re.compile(r"\s+")


def _image_of(node: Any) -> str | None:
    """The node's image as a data URI; "" for an image in a format a record cannot hold; None when not
    an image (a data URI string, `{"type": "image", "data", "mime"}` or MCP ImageContent: known by
    type, data and mimeType, whatever optional keys it carries, e.g. `annotations`, `_meta` or `meta`)."""
    if isinstance(node, str):
        if not _IMAGE_STRING.match(node):
            return None
        uri = _WHITESPACE.sub("", node)
    elif isinstance(node, dict) and node.get("type") == "image" and isinstance(node.get("data"), str):
        if set(node) <= {"type", "data", "mime"}:
            mime = node.get("mime", "image/png")
        elif isinstance(node.get("mimeType"), str):
            mime = node["mimeType"]
        else:
            return None
        uri = f"data:{mime};base64,{_WHITESPACE.sub('', node['data'])}"
    else:
        return None
    return uri if is_data_uri(uri) else ""


def split_output_images(text: str, *, images_max: int, image_bytes: int) -> tuple[str, list[str]]:
    """JSON text with each image replaced by `<image k>` (k from 1, in a canonical walk: object keys
    sorted, list items in order) and those images as data URIs. From the first image past `images_max`
    or past `image_bytes` (data URI characters, cumulated), every further one is dropped for
    OVER_LIMIT; an image in another format is dropped for OTHER_FORMAT. Text that is not JSON, or holds
    no image, comes back as it is (`reliquary_harness.images.split_images(mcp=True)`, with budgets)."""
    images: list[str] = []
    met = over = used = 0

    def walk(node: Any) -> Any:
        nonlocal met, over, used
        uri = _image_of(node)
        if uri is None:
            if isinstance(node, dict):
                return {key: walk(node[key]) for key in sorted(node)}
            if isinstance(node, list):
                return [walk(item) for item in node]
            return node
        met += 1
        if not uri:
            return OTHER_FORMAT
        if not over and len(images) < images_max and used + len(uri) <= image_bytes:
            images.append(uri)
            used += len(uri)
            return f"<image {len(images)}>"
        over += 1  # and every image after it
        return OVER_LIMIT.format(len(images) + over)

    try:
        replaced = walk(json.loads(text))
        if not met:
            return text, []
        out = json.dumps(replaced, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        try:
            out.encode("utf-8")
        except UnicodeEncodeError:  # a lone surrogate escaped in the answer: keep it escaped
            out = json.dumps(replaced, sort_keys=True, separators=(",", ":"))
    except (ValueError, RecursionError):
        return text, []
    return out, images


class _OutOfTime(Exception):
    pass


def _edit(boxes: Any, box_id: str, task: SandboxTask, arguments: dict[str, Any], limit: int,
          timeout_s: float) -> ToolOutcome:
    """The edit's helpers share the call's timeout: each gets what is left of it.
    Running out of it (before a helper, or a helper cut by it) is a timed-out
    call, recorded like a bash timeout; the box is not blamed. A helper that
    hits its own fixed bound still raises its classified fault (BoxFault)."""
    timed_out = ToolOutcome("error: the edit ran out of time", -1, False, True)
    if timeout_s < EDIT_MIN_TIME_S:
        return timed_out
    deadline = time.monotonic() + timeout_s

    def left() -> float:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise _OutOfTime
        return remaining

    try:
        return _edit_within(boxes, box_id, task, arguments, limit, left)
    except (_OutOfTime, HelperBudgetTimeout):
        return timed_out


def _edit_within(boxes: Any, box_id: str, task: SandboxTask, arguments: dict[str, Any],
                 limit: int, left) -> ToolOutcome:
    problem = _strings(arguments, ("path", "old_str", "new_str"))
    if problem:
        return _error(problem)
    path, old, new = arguments["path"], arguments["old_str"], arguments["new_str"]
    if not path or "\x00" in path:
        return _error("error: 'path' is required")
    if not old:
        return _error("error: 'old_str' must be a non-empty string")
    target = path if path.startswith("/") else posixpath.join(task.workdir, path)
    # Plumbing runs from the controller's own busybox; a helper that cannot run
    # raises a classified fault (BoxFault: the agent's box), never a tool result.
    kind = boxes.file_kind(box_id, target, user=task.user, timeout_s=left())
    if kind == "other":
        return _error(f"error: could not read {path}: not a regular file", 1)
    if kind == "absent":
        return _error(f"error: {path} not found", 1)
    try:
        data = boxes.read_file(box_id, target, limit, user=task.user, timeout_s=left())
    except FileNotFoundError:
        return _error(f"error: {path} not found", 1)
    except IsADirectoryError:
        return _error(f"error: could not read {path}: is a directory", 1)
    except PermissionError:
        return _error(f"error: could not read {path}: permission denied", 1)
    except ValueError:
        return _error(f"error: could not read {path}: larger than {limit} bytes", 1)
    except OSError as exc:
        return _error(f"error: could not read {path}: {exc.strerror or exc}", 1)
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError:
        return _error(f"error: could not read {path}: not UTF-8 text", 1)
    count = content.count(old)
    if count != 1:
        return _error(f"error: old_str must appear exactly once in {path} (found {count})", 1)
    try:
        boxes.write_file(box_id, target, content.replace(old, new, 1).encode("utf-8"),
                         user=task.user, timeout_s=left())
    except PermissionError:
        return _error(f"error: could not write {path}: permission denied", 1)
    except OSError as exc:  # ENOSPC: the disk is the agent's own quota
        return _error(f"error: could not write {path}: {exc.strerror or exc}", 1)
    return ToolOutcome(f"Edited {path}", 0, False, False)


_B64 = r"(?:[A-Za-z0-9+/=]|\\/)"  # JSON may escape `/` as `\/`
_IMAGE_RUN = re.compile(  # a data URI (even cut short), or a bare base64 png/jpeg/gif/webp blob
    # Every part is bounded or stops at a character the next start cannot use: linear in the text.
    rf"data:image/[A-Za-z0-9.+-]{{1,64}};base64,{_B64}*"
    rf"|(?<![A-Za-z0-9+/])(?:iVBORw0KGgo|/9j/|R0lGOD|UklGR){_B64}{{64,}}")


def scrub_images(text: str) -> str:
    """Text an answer cut short left behind, each image in it (`_IMAGE_RUN`) replaced by
    OVER_LIMIT, k from 1 in text order."""
    count = 0

    def omitted(_: re.Match) -> str:
        nonlocal count
        count += 1
        return OVER_LIMIT.format(count)

    return _IMAGE_RUN.sub(omitted, text)


def _cut(text: str, cap: int) -> tuple[str, bool]:
    data = text.encode("utf-8")
    return (text, False) if len(data) <= cap else (data[:cap].decode("utf-8", "replace"), True)


def _task_tool(boxes: Any, box_id: str, task: SandboxTask, name: str, arguments: Any, *, timeout_s: float,
               output_cap: int) -> FunctionOutcome:
    """A tool of the task itself (route `task`): its `tool_command` in the agent's box as `tool_user`, never the
    box's user nor root, with `tool_env`, killed with its process group at the call's timeout. The answer is the
    command's last stdout line (`{"ok", "output"}` or `{"ok": false, "kind", "detail"}`); its stderr is dropped.
    Whatever the tool does wrong is the call's error, never the episode's."""
    def error(text: str, code: int = 1) -> FunctionOutcome:
        return FunctionOutcome(text, (), code, False, False)

    if not isinstance(arguments, dict):
        return error("error: arguments must be an object", 2)
    if task.tool_command is None or task.tool_user is None:
        return error(f"error: unknown tool {name!r}", 127)
    box_user = getattr(boxes, "box_user", lambda _: None)(box_id) or task.user or ""
    uid = str(box_user).split(":")[0]
    if not uid.isdigit() or uid in ("0", task.tool_user.split(":")[0]):
        return error("error: this box's user cannot be kept apart from the task's tools", 126)
    try:
        argv = list(task.tool_command(name, arguments))
    except (TypeError, ValueError) as exc:
        return error(f"error: {exc}", 2)
    result = boxes.bash(box_id, uuid.uuid4().hex, " ".join(shlex.quote(word) for word in ["exec", *argv]),
                        timeout_s=timeout_s, output_limit=2 * output_cap + 65536, env=dict(task.tool_env),
                        workdir="/", user=task.tool_user)
    if result.timed_out:
        return FunctionOutcome(f"error: the tool {name!r} did not finish in time", (), 124, False, True)
    if result.truncated:
        return error(f"error: the tool {name!r} wrote more than the output limit")
    lines = [line for line in result.stdout.decode("utf-8", "replace").splitlines() if line.strip()]
    try:
        answer = json.loads(lines[-1]) if lines else None
    except ValueError:
        answer = None
    if not isinstance(answer, dict) or not isinstance(answer.get("ok"), bool):
        return error(f"error: the tool {name!r} gave no answer")
    if not answer["ok"]:
        kind, detail = str(answer.get("kind", ""))[:100], str(answer.get("detail", ""))
        output, cut = _cut(f"error: {kind}: {detail}", output_cap)
        return FunctionOutcome(output, (), 1 if kind != "unknown_tool" else 127, cut, False)
    output, cut = _cut(str(answer.get("output", "")), output_cap)
    return FunctionOutcome(output, (), 0, cut, False)


def run_function(boxes: Any, box_id: str, task: SandboxTask, route: str | None, name: str,
                 arguments: dict[str, Any], *, timeout_s: float, output_cap: int, image_bytes: int,
                 images_max: int, edit_max_bytes: int) -> FunctionOutcome:
    """One call of a reliquary-tools/3 session; `route` is the function's (None: not in the env spec)."""
    if route == "exec":
        outcome = _exec(boxes, box_id, task, name, arguments, timeout_s=timeout_s, output_cap=output_cap,
                        edit_max_bytes=edit_max_bytes)
        return FunctionOutcome(outcome.output, (), outcome.exit_code, outcome.truncated, outcome.timed_out)
    if route == "task":
        return _task_tool(boxes, box_id, task, name, arguments, timeout_s=timeout_s, output_cap=output_cap)
    if route not in ("step", "mcp"):
        return FunctionOutcome(f"error: unknown tool {name!r}", (), 127, False, False)
    if not isinstance(arguments, dict):
        return FunctionOutcome("error: arguments must be an object", (), 2, False, False)
    from reliquary_sandbox_verifiers.customer_openenv import step_command

    action = arguments if route == "step" else {"type": "call_tool", "tool_name": name, "arguments": arguments}
    refusal = _control_refusal(task, action)
    if refusal is not None:
        return FunctionOutcome(refusal, (), 127, False, False)
    limit = output_cap + image_bytes  # the images come out of the text before the text cap
    result = boxes.bash(box_id, uuid.uuid4().hex, step_command(action), timeout_s=timeout_s,
                        output_limit=limit, env={}, workdir=task.workdir, user=task.user)
    raw, cut_in_box = assemble_output(result.stdout, result.stderr, limit, result.truncated)
    if cut_in_box:  # no longer whole JSON: drop every image, never record its base64 as text
        text, images = scrub_images(raw), []
    else:
        text, images = split_output_images(raw, images_max=images_max, image_bytes=image_bytes)
    output, cut = _cut(text, output_cap)
    return FunctionOutcome(output, tuple(images), result.exit_code, cut_in_box or cut, result.timed_out)
