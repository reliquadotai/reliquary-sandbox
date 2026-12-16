"""The env spec (`reliquary-env/1`) of a frozen task line, and how the gateway runs each function.

A `reliquary-tools/3` session signs the spec in record 0; the routes stay with the gateway:

* an OpenEnv task with `mcp_tools`: one function per MCP tool, routed `mcp`;
* an OpenEnv task without: one `step` function (the task's `action_schema` as its parameters, else an
  open object), routed `step`;
* a Harbor or verifiers task: `bash`, and `edit` when its legacy tools have it, routed `exec`.

The first message is the task's one user turn, its inline images cut out as image blocks.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from reliquary_harness.spec import (
    BASH_TOOL,
    EDIT_TOOL,
    STEP_TOOL_V2,
    mcp_tool_specs,
    task_parameters,
)

from reliquary_sandbox.env_spec import ENV_SPEC_FORMAT, blocks_from_text, check_env_spec

__all__ = ["build_env_spec"]


def _prompt(declared: Mapping) -> str | None:
    turns = declared.get("messages")
    if not isinstance(turns, list) or len(turns) != 1:
        return None
    turn = turns[0]
    if not isinstance(turn, Mapping) or turn.get("role") != "user" or not isinstance(turn.get("content"), str):
        return None
    return turn["content"]


def _functions(declared: Mapping, tools: Iterable[str]) -> tuple[list[dict[str, Any]], dict[str, str]]:
    if declared.get("format") == "openenv":
        if declared.get("mcp_tools"):
            functions = [dict(spec["function"]) for spec in mcp_tool_specs(declared["mcp_tools"])]
            return functions, {f["name"]: "mcp" for f in functions}
        schema = declared.get("action_schema")
        step = copy.deepcopy(STEP_TOOL_V2["function"])
        if schema:
            step["parameters"] = task_parameters(schema)
        return [step], {"step": "step"}
    offered = [BASH_TOOL] + ([EDIT_TOOL] if "edit" in set(tools) else [])
    functions = [copy.deepcopy(tool["function"]) for tool in offered]
    return functions, {f["name"]: "exec" for f in functions}


def build_env_spec(declared: Mapping, *, tools: Iterable[str] = ("bash", "edit")
                   ) -> tuple[dict, dict[str, str]] | None:
    """(env spec, {function: route}) for a frozen task line; None when the task has no single user turn
    with string content, or its schemas do not make a valid spec (a /3 open is then refused).
    `tools`: the task's legacy tools (`SandboxTask.tools`), which decide whether a shell task has `edit`."""
    text = _prompt(declared)
    if text is None:
        return None
    try:
        functions, routes = _functions(declared, tools)
        first = blocks_from_text(text)
        spec = {"format": ENV_SPEC_FORMAT, "instructions": "", "functions": functions,
                "first_message": first, "modalities": sorted({block["type"] for block in first})}
        check_env_spec(spec)
    except ValueError:  # EnvSpecError is one
        return None
    return spec, routes
