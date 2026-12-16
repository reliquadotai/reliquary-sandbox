"""The env spec (`reliquary-env/1`) the gateway builds from a frozen task line."""

import copy

import pytest
from reliquary_harness.spec import BASH_TOOL, EDIT_TOOL, STEP_TOOL_V2, task_parameters

from reliquary_sandbox.env_spec import ENV_SPEC_FORMAT, check_env_spec
from reliquary_sandbox_service.episodes.env_spec_build import build_env_spec

PIXEL = "data:image/png;base64,iVBORw0KGgo="

MCP_TOOLS = [
    {"name": "view_reference", "description": "Show the target design.",
     "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "add_text", "description": "Add a text box.",
     "inputSchema": {"type": "object", "additionalProperties": False, "required": ["text"],
                     "properties": {"text": {"type": "string"},
                                    "font": {"$ref": "#/$defs/Font"}},
                     "$defs": {"Font": {"type": "string"}}}},
]

ACTION_SCHEMA = {"type": "object", "required": ["amount"],
                 "properties": {"amount": {"type": "integer"}, "how": {"$ref": "#/$defs/How"}},
                 "$defs": {"How": {"type": "string", "enum": ["add", "sub"]}}}


def openenv(**fields):
    body = {"format": "openenv", "key": "seed-4", "index": 0, "workdir": "/app",
            "command": ["python", "-m", "uvicorn", "counter_app:app"], "port": 9000,
            "reset": {"seed": 4}, "observation_sha256": "0" * 64,
            "messages": [{"role": "user", "content": "reach 10"}], "content_sha256": "1" * 64}
    body.update(fields)
    return body


def designworld():
    return openenv(key="dw-3", mcp_tools=MCP_TOOLS, messages=[
        {"role": "user", "content": f"Recreate this poster:\n{PIXEL}\nThen stop."}])


def harbor(**fields):
    body = {"format": "harbor", "key": "fix-bug", "index": 0, "name": "fix-bug",
            "messages": [{"role": "user", "content": "Fix the bug in /app."}], "workdir": "/app",
            "content_sha256": "d" * 64}
    body.update(fields)
    return body


def test_an_mcp_task_offers_its_tools_routed_through_mcp():
    spec, routes = build_env_spec(designworld())
    assert check_env_spec(spec) is spec
    assert spec["format"] == ENV_SPEC_FORMAT and spec["instructions"] == ""
    assert spec["functions"] == [
        {"name": "view_reference", "description": "Show the target design.",
         "parameters": task_parameters(MCP_TOOLS[0]["inputSchema"])},
        {"name": "add_text", "description": "Add a text box.",
         "parameters": task_parameters(MCP_TOOLS[1]["inputSchema"])},
    ]
    assert "$ref" not in str(spec["functions"])
    assert routes == {"view_reference": "mcp", "add_text": "mcp"}


def test_a_step_task_offers_step_with_its_inlined_action_schema():
    spec, routes = build_env_spec(openenv(action_schema=ACTION_SCHEMA))
    (step,) = spec["functions"]
    assert step == {"name": "step", "description": STEP_TOOL_V2["function"]["description"],
                    "parameters": task_parameters(ACTION_SCHEMA)}
    assert step["parameters"]["properties"]["how"] == {"type": "string", "enum": ["add", "sub"]}
    assert routes == {"step": "step"}
    assert spec["first_message"] == [{"type": "text", "text": "reach 10"}]
    assert spec["modalities"] == ["text"]

    spec, routes = build_env_spec(openenv())  # no action schema: the open object
    assert spec["functions"] == [{"name": "step", "description": STEP_TOOL_V2["function"]["description"],
                                  "parameters": STEP_TOOL_V2["function"]["parameters"]}]
    assert routes == {"step": "step"}


def test_a_harbor_task_offers_bash_and_edit_routed_through_exec():
    spec, routes = build_env_spec(harbor())
    assert check_env_spec(spec) is spec
    assert spec["functions"] == [BASH_TOOL["function"], EDIT_TOOL["function"]]
    assert routes == {"bash": "exec", "edit": "exec"}
    assert spec["first_message"] == [{"type": "text", "text": "Fix the bug in /app."}]

    spec, routes = build_env_spec(harbor(), tools=("bash",))  # legacy tools without edit
    assert spec["functions"] == [BASH_TOOL["function"]] and routes == {"bash": "exec"}

    verifiers = {k: v for k, v in harbor().items() if k != "format"}  # a verifiers declaration
    spec, routes = build_env_spec(verifiers)
    assert [f["name"] for f in spec["functions"]] == ["bash", "edit"]
    assert routes == {"bash": "exec", "edit": "exec"}


def test_the_prompts_data_uris_become_image_blocks_in_the_first_message():
    spec, _ = build_env_spec(designworld())
    assert spec["first_message"] == [{"type": "text", "text": "Recreate this poster:\n"},
                                     {"type": "image", "data": PIXEL},
                                     {"type": "text", "text": "\nThen stop."}]
    assert spec["modalities"] == ["image", "text"]


@pytest.mark.parametrize("messages", [
    None,
    [],
    [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
    [{"role": "system", "content": "a"}],
    [{"role": "user", "content": [{"type": "text", "text": "a"}]}],
    [{"role": "user", "content": ""}],
])
def test_a_task_without_one_user_turn_has_no_env_spec(messages):
    task = harbor(messages=messages)
    if messages is None:
        del task["messages"]
    assert build_env_spec(task) is None


def test_a_task_whose_schemas_do_not_read_has_no_env_spec():
    assert build_env_spec(openenv(action_schema={"type": "string"})) is None
    bad = copy.deepcopy(MCP_TOOLS)
    bad[1]["name"] = "view_reference"
    assert build_env_spec(openenv(mcp_tools=bad)) is None


def test_a_customer_task_carries_its_env_spec(tmp_path, monkeypatch):
    pytest.importorskip("verifiers.v1")
    from test_customer_harbor import declared, write_version

    from reliquary_sandbox_verifiers import customer

    write_version(tmp_path, [declared()])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task("acct/tb3@" + "a" * 64, 0)
    assert [f["name"] for f in task.env_spec["functions"]] == ["bash", "edit"]
    assert task.function_routes == {"bash": "exec", "edit": "exec"}
    assert task.tools == ("bash", "edit")  # legacy meaning unchanged


def test_a_customer_task_without_one_user_turn_still_serves_the_legacy_tools(tmp_path, monkeypatch):
    pytest.importorskip("verifiers.v1")
    from test_customer_harbor import declared, write_version

    from reliquary_sandbox_verifiers import customer

    write_version(tmp_path, [declared(messages=[{"role": "user", "content": "a"},
                                                {"role": "user", "content": "b"}])])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task("acct/tb3@" + "a" * 64, 0)
    assert task.env_spec is None and task.function_routes is None
