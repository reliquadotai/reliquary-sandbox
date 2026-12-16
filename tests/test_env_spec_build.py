"""A customer task carries the env spec the client builds from its frozen line
(`reliquary_sandbox.env_spec_build`, tested in the client); the fixtures serve the episode tests."""

import logging

import pytest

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


def test_a_customer_task_without_one_user_turn_still_serves_the_legacy_tools(tmp_path, monkeypatch, caplog):
    pytest.importorskip("verifiers.v1")
    from test_customer_harbor import declared, write_version

    from reliquary_sandbox_verifiers import customer

    write_version(tmp_path, [declared(messages=[{"role": "user", "content": "a"},
                                                {"role": "user", "content": "b"}])])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="reliquary_sandbox_verifiers.customer"):
        task = customer.sandbox_task("acct/tb3@" + "a" * 64, 0)
    assert task.env_spec is None and task.function_routes is None
    assert [r.getMessage() for r in caplog.records] == [
        "customer task acct/tb3@" + "a" * 64 + "[0] has no env spec (reliquary-tools/3 refused): "
        "the task has no one user turn"]


def test_a_customer_task_whose_spec_build_fails_still_serves_the_legacy_tools(tmp_path, monkeypatch, caplog):
    pytest.importorskip("verifiers.v1")
    from test_customer_harbor import declared, write_version

    from reliquary_sandbox import env_spec_build
    from reliquary_sandbox_verifiers import customer

    def boom(text):
        raise RecursionError("deep")

    monkeypatch.setattr(env_spec_build, "blocks_from_text", boom)
    write_version(tmp_path, [declared()])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    with caplog.at_level(logging.WARNING, logger="reliquary_sandbox_verifiers.customer"):
        task = customer.sandbox_task("acct/tb3@" + "a" * 64, 0)
    assert task.env_spec is None and task.tools == ("bash", "edit")
    assert "RecursionError" in caplog.text


# -- control tools: the version's record names them; the default list otherwise ------------------------------------

def _openenv_version(root, record_extra, mcp_tools):
    import hashlib
    import json

    sha = "a" * 64
    body = {k: v for k, v in openenv(mcp_tools=mcp_tools,
                                     image="registry.reliqua.ai/envs/dw@sha256:" + "e" * 64).items()
            if k != "content_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    line = {**body, "content_sha256": hashlib.sha256(canonical).hexdigest()}
    folder = root / "acct" / "dw" / sha
    folder.mkdir(parents=True)
    tasks = json.dumps(line, sort_keys=True).encode() + b"\n"
    (folder / "tasks.jsonl").write_bytes(tasks)
    record = {"env_id": f"customer:acct/dw@{sha}", "account": "acct", "name": "dw", "sha256": sha,
              "status": "qualified", "kind": "agentic", "format": "openenv",
              "prompt_set": {"count": 1, "sha256": hashlib.sha256(tasks).hexdigest()}, **record_extra}
    (folder / "record.json").write_text(json.dumps(record))
    return f"acct/dw@{sha}"


def _tool(name):
    return {"name": name, "description": "", "inputSchema": {"type": "object", "properties": {}}}


def test_a_designworld_version_offers_no_start_task(tmp_path, monkeypatch):
    from reliquary_sandbox.control_tools import DEFAULT_CONTROL_TOOLS
    from reliquary_sandbox_verifiers import customer

    version = _openenv_version(tmp_path, {}, [_tool("start_task"), _tool("get_task"), *MCP_TOOLS])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task(version, 0)
    assert [f["name"] for f in task.env_spec["functions"]] == ["get_task", "view_reference", "add_text"]
    assert "start_task" not in task.function_routes
    assert task.control_tools == DEFAULT_CONTROL_TOOLS and task.tools == ("step",)


def test_a_version_declaring_control_tools_has_those_dropped_and_refused(tmp_path, monkeypatch):
    from reliquary_sandbox_verifiers import customer

    version = _openenv_version(tmp_path, {"control_tools": ["switch_level"]},
                               [_tool("switch_level"), _tool("start_task"), *MCP_TOOLS])
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task(version, 0)
    assert sorted(task.function_routes) == ["add_text", "start_task", "view_reference"]
    assert task.control_tools == ("switch_level",)


def test_a_record_with_bad_control_tools_is_refused(tmp_path, monkeypatch):
    from reliquary_sandbox_verifiers import customer
    from reliquary_sandbox_verifiers.declaration import TaskDeclarationError

    version = _openenv_version(tmp_path, {"control_tools": "start_task"}, MCP_TOOLS)
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    with pytest.raises(TaskDeclarationError, match="control_tools"):
        customer.sandbox_task(version, 0)
