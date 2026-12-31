"""A customer version's grading files (never in its image) staged by the gateway, and the task's own tools run in
the agent's box as the grader uid (docs 2026-12-28 in reliquary-envhub). FakeBoxes, no Docker."""

import base64
import dataclasses
import hashlib
import io
import json
import shlex
import tarfile

import pytest

pytest.importorskip("verifiers.v1")

from test_customer_episodes import (  # noqa: E402
    IMAGE,
    SETTINGS,
    SHA,
    VERSION,
    Episode,
    RunnerBoxes,
    declared,
    write_version,
)

from reliquary_sandbox.customer_versions import CustomerVersionError, CustomerVersions  # noqa: E402
from reliquary_sandbox_service.episodes.grader import Grader  # noqa: E402
from reliquary_sandbox_service.episodes.testing import ExecResult  # noqa: E402
from reliquary_sandbox_service.episodes.tools import run_function  # noqa: E402
from reliquary_sandbox_verifiers import customer  # noqa: E402
from reliquary_sandbox_verifiers.declaration import TaskDeclarationError  # noqa: E402

G0 = Grader.pristine_box_id("s-1", 0)
TOOL = {"name": "check", "description": "Tells how close the answer is.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"],
                       "additionalProperties": False}}


def bundle(files=None, *, extra=None):
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w:gz") as tar:
        for name, data in (files or {"targets/k1.txt": b"42\n"}).items():
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.uid = len(data), 0o4755, 7
            tar.addfile(info, io.BytesIO(data))
        for info in extra or ():
            tar.addfile(info)
    return out.getvalue()


def members(tar_bytes):
    with tarfile.open(fileobj=io.BytesIO(tar_bytes)) as tar:
        return [(i.name, i.type, oct(i.mode), i.uid) for i in tar.getmembers()]


class ToolBoxes(RunnerBoxes):
    """The agent's box also runs the task's tools: the runner's `tool` command, through `bash`."""

    def __init__(self, images, tool_line=None, **behaviour):
        super().__init__(images, **behaviour)
        self.tool_line = tool_line
        self.tool_calls = []

    def bash(self, box_id, call_id, command, *, timeout_s, output_limit, env, workdir, user):
        words = shlex.split(command)
        if words[:1] != ["exec"] or tuple(words[1:5]) != customer.RUNNER:
            return super().bash(box_id, call_id, command, timeout_s=timeout_s, output_limit=output_limit, env=env,
                                workdir=workdir, user=user)
        hook, key, name, raw = words[5:]
        self.tool_calls.append({"box": box_id, "hook": hook, "key": key, "name": name, "env": dict(env),
                                "workdir": workdir, "user": user,
                                "arguments": json.loads(base64.b64decode(raw))})
        if self.tool_line == "timeout":
            return ExecResult(b"", b"", -1, True, False)
        line = self.tool_line if self.tool_line is not None else {"ok": True, "result": "tool", "output": "close: 0.9"}
        out = line if isinstance(line, bytes) else json.dumps(line).encode() + b"\n"
        return ExecResult(b"a print\n" + out, b"Traceback: secret\n", 0, False, False)


class ToolEpisode(Episode):
    def __init__(self, decl=None, grading=None, tool_line=None, **behaviour):
        super().__init__(decl, **behaviour)
        self.task = customer.task_from_declaration(decl or declared(tools=[TOOL]), image=IMAGE, grading=grading)
        self.boxes = ToolBoxes([IMAGE], tool_line=tool_line, **behaviour)
        self.boxes.create("s-1", "s-1", self.spec)
        self.boxes.users["s-1"] = "65534:65534"  # the customer image's USER, as the runtime resolves it
        self.grader = Grader(SETTINGS, self.boxes)

    def call(self, name="check", arguments=None, route="task", cap=1000):
        return run_function(self.boxes, "s-1", self.task, route, name,
                            {"path": "/work/out/answer.txt"} if arguments is None else arguments,
                            timeout_s=30, output_cap=cap, image_bytes=0, images_max=0, edit_max_bytes=1 << 20)


def test_the_grading_files_are_rebuilt_as_a_plain_tar_of_files():
    rebuilt = customer.grading_tar(bundle({"targets/a/k1.txt": b"42\n", "notes.txt": b"n"}))
    assert members(rebuilt) == [("targets", tarfile.DIRTYPE, "0o755", 0), ("targets/a", tarfile.DIRTYPE, "0o755", 0),
                                ("notes.txt", tarfile.REGTYPE, "0o644", 0),
                                ("targets/a/k1.txt", tarfile.REGTYPE, "0o644", 0)]
    assert customer.grading_tar(bundle({"targets/a/k1.txt": b"42\n", "notes.txt": b"n"})) == rebuilt


def link(name, kind, target):
    info = tarfile.TarInfo(name)
    info.type, info.linkname = kind, target
    return info


@pytest.mark.parametrize("files, extra, message", [
    ({"/etc/x": b"1"}, None, "unsafe path"),
    ({"a/../../x": b"1"}, None, "unsafe path"),
    ({"a\nb": b"1"}, None, "unsafe path"),
    ({}, [link("l", tarfile.SYMTYPE, "/etc/shadow")], "not a regular file"),
    ({"a": b"1"}, [link("h", tarfile.LNKTYPE, "a")], "not a regular file"),
    ({}, [link("d", tarfile.CHRTYPE, "")], "not a regular file"),
    ({f"f{i}": b"" for i in range(65)}, None, "over their bounds"),
])
def test_grading_files_a_box_should_not_receive_are_refused(files, extra, message):
    with pytest.raises(TaskDeclarationError, match=message):
        customer.grading_tar(bundle(files, extra=extra))
    with pytest.raises(TaskDeclarationError, match="do not read"):
        customer.grading_tar(b"not a gzip")


def test_a_task_with_tools_has_the_grading_files_closed_to_the_agent():
    episode = ToolEpisode(grading=bundle())
    episode.open()
    box = episode.boxes.boxes["s-1"]
    assert box["files"][f"{customer.GRADING_DIR}/targets/k1.txt"] == b"42\n"
    assert box["handed_over"] == {customer.GRADING_DIR: customer.GRADER_USER}
    staging = [(name, args["user"]) for name, b, args in episode.boxes.helper_calls
               if b == "s-1" and name in ("make_dirs", "tar_extract")][:2]
    assert staging == [("make_dirs", "0:0"), ("tar_extract", "0:0")]
    setup = [env for b, hook, _, env in episode.boxes.runner_calls if hook == "setup"]
    assert setup == [{"LANG": "C", customer.GRADING_DIR_ENV: customer.GRADING_DIR}]


def test_the_grading_box_reads_the_grading_files_before_grading_setup():
    episode = ToolEpisode(decl=declared(), grading=bundle())  # no tools: never in the agent's box
    episode.open()
    assert "handed_over" not in episode.boxes.boxes["s-1"]
    assert not any(p.startswith(customer.GRADING_DIR) for p in episode.boxes.boxes["s-1"]["files"])
    episode.agent_writes("/work/out/answer.txt", b"42\n")
    outcome = episode.grade()
    assert outcome.status == "graded" and outcome.reward == 1.0, outcome
    assert [(b, args["owner"]) for name, b, args in episode.boxes.helper_calls if name == "hand_over"] == [
        (G0, None)]
    hooks = {hook: env for b, hook, _, env in episode.boxes.runner_calls if b == G0}
    assert hooks["grading_setup"][customer.GRADING_DIR_ENV] == customer.GRADING_DIR == hooks["score"][
        customer.GRADING_DIR_ENV]


def test_a_version_without_grading_files_stages_nothing():
    episode = ToolEpisode()
    episode.open()
    episode.agent_writes("/work/out/answer.txt", b"42\n")
    assert episode.grade().reward == 1.0
    assert all("handed_over" not in box for box in episode.boxes.boxes.values())
    assert all(customer.GRADING_DIR_ENV not in env for _, _, _, env in episode.boxes.runner_calls)


def test_a_tool_runs_as_the_grader_and_answers_its_output_only():
    episode = ToolEpisode(grading=bundle())
    episode.open()
    outcome = episode.call()
    assert (outcome.output, outcome.exit_code, outcome.truncated) == ("close: 0.9", 0, False)
    assert episode.boxes.tool_calls == [{
        "box": "s-1", "hook": "tool", "key": "k1", "name": "check", "workdir": "/", "user": customer.GRADER_USER,
        "env": {"LANG": "C", customer.GRADING_DIR_ENV: customer.GRADING_DIR},
        "arguments": {"path": "/work/out/answer.txt"}}]


@pytest.mark.parametrize("line, output, code", [
    ({"ok": False, "kind": "bad_arguments", "detail": "path: missing"}, "error: bad_arguments: path: missing", 1),
    ({"ok": False, "kind": "unknown_tool", "detail": "no tool 'x'"}, "error: unknown_tool: no tool 'x'", 127),
    (b"not json\n", "error: the tool 'check' gave no answer", 1),
    (b"", "error: the tool 'check' gave no answer", 1),
    ("timeout", "error: the tool 'check' did not finish in time", 124),
])
def test_a_tool_that_fails_is_the_calls_error(line, output, code):
    episode = ToolEpisode(tool_line=line)
    episode.open()
    outcome = episode.call()
    assert (outcome.output, outcome.exit_code) == (output, code)


def test_a_long_answer_is_cut_and_bad_arguments_never_reach_the_box():
    episode = ToolEpisode(tool_line={"ok": True, "result": "tool", "output": "x" * 50})
    episode.open()
    outcome = episode.call(cap=10)
    assert (outcome.output, outcome.truncated) == ("x" * 10, True)
    assert episode.call(arguments=["a"]).exit_code == 2
    assert episode.call(arguments={"path": "x" * 60_000}).exit_code == 2
    assert len(episode.boxes.tool_calls) == 1


@pytest.mark.parametrize("user", ["0:0", "65533:65533"])
def test_a_box_whose_user_is_root_or_the_grader_runs_no_tool(user):
    episode = ToolEpisode()
    episode.open()
    episode.boxes.users["s-1"] = user
    outcome = episode.call()
    assert outcome.exit_code == 126 and episode.boxes.tool_calls == []


def test_a_box_whose_user_is_unknown_runs_no_tool_unless_the_task_names_one():
    episode = ToolEpisode()
    episode.open()
    episode.boxes.users["s-1"] = None
    assert episode.task.user == customer.AGENT_USER       # named: the box runs as it
    assert episode.call().exit_code == 0 and len(episode.boxes.tool_calls) == 1
    episode.task = dataclasses.replace(episode.task, user=None)
    assert episode.call().exit_code == 126 and len(episode.boxes.tool_calls) == 1


def test_a_task_without_tools_has_no_tool_route():
    task = customer.task_from_declaration(declared(), image=IMAGE)
    assert task.tool_command is None and task.tool_user is None
    outcome = run_function(RunnerBoxes([IMAGE]), "s-1", task, "task", "check", {}, timeout_s=1, output_cap=10,
                           image_bytes=0, images_max=0, edit_max_bytes=10)
    assert outcome.exit_code == 127


def test_the_factory_serves_the_grading_files_and_offers_the_tools(tmp_path, monkeypatch):
    graded = bundle()
    folder = write_version(tmp_path, [declared(tools=[TOOL])], grading_sha256=hashlib.sha256(graded).hexdigest())
    (folder / "grading.tar.gz").write_bytes(graded)
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task(VERSION, 0)
    assert task.function_routes == {"bash": "exec", "edit": "exec", "check": "task"}
    assert [f["name"] for f in task.env_spec["functions"]] == ["bash", "edit", "check"]
    assert task.env_spec["functions"][2]["parameters"] == TOOL["parameters"]
    assert task.tool_user == customer.GRADER_USER
    assert CustomerVersions(tmp_path).grading(VERSION) == graded


def test_the_agent_runs_as_the_images_user_even_where_the_host_ignores_it(tmp_path, monkeypatch):
    # Cathedral runs a box as root whatever the image's USER: a task tool beside a root agent refuses to run.
    graded = bundle()
    folder = write_version(tmp_path, [declared(tools=[TOOL])], grading_sha256=hashlib.sha256(graded).hexdigest())
    (folder / "grading.tar.gz").write_bytes(graded)
    monkeypatch.setenv("RELIQUARY_SANDBOX_EPISODE_CUSTOMER_DIR", str(tmp_path))
    task = customer.sandbox_task(VERSION, 0)
    assert task.user == customer.AGENT_USER == "65534:65534"
    assert task.user.split(":")[0] not in ("0", task.tool_user.split(":")[0])


@pytest.mark.parametrize("damage, message", [("missing", "not here"), ("changed", "not the qualified one")])
def test_grading_files_that_are_not_the_qualified_ones_are_refused(tmp_path, damage, message):
    graded = bundle()
    folder = write_version(tmp_path, [declared()], grading_sha256=hashlib.sha256(graded).hexdigest())
    if damage == "changed":
        (folder / "grading.tar.gz").write_bytes(graded + b"x")
    with pytest.raises(CustomerVersionError, match=message):
        CustomerVersions(tmp_path).load(VERSION)
    assert SHA in VERSION
