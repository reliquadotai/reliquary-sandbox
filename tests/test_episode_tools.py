import errno
import json
import os

import pytest
from episode_fixtures import IMAGE
from fake_boxes import FakeBoxes
from fake_episode_env import sandbox_task

from reliquary_sandbox_service.episodes import tools as tools_module
from reliquary_sandbox_service.episodes.tools import TOOLS_VERSION, assemble_output, run_tool
from reliquary_sandbox_service.runtime import RuntimeOperationError
from reliquary_sandbox_service.task_runtime import HelperBudgetTimeout


@pytest.fixture
def box():
    boxes = FakeBoxes([IMAGE])
    boxes.create("s-1", "s-1", None)
    return boxes


def call(boxes, tool, arguments, cap=64):
    return run_tool(boxes, "s-1", sandbox_task("train", 0), tool, arguments, timeout_s=5,
                    output_cap=cap, edit_max_bytes=1024)


def test_tools_version_is_pinned():
    assert TOOLS_VERSION == "reliquary-tools/1"


def test_bash_returns_stdout_then_stderr(box):
    outcome = call(box, "bash", {"command": "fail"})
    assert (outcome.output, outcome.exit_code) == ("out\nboom\n", 2)


def test_output_beyond_the_cap_is_cut_and_flagged(box):
    outcome = call(box, "bash", {"command": "big 100"}, cap=10)
    assert outcome.output == "y" * 10 and outcome.truncated


def test_assembled_output_cuts_combined_streams_and_replaces_split_utf8():
    assert assemble_output(b"ab", b"cd", 3, False) == ("abc", True)
    assert assemble_output("é".encode(), b"", 1, False) == ("�", True)
    assert assemble_output(b"ab", b"", 3, False) == ("ab", False)


def test_timeout_is_reported_not_fatal(box):
    outcome = call(box, "bash", {"command": "sleep 60"})
    assert outcome.timed_out and outcome.exit_code == -1
    assert call(box, "bash", {"command": "echo still here"}).output == "still here\n"


@pytest.mark.parametrize("arguments", [{}, {"command": 3}, {"command": "ls", "extra": 1}, {"command": "  "}])
def test_bad_bash_arguments_are_errors_not_executions(box, arguments):
    outcome = call(box, "bash", arguments)
    assert outcome.exit_code == 2 and outcome.output.startswith("error:")


def test_unknown_tool_is_a_signed_error(box):
    outcome = call(box, "browser", {"url": "x"})
    assert outcome.exit_code == 127 and "unknown tool" in outcome.output


def test_edit_replaces_exactly_one_occurrence_relative_to_workdir(box):
    box.write_file("s-1", "/work/a.py", b"x = 1\ny = 2\n")
    assert call(box, "edit", {"path": "a.py", "old_str": "x = 1", "new_str": "x = 3"}).output == "Edited a.py"
    assert box.read_file("s-1", "/work/a.py", 100) == b"x = 3\ny = 2\n"


@pytest.mark.parametrize("content,arguments,message", [
    (None, {"path": "missing.py", "old_str": "a", "new_str": "b"}, "error: missing.py not found"),
    (b"a a", {"path": "a.py", "old_str": "a", "new_str": "b"}, "found 2"),
    (b"abc", {"path": "a.py", "old_str": "", "new_str": "b"}, "non-empty"),
    (b"\xff\xfe", {"path": "a.py", "old_str": "a", "new_str": "b"}, "not UTF-8"),
    (b"x" * 2000, {"path": "a.py", "old_str": "x", "new_str": "b"}, "larger than 1024 bytes"),
])
def test_edit_failures_are_reported(box, content, arguments, message):
    if content is not None:
        box.write_file("s-1", "/work/a.py", content)
    outcome = call(box, "edit", arguments)
    assert outcome.exit_code in (1, 2) and message in outcome.output


@pytest.mark.parametrize("tool,arguments", [
    ("bash", {"command": "\ud800"}),
    ("edit", {"path": "\ud800", "old_str": "a", "new_str": "b"}),
    ("edit", {"path": "a.py", "old_str": "\ud800", "new_str": "b"}),
    ("edit", {"path": "a.py", "old_str": "a", "new_str": "\ud800"}),
])
def test_lone_surrogates_are_bad_arguments(box, tool, arguments):
    outcome = call(box, tool, arguments)
    assert outcome.exit_code == 2 and outcome.output.startswith("error:")


def test_non_object_arguments_are_bad_arguments(box):
    assert call(box, "bash", "ls").exit_code == 2
    assert call(box, "edit", None).exit_code == 2


def test_disabled_tool_is_refused_and_nothing_runs(box):
    from reliquary_sandbox.episode_task import SandboxTask
    task = sandbox_task("train", 0)
    only_bash = SandboxTask(image=task.image, workdir=task.workdir, tools=("bash",),
                            prepare=task.prepare, extract=task.extract, grade=task.grade,
                            publish_state=True)
    outcome = run_tool(box, "s-1", only_bash, "edit", {"path": "a", "old_str": "a", "new_str": "b"},
                       timeout_s=5, output_cap=64, edit_max_bytes=1024)
    assert outcome.exit_code == 127 and "unknown tool" in outcome.output


def test_edit_on_a_non_regular_file_is_an_edit_error(box):
    box.boxes["s-1"]["special"] = {"/work/fifo"}
    outcome = call(box, "edit", {"path": "fifo", "old_str": "a", "new_str": "b"})
    assert outcome.exit_code == 1 and "not a regular file" in outcome.output


@pytest.mark.parametrize("method", ["read_file", "write_file"])
def test_infrastructure_errors_from_read_or_write_propagate(box, monkeypatch, method):
    box.write_file("s-1", "/work/a.py", b"x")

    def fail(*args, **kwargs):
        raise RuntimeOperationError("The box is gone")
    monkeypatch.setattr(box, method, fail)
    with pytest.raises(RuntimeOperationError):
        call(box, "edit", {"path": "a.py", "old_str": "x", "new_str": "y"})


def test_edit_helpers_get_the_remaining_call_time(box):
    box.write_file("s-1", "/work/a.py", b"x")
    box.helper_calls.clear()
    outcome = run_tool(box, "s-1", sandbox_task("train", 0), "edit",
                       {"path": "a.py", "old_str": "x", "new_str": "y"}, timeout_s=2.5,
                       output_cap=64, edit_max_bytes=1024)
    assert outcome.exit_code == 0
    names = [name for name, _, _ in box.helper_calls]
    assert names == ["file_kind", "read_file", "write_file"]
    assert all(0 < kwargs["timeout_s"] <= 2.5 for _, _, kwargs in box.helper_calls)


def test_an_edit_that_runs_out_of_time_is_a_timed_out_call(box, monkeypatch):
    box.write_file("s-1", "/work/a.py", b"x")
    clock = iter([100.0, 100.0, 103.0, 103.0, 103.0])
    monkeypatch.setattr(tools_module.time, "monotonic", lambda: next(clock))
    outcome = run_tool(box, "s-1", sandbox_task("train", 0), "edit",
                       {"path": "a.py", "old_str": "x", "new_str": "y"}, timeout_s=2.5,
                       output_cap=64, edit_max_bytes=1024)
    assert outcome.timed_out and outcome.exit_code == -1
    assert box.boxes["s-1"]["files"]["/work/a.py"] == b"x"


def test_a_helper_fault_from_the_type_check_propagates(box, monkeypatch):
    box.write_file("s-1", "/work/a.py", b"x")
    sentinel = RuntimeOperationError("classified")

    def fail(*args, **kwargs):
        raise sentinel
    monkeypatch.setattr(box, "file_kind", fail)
    with pytest.raises(RuntimeOperationError) as caught:
        call(box, "edit", {"path": "a.py", "old_str": "x", "new_str": "y"})
    assert caught.value is sentinel


@pytest.mark.parametrize("method,code", [("write_file", errno.ENOSPC), ("read_file", errno.EIO)])
def test_os_errors_in_edit_are_signed_tool_errors_never_exceptions(box, monkeypatch, method, code):
    box.write_file("s-1", "/work/a.py", b"x")

    def fail(*args, **kwargs):
        raise OSError(code, os.strerror(code), "/work/a.py")
    monkeypatch.setattr(box, method, fail)
    outcome = call(box, "edit", {"path": "a.py", "old_str": "x", "new_str": "y"})
    assert outcome.exit_code == 1 and os.strerror(code) in outcome.output


def edit_with(box, timeout_s):
    return run_tool(box, "s-1", sandbox_task("train", 0), "edit",
                    {"path": "a.py", "old_str": "x", "new_str": "y"}, timeout_s=timeout_s,
                    output_cap=64, edit_max_bytes=1024)


def test_an_edit_with_under_two_seconds_left_times_out_without_running_a_helper(box):
    box.write_file("s-1", "/work/a.py", b"x")
    box.helper_calls.clear()
    outcome = edit_with(box, 0.5)
    assert outcome.timed_out and outcome.exit_code == -1
    assert box.helper_calls == [] and box.boxes["s-1"]["files"]["/work/a.py"] == b"x"


@pytest.mark.parametrize("method", ["file_kind", "read_file", "write_file"])
def test_a_helper_cut_by_the_call_budget_is_a_timed_out_edit(box, monkeypatch, method):
    box.write_file("s-1", "/work/a.py", b"x")

    def out_of_time(*args, **kwargs):
        raise HelperBudgetTimeout("ran out of the caller's time")

    monkeypatch.setattr(box, method, out_of_time)
    outcome = edit_with(box, 5)
    assert outcome.timed_out and outcome.exit_code == -1


def test_the_machine_serves_the_three_tools_versions():
    assert tools_module.TOOLS_VERSIONS == ("reliquary-tools/1", "reliquary-tools/2", "reliquary-tools/3")


# -- reliquary-tools/3: a call routed by function, its images apart from its text ------------------

PNG = "data:image/png;base64,iVBORw0KGgo="


class _StepBoxes:
    """Answers every command with `answer` and keeps what it was asked to run."""

    def __init__(self, answer: bytes, exit_code: int = 0, stderr: bytes = b""):
        self.answer, self.exit_code, self.stderr, self.seen = answer, exit_code, stderr, []

    def bash(self, box_id, call_id, command, **kwargs):
        from types import SimpleNamespace

        self.seen.append(dict(command=command, **kwargs))
        out = self.answer[:kwargs["output_limit"]]
        return SimpleNamespace(stdout=out, stderr=self.stderr, exit_code=self.exit_code,
                               truncated=len(self.answer) > kwargs["output_limit"], timed_out=False)


def function(boxes, route, name, arguments, cap=64 * 1024, image_bytes=4 * 1024**2, images_max=8,
             task=None):
    return tools_module.run_function(boxes, "s-1", task or sandbox_task("train", 0), route, name, arguments,
                                     timeout_s=5, output_cap=cap, image_bytes=image_bytes,
                                     images_max=images_max, edit_max_bytes=1024)


def test_an_mcp_call_runs_as_the_envs_call_tool_action():
    from reliquary_sandbox_verifiers.customer_openenv import step_command

    boxes = _StepBoxes(b'{"observation":{"text":"done"},"reward":0.0,"done":false}\n')
    outcome = function(boxes, "mcp", "add_text", {"text": "hi"})
    action = {"type": "call_tool", "tool_name": "add_text", "arguments": {"text": "hi"}}
    assert boxes.seen[0]["command"] == step_command(action) and boxes.seen[0]["env"] == {}
    assert boxes.seen[0]["output_limit"] == 64 * 1024 + 4 * 1024**2
    assert outcome.exit_code == 0 and outcome.images == () and not outcome.truncated
    assert '"done"' in outcome.output


def test_a_step_call_runs_its_arguments_as_the_action():
    from reliquary_sandbox_verifiers.customer_openenv import step_command

    boxes = _StepBoxes(b'{"observation":{"total":1}}\n', exit_code=1)
    outcome = function(boxes, "step", "step", {"amount": 1})
    assert boxes.seen[0]["command"] == step_command({"amount": 1})
    assert outcome.exit_code == 1 and outcome.output == '{"observation":{"total":1}}\n'


def test_a_name_outside_the_env_spec_is_a_signed_unknown_tool(box):
    outcome = function(box, None, "browser", {"url": "x"})
    assert outcome.exit_code == 127 and outcome.output == "error: unknown tool 'browser'"
    assert outcome.images == () and not outcome.truncated and not outcome.timed_out


def test_an_exec_function_runs_bash_and_edit_as_before(box):
    task = sandbox_task("train", 0)
    assert function(box, "exec", "bash", {"command": "fail"}) == tools_module.FunctionOutcome(
        "out\nboom\n", (), 2, False, False)
    box.write_file("s-1", "/work/a.py", b"x = 1\n")
    assert function(box, "exec", "edit", {"path": "a.py", "old_str": "x = 1", "new_str": "x = 2"},
                    task=task).output == "Edited a.py"
    assert box.read_file("s-1", "/work/a.py", 100) == b"x = 2\n"


def test_an_image_in_a_step_answer_comes_back_apart_and_the_text_is_cut_after():
    big = "data:image/png;base64," + "A" * (200 * 1024)
    answer = json.dumps({"observation": {"screen": big, "log": "z" * 5000}}).encode()
    outcome = function(_StepBoxes(answer), "step", "step", {}, cap=1024)
    assert outcome.images == (big,)
    assert outcome.truncated and len(outcome.output.encode()) == 1024
    assert outcome.output.startswith('{"observation":{"log":"zzz')


def test_split_moves_every_image_shape_out_in_canonical_order():
    mcp = {"type": "image", "data": "iVBORw0KGgo=", "mimeType": "image/jpeg", "annotations": None}
    plain = {"type": "image", "data": "R0lGOD lhAQ==\n", "mime": "image/gif"}
    text = json.dumps({"b": [PNG, mcp], "a": plain, "c": "é"}, ensure_ascii=False)
    stripped, images = tools_module.split_output_images(text, images_max=8, image_bytes=1024)
    assert json.loads(stripped) == {"a": "<image 1>", "b": ["<image 2>", "<image 3>"], "c": "é"}
    assert images == ["data:image/gif;base64,R0lGODlhAQ==", PNG, "data:image/jpeg;base64,iVBORw0KGgo="]


def test_a_real_openenv_mcp_image_content_is_split_whatever_optional_keys_it_carries():
    # designworld view_reference answer as openenv-core serialises it (pydantic names: `meta`)
    jpeg = "/9j/4AAQSkZJRgABAQ=="
    answer = {"done": False, "observation": {"error": None, "metadata": {}, "result": {
        "content": [{"annotations": None, "data": jpeg, "meta": None, "mimeType": "image/jpeg",
                     "type": "image"}],
        "data": None, "is_error": False, "meta": None, "structured_content": None},
        "tool_name": "view_reference"}, "reward": 0.0}
    stripped, images = tools_module.split_output_images(json.dumps(answer), images_max=8, image_bytes=1024)
    assert images == ["data:image/jpeg;base64," + jpeg]
    assert json.loads(stripped)["observation"]["result"] == {
        "content": ["<image 1>"], "data": None, "is_error": False, "meta": None, "structured_content": None}
    other = {"type": "image", "data": jpeg, "mimeType": "image/png", "_meta": {"k": 1},
             "annotations": {"audience": ["user"]}}
    assert tools_module.split_output_images(json.dumps([other]), images_max=8, image_bytes=1024)[1] == [
        "data:image/png;base64," + jpeg]


@pytest.mark.parametrize("node", [{"type": "image", "data": None, "mimeType": "image/png", "meta": None},
                                  {"type": "image", "data": "iVBORw0KGgo=", "mimeType": None, "meta": None},
                                  {"type": "text", "data": "iVBORw0KGgo=", "mimeType": "image/png"}])
def test_an_object_without_the_image_shape_stays_as_it_is(node):
    text = json.dumps([node])
    assert tools_module.split_output_images(text, images_max=8, image_bytes=1024) == (text, [])


@pytest.mark.parametrize("text", ["plain output\n", '{"observation": "no image"}', "[1, 2", ""])
def test_text_without_images_comes_back_unchanged(text):
    assert tools_module.split_output_images(text, images_max=8, image_bytes=1024) == (text, [])


def test_images_past_the_count_or_byte_budget_are_omitted_with_a_placeholder():
    text = json.dumps([PNG] * 4)
    stripped, images = tools_module.split_output_images(text, images_max=2, image_bytes=1024)
    over = "<image {} omitted: over the per-call image limit>"
    assert json.loads(stripped) == ["<image 1>", "<image 2>", over.format(3), over.format(4)]
    assert images == [PNG, PNG]
    small, large = PNG, "data:image/png;base64," + "A" * 100
    stripped, images = tools_module.split_output_images(json.dumps([small, large, small]), images_max=8,
                                                        image_bytes=len(small) + 50)
    assert json.loads(stripped) == ["<image 1>", over.format(2), over.format(3)]
    assert images == [small]


def test_an_image_in_another_format_is_dropped_for_a_placeholder():
    text = json.dumps([{"type": "image", "data": "Qk0=", "mime": "image/bmp"},
                       "data:image/svg+xml;base64,PHN2Zz4=", PNG])
    stripped, images = tools_module.split_output_images(text, images_max=8, image_bytes=1024)
    other = "<image omitted: not a png, jpeg, webp or gif image>"
    assert json.loads(stripped) == [other, other, "<image 1>"] and images == [PNG]


def test_a_lone_surrogate_in_the_answer_still_gives_signable_text():
    stripped, images = tools_module.split_output_images('["\\ud800", "%s"]' % PNG, images_max=8,
                                                        image_bytes=1024)
    stripped.encode("utf-8")
    assert json.loads(stripped) == ["\ud800", "<image 1>"] and images == [PNG]


def test_an_answer_past_the_box_limit_keeps_no_base64_only_placeholders():
    over = "<image {} omitted: over the per-call image limit>"
    png = "data:image/png;base64,iVBORw0KGgo" + "A" * 3000
    bare = {"type": "image", "data": "/9j/4AAQSkZJRg" + "B" * 3000, "mimeType": "image/jpeg"}
    answer = json.dumps({"a": png, "b": "log line", "c": bare, "d": png}).encode()
    outcome = function(_StepBoxes(answer), "mcp", "look", {}, cap=1024, image_bytes=6500)
    assert outcome.images == () and outcome.truncated
    assert "base64" not in outcome.output and "AAAA" not in outcome.output and "BBBB" not in outcome.output
    assert outcome.output == ('{"a": "' + over.format(1) + '", "b": "log line", "c": {"type": "image", "data": "'
                              + over.format(2) + '", "mimeType": "image/jpeg"}, "d": "' + over.format(3))
    assert len(outcome.output.encode()) <= 1024


def test_a_cut_answer_without_images_is_only_cut():
    outcome = function(_StepBoxes(b"z" * 5000), "step", "step", {}, cap=1024, image_bytes=1024)
    assert outcome.output == "z" * 1024 and outcome.truncated and outcome.images == ()


_SCRUB_TIMED = """
import sys, time
from reliquary_sandbox_service.episodes.tools import scrub_images
text = sys.argv[1] * (4 * 1024**2 // len(sys.argv[1]))
started = time.monotonic()
scrub_images(text)
print(time.monotonic() - started)
"""


@pytest.mark.parametrize("unit", ["data:image/", "data:image/png;base64", "data:image/" + "a" * 70,
                                  "/9j/" + "A" * 60 + "!", "iVBORw0KGgo!", "x/9j/AAAA", "iVBORw0KGgo",
                                  "\\/9j\\/"])
def test_scrubbing_box_controlled_text_stays_linear(unit):
    import subprocess
    import sys

    # In a child killed at 30 s: a quadratic scrub of 4 MiB would run for hours.
    done = subprocess.run([sys.executable, "-c", _SCRUB_TIMED, unit], capture_output=True, text=True,
                          timeout=30, check=True)
    assert float(done.stdout) < 2


# -- control tools: a call that would switch the episode's task never reaches the env ------------------------------

def _step_task(**fields):
    import dataclasses

    return dataclasses.replace(sandbox_task("train", 0), tools=("step",), **fields)


def _legacy_step(boxes, task, action):
    return run_tool(boxes, "s-1", task, "step", action, timeout_s=5, output_cap=1024, edit_max_bytes=1024)


def test_a_legacy_step_calling_start_task_is_refused_before_the_env():
    boxes = _StepBoxes(b'{"observation":{}}\n')
    action = {"type": "call_tool", "tool_name": "start_task", "arguments": {"split": "rl"}}
    outcome = _legacy_step(boxes, _step_task(), action)
    assert outcome == tools_module.ToolOutcome("error: 'start_task' is a control tool: it is never run", 127,
                                               False, False)
    assert boxes.seen == []
    assert _legacy_step(boxes, _step_task(), {"type": "call_tool", "tool_name": "view_canvas",
                                              "arguments": {}}).exit_code == 0
    assert len(boxes.seen) == 1


def test_a_version_declaring_its_control_tools_refuses_those():
    boxes = _StepBoxes(b'{"observation":{}}\n')
    task = _step_task(control_tools=("switch_level",))
    assert _legacy_step(boxes, task, {"type": "call_tool", "tool_name": "switch_level",
                                      "arguments": {}}).exit_code == 127
    assert boxes.seen == []
    assert _legacy_step(boxes, task, {"type": "call_tool", "tool_name": "start_task",
                                      "arguments": {}}).exit_code == 0


def test_a_functions_step_calling_a_control_tool_is_refused_too():
    boxes = _StepBoxes(b'{"observation":{}}\n')
    outcome = function(boxes, "step", "step", {"type": "call_tool", "tool_name": "reset_task", "arguments": {}})
    assert (outcome.exit_code, outcome.images) == (127, ()) and "control tool" in outcome.output
    assert boxes.seen == []


def test_a_functions_call_to_a_control_tool_is_an_unknown_tool():
    # Not offered in the env spec, so it has no route.
    boxes = _StepBoxes(b'{"observation":{}}\n')
    outcome = function(boxes, None, "start_task", {"split": "rl"})
    assert outcome.exit_code == 127 and outcome.output == "error: unknown tool 'start_task'"
    assert boxes.seen == []
