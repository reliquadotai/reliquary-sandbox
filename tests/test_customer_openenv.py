"""An OpenEnv task end to end against a real openenv-core server, its commands run as local processes (the box)."""

import asyncio
import hashlib
import json
import os
import socket
import sys
import textwrap
from types import SimpleNamespace

import pytest

pytest.importorskip("openenv")
pytest.importorskip("websockets")

from reliquary_sandbox.episode_task import EnvInfraError  # noqa: E402
from reliquary_sandbox.observation import tools_version  # noqa: E402
from reliquary_sandbox_verifiers import customer_openenv as co  # noqa: E402
from reliquary_sandbox_verifiers.declaration import TaskDeclarationError  # noqa: E402

IMAGE = "registry.reliqua.ai/envs/counter@sha256:" + "e" * 64

COUNTER = textwrap.dedent('''
    from openenv.core.env_server.http_server import create_fastapi_app
    from openenv.core.env_server.interfaces import Environment
    from openenv.core.env_server.types import Action, Observation, State

    class Add(Action):
        amount: int

    class Count(Observation):
        total: int = 0

    class Counter(Environment):
        SUPPORTS_CONCURRENT_SESSIONS = True

        def __init__(self):
            super().__init__()
            self._total, self._steps = 0, 0

        def reset(self, seed=None, episode_id=None, **kwargs):
            self._total, self._steps = int(seed or 0), 0
            return Count(total=self._total)

        def step(self, action, timeout_s=None, **kwargs):
            self._total += action.amount
            self._steps += 1
            return Count(total=self._total, done=self._total >= 10, reward=0.5 if self._total == 10 else 0.0)

        @property
        def state(self):
            return State(step_count=self._steps)

    app = create_fastapi_app(Counter, Add, Count, max_concurrent_envs=2)
''')


class LocalBox:
    """A TaskRuntime whose box is this host: commands as subprocesses, this interpreter's venv first on PATH."""

    def __init__(self, workdir):
        self.env, self.config = {}, SimpleNamespace(type="reliquary-sandbox", workdir=str(workdir))
        self.path = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

    async def run(self, argv, env):
        proc = await asyncio.create_subprocess_exec(
            *argv, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
            env={"PATH": self.path, "HOME": os.environ.get("HOME", "/tmp"), **env})
        out, err = await proc.communicate()
        return SimpleNamespace(exit_code=proc.returncode, stdout=out.decode(), stderr=err.decode())

    async def read(self, path, max_bytes=None):
        with open(path, "rb") as f:
            return f.read(max_bytes)

    async def write(self, path, data):
        with open(path, "wb") as f:
            f.write(data)

    async def prepare_setup(self):
        pass

    async def prepare_execution(self, routes):
        pass

    async def stop_processes(self):
        pass


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def _declaration(workdir, port, *, seed=4, observation=None, **extra):
    body = {"format": "openenv", "key": f"seed-{seed}", "index": 0, "image": IMAGE, "workdir": str(workdir),
            "command": [sys.executable, "-m", "uvicorn", "counter_app:app", "--host", "127.0.0.1",
                        "--port", str(port)],
            "port": port, "reset": {"seed": seed},
            "observation_sha256": hashlib.sha256(_canonical(observation or {"total": seed})).hexdigest(),
            "messages": [{"role": "user", "content": "reach 10"}], **extra}
    return {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}


@pytest.fixture
def box(tmp_path, monkeypatch):
    (tmp_path / "counter_app.py").write_text(COUNTER)
    bridge = tmp_path / "bridge"
    monkeypatch.setattr(co, "BRIDGE_DIR", str(bridge))
    monkeypatch.setattr(co, "BRIDGE", str(bridge / "bridge.py"))
    monkeypatch.setattr(co, "SOCKET", str(bridge / "bridge.sock"))
    monkeypatch.setattr(co, "TRAJECTORY", str(bridge / "trajectory.jsonl"))
    yield tmp_path, LocalBox(tmp_path)
    os.system(f"pkill -f 'counter_app:app' >/dev/null 2>&1; pkill -f '{bridge}/bridge.py' >/dev/null 2>&1")


def _step(runtime, action):
    async def go():
        done = await runtime.run(["sh", "-c", co.step_command(action)], {})
        return done.exit_code, json.loads(done.stdout)
    return asyncio.run(go())


def test_an_episode_plays_through_the_bridge_and_grades_from_its_trajectory(box):
    workdir, runtime = box
    task = co.task_from_openenv(_declaration(workdir, _port()))
    assert task.tools == ("step",) and tools_version(task.tools) == "reliquary-tools/2"
    setup = asyncio.run(task.prepare(runtime))
    assert json.loads(setup) == {"openenv": task.content_sha256}
    code, answer = _step(runtime, {"amount": "many"})
    assert code == 1 and answer["error"] == "VALIDATION_ERROR"           # the agent's; the episode goes on
    code, answer = _step(runtime, {"amount": 3})
    assert code == 0 and answer == {"done": False, "observation": {"total": 7}, "reward": 0.0}
    code, answer = _step(runtime, {"amount": 3})
    assert answer["done"] and answer["reward"] == 0.5
    code, answer = _step(runtime, {"amount": 1})
    assert code == 1 and answer["error"] == "episode_over"
    state = asyncio.run(task.extract(runtime))
    result = asyncio.run(task.grade(runtime, state))
    assert result.reward == 0.5 and result.facts == {"steps": 2, "done": True}


def test_another_initial_observation_aborts_the_open(box):
    workdir, runtime = box
    task = co.task_from_openenv(_declaration(workdir, _port(), observation={"total": 99}))
    with pytest.raises(EnvInfraError, match="not the frozen one"):
        asyncio.run(task.prepare(runtime))


def test_rewards_are_aggregated_as_declared():
    lines = b"".join(_canonical({"op": op, "reward": r, "done": d}) + b"\n"
                     for op, r, d in (("reset", None, False), ("step", 0.25, False), ("step", None, False),
                                      ("step", 0.5, True)))
    assert co.reward_of(lines, "sum").reward == 0.75
    assert co.reward_of(lines, "last").reward == 0.5
    assert co.reward_of(lines, "max").reward == 0.5
    assert co.reward_of(b"", "sum").facts["no_step"]
    over = _canonical({"op": "step", "reward": 3.0, "done": True}) + b"\n"
    assert co.reward_of(over, "sum").reward == 0.0 and co.reward_of(over, "sum").facts["reward_out_of_range"] == 3.0


@pytest.mark.parametrize("change, why", [
    ({"content_sha256": "0" * 64}, "content_sha256"),
    ({"image": "registry.reliqua.ai/harbor/x@sha256:" + "e" * 64}, "env server images"),
    ({"port": 80}, "unprivileged"),
    ({"aggregate": "mean"}, "aggregate"),
])
def test_declarations_are_checked(tmp_path, change, why):
    declared = _declaration(tmp_path, 9000)
    if "content_sha256" not in change:
        body = {**{k: v for k, v in declared.items() if k != "content_sha256"}, **change}
        declared = {**body, "content_sha256": hashlib.sha256(_canonical(body)).hexdigest()}
    else:
        declared = {**declared, **change}
    with pytest.raises(TaskDeclarationError, match=why):
        co.task_from_openenv(declared)


def test_the_step_tool_runs_the_bridge_client_with_the_action():
    from reliquary_sandbox_service.episodes.tools import run_tool

    seen = {}

    class Boxes:
        def bash(self, box_id, call_id, command, **kwargs):
            seen.update(command=command, **kwargs)
            return SimpleNamespace(stdout=b'{"done":false,"observation":{"total":1},"reward":0.0}\n', stderr=b"",
                                   exit_code=0, truncated=False, timed_out=False)

    task = SimpleNamespace(tools=("step",), workdir="/app", user=None, env={})
    out = run_tool(Boxes(), "b", task, "step", {"amount": 1}, timeout_s=30, output_cap=1000, edit_max_bytes=10)
    assert out.exit_code == 0 and json.loads(out.output)["observation"] == {"total": 1}
    assert seen["command"] == co.step_command({"amount": 1}) and seen["env"] == {}
    assert run_tool(Boxes(), "b", task, "bash", {"command": "ls"}, timeout_s=30, output_cap=1000,
                    edit_max_bytes=10).exit_code == 127
