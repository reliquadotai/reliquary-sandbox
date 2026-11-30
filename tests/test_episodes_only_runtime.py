"""A Cathedral gateway runs without a Docker daemon: EpisodesOnlyRuntime."""

import pytest
from fastapi.testclient import TestClient

from reliquary_sandbox_service.app import create_app
from reliquary_sandbox_service.runtime import DockerRuntime, EpisodesOnlyRuntime, RuntimeUnavailable
from reliquary_sandbox_service.settings import Settings


def test_keeps_the_namespace_and_refuses_tenant_sandboxes(tmp_path):
    config = Settings(tokens={"evals": "e" * 32}, state_dir=tmp_path)
    first, again = EpisodesOnlyRuntime(config), EpisodesOnlyRuntime(config)
    assert first.namespace == again.namespace and len(first.namespace) == 32
    assert first.readiness()["ready"] and first.managed_sandboxes() == {}
    assert first.status("x") == "deleted"
    for call in (first.create, first.execute, first.upload, first.download,
                 first.export_workspace, first.import_workspace):
        with pytest.raises(RuntimeUnavailable):
            call("x")


def test_app_on_the_cathedral_backend_needs_no_docker(tmp_path, monkeypatch):
    def no_docker(*args, **kwargs):
        raise AssertionError("Docker was used")

    monkeypatch.setattr(DockerRuntime, "__init__", no_docker)
    config = Settings(tokens={"evals": "e" * 32}, state_dir=tmp_path,
                      episode_boxes_backend="cathedral")
    with TestClient(create_app(config)) as client:
        assert client.get("/readyz").status_code == 200
        created = client.post("/api/v1/sandboxes", headers={"Authorization": "Bearer " + "e" * 32},
                              json={"image": "x"})
        assert created.status_code >= 400
