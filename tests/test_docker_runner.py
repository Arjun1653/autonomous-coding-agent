from __future__ import annotations

from pathlib import Path

from coding_agent.tools.docker_runner import DockerCommandRunner, DockerSandbox, SandboxResult


def test_docker_sandbox_returns_skip_when_unavailable(tmp_path):
    """When Docker is not installed the sandbox must return a skipped result, not raise."""
    sandbox = DockerSandbox(project_root=tmp_path)
    # Force unavailable regardless of environment
    sandbox._docker_available = False

    result = sandbox.run(["pytest"])
    assert result.skipped
    assert result.exit_code == -1
    assert not result.sandboxed
    assert "Docker" in result.skip_reason


def test_docker_sandbox_run_python_skips_gracefully(tmp_path):
    sandbox = DockerSandbox(project_root=tmp_path)
    sandbox._docker_available = False

    result = sandbox.run_python("print('hello')")
    assert result.skipped
    assert "Docker" in result.skip_reason or "unavailable" in result.skip_reason.lower()


def test_docker_sandbox_run_tests_skips_gracefully(tmp_path):
    sandbox = DockerSandbox(project_root=tmp_path)
    sandbox._docker_available = False

    result = sandbox.run_tests(".")
    assert result.skipped


def test_docker_sandbox_ensure_image_returns_false_when_unavailable(tmp_path):
    sandbox = DockerSandbox(project_root=tmp_path)
    sandbox._docker_available = False

    assert sandbox.ensure_image() is False


def test_docker_runner_prepares_regression_overlay_in_read_only_snapshot(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("original", encoding="utf-8")
    (tmp_path / ".env").write_text("private", encoding="utf-8")
    sandbox = DockerSandbox(tmp_path)
    monkeypatch.setattr(sandbox, "ensure_image", lambda: True)

    def run(command, *, extra_mounts, timeout_seconds):
        path, ending = extra_mounts[0].rsplit(":/snapshot", maxsplit=1)
        assert ending == ":ro"
        snapshot = Path(path)
        assert (snapshot / "app.py").read_text() == "original"
        assert (snapshot / "tests/test_app.py").read_text() == "regression"
        assert not (snapshot / ".env").exists()
        assert command[-2:] == ["pytest", "-q"]
        return SandboxResult(command, "failed regression", "", 1, True)

    monkeypatch.setattr(sandbox, "_run_in_container", run)
    runner = DockerCommandRunner(sandbox)
    result = runner.run_with_files(["pytest", "-q"], tmp_path, {"tests/test_app.py": "regression"})

    assert result.exit_code == 1
    assert not (tmp_path / "tests").exists()
