from __future__ import annotations

from coding_agent.tools.docker_runner import DockerSandbox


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
