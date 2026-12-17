from pathlib import Path

from coding_agent.tools.git_manager import GitManager


def test_checkpoint_records_workspace_version_without_moving_head_or_index(tmp_path):
    git = GitManager(tmp_path)

    def run(*args: str) -> str:
        result = git.runner.run(["git", *args], tmp_path)
        assert result.passed, result.stderr
        return result.stdout.strip()

    run("init")
    run("config", "user.name", "Agent test")
    run("config", "user.email", "agent-test@example.invalid")
    tracked = Path(tmp_path) / "app.py"
    tracked.write_text("original\n", encoding="utf-8")
    run("add", "app.py")
    run("commit", "-m", "Original")
    head = run("rev-parse", "HEAD")

    tracked.write_text("iteration one\n", encoding="utf-8")
    first = git.checkpoint("test", ["app.py"], 1)
    assert first.passed, first.stderr
    tracked.write_text("iteration two\n", encoding="utf-8")
    second = git.checkpoint("test", ["app.py"], 2)
    assert second.passed, second.stderr

    ref = "refs/coding-agent/checkpoints/test"
    assert run("show", ref + ":app.py") == "iteration two"
    assert run("show", ref + "^:app.py") == "iteration one"
    assert run("rev-parse", "HEAD") == head
    assert run("diff", "--cached", "--name-only") == ""
