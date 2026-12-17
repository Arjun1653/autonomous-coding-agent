from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from coding_agent.tools.command_runner import CommandResult, CommandRunner


class GitManager:
    def __init__(self, project_root: str | Path, runner: CommandRunner | None = None) -> None:
        self.project_root = Path(project_root).resolve()
        self.runner = runner or CommandRunner()

    def is_repo(self) -> bool:
        result = self.runner.run(["git", "rev-parse", "--is-inside-work-tree"], self.project_root, 10)
        return result.passed and result.stdout.strip() == "true"

    def status_short(self) -> CommandResult:
        return self.runner.run(["git", "status", "--short"], self.project_root, 30)

    def diff(self) -> CommandResult:
        return self.runner.run(["git", "diff", "--"], self.project_root, 30)

    def checkpoint(self, session_id: str, paths: list[str], iteration: int) -> CommandResult:
        ref = f"refs/coding-agent/checkpoints/{session_id}"
        parent = self.runner.run(["git", "rev-parse", "--verify", ref], self.project_root, 10)
        if not parent.passed:
            parent = self.runner.run(["git", "rev-parse", "--verify", "HEAD"], self.project_root, 10)
        previous = parent.stdout.strip() if parent.passed else None

        with TemporaryDirectory(prefix="coding-agent-index-") as directory:
            environment = {"GIT_INDEX_FILE": str(Path(directory) / "index")}
            read_tree = ["git", "read-tree", previous] if previous else ["git", "read-tree", "--empty"]
            commands = (
                read_tree,
                ["git", "--literal-pathspecs", "add", "--", *paths],
                ["git", "write-tree"],
            )
            for command in commands:
                result = self.runner.run(command, self.project_root, 30, environment=environment)
                if not result.passed:
                    return result
        commit = ["git", "commit-tree", result.stdout.strip(), "-m", f"Agent checkpoint {session_id}, iteration {iteration}"]
        if previous:
            commit.extend(["-p", previous])
        result = self.runner.run(commit, self.project_root, 30)
        if not result.passed:
            return result
        return self.runner.run(["git", "update-ref", ref, result.stdout.strip()], self.project_root, 30)

    def commit_files(self, message: str, paths: list[str]) -> list[CommandResult]:
        if not paths or not self.is_repo():
            return []
        add_result = self.runner.run(["git", "--literal-pathspecs", "add", "--", *paths], self.project_root, 30)
        if not add_result.passed:
            return [add_result]
        commit = self.runner.run(
            ["git", "--literal-pathspecs", "commit", "--only", "-m", message, "--", *paths], self.project_root, 60,
        )
        return [add_result, commit]

    def revert_last_agent_commit(self) -> str:
        status = self.status_short()
        if not status.passed or status.stdout.strip():
            return "Rollback needs a clean Git working tree."
        head = self.runner.run(["git", "log", "-1", "--format=%s"], self.project_root, 10)
        if not head.passed or not head.stdout.startswith("Agent iteration: "):
            return "The latest Git commit was not made by this agent."
        revert = self.runner.run(["git", "revert", "--no-edit", "HEAD"], self.project_root, 60)
        return "Reverted the latest agent commit." if revert.passed else revert.stderr.strip()

    def commit_all(self, message: str) -> list[CommandResult]:
        if not self.is_repo():
            return [
                CommandResult(
                    command=["git", "commit"],
                    cwd=self.project_root,
                    exit_code=1,
                    stdout="",
                    stderr="",
                    skipped=True,
                    skip_reason="Project is not a Git repository",
                )
            ]
        add_result = self.runner.run(["git", "add", "-A"], self.project_root, 30)
        if not add_result.passed:
            return [add_result]
        commit_result = self.runner.run(["git", "commit", "-m", message], self.project_root, 60)
        return [add_result, commit_result]

