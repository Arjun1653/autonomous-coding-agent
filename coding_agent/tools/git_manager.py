from __future__ import annotations

from pathlib import Path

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

