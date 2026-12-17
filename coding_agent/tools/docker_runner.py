from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from coding_agent.tools.command_runner import CommandResult, CommandRunner, copy_project_snapshot


_RUN_SNAPSHOT = """\
set -eu
cp -R /snapshot/. /tmp/project
cd /tmp/project
if [ "$1" = windows ]; then
    find . -type f -name '*.py' -exec sh -c '
        for file do
            case "$(head -c 2 "$file")" in
                "#!") ;;
                *) chmod a-x -- "$file" ;;
            esac
        done
    ' sh {} +
fi
shift
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
exec "$@"
"""


@dataclass(frozen=True)
class SandboxResult:
    command: list[str]
    stdout: str
    stderr: str
    exit_code: int
    sandboxed: bool
    skip_reason: str = ""

    @property
    def passed(self) -> bool:
        return self.exit_code == 0

    @property
    def skipped(self) -> bool:
        return bool(self.skip_reason)


class DockerSandbox:
    """Run commands in an isolated Docker container.

    Falls back to a subprocess warning when Docker is unavailable.
    """

    IMAGE = "autonomous-coding-agent-sandbox:v2"
    DOCKERFILE = Path(__file__).parent.parent.parent / "sandbox" / "Dockerfile"

    def __init__(self, project_root: str | Path, timeout: int = 60) -> None:
        self.project_root = Path(project_root).resolve()
        self.timeout = timeout
        self._docker_available: bool | None = None

    @property
    def available(self) -> bool:
        if self._docker_available is None:
            self._docker_available = shutil.which("docker") is not None and self._docker_daemon_running()
        return self._docker_available

    def run(self, command: list[str], workdir: str = "/sandbox") -> SandboxResult:
        if not self.available:
            return SandboxResult(
                command=command,
                stdout="",
                stderr="",
                exit_code=-1,
                sandboxed=False,
                skip_reason="Docker is not available; sandbox skipped. Install Docker Desktop to enable isolated execution.",
            )
        return self._run_in_container(command, workdir)

    def run_python(self, script: str) -> SandboxResult:
        """Write script to a temp file, mount it, and run it in the sandbox."""
        if not self.available:
            return SandboxResult(
                command=["python", "<script>"],
                stdout="",
                stderr="",
                exit_code=-1,
                sandboxed=False,
                skip_reason="Docker unavailable",
            )
        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False, encoding="utf-8") as f:
            f.write(script)
            host_path = Path(f.name)

        try:
            result = self._run_in_container(
                ["python", "/tmp/script.py"],
                extra_mounts=[f"{host_path}:/tmp/script.py:ro"],
            )
        finally:
            host_path.unlink(missing_ok=True)
        return result

    def run_tests(self, test_dir: str = ".") -> SandboxResult:
        """Mount the project root and run pytest inside the sandbox."""
        if not self.available:
            return SandboxResult(
                command=["python", "-m", "pytest", test_dir, "--tb=short", "-q"],
                stdout="",
                stderr="",
                exit_code=-1,
                sandboxed=False,
                skip_reason="Docker unavailable",
            )
        return self._run_in_container(
            ["python", "-m", "pytest", test_dir, "--tb=short", "-q"],
            project_mount=True,
        )

    def ensure_image(self) -> bool:
        """Build the sandbox image if it does not exist. Returns True on success."""
        if not self.available:
            return False
        check = subprocess.run(
            ["docker", "image", "inspect", self.IMAGE],
            capture_output=True,
            timeout=10,
        )
        if check.returncode == 0:
            return True
        if not self.DOCKERFILE.exists():
            return False
        result = subprocess.run(
            ["docker", "build", "-t", self.IMAGE, str(self.DOCKERFILE.parent)],
            capture_output=True,
            timeout=120,
        )
        return result.returncode == 0

    def _run_in_container(
        self,
        command: list[str],
        workdir: str = "/sandbox",
        extra_mounts: list[str] | None = None,
        project_mount: bool = False,
        timeout_seconds: int | None = None,
    ) -> SandboxResult:
        name = f"coding-agent-{uuid4().hex}"
        timeout = timeout_seconds or self.timeout
        cmd = [
            "docker", "run", "--rm",
            "--name", name,
            "--network=none",
            "--memory=512m",
            "--cpus=1",
            "--pids-limit=128", "--cap-drop=ALL", "--security-opt=no-new-privileges",
            f"--workdir={workdir}",
        ]
        if project_mount:
            cmd += ["-v", f"{self.project_root}:{workdir}:ro"]
        for mount in extra_mounts or []:
            cmd += ["-v", mount]
        cmd += [self.IMAGE, *command]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return SandboxResult(
                command=command,
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                sandboxed=True,
            )
        except subprocess.TimeoutExpired:
            try:
                subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                pass
            return SandboxResult(
                command=command,
                stdout="",
                stderr=f"Sandbox timeout after {timeout}s",
                exit_code=1,
                sandboxed=True,
            )

    def _docker_daemon_running(self) -> bool:
        try:
            result = subprocess.run(
                ["docker", "info"],
                capture_output=True,
                timeout=5,
            )
            return result.returncode == 0
        except (subprocess.TimeoutExpired, FileNotFoundError, OSError):
            return False


class DockerCommandRunner(CommandRunner):
    """Run verification against a disposable copy with no host-write access."""

    TOOLS = {"python", "pytest", "ruff", "mypy", "bandit", "mutmut", "npm", "eslint", "tsc"}
    isolated = True

    def __init__(self, sandbox: DockerSandbox) -> None:
        self.sandbox = sandbox
        self._ready: bool | None = None

    def executable(self, tool: str) -> str | None:
        return tool if tool in self.TOOLS else None

    def ensure_ready(self) -> bool:
        if not self._ready:
            try:
                self._ready = self.sandbox.ensure_image()
            except (OSError, subprocess.TimeoutExpired):
                self._ready = False
        return self._ready

    def run(self, command: list[str], cwd: str | Path, timeout_seconds: int = 120) -> CommandResult:
        return self.run_with_files(command, cwd, {}, timeout_seconds)

    def run_with_files(
        self, command: list[str], cwd: str | Path, files: dict[str, str], timeout_seconds: int = 120,
    ) -> CommandResult:
        root = Path(cwd).resolve()
        if not self.ensure_ready():
            return CommandResult(command, root, 127, "", "", True, "Docker sandbox image is unavailable")

        try:
            with tempfile.TemporaryDirectory(prefix="coding-agent-") as temporary:
                snapshot = Path(temporary) / "workspace"
                copy_project_snapshot(root, snapshot)
                for relative, content in files.items():
                    target = (snapshot / relative).resolve()
                    if not target.is_relative_to(snapshot.resolve()):
                        raise ValueError(f"Overlay path is outside the workspace: {relative}")
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                result = self.sandbox._run_in_container(
                    ["sh", "-c", _RUN_SNAPSHOT, "sh", "windows" if os.name == "nt" else "posix", *command],
                    extra_mounts=[f"{snapshot}:/snapshot:ro"],
                    timeout_seconds=timeout_seconds,
                )
        except OSError as exc:
            return CommandResult(command, root, 1, "", f"Sandbox preparation failed: {exc}")
        return CommandResult(command, root, result.exit_code, result.stdout, result.stderr)
