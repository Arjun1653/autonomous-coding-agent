from pathlib import Path
import json
from zipfile import ZipFile

import pytest

from coding_agent.config import AgentConfig, AppConfig, AppSettings, ToolsConfig
from coding_agent.nodes.reviewer import ReviewReport
from coding_agent.nodes.tester import CheckSummary, VerificationSummary
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.orchestrator.task_control import TaskControl
from coding_agent.tools.command_runner import CommandResult
from coding_agent.tools.model_clients import HealthCheck, ModelResponse
from coding_agent.tools.dep_auditor import DependencyAuditError


class FakeClient:
    def __init__(self, provider: str, model: str, content: str) -> None:
        self.provider = provider
        self.model = model
        self.content = content
        self.calls: list[str] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        self.calls.append(prompt)
        return ModelResponse(provider=self.provider, model=self.model, content=self.content)

    def health_check(self) -> HealthCheck:
        return HealthCheck(self.provider, True, "ok")


class FakeRouter:
    def __init__(self, fix_content: str = "fix it carefully") -> None:
        self.local_client = FakeClient("ollama", "qwen-test", fix_content)
        self.claude_client = FakeClient("claude", "claude-test", '{"passed":true,"summary":"Accepted","findings":[]}')

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse(provider="ollama", model="qwen-test", content="generated approach")


class PassingTester:
    def run(self, project_root: str | Path) -> VerificationSummary:
        return VerificationSummary(
            tests=[CheckSummary(name="tests", passed=True, skipped=False, detail="ok")],
            static_analysis=[CheckSummary(name="static", passed=True, skipped=False, detail="ok")],
        )


class PassingReviewer:
    def run(
        self,
        task,
        changed_files,
        test_output: str = "",
        static_analysis_output: str = "",
    ) -> ReviewReport:
        return ReviewReport(passed=True, results=[])


class FailingTester:
    def run(self, project_root: str | Path) -> VerificationSummary:
        return VerificationSummary(
            tests=[CheckSummary(name="tests", passed=False, skipped=False, detail="boom")],
            static_analysis=[],
        )


class FailsOnceTester:
    def __init__(self) -> None:
        self.calls = 0

    def run(self, project_root: str | Path) -> VerificationSummary:
        self.calls += 1
        if self.calls == 1:
            return VerificationSummary(
                tests=[CheckSummary(name="tests", passed=False, skipped=False, detail="boom")],
                static_analysis=[],
            )
        return VerificationSummary(
            tests=[CheckSummary(name="tests", passed=True, skipped=False, detail="ok")],
            static_analysis=[],
        )


@pytest.mark.parametrize("request_text", ["build a calculator", "add a calculator", "fix the calculator bug"])
def test_agent_loop_delivers_after_two_clean_rounds_in_each_coding_mode(tmp_path, request_text):
    class CalculatorRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            return ModelResponse("ollama", "test", json.dumps({"operations": [
                {"operation": "create", "path": "calculator.py", "content": "def add(a, b):\n    return a + b\n"},
                {"operation": "create", "path": "tests/test_calculator.py", "content": "from calculator import add\n\ndef test_add():\n    assert add(2, 3) == 5\n"},
                {"operation": "create", "path": "README.md", "content": "Run tests with pytest.\n"},
            ]}))

    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        tools=ToolsConfig(use_docker_sandbox=False),
    )
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=CalculatorRouter(),
        tester=PassingTester(),
        reviewer=PassingReviewer(),
    )

    proposal = loop.run(request_text)
    assert proposal.status == "awaiting_approval"
    assert "Proposed scope" in proposal.unresolved_report and "Proposed plan" in proposal.unresolved_report
    assert not (tmp_path / "calculator.py").exists()
    assert not loop.router.claude_client.calls
    result = loop.approve(proposal.session_id)

    assert result.status == "passed"
    assert result.iterations == 2
    assert "Consecutive clean local rounds: 2/2." in result.delivery.notes
    assert result.fix_attempts == []
    assert result.log_path.exists()
    assert result.delivery.changed_files == ["calculator.py", "tests/test_calculator.py", "README.md"]
    with ZipFile(result.delivery.bundle_path) as bundle:
        assert {"project/calculator.py", "project/tests/test_calculator.py", "project/README.md"} <= set(bundle.namelist())
        assert b"+def add(a, b):" in bundle.read("changes.diff")
        assert json.loads(bundle.read("final-review.json"))["status"] == "passed"
    assert len(loop.router.claude_client.calls) == 1
    with pytest.raises(ValueError, match="no longer awaiting approval"):
        loop.approve(proposal.session_id)
    assert len(loop.router.claude_client.calls) == 1


def test_malformed_generation_cannot_pass_against_unchanged_workspace(tmp_path):
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"), agent=AgentConfig(max_iterations=1))
    loop = AgentLoop(config, tmp_path, router=FakeRouter(), tester=PassingTester(), reviewer=PassingReviewer())

    result = loop.approve(loop.run("build a calculator").session_id)

    assert result.status == "failed"
    assert result.delivery.bundle_path is None
    assert "Invalid structured patch" in result.unresolved_report


def test_stop_before_patch_keeps_workspace_unchanged(tmp_path):
    class StoppingRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            control.request_stop()
            return ModelResponse("ollama", "test", '{"operations":[{"operation":"create","path":"app.py","content":"pass"}]}')

    control = TaskControl()
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"))
    loop = AgentLoop(
        config, tmp_path, router=StoppingRouter(), tester=PassingTester(), reviewer=PassingReviewer(), control=control,
    )

    result = loop.approve(loop.run("build an app").session_id)

    assert result.status == "stopped"
    assert not (tmp_path / "app.py").exists()
    assert result.delivery.bundle_path is None


def test_automatic_formatting_rejects_semantic_changes(tmp_path):
    class FakeFormatter:
        def run(self, command, cwd):
            return CommandResult(command, cwd, 0, "value = 2\n", "")

    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"))
    loop = AgentLoop(config, tmp_path, router=FakeRouter(), tester=PassingTester(), reviewer=PassingReviewer())
    loop._sandbox_runner = FakeFormatter()
    loop._applied_files = {"app.py"}
    verification = VerificationSummary(static_analysis=[
        CheckSummary(name="ruff check .", passed=False, skipped=False, detail="I001 import block formatting"),
    ])

    assert loop._format_python_patch(verification, {"app.py": "value = 1\n"}, "format check") is None


def test_agent_loop_requests_fix_plan_when_checks_fail(tmp_path):
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs"),
        agent=AgentConfig(max_iterations=2),
    )
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=FakeRouter(),
        tester=FailingTester(),
        reviewer=PassingReviewer(),
    )

    result = loop.approve(loop.run("build a calculator").session_id)

    assert result.status == "failed"
    assert result.fix_attempts == ["fix it carefully"]
    assert result.patch_events[0].startswith("Patch rejected:")
    assert result.unresolved_report is not None
    assert result.log_path.exists()


def test_agent_loop_applies_structured_patch_when_fix_response_is_valid(tmp_path):
    fix_content = """
    {
      "summary": "create calculator",
      "operations": [
        {"operation": "create", "path": "calculator.py", "content": "def add(a, b):\\n    return a + b\\n"}
      ]
    }
    """
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"))
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=FakeRouter(fix_content=fix_content),
        tester=FailsOnceTester(),
        reviewer=PassingReviewer(),
    )

    result = loop.approve(loop.run("build a calculator").session_id)

    assert (tmp_path / "calculator.py").read_text(encoding="utf-8") == (
        "def add(a, b):\n    return a + b\n"
    )
    assert result.status == "passed"
    assert result.iterations == 3
    assert len(loop.router.local_client.calls) >= 1 and len(loop.router.claude_client.calls) == 1
    entries = [json.loads(line)["event"] for line in result.log_path.read_text().splitlines()]
    assert entries.index("plan_approved") < entries.index("generation_started")
    assert entries.index("fix_attempted") < entries.index("final_review_started") < entries.index("delivery_created")
    assert any("create" in event and "calculator.py" in event for event in result.patch_events)


@pytest.mark.parametrize("limit", [3, 4])
def test_failed_confirmation_resets_streak_and_claude_waits_for_two_fresh_rounds(tmp_path, limit):
    class PatchRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            patch = '{"operations":[{"operation":"create","path":"app.py","content":"value = 1"}]}'
            return ModelResponse("ollama", "test", patch)

    class FailsSecondReview:
        def run(self, task, changed_files, **kwargs):
            assert not router.claude_client.calls
            snapshots.append(changed_files.copy())
            return ReviewReport(passed=len(snapshots) != 2, results=[])

    snapshots = []
    router = PatchRouter('{"operations":[{"operation":"replace","path":"app.py","content":"value = 2"}]}')
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        agent=AgentConfig(max_iterations=limit),
    )
    loop = AgentLoop(config, tmp_path, router=router, tester=PassingTester(), reviewer=FailsSecondReview())

    result = loop.approve(loop.run("Build an app").session_id)

    assert snapshots == [{"app.py": value} for value in ["value = 1", "value = 1", "value = 2", "value = 2"][:limit]]
    assert len(result.fix_attempts) == 1
    events = [json.loads(line) for line in result.log_path.read_text().splitlines()]
    assert [event["payload"]["clean_rounds"] for event in events if event["event"] == "local_clean_rounds"] == [1, 0, 1, 2][:limit]
    if limit == 3:
        assert result.status == "failed"
        assert "1/2" in result.unresolved_report
        assert not router.claude_client.calls
    else:
        assert result.status == "passed"
        assert len(router.claude_client.calls) == 1
        second_clean = next(i for i, event in enumerate(events) if event["payload"].get("clean_rounds") == 2)
        final_review = next(i for i, event in enumerate(events) if event["event"] == "final_review_started")
        assert second_clean < final_review


def test_agent_loop_keeps_repeated_failures_local(tmp_path):
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs"),
        agent=AgentConfig(max_iterations=4, repeated_fix_escalation_count=3),
    )
    router = FakeRouter()
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=router,
        tester=FailingTester(),
        reviewer=PassingReviewer(),
    )

    result = loop.approve(loop.run("build a calculator").session_id)

    assert result.status == "failed"
    assert len(result.fix_attempts) == 3
    assert len(router.local_client.calls) == 3
    assert not router.claude_client.calls
    assert result.unresolved_report is not None


def test_revision_requires_new_approval_and_final_rejection_blocks_delivery(tmp_path):
    class PatchRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            return ModelResponse("ollama", "test", '{"operations":[{"operation":"create","path":"app.py","content":"value = 1"}]}')

    router = PatchRouter()
    router.claude_client.content = '{"passed":false,"summary":"Acceptance check failed","findings":[]}'
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"))
    loop = AgentLoop(config, tmp_path, router=router, tester=PassingTester(), reviewer=PassingReviewer())
    first = loop.run("Build an app")
    revised = loop.run("Build an app without any dependencies")
    assert revised.plan.constraints == ["without any dependencies"]
    with pytest.raises(ValueError, match="no longer awaiting approval"):
        loop.approve(first.session_id)
    assert not (tmp_path / "app.py").exists()

    result = loop.approve(revised.session_id)

    assert result.status == "failed" and result.delivery.final_review.status == "rejected"
    assert result.delivery.bundle_path is None and result.git_events == []
    assert (tmp_path / "app.py").is_file()
    assert len(router.claude_client.calls) == 1


def test_terminal_approval_starts_the_displayed_plan(tmp_path, monkeypatch):
    from coding_agent.interface.terminal_ui import TerminalUI

    class PatchRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            return ModelResponse("ollama", "test", '{"operations":[{"operation":"create","path":"app.py","content":"value = 1"}]}')

    project = tmp_path / "project"
    project.mkdir()
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"))
    terminal = TerminalUI(config, project)
    router = PatchRouter()
    terminal.loop = AgentLoop(config, project, router=router, tester=PassingTester(), reviewer=PassingReviewer())
    monkeypatch.setattr(terminal, "_print_health_checks", lambda: None)
    messages = []

    def input_line(prompt):
        if terminal._worker is None:
            return "loop Build an app"
        terminal._worker.join(timeout=5)
        assert not terminal._worker.is_alive()
        if terminal._proposal:
            assert any(isinstance(message, str) and "Proposed scope" in message for message in messages)
            assert not router.claude_client.calls
            assert not (project / "app.py").exists()
            return "approve"
        assert (project / "app.py").is_file()
        assert len(router.claude_client.calls) == 1
        return "exit"

    monkeypatch.setattr(terminal.console, "input", input_line)
    monkeypatch.setattr(terminal.console, "print", lambda content, **kwargs: messages.append(content))
    terminal.run()


def test_dependency_rejection_reaches_fixer_and_allows_corrected_patch(tmp_path, monkeypatch):
    def patch(version):
        return json.dumps({"operations": [
            {"operation": "create", "path": "requirements.txt", "content": f"demo=={version}\n"}
        ]})

    class DependencyRouter(FakeRouter):
        def generate(self, prompt, system_prompt=None):
            return ModelResponse("ollama", "test", patch(1))

    def check(manifests):
        if "demo==1" in manifests[Path("requirements.txt")][1]:
            raise DependencyAuditError("demo 1 affected by TEST-1")
        return []

    monkeypatch.setattr("coding_agent.tools.structured_patch.audit_dependencies", check)
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"), agent=AgentConfig(max_iterations=1))
    router = DependencyRouter(patch(2))
    loop = AgentLoop(config, tmp_path, router=router, tester=PassingTester(), reviewer=PassingReviewer())
    blocked = loop.approve(loop.run("build a demo").session_id)
    assert blocked.status == "failed" and "TEST-1" in blocked.unresolved_report
    assert blocked.git_events == [] and not (tmp_path / "requirements.txt").exists()
    config.agent.max_iterations = 3
    fixed = loop.approve(loop.run("build a demo").session_id)
    assert fixed.status == "passed" and fixed.iterations == 3
    assert "TEST-1" in router.local_client.calls[0]
    assert (tmp_path / "requirements.txt").read_text() == "demo==2\n"
