from pathlib import Path
import json

from coding_agent.config import AgentConfig, AppConfig, AppSettings
from coding_agent.nodes.reviewer import ReviewReport
from coding_agent.nodes.tester import CheckSummary, VerificationSummary
from coding_agent.orchestrator.graph import AgentLoop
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
        self.claude_client = FakeClient("claude", "claude-test", "escalated fix")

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


def test_agent_loop_delivers_when_checks_and_review_pass(tmp_path):
    config = AppSettings(app=AppConfig(logs_dir=tmp_path / "logs"))
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=FakeRouter(),
        tester=PassingTester(),
        reviewer=PassingReviewer(),
    )

    result = loop.run("build a calculator")

    assert result.status == "passed"
    assert result.fix_attempts == []
    assert result.log_path.exists()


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

    result = loop.run("build a calculator")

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

    result = loop.run("build a calculator")

    assert (tmp_path / "calculator.py").read_text(encoding="utf-8") == (
        "def add(a, b):\n    return a + b\n"
    )
    assert result.status == "passed"
    assert any("create" in event and "calculator.py" in event for event in result.patch_events)


def test_agent_loop_escalates_repeated_failures(tmp_path):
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

    result = loop.run("build a calculator")

    assert result.status == "failed"
    assert len(result.fix_attempts) == 3
    assert len(router.local_client.calls) == 2
    assert len(router.claude_client.calls) == 1
    assert result.unresolved_report is not None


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
    blocked = loop.run("build a demo")
    assert blocked.status == "failed" and "TEST-1" in blocked.unresolved_report
    assert blocked.git_events == [] and not (tmp_path / "requirements.txt").exists()
    config.agent.max_iterations = 2
    fixed = loop.run("build a demo")
    assert fixed.status == "passed" and fixed.iterations == 2
    assert "TEST-1" in router.local_client.calls[0]
    assert (tmp_path / "requirements.txt").read_text() == "demo==2\n"
