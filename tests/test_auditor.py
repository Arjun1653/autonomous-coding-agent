import json

import pytest

from coding_agent.config import AgentConfig, AppConfig, AppSettings, ProjectIndexConfig
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.auditor import AuditorNode
from coding_agent.nodes.reviewer import ReviewSeverity
from coding_agent.nodes.tester import CheckSummary, VerificationSummary
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.orchestrator.task_control import TaskControl
from coding_agent.tools.model_clients import HealthCheck, ModelResponse


CLEAN = '{"passed": true, "summary": "clean", "findings": []}'
BUG = json.dumps({
    "passed": False, "summary": "Incorrect addition",
    "findings": [{"file": "app.py", "location": "add", "issue": "Addition subtracts.",
                  "recommendation": "Return the sum."}],
})
FIX = json.dumps({
    "summary": "Correct addition",
    "operations": [{"operation": "replace", "path": "app.py",
                    "content": "def add(a, b):\n    return a + b\n"}],
})


class FakeClient:
    def __init__(self, provider: str, model: str, responses: list[str]) -> None:
        self.provider = provider
        self.model = model
        self.responses = responses
        self.calls: list[str] = []

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        self.calls.append(prompt)
        content = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        return ModelResponse(provider=self.provider, model=self.model, content=content)

    def health_check(self) -> HealthCheck:
        return HealthCheck(self.provider, True, "ok")


class FakeRouter:
    def __init__(self) -> None:
        self.local_client = FakeClient(
            "ollama",
            "qwen-test",
            ['{"passed": true, "summary": "clean", "findings": []}'],
        )
        self.claude_client = FakeClient("claude", "claude-test", [CLEAN])

    def generate(self, prompt: str, system_prompt: str | None = None) -> ModelResponse:
        return ModelResponse(provider="ollama", model="qwen-test", content="generated")


class PassingTester:
    def run(self, project_root):
        return VerificationSummary(
            tests=[CheckSummary(name="tests", passed=True, skipped=False, detail="ok")],
            static_analysis=[],
        )


class PassingReviewer:
    def run(self, task, changed_files, test_output: str = "", static_analysis_output: str = ""):
        from coding_agent.nodes.reviewer import ReviewReport

        return ReviewReport(passed=True, results=[])


def test_auditor_parses_findings_and_writes_markdown(tmp_path):
    source = tmp_path / "app.py"
    source.write_text("def divide(a, b):\n    return a / b\n", encoding="utf-8")
    index = ProjectIndexer(
        ProjectIndexConfig(include_extensions=[".py"], ignore_dirs=[], max_file_bytes=10000)
    ).build(tmp_path)
    local = FakeClient(
        "ollama",
        "qwen-test",
        [
            """
            {
              "passed": false,
              "summary": "division has edge-case risk",
              "findings": [
                {
                  "severity": "medium",
                  "category": "edge_case",
                  "file": "app.py",
                  "location": "app.py:2",
                  "issue": "Division by zero is not handled.",
                  "recommendation": "Validate b before division."
                }
              ]
            }
            """
        ],
    )
    cross = FakeClient("claude", "claude-test", [CLEAN])

    auditor = AuditorNode(local, cross)
    report = auditor.run(index)
    report_path = auditor.write_report(report, tmp_path / "out")

    assert report.issues_found == 1
    assert report.file_results[0].findings[0].severity == ReviewSeverity.MEDIUM
    assert "Division by zero" in report_path.read_text(encoding="utf-8")


def test_auditor_uses_dependency_order(tmp_path):
    (tmp_path / "leaf.py").write_text("VALUE = 1\n", encoding="utf-8")
    (tmp_path / "root.py").write_text("import leaf\nprint(leaf.VALUE)\n", encoding="utf-8")
    index = ProjectIndexer(
        ProjectIndexConfig(include_extensions=[".py"], ignore_dirs=[], max_file_bytes=10000)
    ).build(tmp_path)
    local = FakeClient(
        "ollama",
        "qwen-test",
        ['{"passed": true, "summary": "clean", "findings": []}'],
    )
    cross = FakeClient("claude", "claude-test", [CLEAN])

    AuditorNode(local, cross).run(index)

    assert "leaf.py" in local.calls[0]


def test_agent_loop_full_audit_writes_audit_report(tmp_path):
    (tmp_path / "app.py").write_text("print('ok')\n", encoding="utf-8")
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        project_index=ProjectIndexConfig(include_extensions=[".py"], ignore_dirs=[], max_file_bytes=10000),
    )
    loop = AgentLoop(
        config=config,
        project_root=tmp_path,
        router=FakeRouter(),
        tester=PassingTester(),
        reviewer=PassingReviewer(),
    )

    result = loop.approve(loop.run("debug this").session_id)

    assert result.audit_report is not None
    assert result.audit_report_path is not None
    assert result.audit_report_path.exists()
    assert result.status == "passed"
    assert result.iterations == result.audit_report.clean_passes == 2
    assert len(loop.router.claude_client.calls) == 1
    assert result.delivery.changed_files == result.fix_attempts == []


def audit_loop(tmp_path, scans, fix, limit):
    (tmp_path / "app.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    config = AppSettings(
        app=AppConfig(logs_dir=tmp_path / "logs", output_dir=tmp_path / "output"),
        agent=AgentConfig(max_iterations=limit),
        project_index=ProjectIndexConfig(include_extensions=[".py"]),
    )
    router = FakeRouter()
    router.local_client.responses = [fix]
    auditor = AuditorNode(FakeClient("ollama", "scanner", scans), FakeClient("ollama", "cross-scanner", [CLEAN]))
    return AgentLoop(config=config, project_root=tmp_path, router=router, auditor=auditor,
                     tester=PassingTester(), reviewer=PassingReviewer())


def test_stopping_mid_audit_delivers_partial_findings(tmp_path):
    loop = audit_loop(tmp_path, [BUG], FIX, 3)
    (tmp_path / "other.py").write_text("pass\n", encoding="utf-8")

    def stop_after_first_file(event, payload):
        if event == "audit_file_completed":
            loop.control.request_stop()

    loop.control = TaskControl(stop_after_first_file)
    result = loop.approve(loop.run("debug this").session_id)

    assert result.status == "stopped"
    assert result.audit_report.files_scanned == 1
    assert not result.audit_report.complete
    assert result.audit_report.issues_remaining == 1
    assert "Addition subtracts." in result.audit_report_path.read_text(encoding="utf-8")


def test_audit_fixes_real_file_then_confirms_with_two_full_scans(tmp_path):
    loop = audit_loop(tmp_path, [BUG, CLEAN, CLEAN], FIX, 3)
    result = loop.approve(loop.run("debug this").session_id)

    assert "Addition subtracts." in loop.router.local_client.calls[0]
    assert "return a - b" in loop.router.local_client.calls[0]
    assert result.fix_attempts == [FIX]
    assert result.delivery.changed_files == ["app.py"]
    assert "return a + b" in (tmp_path / "app.py").read_text()
    scans = loop.auditor.local_client.calls
    assert len(scans) == 3
    assert "return a - b" in scans[0]
    assert all("return a + b" in prompt for prompt in scans[1:])
    assert result.status == "passed"
    assert result.audit_report.clean_passes == 2
    assert (result.audit_report.issues_found, result.audit_report.issues_fixed,
            result.audit_report.issues_remaining) == (1, 1, 0)
    assert "Addition subtracts." in result.audit_report_path.read_text()


@pytest.mark.parametrize("patch", [FIX, "malformed patch"])
def test_audit_at_cap_returns_open_finding_and_records_invalid_patch(tmp_path, patch):
    loop = audit_loop(tmp_path, [BUG], patch, 2)
    result = loop.approve(loop.run("debug this").session_id)

    assert result.status == result.delivery.status == "failed"
    assert result.verification.passed == (patch == FIX)
    assert result.review_report.passed
    assert result.iterations == 2 and result.fix_attempts == [patch]
    assert result.git_events == []
    assert result.audit_report.issues_remaining == 1 and result.audit_report.issues_fixed == 0
    assert "Addition subtracts." in result.unresolved_report
    assert "Issues remaining: 1" in result.audit_report_path.read_text()


def test_audit_restarts_clean_streak_when_cross_file_finding_appears(tmp_path):
    loop = audit_loop(tmp_path, [CLEAN], FIX, 3)
    loop.auditor.cross_file_client.responses = [CLEAN, BUG, CLEAN]
    result = loop.approve(loop.run("debug this").session_id)

    assert result.fix_attempts == [FIX]
    assert result.status == "failed"
    assert result.audit_report.issues_remaining == 0
    assert not result.audit_report.passed
    assert "1/2 consecutive clean scans" in result.unresolved_report


def test_incomplete_rescan_preserves_last_known_finding(tmp_path):
    loop = audit_loop(tmp_path, [BUG, "invalid JSON"], FIX, 3)
    result = loop.approve(loop.run("debug this").session_id)

    assert result.fix_attempts == [FIX]
    assert result.status == "failed"
    assert result.audit_report.issues_remaining == 1
    assert result.audit_report.clean_passes == result.audit_report.issues_fixed == 0
    assert "Addition subtracts." in result.unresolved_report
    assert "invalid JSON" in result.unresolved_report


def test_audit_rescans_files_created_by_the_patch(tmp_path):
    patch = json.loads(FIX)
    patch["operations"].append({"operation": "create", "path": "helper.py", "content": "VALUE = 2\n"})
    loop = audit_loop(tmp_path, [BUG, CLEAN], json.dumps(patch), 3)
    result = loop.approve(loop.run("debug this").session_id)

    assert result.status == "passed"
    assert result.audit_report.files_scanned == 2
    assert sum("Audit file: helper.py" in prompt for prompt in loop.auditor.local_client.calls) == 2


def test_clean_audit_still_requires_passing_verification(tmp_path):
    loop = audit_loop(tmp_path, [CLEAN], FIX, 1)
    loop.config.agent.audit_clean_passes_required = 1

    class FailingTester:
        def run(self, project_root):
            return VerificationSummary(tests=[
                CheckSummary(name="pytest", passed=False, skipped=False, detail="addition test failed")
            ])

    loop.tester = FailingTester()
    result = loop.approve(loop.run("debug this").session_id)

    assert result.status == "failed"
    assert result.audit_report.clean_passes == 1
    assert result.fix_attempts == result.git_events == []
    assert "addition test failed" in result.audit_report_path.read_text()


def test_single_clean_audit_scan_cannot_bypass_two_local_rounds(tmp_path):
    loop = audit_loop(tmp_path, [CLEAN], FIX, 1)
    loop.config.agent.audit_clean_passes_required = 1

    result = loop.approve(loop.run("debug this").session_id)

    assert result.status == "failed"
    assert result.audit_report.clean_passes == 1
    assert not loop.router.claude_client.calls
    assert "Consecutive clean local rounds: 1/2" in result.unresolved_report

