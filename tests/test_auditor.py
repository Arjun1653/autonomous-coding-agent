from coding_agent.config import AppConfig, AppSettings, ProjectIndexConfig
from coding_agent.memory.project_index import ProjectIndexer
from coding_agent.nodes.auditor import AuditorNode
from coding_agent.nodes.reviewer import ReviewSeverity
from coding_agent.nodes.tester import CheckSummary, VerificationSummary
from coding_agent.orchestrator.graph import AgentLoop
from coding_agent.tools.model_clients import HealthCheck, ModelResponse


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
        self.claude_client = FakeClient("claude", "claude-test", ["cross-file clean"])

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
    cross = FakeClient("claude", "claude-test", ["No cross-file issues."])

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
    cross = FakeClient("claude", "claude-test", ["No cross-file issues."])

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

    result = loop.run("debug this")

    assert result.audit_report is not None
    assert result.audit_report_path is not None
    assert result.audit_report_path.exists()

