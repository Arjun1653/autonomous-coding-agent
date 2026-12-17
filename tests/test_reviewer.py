from coding_agent.config import AppSettings
from coding_agent.nodes.reviewer import ReviewPass, ReviewerNode
from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.tools.model_clients import HealthCheck, ModelResponse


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


def test_reviewer_runs_four_local_passes():
    local = FakeClient(
        "ollama",
        "qwen-test",
        '{"passed": true, "summary": "local clean", "findings": []}',
    )
    task = IntentParser().parse("add pagination to users.py")

    report = ReviewerNode(AppSettings(), local_client=local).run(
        task,
        changed_files={"users.py": "def list_users():\n    return []\n"},
    )

    assert report.passed is True
    assert len(report.results) == 4
    assert len(local.calls) == 4
    providers_by_pass = {result.review_pass: result.model_provider for result in report.results}
    assert providers_by_pass[ReviewPass.REQUIREMENTS] == "ollama"
    assert providers_by_pass[ReviewPass.LOGIC] == "ollama"
    assert providers_by_pass[ReviewPass.SECURITY] == "ollama"
    assert providers_by_pass[ReviewPass.PERFORMANCE] == "ollama"


def test_reviewer_turns_invalid_json_into_failed_pass():
    bad = FakeClient("ollama", "qwen-test", "not json")
    task = IntentParser().parse("build a calculator")

    report = ReviewerNode(AppSettings(), local_client=bad).run(
        task,
        changed_files={"calculator.py": "def add(a, b): return a + b\n"},
    )

    assert report.passed is False
    assert report.results[0].passed is False
    assert report.results[0].findings[0].location == "reviewer_output"

