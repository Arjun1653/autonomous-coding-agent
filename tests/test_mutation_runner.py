from __future__ import annotations

from coding_agent.tools.mutation_runner import CoverageRunner, MutationRunner


def test_mutation_runner_skips_when_mutmut_missing(tmp_path):
    runner = MutationRunner()
    result = runner.run(tmp_path)
    # mutmut almost certainly not installed in CI; expect a skipped result
    if result.skipped:
        assert "mutmut" in result.skip_reason.lower() or "not installed" in result.skip_reason.lower()
    else:
        # If mutmut is installed, result should have valid fields
        assert result.total >= 0
        assert 0.0 <= result.score <= 1.0


def test_mutation_result_passed_threshold():
    from coding_agent.tools.mutation_runner import MutationResult
    passing = MutationResult(ran=True, score=0.85, killed=85, survived=15, total=100)
    assert passing.passed

    failing = MutationResult(ran=True, score=0.50, killed=50, survived=50, total=100)
    assert not failing.passed
    assert not MutationResult(True, 0.80, 80, 20, 100).passed

    skipped = MutationResult(ran=False, score=0.0, killed=0, survived=0, total=0, skip_reason="no mutmut")
    assert not skipped.passed
    assert skipped.skipped


def test_mutation_result_summary():
    from coding_agent.tools.mutation_runner import MutationResult
    r = MutationResult(ran=True, score=0.90, killed=9, survived=1, total=10)
    s = r.summary()
    assert "90%" in s
    assert "9 killed" in s


def test_mutmut_counts_include_timeouts_and_skips():
    result = MutationRunner()._parse_results(
        'CODING_AGENT_MUTATIONS={"killed":8,"survived":0,"timeout":1,"suspicious":0,"skipped":1,"untested":0}'
    )
    assert result.ran and result.killed == 8 and result.total == 10
    assert not result.passed


def test_coverage_runner_skips_gracefully(tmp_path):
    runner = CoverageRunner()
    result = runner.run(tmp_path)
    # pytest-cov may or may not be installed; either outcome must be clean
    if result.skipped:
        assert result.skip_reason
    else:
        assert result.coverage_pct >= 0.0


def test_coverage_result_threshold():
    from coding_agent.tools.mutation_runner import CoverageResult
    passing = CoverageResult(ran=True, coverage_pct=90.0)
    assert passing.passed

    failing = CoverageResult(ran=True, coverage_pct=50.0)
    assert not failing.passed

    skipped = CoverageResult(ran=False, coverage_pct=0.0, skip_reason="not installed")
    assert skipped.skipped
    assert not skipped.passed


def test_tester_node_includes_mutation_and_coverage_fields(tmp_path):
    from coding_agent.nodes.tester import TesterNode
    node = TesterNode(run_mutation=True, run_coverage=True)
    summary = node.run(tmp_path)
    # Both fields must be populated (even if skipped)
    assert summary.mutation is not None
    assert summary.coverage is not None
    assert summary.mutation.skipped or summary.mutation.name == "mutmut"
    assert summary.coverage.skipped or summary.coverage.name == "coverage"


def test_missing_checks_and_skipped_mutation_block_delivery():
    from coding_agent.nodes.tester import CheckSummary, VerificationSummary

    missing = CheckSummary(name="mutmut", passed=False, skipped=True, detail="mutmut unavailable")
    summary = VerificationSummary(require_checks=True, mutation=missing)

    assert not summary.passed
    assert {check.name for check in summary.failures} == {"tests", "static analysis", "mutmut"}
