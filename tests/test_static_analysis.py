from coding_agent.tools.static_analysis import StaticAnalysisRunner


def test_bandit_warnings_allow_delivery_and_medium_findings_block(tmp_path):
    import json

    from coding_agent.tools.command_runner import CommandResult

    for severity, expected_pass in [("LOW", True), ("MEDIUM", False)]:
        result = CommandResult(["bandit"], tmp_path, 1, json.dumps({
            "results": [{"issue_severity": severity, "issue_text": "Issue", "filename": "app.py", "line_number": 5}],
            "errors": [],
        }), "")
        check = StaticAnalysisRunner._summarize_bandit(result)
        assert check.passed == expected_pass
        assert "warnings" in check.stdout


def test_static_analysis_reports_unavailable_tools_for_python(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("print('hello')\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _tool: None)

    results = StaticAnalysisRunner().run(tmp_path)

    assert results[-1].skipped is True
    assert "Unavailable tools" in results[-1].skip_reason

