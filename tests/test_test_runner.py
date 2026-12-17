from coding_agent.tools.test_runner import TestRunner as ProjectTestRunner


def test_test_runner_reports_missing_python_when_tests_exist(tmp_path, monkeypatch):
    (tmp_path / "tests").mkdir()
    monkeypatch.setattr("shutil.which", lambda _tool: None)

    result = ProjectTestRunner().run(tmp_path)

    assert result[0].skipped is True
    assert "no Python or pytest executable" in result[0].skip_reason

