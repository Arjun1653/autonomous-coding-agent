from coding_agent.tools.static_analysis import StaticAnalysisRunner


def test_static_analysis_reports_unavailable_tools_for_python(tmp_path, monkeypatch):
    (tmp_path / "app.py").write_text("print('hello')\n", encoding="utf-8")
    monkeypatch.setattr("shutil.which", lambda _tool: None)

    results = StaticAnalysisRunner().run(tmp_path)

    assert results[-1].skipped is True
    assert "Unavailable tools" in results[-1].skip_reason

