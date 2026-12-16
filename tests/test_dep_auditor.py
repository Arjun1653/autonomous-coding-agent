import json
from pathlib import Path
from unittest.mock import Mock

import pytest
import requests

from coding_agent.tools import dep_auditor
from coding_agent.tools.dep_auditor import DependencyAuditError, audit_dependencies
from coding_agent.tools.structured_patch import StructuredPatchApplier


def fake_osv(monkeypatch, respond):
    calls = []

    def post(url, json, timeout):
        assert url == "https://api.osv.dev/v1/querybatch" and timeout > 0
        queries = json["queries"]
        calls.extend(queries)
        payload = respond(queries)
        response = Mock()
        response.json.return_value = payload
        return response

    monkeypatch.setattr(dep_auditor.requests, "post", post)
    return calls


def apply(root, *operations):
    patch = {"operations": [
        {"operation": kind, "path": path, "content": content} for kind, path, content in operations
    ]}
    return StructuredPatchApplier(root).parse_preview_apply(json.dumps(patch))


def test_preflight_rejects_entire_patch_before_any_write(tmp_path, monkeypatch):
    manifest = tmp_path / "requirements.txt"
    manifest.write_text("existing==1\n")
    calls = fake_osv(monkeypatch, lambda qs: {"results": [{"vulns": [{"id": "TEST-1"}]}]})
    with pytest.raises(DependencyAuditError, match="TEST-1"):
        apply(tmp_path, ("create", "app.py", "x = 1"), ("append", "requirements.txt", "new_pkg==2\n"))
    assert calls == [{"package": {"ecosystem": "PyPI", "name": "new-pkg"}, "version": "2"}]
    assert not (tmp_path / "app.py").exists()
    assert manifest.read_text() == "existing==1\n"


def test_multiple_operations_check_and_write_only_final_manifest(tmp_path, monkeypatch):
    calls = fake_osv(monkeypatch, lambda qs: {"results": [{} for _ in qs]})
    result = apply(tmp_path, ("create", "requirements.txt", "unused==1\n"),
                   ("replace", "./requirements.txt", "demo"), ("append", "requirements.txt", "==2\n"))
    assert calls == [{"package": {"ecosystem": "PyPI", "name": "demo"}, "version": "2"}]
    assert (tmp_path / "requirements.txt").read_text() == "demo==2\n"
    assert len(result.changes) == 1


def test_no_query_for_unchanged_pins_removals_or_skipped_creates(tmp_path, monkeypatch):
    calls = fake_osv(monkeypatch, lambda qs: pytest.fail("unexpected OSV call"))
    (tmp_path / "requirements.txt").write_text("kept==1\nremoved==2\n")
    apply(tmp_path, ("create", "requirements.txt", "different==3"))
    apply(tmp_path, ("replace", "requirements.txt", "kept==1  # same version"))
    assert not calls


def test_ranges_and_direct_references_have_distinct_review_notes(monkeypatch):
    calls = fake_osv(monkeypatch, lambda qs: {"results": [{"vulns": [{"id": "TEST-range"}]}]})
    content = json.dumps({"dependencies": {"alias": "npm:@org/real@^2", "local-lib": "file:../local"}})
    notes = audit_dependencies({Path("package.json"): ("{}", content)})
    assert calls == [{"package": {"ecosystem": "npm", "name": "@org/real"}}]
    assert any("TEST-range" in n and "resolved version" in n for n in notes)
    assert any("unverified" in n for n in notes)


@pytest.mark.parametrize(("file", "source", "ecosystem", "name", "version"), [
    ("pyproject.toml", '[project.optional-dependencies]\nweb=["demo[web]==2.4"]', "PyPI", "demo", "2.4"),
    ("uv.lock", '[[package]]\nname="my_pkg"\nversion="2.0"\nsource={registry="https://pypi.org/simple"}',
     "PyPI", "my-pkg", "2.0"),
    ("poetry.lock", '[[package]]\nname="demo"\nversion="2.0"', "PyPI", "demo", "2.0"),
    ("package-lock.json", '{"packages":{"node_modules/alias":{"name":"@org/demo","version":"1.2.3"}}}',
     "npm", "@org/demo", "1.2.3"),
    ("npm-shrinkwrap.json", '{"lockfileVersion":1,"dependencies":{"demo":{"version":"1.2.3"}}}',
     "npm", "demo", "1.2.3"),
])
def test_version_from_manifest_or_lockfile(monkeypatch, file, source, ecosystem, name, version):
    calls = fake_osv(monkeypatch, lambda qs: {"results": [{}]})
    assert audit_dependencies({Path(file): (None, source)}) == []
    assert calls == [{"package": {"ecosystem": ecosystem, "name": name}, "version": version}]


@pytest.mark.parametrize("response", [requests.Timeout(), {"results": []}, {"results": [{"vulns": [{}]}]}])
def test_lookup_failure_never_reports_clean_or_writes(tmp_path, monkeypatch, response):
    def reply(queries):
        if isinstance(response, Exception):
            raise response
        return response
    fake_osv(monkeypatch, reply)
    with pytest.raises(DependencyAuditError, match="incomplete"):
        apply(tmp_path, ("create", "requirements.txt", "demo==1"))
    assert not (tmp_path / "requirements.txt").exists()


def test_empty_first_page_does_not_hide_advisory(monkeypatch):
    pages = iter([{"results": [{"next_page_token": "next"}]}, {"results": [{"vulns": [{"id": "TEST-page"}]}]}])
    calls = fake_osv(monkeypatch, lambda qs: next(pages))
    with pytest.raises(DependencyAuditError, match="TEST-page"):
        audit_dependencies({Path("requirements.in"): (None, "demo==1")})
    assert calls[1]["page_token"] == "next"


def test_manifest_changed_during_lookup_is_preserved(tmp_path, monkeypatch):
    def edit_during_lookup(queries):
        (tmp_path / "requirements.txt").write_text("concurrent==1\n")
        return {"results": [{}]}
    fake_osv(monkeypatch, edit_during_lookup)
    with pytest.raises(DependencyAuditError, match="changed during"):
        apply(tmp_path, ("create", "other.py", "x = 1"), ("append", "requirements.txt", "demo==2\n"))
    assert not (tmp_path / "other.py").exists()
    assert (tmp_path / "requirements.txt").read_text() == "concurrent==1\n"
