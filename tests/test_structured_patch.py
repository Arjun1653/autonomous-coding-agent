import pytest

from coding_agent.tools.structured_patch import StructuredPatchApplier, StructuredPatchError


def test_structured_patch_applies_create_and_collects_changed_file(tmp_path):
    applier = StructuredPatchApplier(tmp_path)
    result = applier.parse_preview_apply(
        """
        {
          "summary": "create hello",
          "operations": [
            {"operation": "create", "path": "hello.txt", "content": "hello\\n"}
          ]
        }
        """
    )

    assert (tmp_path / "hello.txt").read_text(encoding="utf-8") == "hello\n"
    assert result.summary == "create hello"
    assert "hello.txt" in result.previews[0].path
    assert applier.collect_changed_files(result) == {"hello.txt": "hello\n"}


def test_structured_patch_rejects_parent_directory_escape(tmp_path):
    applier = StructuredPatchApplier(tmp_path)

    with pytest.raises(StructuredPatchError):
        applier.parse(
            """
            {
              "summary": "bad",
              "operations": [
                {"operation": "create", "path": "../escape.txt", "content": "no"}
              ]
            }
            """
        )


def test_structured_patch_rejects_empty_operations(tmp_path):
    applier = StructuredPatchApplier(tmp_path)

    with pytest.raises(StructuredPatchError):
        applier.parse('{"summary": "empty", "operations": []}')


def test_patch_restores_first_file_if_second_write_fails(tmp_path, monkeypatch):
    import json

    applier = StructuredPatchApplier(tmp_path)
    first = tmp_path / "first.py"
    first.write_bytes(b"original\r\n")
    original_apply = applier.editor.apply_operation

    def fail_second(operation):
        if operation.path.name == "second.py":
            raise OSError("simulated write failure")
        return original_apply(operation)

    monkeypatch.setattr(applier.editor, "apply_operation", fail_second)
    patch = {"operations": [
        {"operation": "replace", "path": "first.py", "content": "changed"},
        {"operation": "create", "path": "second.py", "content": "new file"},
    ]}
    with pytest.raises(OSError, match="simulated write failure"):
        applier.parse_preview_apply(json.dumps(patch))

    assert first.read_bytes() == b"original\r\n"
    assert not (tmp_path / "second.py").exists()
