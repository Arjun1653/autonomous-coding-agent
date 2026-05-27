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

