import pytest

from coding_agent.tools.patch_manager import FileOperation, FileOperationType, WorkspaceEditor


def test_workspace_editor_creates_file_inside_root(tmp_path):
    editor = WorkspaceEditor(tmp_path)
    result = editor.apply_operation(
        FileOperation(FileOperationType.CREATE, tmp_path / "notes.txt", "hello")
    )

    assert result.changed is True
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "hello"


def test_workspace_editor_blocks_path_escape(tmp_path):
    editor = WorkspaceEditor(tmp_path)

    with pytest.raises(ValueError):
        editor.apply_operation(FileOperation(FileOperationType.REPLACE, "../escape.txt", "nope"))

