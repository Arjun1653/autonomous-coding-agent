from coding_agent.config import ProjectIndexConfig
from coding_agent.memory.project_index import ProjectIndexer


def test_project_indexer_extracts_python_imports_and_symbols(tmp_path):
    source = tmp_path / "app.py"
    source.write_text(
        "import os\nfrom pathlib import Path\n\nclass App:\n    pass\n\ndef main():\n    return Path.cwd()\n",
        encoding="utf-8",
    )

    index = ProjectIndexer(
        ProjectIndexConfig(include_extensions=[".py"], ignore_dirs=[".git"], max_file_bytes=10000)
    ).build(tmp_path)

    assert len(index.files) == 1
    assert index.files[0].language == "python"
    assert "os" in index.files[0].imports
    assert "pathlib" in index.files[0].imports
    assert "App" in index.files[0].symbols
    assert "main" in index.files[0].symbols

