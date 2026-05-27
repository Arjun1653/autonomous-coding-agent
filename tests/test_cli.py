from __future__ import annotations

import sys
from pathlib import Path

import pytest

import main as main_module


def test_version_flag(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["--version"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "0.1.0" in captured.out


def test_unknown_flag_exits(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["--not-a-real-flag"])
    assert exc_info.value.code != 0


def test_missing_custom_config_exits(tmp_path, capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["--config", str(tmp_path / "nonexistent.yaml")])
    assert exc_info.value.code != 0


def test_help_flag(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main_module.main(["--help"])
    assert exc_info.value.code == 0
    captured = capsys.readouterr()
    assert "interface" in captured.out
    assert "web" in captured.out


def test_build_parser_defaults():
    parser = main_module._build_parser()
    args = parser.parse_args([])
    assert args.config == "config.yaml"
    assert args.interface is None
    assert args.port == 7860
    assert args.host == "127.0.0.1"
    assert args.project == "."
    assert args.log_level is None


def test_build_parser_web_interface():
    parser = main_module._build_parser()
    args = parser.parse_args(["--interface", "web", "--port", "8080"])
    assert args.interface == "web"
    assert args.port == 8080


def test_build_parser_project_path(tmp_path):
    parser = main_module._build_parser()
    args = parser.parse_args(["--project", str(tmp_path)])
    assert args.project == str(tmp_path)
