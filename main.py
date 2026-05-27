from __future__ import annotations

import argparse
import sys
from pathlib import Path

from coding_agent.config import AppSettings, load_config
from coding_agent.logging_setup import configure_logging

__version__ = "0.1.0"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coding-agent",
        description="Autonomous Coding Agent — powered by Claude and Qwen2.5-Coder.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        Start terminal chat interface
  python main.py --interface web        Start web UI at localhost:7860
  python main.py --interface web --port 8080
  python main.py --config my.yaml      Use a custom config file
  python main.py --project ./myapp      Set project root for indexing
  python main.py --version             Show version and exit
""",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        metavar="PATH",
        default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--interface",
        choices=["terminal", "web"],
        default=None,
        help="Interface to launch: terminal (default) or web",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port for the web UI (default: 7860, only used with --interface web)",
    )
    parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host for the web UI (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--project",
        metavar="PATH",
        default=".",
        help="Project root directory for indexing and file operations (default: .)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level from config",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    config_path = Path(args.config)
    if not config_path.exists() and args.config != "config.yaml":
        print(f"Error: config file not found: {args.config}", file=sys.stderr)
        sys.exit(1)

    config = load_config(config_path)

    if args.log_level:
        config = AppSettings.model_validate(
            {**config.model_dump(), "app": {**config.app.model_dump(), "log_level": args.log_level}}
        )

    configure_logging(config.app.log_level, config.app.logs_dir)

    interface = args.interface or config.app.interface
    project_root = Path(args.project).resolve()

    if interface == "web":
        from coding_agent.interface.web_ui import WebUI
        WebUI(config, project_root=project_root).run(host=args.host, port=args.port)
    else:
        from coding_agent.interface.terminal_ui import TerminalUI
        TerminalUI(config, project_root=project_root).run()


if __name__ == "__main__":
    main()
