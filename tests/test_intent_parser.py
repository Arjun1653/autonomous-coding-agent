from coding_agent.orchestrator.intent_parser import IntentParser
from coding_agent.orchestrator.state import OperatingMode


def test_full_audit_detection():
    task = IntentParser().parse("debug this")

    assert task.mode == OperatingMode.FULL_AUDIT


def test_targeted_debug_detection():
    task = IntentParser().parse("users.py line 47 throws KeyError")

    assert task.mode == OperatingMode.TARGETED_DEBUG
    assert task.target_paths


def test_greenfield_detection():
    task = IntentParser().parse("build a REST API for todos")

    assert task.mode == OperatingMode.GREENFIELD

