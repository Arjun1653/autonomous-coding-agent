from coding_agent.orchestrator.intent_parser import IntentParser, is_task_request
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


def test_plain_language_task_detection_preserves_read_only_questions():
    assert is_task_request("can you fix the invoice endpoint?")
    assert is_task_request("the login endpoint returns 500 on the wrong password")
    assert not is_task_request("can you explain why the app crashes?")


def test_parser_captures_explicit_constraints():
    task = IntentParser().parse("Add pagination without changing the response format.")
    assert task.constraints == ["without changing the response format"]


def test_targeted_requirements_preserve_pre_fix_and_expected_behavior_in_context():
    task = IntentParser().parse("Fix counter.py: it returns value minus 1, but should return value plus 1. Add tests.")
    assert task.requirements == ["Fix counter.py: it returns value minus 1, but should return value plus 1", "Add tests"]
