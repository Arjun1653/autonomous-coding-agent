from coding_agent.nodes.planner import PlanAction, PlannerNode
from coding_agent.orchestrator.intent_parser import IntentParser


def test_planner_for_feature_includes_index_modify_and_checks():
    task = IntentParser().parse("add pagination to users.py")
    plan = PlannerNode().run(task)
    actions = [step.action for step in plan.steps]

    assert PlanAction.INDEX_PROJECT in actions
    assert PlanAction.READ_TARGETS in actions
    assert PlanAction.MODIFY_CODE in actions
    assert PlanAction.RUN_TESTS in actions
    assert PlanAction.RUN_STATIC_ANALYSIS in actions

