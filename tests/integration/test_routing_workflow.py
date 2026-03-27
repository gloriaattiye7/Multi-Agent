from src.orchestration.graph_builder import MultiAgentWorkflowBuilder
from src.orchestration.state import create_initial_state

# Fake agents (deterministic)

class FakeTriageAgent:
    def execute(self, state):
        return {
            "issue_categories": ["general"],
            "issue_urgencies": ["low"],
            "customer_sentiment": "neutral",
            "overall_urgency": "low",
            "routing_decision": "kb"
        }


class FakeKBAgentResolved:
    def execute(self, state):
        return {
            "kb_answer": "Here is how you reset your password.",
            "kb_confidence": 0.8,
            "result_count": 1
        }


class FakeKBAgentLowConfidence:
    def execute(self, state):
        return {
            "kb_answer": "Maybe try restarting.",
            "kb_confidence": 0.2,
            "result_count": 1
        }


class FakeSpecialistAgentResolved:
    def execute(self, state):
        return {
            "resolution_status": "resolved",
            "is_resolved": True,
            "hypothesis_confidence": 0.7
        }


class FakeFollowupAgent:
    def execute(self, state):
        return {
            "final_message": "Your issue has been resolved.",
            "followup_required": False
        }


# Helpers
def build_workflow_with_agents(agents: dict):
    builder = MultiAgentWorkflowBuilder(enable_checkpoints=False)
    builder.agents.update(agents)
    return builder.build_workflow()


# TESTS
def test_routing_kb_to_followup_when_confident():
    """
    triage -> kb (confident) -> followup
    """
    workflow = build_workflow_with_agents({
        "triage": FakeTriageAgent(),
        "kb": FakeKBAgentResolved(),
        "followup": FakeFollowupAgent(),
    })

    state = create_initial_state(
        customer_query="How do I reset my password?",
        customer_id="test"
    )

    final_state = workflow.invoke(state)

    agents = [a["agent"] for a in final_state["agent_history"]]

    assert agents == ["triage", "kb", "followup"]
    assert final_state["resolution_status"] == "resolved"


def test_routing_kb_to_specialist_when_low_confidence():
    """
    triage -> kb (low confidence) -> specialist -> followup
    """
    workflow = build_workflow_with_agents({
        "triage": FakeTriageAgent(),
        "kb": FakeKBAgentLowConfidence(),
        "specialist": FakeSpecialistAgentResolved(),
        "followup": FakeFollowupAgent(),
    })

    state = create_initial_state(
        customer_query="App keeps crashing",
        customer_id="test"
    )

    final_state = workflow.invoke(state)

    agents = [a["agent"] for a in final_state["agent_history"]]

    assert agents == ["triage", "kb", "specialist", "followup"]
    assert final_state["resolution_status"] == "resolved"


def test_empty_query_forces_human_escalation():
    """
    triage -> human
    """
    workflow = build_workflow_with_agents({
        "triage": FakeTriageAgent()
    })

    state = create_initial_state(
        customer_query="",
        customer_id="test"
    )

    final_state = workflow.invoke(state)

    agents = [a["agent"] for a in final_state["agent_history"]]

    assert agents == ["triage", "human"]
    assert final_state["resolution_status"] == "escalated"
    assert final_state["waiting_for_human"] is True


def test_security_query_forces_human_routing():
    """
    triage routing_decision=human -> router validates security keywords
    """
    class SecurityTriage:
        def execute(self, state):
            return {
                "issue_categories": ["account"],
                "issue_urgencies": ["high"],
                "customer_sentiment": "angry",
                "overall_urgency": "high",
                "routing_decision": "human"
            }

    workflow = build_workflow_with_agents({
        "triage": SecurityTriage()
    })

    state = create_initial_state(
        customer_query="My account was hacked and data was stolen",
        customer_id="test"
    )

    final_state = workflow.invoke(state)

    agents = [a["agent"] for a in final_state["agent_history"]]

    assert agents == ["triage", "human"]
    assert final_state["resolution_status"] == "escalated"