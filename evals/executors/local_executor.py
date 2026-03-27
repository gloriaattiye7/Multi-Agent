from src.orchestration.graph_builder import MultiAgentWorkflowBuilder


def run_case(query: str, customer_id: str) -> dict:
    """
    Execute a single evaluation case locally using the orchestration graph
    """
    builder = MultiAgentWorkflowBuilder(enable_checkpoints=False)
    init_state, workflow = builder.create_conversation(
        query,
        customer_id=customer_id
    )

    final_state = workflow.invoke(init_state)

    agent_path = [
        step.get("agent")
        for step in final_state.get("agent_history", [])
        if step.get("agent")
    ]

    return {
        "reply": final_state.get("final_message"),
        "agent_path": agent_path,
        "resolution_status": final_state.get("resolution_status"),
    }
