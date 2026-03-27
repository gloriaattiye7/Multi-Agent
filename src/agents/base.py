"""
Protocol defining the interface all agents must implement.
"""
from typing import Protocol, Union
from src.orchestration.state import ConversationState
from src.contracts.agent_interface import (
    TriageAgentUpdate,
    KBAgentUpdate,
    SpecialistAgentUpdate,
    FollowupAgentUpdate
)

AgentUpdate = Union[
    TriageAgentUpdate,
    KBAgentUpdate,
    SpecialistAgentUpdate,
    FollowupAgentUpdate
]


class SupportAgent(Protocol):
    """Protocol that all agents must follow."""
    agent_name: str

    def execute(self, state: ConversationState) -> AgentUpdate:
        """
        The core agent method.
        Receives the current state, performs work, and returns
        a strictly-typed dictionary of updates.
        """
        ...
