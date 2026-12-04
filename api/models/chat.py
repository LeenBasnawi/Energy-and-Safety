"""
chat.py
=======
Pydantic request/response models for POST /api/chat.

Security note
-------------
ChatRequest accepts only a natural-language message and an optional thread ID.
It does NOT accept API keys, system prompts, agent IDs, tool names, or any
authentication configuration — all of those are server-side concerns.

Safety note
-----------
The chat endpoint only passes the user message to the existing
energy_safety_incident_agent.  It does not expose or override any safety
instruction.  autonomous_action_allowed=False remains enforced by the agent.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

_MAX_MESSAGE_LEN = 4000


class ChatRequest(BaseModel):
    """
    Incoming chat message from the client.

    Fields
    ------
    message
        Natural-language message to send to the agent.
        Must be non-empty after trimming whitespace.
        Maximum 4000 characters.

    thread_id
        Optional Orchestrate conversation thread ID returned by a previous
        successful call.  Pass None (or omit) to start a new conversation.
    """

    message: str = Field(
        ...,
        description=(
            "Natural-language message to send to the agent. "
            "Must be non-empty. Maximum 4000 characters."
        ),
    )
    thread_id: str | None = Field(
        default=None,
        description=(
            "Orchestrate thread ID from a prior chat turn. "
            "Null or omitted to start a new conversation."
        ),
    )

    @field_validator("message")
    @classmethod
    def _strip_and_check_non_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("message must not be blank or whitespace-only.")
        if len(v) > _MAX_MESSAGE_LEN:
            raise ValueError(
                f"message exceeds the {_MAX_MESSAGE_LEN}-character limit "
                f"(got {len(v)} characters)."
            )
        return v


class ChatResponse(BaseModel):
    """
    Agent reply returned to the client.

    Fields
    ------
    message
        Final assistant text from the Orchestrate agent.

    thread_id
        Orchestrate conversation thread ID for the next follow-up turn.
        May be None if the upstream service did not return one.
    """

    message: str = Field(
        ...,
        description="Final assistant text returned by the Orchestrate agent.",
    )
    thread_id: str | None = Field(
        default=None,
        description=(
            "Orchestrate thread ID to include in the next chat request "
            "to continue this conversation."
        ),
    )
