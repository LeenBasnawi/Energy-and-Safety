"""
chat.py
=======
FastAPI router for POST /api/chat.

Route
-----
  POST /chat   — send a natural-language message to energy_safety_incident_agent

This router is a thin HTTP adapter over api.services.orchestrate_chat.
It owns:
  - HTTP method/path registration
  - request/response schema binding
  - mapping service exceptions to HTTP status codes

It does NOT contain:
  - Orchestrate SDK calls (those live in orchestrate_chat.py)
  - credentials (loaded server-side by orchestrate_chat.py)
  - model inference (that lives in the analyse router)

Safety note
-----------
Only natural-language messages are forwarded to the agent.
autonomous_action_allowed=False is enforced by the agent instructions.
This endpoint does not expose, modify, or bypass any safety constraint.

Error mapping
-------------
  OrchestrateUnavailableError → HTTP 503 Service Unavailable
  OrchestrateError            → HTTP 500 Internal Server Error (safe message)
  Pydantic validation error   → HTTP 422 Unprocessable Entity (automatic)
"""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from api.models.chat import ChatRequest, ChatResponse
from api.services.orchestrate_chat import (
    OrchestrateError,
    OrchestrateUnavailableError,
    send_message,
)

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Chat with the OT incident analyst agent",
    description=(
        "Send a natural-language message to the energy_safety_incident_agent "
        "in IBM watsonx Orchestrate and receive its reply.  "
        "Pass the returned thread_id in subsequent requests to continue the "
        "conversation.  "
        "This is a decision-support prototype only — not a certified safety "
        "instrument.  autonomous_action_allowed is always False."
    ),
)
def chat(body: ChatRequest) -> ChatResponse:
    """
    Forward the user message to energy_safety_incident_agent and return the reply.

    The message field is already stripped and length-validated by ChatRequest.
    The thread_id is optional: None starts a new conversation.
    """
    try:
        result = send_message(message=body.message, thread_id=body.thread_id)
    except OrchestrateUnavailableError as exc:
        logger.warning("Orchestrate unavailable: %s", exc)
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )
    except OrchestrateError as exc:
        logger.error("Orchestrate error: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=str(exc),
        )

    return ChatResponse(
        message=result["message"],
        thread_id=result.get("thread_id"),
    )
