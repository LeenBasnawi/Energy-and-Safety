"""
orchestrate_chat.py
===================
Server-side service layer for POST /api/chat.

This module handles:
- Loading runtime credentials from environment variables (never from code)
- Constructing the Orchestrate SDK client with IAM token refresh
- Resolving the target agent UUID once and caching it
- Sending messages and waiting for run completion
- Extracting final assistant text from thread messages

Security contract
-----------------
- Credentials are read exclusively from WATSONX_ORCHESTRATE_API_KEY and
  WXO_URL environment variables (or a .env file that is gitignored).
- The API key is NEVER logged, returned to callers, or exposed in errors.
- An authenticator object is built once and cached; its token_manager.get_token()
  is called live on every HTTP request, refreshing automatically before expiry.
- ~/.cache/orchestrate is NOT read.

Safety contract
---------------
- Only natural-language messages are forwarded to energy_safety_incident_agent.
- The target agent name is fixed server-side; the client cannot supply an
  arbitrary agent ID.
- autonomous_action_allowed=False is enforced by the agent instructions.

Error handling
--------------
- OrchestrateUnavailableError → caller maps to HTTP 503
- OrchestrateError            → caller maps to HTTP 500 (safe message only)
"""
from __future__ import annotations

import logging
import os
import threading
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_AGENT_NAME = "energy_safety_incident_agent"
_RUN_MAX_POLL_RETRIES = 60   # 60 × 2 s = 120 s max wait
_RUN_POLL_INTERVAL   = 2     # seconds

# ---------------------------------------------------------------------------
# Custom exceptions (safe — no credentials in messages)
# ---------------------------------------------------------------------------

class OrchestrateUnavailableError(Exception):
    """Raised when Orchestrate credentials are missing or the service is unreachable."""


class OrchestrateError(Exception):
    """Raised when an unexpected error occurs during an Orchestrate operation."""


# ---------------------------------------------------------------------------
# Module-level cache (populated lazily, once per process)
# ---------------------------------------------------------------------------

_cache_lock   = threading.Lock()
_run_client   = None   # RunClient instance
_agent_client = None   # AgentClient instance
_threads_client = None # ThreadsClient instance
_agent_id: Optional[str] = None


def _load_env() -> None:
    """Load .env if present (gitignored). Process env vars take precedence."""
    load_dotenv(override=False)


def _get_config() -> tuple[str, str]:
    """
    Return (wxo_url, api_key) from environment.

    Raises OrchestrateUnavailableError if either is missing.
    """
    _load_env()
    wxo_url = os.environ.get("WXO_URL", "").strip()
    api_key = os.environ.get("WATSONX_ORCHESTRATE_API_KEY", "").strip()
    if not wxo_url or not api_key:
        missing = []
        if not wxo_url:
            missing.append("WXO_URL")
        if not api_key:
            missing.append("WATSONX_ORCHESTRATE_API_KEY")
        raise OrchestrateUnavailableError(
            f"Missing required environment variable(s): {', '.join(missing)}. "
            "Set them in the process environment or a .env file."
        )
    return wxo_url, api_key


def _build_clients(wxo_url: str, api_key: str):
    """
    Construct RunClient, AgentClient, and ThreadsClient using server-side
    credentials.

    Token-refresh safety
    --------------------
    BaseAPIClient._get_headers() has two branches:
      1. if self.api_key   → "Bearer {self.api_key}"  (static snapshot, never refreshes)
      2. elif self.authenticator → "Bearer {authenticator.token_manager.get_token()}"
                                   (live call per request; refreshes automatically)

    We use branch 2 by passing authenticator= and leaving api_key=None.
    ServiceInstance._get_authenticator() builds the same authenticator objects
    but we replicate the selection logic here so that the authenticator lives
    for the lifetime of the process, calling get_token() on every request.
    """
    from ibm_watsonx_orchestrate_clients.common.utils import (
        is_local_dev, is_ibm_cloud_platform, is_cpd_env, detect_mcsp_key_type,
        infer_mcspv2_iam_url,
    )
    from ibm_watsonx_orchestrate_clients.common.service_instance.service_instance import (
        _ScopelessMCSPV2TokenManager,
    )
    from ibm_cloud_sdk_core.authenticators import (
        IAMAuthenticator, MCSPAuthenticator, MCSPV2Authenticator,
    )
    from ibm_watsonx_orchestrate_clients.chat.run_client import RunClient
    from ibm_watsonx_orchestrate_clients.agents.agent_client import AgentClient
    from ibm_watsonx_orchestrate_clients.threads.threads_client import ThreadsClient

    # --- Determine authenticator (same logic as ServiceInstance._infer_auth_type /
    #     _get_authenticator, but we keep the authenticator object alive) -----------
    if is_ibm_cloud_platform(wxo_url):
        authenticator = IAMAuthenticator(apikey=api_key)
    elif is_cpd_env(wxo_url):
        # CPD auth not needed for the target deployment, but handle gracefully
        from ibm_cloud_sdk_core.authenticators import CloudPakForDataAuthenticator
        base_url = wxo_url.split("/orchestrate")[0]
        authenticator = CloudPakForDataAuthenticator(
            apikey=api_key,
            url=f"{base_url}/icp4d-api",
            disable_ssl_verification=True,
        )
    else:
        # MCSP v1 or v2 (SaaS / AWS deployment)
        key_type = detect_mcsp_key_type(api_key)
        if key_type == "k2":
            iam_url = infer_mcspv2_iam_url(wxo_url).rstrip("/")
            token_manager = _ScopelessMCSPV2TokenManager(
                apikey=api_key,
                url=iam_url,
                scope_collection_type="services",
                scope_id="placeholder",
            )
            authenticator = MCSPV2Authenticator(
                apikey=api_key,
                url=iam_url,
                scope_collection_type="services",
                scope_id="placeholder",
            )
            authenticator.token_manager = token_manager
        else:
            # MCSP v1 (default fallback)
            iam_url = "https://iam.platform.saas.ibm.com"
            authenticator = MCSPAuthenticator(apikey=api_key, url=iam_url)

    # --- Build low-level clients using the authenticator (not a static token) ----
    # Passing authenticator= (api_key=None) ensures _get_headers() calls
    # authenticator.token_manager.get_token() on every request, which
    # automatically handles token refresh without any intervention.
    is_local = is_local_dev(wxo_url)
    run_cl     = RunClient(base_url=wxo_url,     authenticator=authenticator, is_local=is_local)
    agent_cl   = AgentClient(base_url=wxo_url,   authenticator=authenticator, is_local=is_local)
    threads_cl = ThreadsClient(base_url=wxo_url, authenticator=authenticator, is_local=is_local)

    return run_cl, agent_cl, threads_cl


def _resolve_agent_id(agent_client) -> str:
    """
    Resolve the UUID of energy_safety_incident_agent.

    Uses AgentClient.get_draft_by_name() which returns a list of matching
    agent dicts.  The 'id' field contains the UUID needed by create_run().

    Raises OrchestrateUnavailableError if the agent is not found.
    Raises OrchestrateError on unexpected failures.
    """
    try:
        agents = agent_client.get_draft_by_name(_AGENT_NAME)
    except Exception as exc:
        logger.error("Failed to list agents for name resolution: %s", type(exc).__name__)
        raise OrchestrateUnavailableError(
            f"Could not resolve agent '{_AGENT_NAME}': service unavailable."
        ) from exc

    if not agents:
        raise OrchestrateUnavailableError(
            f"Agent '{_AGENT_NAME}' was not found in the Orchestrate environment."
        )

    agent = agents[0] if isinstance(agents, list) else agents
    agent_id = agent.get("id")
    if not agent_id:
        raise OrchestrateError(
            f"Agent '{_AGENT_NAME}' was found but has no 'id' field."
        )

    logger.info("Resolved agent '%s' → id=%s", _AGENT_NAME, agent_id)
    return agent_id


def _get_or_init() -> tuple:
    """
    Return (run_client, threads_client, agent_id), initialising once per process.

    Thread-safe via _cache_lock.
    """
    global _run_client, _agent_client, _threads_client, _agent_id

    if _run_client is not None and _agent_id is not None:
        return _run_client, _threads_client, _agent_id

    with _cache_lock:
        # Double-checked locking
        if _run_client is not None and _agent_id is not None:
            return _run_client, _threads_client, _agent_id

        wxo_url, api_key = _get_config()
        run_cl, agent_cl, threads_cl = _build_clients(wxo_url, api_key)
        agent_id = _resolve_agent_id(agent_cl)

        _run_client     = run_cl
        _agent_client   = agent_cl
        _threads_client = threads_cl
        _agent_id       = agent_id

    return _run_client, _threads_client, _agent_id


def _extract_assistant_text(thread_messages: dict | list) -> str:
    """
    Extract the final assistant message text from a thread messages response.

    The Orchestrate threads API returns either:
      - a list of message dicts directly
      - a dict with a "data" key containing the list

    Each message dict has:
      "role": "assistant" | "user"
      "content": str  — plain text, or
      "content": list — list of content-block dicts with
                        {"response_type": "text", "text": "..."}

    We find the last assistant message and extract its text.
    """
    if isinstance(thread_messages, dict):
        messages = thread_messages.get("data", thread_messages.get("messages", []))
    elif isinstance(thread_messages, list):
        messages = thread_messages
    else:
        messages = []

    # Iterate in reverse to find the most recent assistant message
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if msg.get("role") != "assistant":
            continue

        content = msg.get("content", "")

        if isinstance(content, str):
            text = content.strip()
            if text:
                return text

        elif isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if not isinstance(block, dict):
                    continue
                # Prefer explicit "text" response_type blocks
                if block.get("response_type") == "text":
                    t = block.get("text", "")
                    if t:
                        parts.append(t)
                elif "text" in block:
                    t = block["text"]
                    if t:
                        parts.append(t)
            text = "\n".join(parts).strip()
            if text:
                return text

    return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def send_message(message: str, thread_id: Optional[str] = None) -> dict:
    """
    Send a natural-language message to energy_safety_incident_agent and
    return the agent's reply.

    Parameters
    ----------
    message
        Pre-validated, stripped natural-language text.
    thread_id
        Optional Orchestrate thread ID to continue an existing conversation.

    Returns
    -------
    dict with keys:
        "message"   : str  — assistant reply text
        "thread_id" : str | None — thread ID for follow-up turns

    Raises
    ------
    OrchestrateUnavailableError
        Missing credentials, agent not found, or service unreachable.
    OrchestrateError
        Unexpected SDK or response-parsing error.
    """
    run_client, threads_client, agent_id = _get_or_init()

    # 1. Create a run (send the message)
    try:
        run_response = run_client.create_run(
            message=message,
            agent_id=agent_id,
            thread_id=thread_id or None,
        )
    except Exception as exc:
        logger.error("create_run failed: %s", type(exc).__name__)
        raise OrchestrateUnavailableError(
            "Could not reach the Orchestrate service. Try again later."
        ) from exc

    run_id      = run_response.get("run_id")
    result_thread_id = run_response.get("thread_id") or thread_id

    if not run_id:
        raise OrchestrateError("Orchestrate returned no run_id.")

    # 2. Poll for completion
    try:
        final_status = run_client.wait_for_run_completion(
            run_id=run_id,
            poll_interval=_RUN_POLL_INTERVAL,
            max_retries=_RUN_MAX_POLL_RETRIES,
        )
    except TimeoutError:
        raise OrchestrateUnavailableError(
            "Agent did not respond within the timeout period. Try again later."
        )
    except Exception as exc:
        logger.error("wait_for_run_completion failed: %s", type(exc).__name__)
        raise OrchestrateUnavailableError(
            "Lost contact with the Orchestrate service while waiting for a reply."
        ) from exc

    # Update thread_id from the final status if available
    if final_status and final_status.get("thread_id"):
        result_thread_id = final_status["thread_id"]

    run_state = (final_status or {}).get("status", "").lower()
    if run_state == "failed":
        err_msg = (final_status or {}).get("error", "")
        logger.error("Run %s failed: %s", run_id, err_msg)
        raise OrchestrateError("The agent run failed. Please try again.")

    if run_state not in ("completed", ""):
        logger.warning("Unexpected run state '%s' for run %s", run_state, run_id)

    # 3. Retrieve messages from the thread
    if not result_thread_id:
        raise OrchestrateError(
            "No thread ID available to retrieve the agent's response."
        )

    try:
        thread_messages = threads_client.get_thread_messages(result_thread_id)
    except Exception as exc:
        logger.error("get_thread_messages failed: %s", type(exc).__name__)
        raise OrchestrateError(
            "Received a run result but could not retrieve the agent's reply."
        ) from exc

    # 4. Extract the final assistant text
    reply_text = _extract_assistant_text(thread_messages)

    if not reply_text:
        logger.warning(
            "No assistant text found in thread %s after run %s",
            result_thread_id,
            run_id,
        )
        raise OrchestrateError(
            "The agent completed but returned no readable text."
        )

    return {
        "message":   reply_text,
        "thread_id": result_thread_id,
    }


def reset_cache() -> None:
    """
    Clear the module-level client/agent cache.

    Intended for use in tests that need to inject mock credentials.
    Not called in production code.
    """
    global _run_client, _agent_client, _threads_client, _agent_id
    with _cache_lock:
        _run_client     = None
        _agent_client   = None
        _threads_client = None
        _agent_id       = None
