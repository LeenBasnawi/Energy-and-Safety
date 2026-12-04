"""
retrieve_project_guidance.py
============================
IBM watsonx Orchestrate Python tool wrapper for the local TF-IDF knowledge
retrieval engine.

This module exposes the ``retrieve()`` function from ``knowledge_base`` as a
single Orchestrate Python tool named ``retrieve_project_guidance``.

SCOPE
-----
Retrieves prototype-project guidance only from three corpus documents:
  - knowledge/model_limitations.md
  - knowledge/risk_classification_guidance.md
  - knowledge/sensor_data_requirements.md

WHAT THIS TOOL IS NOT
---------------------
- It does NOT provide approved site SOPs.
- It does NOT provide certified safety guidance.
- It does NOT provide emergency response procedures.
- It does NOT authorise any operational action.

All results carry a corpus_disclaimer stating:
  "Prototype project guidance only. Not an approved site SOP, not a certified
  safety standard, and not a substitute for facility-specific procedures."

SAFETY CONTRACT (inherited — not weakened)
-------------------------------------------
``autonomous_action_allowed`` remains ALWAYS ``False``.
All consequential safety decisions require authorised human approval.
Retrieved guidance is decision-support context only.
"""
from __future__ import annotations

from ibm_watsonx_orchestrate.agent_builder.tools import tool, ToolPermission

from knowledge_base import retrieve as _retrieve


@tool(
    name="retrieve_project_guidance",
    description=(
        "Retrieve prototype project guidance on model limitations, risk "
        "classification thresholds (LOW/MEDIUM/HIGH), and P-TPT sensor data "
        "requirements. Uses a local TF-IDF index over three project corpus "
        "documents. Returns matched excerpts with source attribution. "
        "This tool provides prototype project context only — it does NOT "
        "provide approved site SOPs, certified safety standards, or emergency "
        "response procedures. All results include a corpus_disclaimer."
    ),
    permission=ToolPermission.READ_ONLY,
)
def retrieve_project_guidance(
    query: str,
    top_k: int = 3,
) -> dict:
    """
    Retrieve relevant project knowledge for a natural-language query.

    Parameters
    ----------
    query : str
        Non-empty text query. Examples:
          - "What does MEDIUM risk mean?"
          - "Minimum P-TPT samples required"
          - "Model binary classification scope"
    top_k : int, optional
        Maximum number of results to return (default 3, minimum 1).

    Returns
    -------
    dict
        query               str — the original query
        results             list[dict] — matched chunks (may be empty)
            source_id       str — one of: model_limitations,
                                  risk_classification_guidance,
                                  sensor_data_requirements
            title           str — document title
            section         str — heading within the document
            excerpt         str — up to 300 chars from the matched chunk
            score           float — cosine similarity [0.0, 1.0]
        knowledge_status    str — "FOUND" | "NO_RELEVANT_GUIDANCE" |
                                  "RETRIEVAL_ERROR"
        corpus_disclaimer   str — prototype/non-SOP disclaimer (always present)

    Notes
    -----
    - knowledge_status "NO_RELEVANT_GUIDANCE" means the corpus contains no
      relevant match; do not substitute fabricated guidance.
    - Queries for site shutdown/isolation/emergency procedures will return
      NO_RELEVANT_GUIDANCE — the corpus contains no approved site procedures.
    - Scores below 0.10 are excluded; off-domain queries return NO_RELEVANT_GUIDANCE.
    """
    return _retrieve(query=query, top_k=top_k)
