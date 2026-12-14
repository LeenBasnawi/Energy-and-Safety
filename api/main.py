"""
main.py
FastAPI application entry point for the Energy & Safety incident-analysis API.

STARTUP REQUIREMENT
-------------------
Must be started from the repository root so that the absolute import
  from src.agent.incident_agent import analyse
resolves correctly. Use:

  venv/Scripts/uvicorn.exe api.main:app --host 127.0.0.1 --port 8001

SAFETY NOTE
-----------
This API wraps src.agent.incident_agent.analyse() without modification.
autonomous_action_allowed is always False in every response. This system
does not issue commands to any industrial control system, shut down or
isolate equipment, evacuate personnel, or change operating parameters.
All consequential safety decisions require authorised human approval.
"""
from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers.analyse import router as analyse_router
from api.routers.chat import router as chat_router
from api.routers.demo import router as demo_router
from api.routers.incidents import router as incidents_router

app = FastAPI(
    title="Energy & Safety — Incident Analysis API",
    description=(
        "Decision-support API for predictive maintenance and OT incident analysis. "
        "Wraps the V6 Compact Flow Instability model and incident-analysis agent. "
        "PROTOTYPE ONLY — not validated for production safety deployment. "
        "autonomous_action_allowed is always False."
    ),
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow the Vite development frontend
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["Content-Type"],
)

# ---------------------------------------------------------------------------
# Routers
# ---------------------------------------------------------------------------
app.include_router(analyse_router, prefix="/api")
app.include_router(chat_router, prefix="/api")
app.include_router(incidents_router, prefix="/api")
app.include_router(demo_router, prefix="/api")
