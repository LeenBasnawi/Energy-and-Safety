"""
scenarios.py
============
Deterministic demo scenario payloads for the Phase 1G demo endpoint.

Each scenario payload is computed ONCE at module import time using a fixed
NumPy seed so that:
  - Every server start returns the exact same sample values.
  - There is no live random generation in the HTTP request path.
  - pytest can import this module and assert exact expected values.

Safety note
-----------
This module only holds pre-computed AnalyseRequest payloads.
It does not call the model, run inference, save incidents, or issue any
industrial control command.  autonomous_action_allowed is never set here
(it is always False on AnalyseResponse, enforced at the API boundary).

HIGH scenario disclaimer
------------------------
The 'high_risk_stress_test' payload is synthetic stress-test data generated
from np.random.default_rng(0).normal(1e7, 800000, 600).
It is NOT real field data, NOT historical production data, and NOT realistic
operating data.  It exists solely to exercise the HIGH-risk code path in a
demonstration context.
"""
from __future__ import annotations

import numpy as np

from api.models.request import AnalyseRequest

# ---------------------------------------------------------------------------
# Scenario: Normal — Stable Operation
# ---------------------------------------------------------------------------
# 600-sample constant P-TPT signal.
# Expected: model_prediction=NORMAL, risk_probability≈0.091044,
#           risk_level=LOW, incident_status=NORMAL,
#           human_review_required=False.
_NORMAL_PAYLOAD = AnalyseRequest(
    diagnostic_scenario_id="normal",
    p_tpt_samples=[100.0] * 600,
)

# ---------------------------------------------------------------------------
# Scenario: Review Required — Pressure Anomaly
# ---------------------------------------------------------------------------
# 600-sample pressure-fluctuation signal generated once with fixed seed.
# Expected: model_prediction=NORMAL, risk_probability≈0.462231,
#           risk_level=MEDIUM, incident_status=REVIEW_REQUIRED,
#           human_review_required=True.
_MEDIUM_SAMPLES: list[float] = (
    np.random.default_rng(2024).normal(10000, 126, 600).tolist()
)
_REVIEW_REQUIRED_PAYLOAD = AnalyseRequest(
    diagnostic_scenario_id="review_required",
    p_tpt_samples=_MEDIUM_SAMPLES,
    recent_alarm="pressure fluctuation warning",
)

# ---------------------------------------------------------------------------
# Scenario: High-Risk Stress Test (SYNTHETIC)
# ---------------------------------------------------------------------------
# Synthetic stress-test data for demonstration only.
# NOT real field data. NOT historical production data. NOT realistic operating data.
# Expected: model_prediction=FLOW_INSTABILITY, risk_probability≈1.0,
#           risk_level=HIGH, incident_status=POTENTIAL_FLOW_INSTABILITY,
#           human_review_required=True.
_HIGH_SAMPLES: list[float] = (
    np.random.default_rng(0).normal(1e7, 800000, 600).tolist()
)
_HIGH_RISK_PAYLOAD = AnalyseRequest(
    diagnostic_scenario_id="high_risk_stress_test",
    p_tpt_samples=_HIGH_SAMPLES,
)

# ---------------------------------------------------------------------------
# Illustrative 1 Hz demo clock only. No field acquisition time is implied.
DEMO_WINDOW_START = "2000-01-01T00:00:00Z"

# Registry — maps URL-safe scenario ID → AnalyseRequest payload
# ---------------------------------------------------------------------------
SCENARIOS: dict[str, AnalyseRequest] = {
    "normal":               _NORMAL_PAYLOAD,
    "review_required":      _REVIEW_REQUIRED_PAYLOAD,
    "high_risk_stress_test": _HIGH_RISK_PAYLOAD,
}
