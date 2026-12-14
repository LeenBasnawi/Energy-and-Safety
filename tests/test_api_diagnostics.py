"""Live API contract with real inference and no incident database writes."""
import json
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.main import app
from api.models.request import AnalyseRequest
from api.services.diagnostic_context import build_diagnostic_context
from src.agent.incident_agent import analyse


@pytest.fixture
def client():
    with patch("api.routers.analyse.store_save"), TestClient(app) as http:
        yield http


def post(client, payload):
    response = client.post("/api/analyse", json=payload)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["autonomous_action_allowed"] is False
    return result


@pytest.mark.parametrize("scenario,label,level,state", [
    ("normal", "NORMAL", "insufficient", "constant"),
    ("review_required", "NORMAL", "limited", "varying"),
    ("high_risk_stress_test", "FLOW_INSTABILITY", "limited", "varying"),
])
def test_demo(client, scenario, label, level, state):
    payload = client.get(f"/api/demo/{scenario}").json()
    assert payload["diagnostic_scenario_id"] == scenario
    result = post(client, payload)
    evidence = result.pop("diagnostic_evidence")
    del payload["diagnostic_scenario_id"]
    assert result == post(client, payload) == analyse(payload)
    assert len(result) == 10 and result["model_prediction"] == label
    assert evidence["predictive_classification"] is evidence["autonomous_action_allowed"] is False
    assert evidence["evidence_level"] == level
    assert evidence["cross_sensor_consistency"] == "insufficient_evidence"
    assert evidence["provenance"]["input_id"] == f"demo:{scenario}"
    assert evidence["provenance"]["history"] is None
    assert any("Historical comparison" in line for line in evidence["limitations"])
    sensors = evidence["sensor_diagnostics"]
    assert sensors["P-TPT"]["quality_state"] == state
    for name in ("P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"):
        assert sensors[name]["quality_state"] == "unavailable"
        assert f"{name} is unavailable in this window." in evidence["limitations"]
    assert all(s["mean_delta_from_history"] is None for s in sensors.values())
    text = json.dumps(evidence).lower()
    for word in ("hydrate", "command", "setpoint", "shutdown", "plc", "scada", "dcs", '"sis"'):
        assert word not in text


@pytest.mark.parametrize("reference", [None, "unknown", {}, ["normal"], "review_required"])
def test_invalid_metadata(client, reference):
    payload = {"p_tpt_samples": [100.] * 600}
    assert post(client, dict(payload, diagnostic_scenario_id=reference)) == post(client, payload)


def test_edit_and_alignment(client):
    payload = client.get("/api/demo/normal").json()
    payload["well_id"] = "A"
    frame = build_diagnostic_context(AnalyseRequest(**payload))["frame"]
    assert frame["well_id"].eq("A").all() and len(frame) == 600
    assert list(frame) == ["P-TPT", "well_id"]
    payload["p_tpt_samples"][10] += 1
    assert "diagnostic_evidence" not in post(client, payload)


def test_legacy_short_window(client):
    payload = {"p_tpt_samples": [100.] * 60}
    assert post(client, payload) == analyse(payload)


@pytest.mark.parametrize("field", ["autonomous_action_allowed", "predictive_classification", "command"])
def test_bad_response(client, field):
    payload = client.get("/api/demo/normal").json()
    result = post(client, payload)
    result["diagnostic_evidence"][field] = True
    with patch("api.routers.analyse.analyse", return_value=result):
        assert post(client, payload) == {k: v for k, v in result.items() if k != "diagnostic_evidence"}


def test_adapter_failure(client, caplog):
    payload = client.get("/api/demo/normal").json()
    with patch("api.routers.analyse.build_diagnostic_context", side_effect=RuntimeError):
        assert "diagnostic_evidence" not in post(client, payload)
    assert "Could not prepare" in caplog.text
