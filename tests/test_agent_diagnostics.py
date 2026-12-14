"""Integration contract for supplementary evidence."""
import json
import re
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from src.agent.incident_agent import analyse
from src.inference.v6_inference import FI_LABEL, NORMAL_LABEL


@pytest.fixture
def case():
    index = pd.date_range("2025-01-01", periods=1201, freq="s")
    frame = pd.DataFrame({"P-TPT": 1e7 + np.arange(len(index)), "P-PDG": 5.,
                          "well_id": "A"}, index=index)
    payload = {"well_id": "A", "p_tpt_samples": frame["P-TPT"].iloc[600:1200].tolist()}
    return payload, {"frame": frame, "window_start": index[600], "input_id": "source"}


def compare(payload, context):
    original = analyse(payload)
    assert len(original) == 10 and "diagnostic_evidence" not in original
    result = analyse(dict(payload, diagnostic_context=context))
    diagnostic = result.pop("diagnostic_evidence")
    assert result == original
    assert result["autonomous_action_allowed"] is diagnostic["autonomous_action_allowed"] is False
    assert diagnostic["predictive_classification"] is False
    assert result["model_prediction"] in (NORMAL_LABEL, FI_LABEL)
    text = json.dumps(diagnostic, allow_nan=False).lower()
    for token in ("hydrate", "flow_instability", "command", "plc", "dcs", "scada", "sis", "setpoint"):
        assert token not in re.findall("[a-z]+", text) and token not in text.split('"')
    return diagnostic


@pytest.mark.parametrize("label,prob", [(NORMAL_LABEL, .01), (FI_LABEL, .99)])
def test_decisions_unchanged(case, label, prob):
    payload, context = case
    with patch("src.agent.incident_agent.predict",
               return_value={"prediction": label, "risk_probability": prob}) as predict:
        diagnostic = compare(payload, context)
        assert predict.call_count == 2
    assert diagnostic["evidence_level"] == "limited"
    assert diagnostic["sensor_diagnostics"]["P-TPT"]["mean_delta_from_history"] == 600
    assert diagnostic["sensor_diagnostics"]["P-PDG"]["quality_state"] == "constant"
    assert diagnostic["sensor_diagnostics"]["T-TPT"]["quality_state"] == "unavailable"
    assert all(any(name in line for line in diagnostic["limitations"])
               for name in ("P-PDG", "T-TPT"))


def test_real_v6_optional_history_and_future_exclusion(case):
    payload, context = case
    context["frame"] = context["frame"].iloc[600:].copy()
    diagnostic = compare(payload, context)
    assert diagnostic["provenance"]["history"] is None
    assert any("Historical" in line for line in diagnostic["limitations"])
    context["frame"].iloc[-1] = [999, 999, "B"]
    assert compare(payload, context) == diagnostic


def test_missing_sensors(case):
    payload, context = case
    context["frame"] = context["frame"][["well_id"]]
    assert compare(payload, context)["evidence_level"] == "insufficient"


@pytest.mark.parametrize("issue", ["well", "pressure", "index", "malformed"])
def test_invalid_context(case, issue):
    payload, context = case
    if issue == "well":
        payload["well_id"] = "B"
    elif issue == "pressure":
        payload["p_tpt_samples"][0] += 1
    elif issue == "index":
        context["frame"] = context["frame"].iloc[:-2]
    else:
        context = None
    assert compare(payload, context)["evidence_level"] == "unavailable"


@pytest.mark.parametrize("unsafe", [True, False])
def test_diagnostic_failure_logged(case, caplog, unsafe):
    evidence = compare(*case)
    evidence["autonomous_action_allowed"] = True
    with patch("src.model2_diagnostics.diagnose_window", return_value=evidence,
               side_effect=None if unsafe else RuntimeError("private detail")):
        diagnostic = compare(*case)
    assert diagnostic["evidence_level"] == "unavailable"
    assert diagnostic["limitations"] and "private detail" not in str(diagnostic)
    assert "Model 2 diagnostic failure" in caplog.text
