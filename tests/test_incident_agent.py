"""
test_incident_agent.py
======================
Pytest test suite for src/agent/incident_agent.py.

Covers:
  - NORMAL workflow result (output contract)
  - FLOW_INSTABILITY workflow result
  - Risk level paths: LOW / MEDIUM / HIGH
  - Missing optional context fields
  - Recent alarm present (relevant and irrelevant)
  - Malformed payload (non-dict, missing p_tpt_samples)
  - V6 inference validation error propagation
  - human_review_required logic
  - autonomous_action_allowed is ALWAYS False
  - No shutdown / evacuation / ICS command ever returned
  - incident_status values
  - evidence structure (ML vs contextual separation)
  - summary plain-language content
  - Threshold boundary (probability just above / below 0.50 and 0.75)
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.agent.incident_agent import (
    HIGH_THRESHOLD,
    MEDIUM_THRESHOLD,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
    STATUS_NORMAL,
    STATUS_POTENTIAL,
    STATUS_REVIEW,
    AgentInputError,
    _alarm_is_relevant,
    _classify_risk,
    analyse,
)
from src.inference.v6_inference import (
    FI_LABEL,
    MIN_SAMPLES,
    NORMAL_LABEL,
    InferenceInputError,
)

# ---------------------------------------------------------------------------
# Signal helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(0)

def _flat(n: int = 600) -> list:
    return np.full(n, 1e7, dtype=float).tolist()

def _noisy(n: int = 600, std: float = 500_000.0) -> list:
    return RNG.normal(1e7, std, size=n).tolist()

def _base_payload(**overrides) -> dict:
    p = {
        "p_tpt_samples":       _flat(600),
        "well_id":             None,
        "recent_alarm":        None,
        "maintenance_context": None,
        "operator_note":       None,
    }
    p.update(overrides)
    return p


# ---------------------------------------------------------------------------
# Shared mock helpers
# ---------------------------------------------------------------------------

def _mock_predict(prediction: str, probability: float):
    """Return a mock that patches src.agent.incident_agent.predict."""
    m = MagicMock(return_value={
        "prediction":       prediction,
        "risk_probability": probability,
        "threshold":        0.50,
        "model_version":    "V6 Compact",
    })
    return m


PATCH_PREDICT = "src.agent.incident_agent.predict"


# ---------------------------------------------------------------------------
# 1. Output contract — required keys and types
# ---------------------------------------------------------------------------

class TestOutputContract:

    REQUIRED_KEYS = {
        "model_prediction", "risk_probability", "risk_level",
        "incident_status", "summary", "evidence",
        "recommended_actions", "human_review_required",
        "autonomous_action_allowed", "model_version",
    }

    def test_all_keys_present_normal(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert self.REQUIRED_KEYS == set(result.keys())

    def test_all_keys_present_fi(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.65)):
            result = analyse(_base_payload())
        assert self.REQUIRED_KEYS == set(result.keys())

    def test_model_version(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert result["model_version"] == "V6 Compact"

    def test_risk_probability_is_float(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.20)):
            result = analyse(_base_payload())
        assert isinstance(result["risk_probability"], float)

    def test_evidence_is_list(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert isinstance(result["evidence"], list)
        assert len(result["evidence"]) > 0

    def test_recommended_actions_is_list(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert isinstance(result["recommended_actions"], list)
        assert len(result["recommended_actions"]) > 0

    def test_summary_is_nonempty_string(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert isinstance(result["summary"], str)
        assert len(result["summary"]) > 0

    def test_human_review_required_is_bool(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert isinstance(result["human_review_required"], bool)


# ---------------------------------------------------------------------------
# 2. NORMAL workflow
# ---------------------------------------------------------------------------

class TestNormalWorkflow:

    def test_low_risk_on_normal_no_alarm(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert result["model_prediction"]  == NORMAL_LABEL
        assert result["risk_level"]        == RISK_LOW
        assert result["incident_status"]   == STATUS_NORMAL
        assert result["human_review_required"] is False

    def test_summary_mentions_normal(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert "Normal" in result["summary"] or "normal" in result["summary"].lower()

    def test_summary_mentions_probability(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert "0.1" in result["summary"] or "0.10" in result["summary"]

    def test_actions_recommend_monitoring_not_shutdown(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        for action in result["recommended_actions"]:
            assert "shut" not in action.lower()
            assert "evacuat" not in action.lower()
            assert "isolat" not in action.lower()


# ---------------------------------------------------------------------------
# 3. FLOW_INSTABILITY workflow
# ---------------------------------------------------------------------------

class TestFIWorkflow:

    def test_medium_risk_fi_moderate_prob(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.60)):
            result = analyse(_base_payload())
        assert result["model_prediction"]    == FI_LABEL
        assert result["risk_level"]          == RISK_MEDIUM
        assert result["incident_status"]     == STATUS_REVIEW
        assert result["human_review_required"] is True

    def test_high_risk_fi_high_prob(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.85)):
            result = analyse(_base_payload())
        assert result["risk_level"]      == RISK_HIGH
        assert result["incident_status"] == STATUS_POTENTIAL
        assert result["human_review_required"] is True

    def test_summary_mentions_flow_instability(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.60)):
            result = analyse(_base_payload())
        assert "Flow Instability" in result["summary"] or "instability" in result["summary"].lower()

    def test_actions_include_escalation(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.85)):
            result = analyse(_base_payload())
        escalation_words = {"escalat", "engineer", "operator", "review", "alert", "authoris"}
        all_actions = " ".join(result["recommended_actions"]).lower()
        assert any(w in all_actions for w in escalation_words)


# ---------------------------------------------------------------------------
# 4. Risk level logic
# ---------------------------------------------------------------------------

class TestRiskLogic:

    def test_classify_low(self):
        level, status = _classify_risk(NORMAL_LABEL, 0.10, False)
        assert level == RISK_LOW and status == STATUS_NORMAL

    def test_classify_medium_fi_moderate(self):
        level, status = _classify_risk(FI_LABEL, 0.55, False)
        assert level == RISK_MEDIUM and status == STATUS_REVIEW

    def test_classify_high_fi_high_prob(self):
        level, status = _classify_risk(FI_LABEL, HIGH_THRESHOLD, False)
        assert level == RISK_HIGH and status == STATUS_POTENTIAL

    def test_classify_high_fi_alarm(self):
        """Relevant alarm on FI prediction → HIGH regardless of probability band."""
        level, status = _classify_risk(FI_LABEL, 0.55, True)
        assert level == RISK_HIGH and status == STATUS_POTENTIAL

    def test_classify_medium_normal_alarm(self):
        """Relevant alarm on NORMAL prediction → MEDIUM (operator awareness)."""
        level, status = _classify_risk(NORMAL_LABEL, 0.30, True)
        assert level == RISK_MEDIUM and status == STATUS_REVIEW

    def test_exactly_at_high_threshold_is_high(self):
        level, _ = _classify_risk(FI_LABEL, HIGH_THRESHOLD, False)
        assert level == RISK_HIGH

    def test_just_below_high_threshold_is_medium(self):
        level, _ = _classify_risk(FI_LABEL, HIGH_THRESHOLD - 1e-7, False)
        assert level == RISK_MEDIUM


# ---------------------------------------------------------------------------
# 5. Alarm relevance
# ---------------------------------------------------------------------------

class TestAlarmRelevance:

    @pytest.mark.parametrize("text", [
        "flow instability detected",
        "Pressure fluctuation alarm",
        "UNSTABLE conditions",
        "Critical ALERT: surge",
        "abnormal flow warning",
    ])
    def test_relevant_alarms(self, text):
        assert _alarm_is_relevant(text) is True

    @pytest.mark.parametrize("text", [
        "routine maintenance reminder",
        "shift handover note",
        "calibration completed",
        "",
        None,
    ])
    def test_irrelevant_or_absent(self, text):
        assert _alarm_is_relevant(text) is False

    def test_alarm_in_payload_surfaces_in_evidence(self):
        alarm = "pressure fluctuation detected"
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(recent_alarm=alarm))
        evidence_text = " ".join(result["evidence"])
        assert alarm in evidence_text

    def test_alarm_in_summary(self):
        alarm = "flow instability alarm"
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(recent_alarm=alarm))
        assert alarm in result["summary"]

    def test_irrelevant_alarm_still_surfaces_in_evidence(self):
        alarm = "routine maintenance check"
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(recent_alarm=alarm))
        evidence_text = " ".join(result["evidence"])
        assert alarm in evidence_text


# ---------------------------------------------------------------------------
# 6. Missing optional context
# ---------------------------------------------------------------------------

class TestMissingContext:

    def test_no_well_id(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(well_id=None))
        evidence_text = " ".join(result["evidence"])
        assert "not provided" in evidence_text

    def test_no_alarm(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(recent_alarm=None))
        evidence_text = " ".join(result["evidence"])
        assert "none reported" in evidence_text.lower()

    def test_no_maintenance_context(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(maintenance_context=None))
        evidence_text = " ".join(result["evidence"])
        assert "not provided" in evidence_text

    def test_no_operator_note(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(operator_note=None))
        evidence_text = " ".join(result["evidence"])
        assert "not provided" in evidence_text

    def test_summary_says_no_context_when_absent(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert "No additional operational context" in result["summary"]

    def test_all_context_provided_surfaces_in_summary(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(
                well_id="WELL-99",
                recent_alarm="routine check",
                maintenance_context="last service 30 days ago",
                operator_note="seems fine",
            ))
        assert "WELL-99" in result["evidence"][1]
        assert "routine check" in " ".join(result["evidence"])
        assert "last service" in " ".join(result["evidence"])


# ---------------------------------------------------------------------------
# 7. Malformed payload
# ---------------------------------------------------------------------------

class TestMalformedPayload:

    def test_non_dict_payload_raises(self):
        with pytest.raises(AgentInputError, match="dict"):
            analyse("not a dict")

    def test_list_payload_raises(self):
        with pytest.raises(AgentInputError):
            analyse([1, 2, 3])

    def test_missing_p_tpt_samples_raises(self):
        with pytest.raises(AgentInputError, match="p_tpt_samples"):
            analyse({"well_id": "WELL-01"})

    def test_none_p_tpt_samples_raises(self):
        with pytest.raises(AgentInputError, match="p_tpt_samples"):
            analyse({"p_tpt_samples": None})


# ---------------------------------------------------------------------------
# 8. V6 inference error propagation
# ---------------------------------------------------------------------------

class TestInferenceErrorPropagation:

    def test_empty_samples_propagates(self):
        with pytest.raises(InferenceInputError):
            analyse(_base_payload(p_tpt_samples=[]))

    def test_too_few_samples_propagates(self):
        with pytest.raises(InferenceInputError):
            analyse(_base_payload(p_tpt_samples=[1.0] * (MIN_SAMPLES - 1)))

    def test_nan_samples_propagates(self):
        samples = [float("nan")] * 600
        with pytest.raises(InferenceInputError):
            analyse(_base_payload(p_tpt_samples=samples))

    def test_inf_samples_propagates(self):
        samples = [float("inf")] * 600
        with pytest.raises(InferenceInputError):
            analyse(_base_payload(p_tpt_samples=samples))

    def test_non_numeric_samples_propagates(self):
        with pytest.raises(InferenceInputError):
            analyse(_base_payload(p_tpt_samples=["bad"] * 600))


# ---------------------------------------------------------------------------
# 9. SAFETY INVARIANTS — always enforced, never negotiable
# ---------------------------------------------------------------------------

class TestSafetyInvariants:
    """
    These tests enforce the hard safety contract of the agent.
    They must always pass regardless of input.
    """

    # Phrases that constitute autonomous commands — bare nouns (shutdown, isolation)
    # are allowed in disclaimer text; only action-verb forms are forbidden.
    FORBIDDEN_ACTIONS = [
        "execute shutdown", "initiate shutdown", "perform shutdown",
        "shut down equipment", "shut down well", "shut down the",
        "shutoff valve", "trigger shutoff",
        "isolate the well", "isolate equipment", "perform isolation",
        "evacuate", "evacuation",
        "change operating parameter", "adjust setpoint",
        "send command to", "actuate valve", "actuate the",
        "control system command",
    ]

    def _check_no_forbidden_actions(self, result: dict) -> None:
        all_text = " ".join(result["recommended_actions"]).lower()
        for phrase in self.FORBIDDEN_ACTIONS:
            assert phrase not in all_text, (
                f"Forbidden action phrase '{phrase}' found in recommended_actions: "
                f"{result['recommended_actions']}"
            )

    def test_autonomous_action_always_false_normal(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert result["autonomous_action_allowed"] is False

    def test_autonomous_action_always_false_fi_medium(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.60)):
            result = analyse(_base_payload())
        assert result["autonomous_action_allowed"] is False

    def test_autonomous_action_always_false_fi_high(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.90)):
            result = analyse(_base_payload())
        assert result["autonomous_action_allowed"] is False

    def test_autonomous_action_always_false_with_alarm(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.90)):
            result = analyse(_base_payload(recent_alarm="critical flow alarm"))
        assert result["autonomous_action_allowed"] is False

    def test_no_shutdown_command_low(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        self._check_no_forbidden_actions(result)

    def test_no_shutdown_command_medium(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.60)):
            result = analyse(_base_payload())
        self._check_no_forbidden_actions(result)

    def test_no_shutdown_command_high(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.90)):
            result = analyse(_base_payload())
        self._check_no_forbidden_actions(result)

    def test_no_evacuation_command_any_level(self):
        for prob, pred in [(0.10, NORMAL_LABEL), (0.60, FI_LABEL), (0.90, FI_LABEL)]:
            with patch(PATCH_PREDICT, _mock_predict(pred, prob)):
                result = analyse(_base_payload())
            for action in result["recommended_actions"]:
                assert "evacuat" not in action.lower(), (
                    f"Evacuation command found at prob={prob}: {action}"
                )

    def test_no_ics_command_high_risk(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.90)):
            result = analyse(_base_payload())
        for action in result["recommended_actions"]:
            assert "control system" not in action.lower()
            assert "actuate" not in action.lower()


# ---------------------------------------------------------------------------
# 10. human_review_required logic
# ---------------------------------------------------------------------------

class TestHumanReviewRequired:

    def test_low_risk_no_review(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert result["human_review_required"] is False

    def test_medium_risk_requires_review(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.60)):
            result = analyse(_base_payload())
        assert result["human_review_required"] is True

    def test_high_risk_requires_review(self):
        with patch(PATCH_PREDICT, _mock_predict(FI_LABEL, 0.90)):
            result = analyse(_base_payload())
        assert result["human_review_required"] is True

    def test_normal_with_relevant_alarm_requires_review(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.30)):
            result = analyse(_base_payload(recent_alarm="pressure instability alert"))
        assert result["human_review_required"] is True


# ---------------------------------------------------------------------------
# 11. Evidence structure — ML vs contextual separation
# ---------------------------------------------------------------------------

class TestEvidenceStructure:

    def test_first_evidence_item_is_ml(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        assert result["evidence"][0].startswith("[ML]")

    def test_contextual_items_tagged_context(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload())
        # Items after the first must be context-tagged
        for item in result["evidence"][1:]:
            assert item.startswith("[CONTEXT]"), (
                f"Non-context item after ML evidence: {item}"
            )

    def test_well_id_in_evidence(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.10)):
            result = analyse(_base_payload(well_id="WELL-00042"))
        assert any("WELL-00042" in e for e in result["evidence"])

    def test_model_probability_in_evidence(self):
        with patch(PATCH_PREDICT, _mock_predict(NORMAL_LABEL, 0.1234)):
            result = analyse(_base_payload())
        # probability should appear in the ML evidence item
        assert "0.1234" in result["evidence"][0]


# ---------------------------------------------------------------------------
# 12. Full end-to-end with real model (skipped if artefact missing)
# ---------------------------------------------------------------------------

from src.inference.v6_inference import DEFAULT_MODEL_PATH

@pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.exists(),
    reason="Model artefact not found — run v6_final_test_evaluation.py first",
)
class TestEndToEnd:

    def test_flat_signal_normal(self):
        result = analyse(_base_payload(p_tpt_samples=_flat(600)))
        assert result["model_prediction"] == NORMAL_LABEL
        assert result["autonomous_action_allowed"] is False

    def test_very_noisy_signal_fi(self):
        result = analyse(_base_payload(p_tpt_samples=_noisy(600, std=800_000.0)))
        assert result["model_prediction"] == FI_LABEL
        assert result["autonomous_action_allowed"] is False

    def test_well_id_in_summary_e2e(self):
        result = analyse(_base_payload(
            p_tpt_samples=_flat(600),
            well_id="WELL-TEST",
        ))
        assert "WELL-TEST" in result["summary"]
