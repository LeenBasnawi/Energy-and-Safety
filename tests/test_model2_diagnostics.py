"""Standalone Model 2 contract and temporal isolation."""
import json
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.model2_diagnostics import diagnose_window

T = pd.Timestamp("2025-01-01T12:00:00Z")
NAMES = ["P-TPT", "P-PDG", "T-TPT", "P-MON-CKP", "T-JUS-CKP"]


@pytest.fixture
def stream():
    index = pd.date_range(T - timedelta(minutes=10), periods=1200, freq="s")
    return pd.DataFrame({s: np.arange(1200, dtype=float) + i for i, s in enumerate(NAMES)},
                        index=index)


def run(frame):
    result = diagnose_window(frame, window_start=T, input_id="record-01")
    assert result["model2_type"] == "diagnostic_evidence"
    assert result["autonomous_action_allowed"] is False
    assert result["predictive_classification"] is False
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    return result


def test_healthy_history_and_summaries(stream):
    before = stream.copy()
    r = run(stream)
    pd.testing.assert_frame_equal(before, stream)
    assert r["evidence_level"] == "sufficient"
    assert r["cross_sensor_consistency"] == "consistent"
    assert r["provenance"]["history"]["end_exclusive"] == T.isoformat()
    assert r["provenance"]["window"]["end_exclusive"] == (T + timedelta(minutes=10)).isoformat()
    assert r["provenance"]["input_id"] == "record-01"
    for i, name in enumerate(NAMES):
        item = r["sensor_diagnostics"][name]
        assert item["quality_state"] == "varying"
        assert item["valid_ratio"] == 1
        assert item["historical_median"] == 299.5+i
        assert item["mean_delta_from_history"] == 600
        assert item["current_summary"] == pytest.approx(dict(
            mean=899.5+i, std=np.std(np.arange(600)), range=599, iqr=299.5,
            slope=1, first_diff_mean=1, first_diff_std=0))


def test_absent_channel(stream):
    r = run(stream.drop(columns="P-PDG"))
    item = r["sensor_diagnostics"]["P-PDG"]
    assert item["available"] is False and item["quality_state"] == "unavailable"
    assert item["valid_ratio"] == 0 and set(item["current_summary"].values()) == {None}
    assert any("P-PDG is unavailable" in text for text in r["limitations"])


def test_one_varying(stream):
    r = run(stream[["P-TPT"]])
    assert r["evidence_level"] == "limited"
    assert r["cross_sensor_consistency"] == "insufficient_evidence"
    assert "Only one" in r["evidence_reasons"][0]


def test_fixed_and_near_fixed_are_flags(stream):
    stream["P-PDG"] = 0.
    stream["T-TPT"] = 10 + np.linspace(0, 1e-7, len(stream))
    r = run(stream)
    for s in ("P-PDG","T-TPT"):
        assert r["sensor_diagnostics"][s]["quality_state"] == "constant"
        assert s not in r["compared_directions"]
    assert r["sensor_diagnostics"]["P-PDG"]["current_summary"]["mean"] == 0


@pytest.mark.parametrize("value", [0., np.nan, np.inf])
def test_no_varying(stream, value):
    stream.iloc[:] = value
    r = run(stream)
    assert r["evidence_level"] == "insufficient"
    assert r["cross_sensor_consistency"] == "insufficient_evidence"


def test_missing_history(stream):
    for frame in (stream.iloc[600:], stream.drop(stream.index[123])):
        r = run(frame)
        assert r["provenance"]["history"] is None
        assert r["evidence_level"] == "limited"
        for item in r["sensor_diagnostics"].values():
            assert item["historical_available"] is False
            assert item["historical_median"] is item["mean_delta_from_history"] is None


def test_coverage_boundaries(stream):
    stream.iloc[600:720, 0] = np.inf
    stream.iloc[600:721, 1] = np.nan
    stream.iloc[:121, 2] = np.nan
    stream.iloc[:120, 3] = np.nan
    sensors = run(stream)["sensor_diagnostics"]
    assert sensors["P-TPT"]["available"] and sensors["P-TPT"]["valid_ratio"] == .8
    assert not sensors["P-PDG"]["available"]
    assert sensors["P-PDG"]["historical_available"]
    assert sensors["P-PDG"]["mean_delta_from_history"] is None
    assert not sensors["T-TPT"]["historical_available"]
    assert sensors["P-MON-CKP"]["historical_available"]


def test_future_earlier_samples_and_labels_ignored(stream):
    original = run(stream)
    stream["class"] = 109
    stream["raw_label"] = "HYDRATE"
    stream["autonomous_action_allowed"] = True
    stream.loc[T+timedelta(seconds=600)] = 999999
    stream.loc[T-timedelta(seconds=601)] = -999999
    assert run(stream.iloc[::-1]) == original


def test_history_not_affected_by_target(stream):
    stream.iloc[600:, 0] = -np.arange(600)
    r = run(stream)
    assert r["sensor_diagnostics"]["P-TPT"]["historical_median"] == 299.5
    assert r["cross_sensor_consistency"] == "mixed"
    assert r["compared_directions"]["P-TPT"] == "down"


def test_different_sensor_families(stream):
    r = run(stream[["P-TPT", "T-TPT"]])
    assert r["cross_sensor_consistency"] == "insufficient_evidence"


def test_no_event_or_control_output_and_stable_schema(stream):
    for frame in (stream, stream.iloc[600:, :0]):
        r = run(frame)
        assert set(r) == {"model2_type", "predictive_classification", "autonomous_action_allowed",
                          "evidence_level", "evidence_reasons", "cross_sensor_consistency",
                          "compared_directions", "sensor_diagnostics", "limitations", "provenance"}
        assert list(r["sensor_diagnostics"]) == r["provenance"]["sensors_evaluated"] == NAMES
        for item in r["sensor_diagnostics"].values():
            assert set(item) == {"available","valid_ratio","quality_state","current_summary",
                                 "historical_available","historical_median","mean_delta_from_history"}
        for term in ["hydrate","flow_instability","shutdown","startup","isolation","evacuation",
                     "setpoint","plc","dcs","scada","command","prediction"]:
            assert term not in json.dumps(r).lower()


def test_bad_indices_and_mixed_sources_rejected(stream):
    with pytest.raises(ValueError):
        run(stream.iloc[:-1])
    with pytest.raises(ValueError):
        run(pd.concat([stream, stream.iloc[:1]]))
    with pytest.raises(ValueError):
        run(stream.reset_index())
    with pytest.raises(ValueError):
        run(stream.assign(well_id=["A"]*600+["B"]*600))
