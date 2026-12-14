"""Standalone, retrospective Model 2 evidence for one timestamped sensor stream."""
from __future__ import annotations

import math
from datetime import timedelta

import numpy as np
import pandas as pd

from src.audit_model2_109_vs_9_separability import SENSORS, WINDOW_SIZE, summarize_sensor
from src.audit_model2_quality_policy import states

DURATION = timedelta(seconds=WINDOW_SIZE)


def _interval(start: pd.Timestamp) -> dict:
    return {"start": start.isoformat(), "end_exclusive": (start + DURATION).isoformat()}


def _samples(frame: pd.DataFrame, start: pd.Timestamp, expected_well_id=None) -> pd.DataFrame:
    """Read only the two requested intervals, ignoring unrelated columns and rows."""
    stop = start + DURATION
    mask = (frame.index >= start - DURATION) & (frame.index < stop)
    for field in ("well_id", "filename"):
        if field in frame.columns:
            source = frame.loc[mask, field]
            if source.ndim != 1 or source.nunique(dropna=False) > 1:
                raise ValueError("Provide one well and one source file per call")
            if field == "well_id" and expected_well_id and not source.dropna().empty:
                if str(source.dropna().iloc[0]).strip() != expected_well_id:
                    raise ValueError("Diagnostic well differs from the incident well")
    selected = frame.loc[mask, frame.columns.isin(SENSORS)]
    if selected.index.has_duplicates or selected.columns.has_duplicates:
        raise ValueError("Ambiguous sample timestamps or repeated sensor names")
    grid = pd.date_range(start - DURATION, periods=2 * WINDOW_SIZE, freq="s")
    if not selected.index.isin(grid).all():
        raise ValueError("Expected timestamps aligned to the one-second grid")
    if not grid[WINDOW_SIZE:].isin(selected.index).all():
        raise ValueError("Provide a complete 600-second target index, using NaN for missing readings")
    return selected.reindex(columns=SENSORS).sort_index()


def _values(series: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(series, errors="coerce")
    data = numeric.to_numpy(dtype=float, na_value=np.nan, copy=True)
    data[~np.isfinite(data)] = np.nan
    return data


def _sensor(current: pd.Series, previous: pd.Series | None) -> dict:
    values = _values(current)
    history = _values(previous) if previous is not None else np.full(WINDOW_SIZE, np.nan)
    state, prior = states(np.stack([values, history]))
    summary = summarize_sensor(pd.Series(values))
    ratio = summary.pop("valid_ratio")
    median = float(np.nanmedian(history)) if prior != "UNAVAILABLE" else None
    available = state != "UNAVAILABLE"
    delta = summary["mean"] - median if available and median is not None else None
    if ((available and not all(math.isfinite(v) for v in summary.values()))
            or (median is not None and not math.isfinite(median))
            or (delta is not None and not math.isfinite(delta))):
        raise ValueError("Sensor values exceed numerical limits")
    return {
        "available": available,
        "valid_ratio": ratio,
        "quality_state": state.lower(),
        "current_summary": {k: v if available else None for k, v in summary.items()},
        "historical_available": median is not None,
        "historical_median": median,
        "mean_delta_from_history": delta,
    }


def _consistency(sensors: dict) -> tuple[str, dict]:
    # Compare direction only within the same measurement family. Do not compare units.
    directions = {}
    results = []
    for prefix in ("P-", "T-"):
        group = {}
        for name, item in sensors.items():
            delta = item["mean_delta_from_history"]
            if (name.startswith(prefix) and item["quality_state"] == "varying"
                    and delta is not None and delta != 0):
                group[name] = "up" if delta > 0 else "down"
        if len(group) >= 2:
            directions.update(group)
            results.append(len(set(group.values())) == 1)
    if not results:
        return "insufficient_evidence", directions
    return ("consistent" if all(results) else "mixed"), directions


def diagnose_window(frame: pd.DataFrame, *, window_start: str | pd.Timestamp,
                    input_id: str, expected_well_id: str | None = None,
                    expected_p_tpt=None) -> dict:
    """Describe one completed 600-second window from one well and one source.

    Supply a DatetimeIndex and sensor names as columns. Timestamps may be unordered.
    History is optional and must be the contiguous 600 seconds before window_start.
    Optional incident references check alignment before evidence is returned.
    No labels, persisted models, external I/O or control interfaces are used.
    """
    if not isinstance(frame, pd.DataFrame) or not isinstance(frame.index, pd.DatetimeIndex):
        raise ValueError("Expected a DataFrame with a DatetimeIndex")
    if not isinstance(input_id, str) or not input_id.strip():
        raise ValueError("A nonempty source identifier is required")
    start = pd.Timestamp(window_start)
    if pd.isna(start) or (start.tz is None) != (frame.index.tz is None):
        raise ValueError("Window start must be valid and match the index timezone awareness")
    samples = _samples(frame, start, expected_well_id)
    target = samples.iloc[-WINDOW_SIZE:]
    if expected_p_tpt is not None:
        expected = np.asarray(expected_p_tpt, dtype=float).ravel()
        observed = _values(target["P-TPT"])
        mask = np.isfinite(observed)
        if expected.shape != observed.shape or not np.array_equal(expected[mask], observed[mask]):
            raise ValueError("Diagnostic pressure differs from the incident window")
    history = samples.iloc[:-WINDOW_SIZE]
    complete = len(history) == WINDOW_SIZE
    sensors = {s: _sensor(target[s], history[s] if complete else None) for s in SENSORS}
    consistency, directions = _consistency(sensors)
    reasons, limits = [], []
    varying = compared = 0
    for name, item in sensors.items():
        state = item["quality_state"]
        if state == "varying":
            varying += 1
            compared += int(item["historical_available"])
        else:
            limits.append(f"{name} is {state} in this window.")
        if complete and item["available"] and not item["historical_available"]:
            limits.append(f"{name} has insufficient historical coverage.")
    if varying == 0:
        level = "insufficient"
        reasons.append("No sensor provides meaningful variation.")
    elif varying == 1:
        level = "limited"
        reasons.append("Only one sensor provides meaningful variation.")
    elif compared < 2:
        level = "limited"
        reasons.append("Fewer than two varying sensors have usable history.")
    else:
        level = "sufficient"
        reasons.append(f"{compared} varying sensors have usable history.")
    if not complete:
        limits.append("Historical comparison is unavailable without 600 contiguous preceding seconds.")
    if consistency == "mixed":
        limits.append("Directions differ within a sensor family. This alone does not establish a fault.")
    elif consistency == "insufficient_evidence":
        limits.append("Too few comparable changes within a sensor family.")
    if directions:
        limits.append("Direction agreement does not establish physical consistency or a cause.")
    used = any(v["historical_available"] for v in sensors.values())
    return {
        "model2_type": "diagnostic_evidence",
        "predictive_classification": False,
        "autonomous_action_allowed": False,
        "evidence_level": level,
        "evidence_reasons": reasons,
        "cross_sensor_consistency": consistency,
        "compared_directions": directions,
        "sensor_diagnostics": sensors,
        "limitations": limits,
        "provenance": {
            "input_id": input_id,
            "window": _interval(start),
            "history": _interval(start - DURATION) if used else None,
            "sensors_evaluated": list(SENSORS),
        },
    }
