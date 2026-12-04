"""
v6_inference.py
===============
Reusable inference module for the V6 Compact Flow Instability detector.

MODEL
-----
V6 Compact — StandardScaler + LogisticRegression trained on 8 P-TPT
temporal-fluctuation features extracted from 10-minute (600-sample) windows.

Saved artefact: models/3w_v6_compact_final.joblib

IMPORTANT DISCLAIMER
--------------------
The output of this module is an **AI-generated risk signal** intended to
support human situational awareness.  It is NOT:

  - an autonomous safety decision
  - a certified or validated production instrument
  - a substitute for qualified engineering judgement
  - approved for any safety-critical deployment

This model was developed as a hackathon proof-of-concept on the Petrobras
open 3W dataset (8 physical wells, binary NORMAL vs FLOW_INSTABILITY scope).
Performance has NOT been validated on data beyond those 8 wells or on any
live production system.

PUBLIC INTERFACE
----------------
  predict(samples, model_path=DEFAULT_MODEL_PATH)

    samples     : array-like of float, length >= MIN_SAMPLES
    model_path  : path to the .joblib pipeline (default: auto-detected)

    Returns dict:
      {
        "prediction":    "NORMAL" | "FLOW_INSTABILITY",
        "risk_probability": float in [0.0, 1.0],
        "threshold":     0.50,
        "model_version": "V6 Compact",
      }

    Raises InferenceInputError for any invalid input (never silently imputes).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Union

import joblib
import numpy as np

# ---------------------------------------------------------------------------
# Public constants
# ---------------------------------------------------------------------------

MODEL_VERSION  = "V6 Compact"
THRESHOLD      = 0.50
MIN_SAMPLES    = 60          # at least 10 % of a 10-min window (600 s at 1 Hz)
NORMAL_LABEL   = "NORMAL"
FI_LABEL       = "FLOW_INSTABILITY"

#: Default model artefact location, resolved relative to this file's repo root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH: Path = _REPO_ROOT / "models" / "3w_v6_compact_final.joblib"

# Feature names (order matches training)
FEATURE_NAMES: tuple[str, ...] = (
    "P_TPT__dyn_std",
    "P_TPT__dyn_mad",
    "P_TPT__dyn_peak_to_peak",
    "P_TPT__dyn_iqr",
    "P_TPT__dyn_mean_abs_first_diff",
    "P_TPT__dyn_median_abs_first_diff",
    "P_TPT__dyn_std_first_diff",
    "P_TPT__dyn_max_abs_first_diff",
)

# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class InferenceInputError(ValueError):
    """Raised for any invalid input.  Never silently imputed."""


# ---------------------------------------------------------------------------
# Feature computation (identical to V4/V6 training definitions)
# ---------------------------------------------------------------------------

def _compute_features(samples: np.ndarray) -> np.ndarray:
    """
    Compute the 8 V6 features from a 1-D array of valid (non-NaN, finite)
    P-TPT samples.

    Parameters
    ----------
    samples : np.ndarray, shape (n,), dtype float64
        Pre-validated window samples (all finite, n >= MIN_SAMPLES).

    Returns
    -------
    np.ndarray, shape (1, 8), float64
        Feature vector ready for pipeline.predict_proba.
    """
    n = len(samples)

    std_val = float(np.std(samples, ddof=1))                        # 1
    mad_val = float(np.median(np.abs(samples - np.median(samples)))) # 2
    p2p_val = float(np.max(samples) - np.min(samples))              # 3

    if n >= 4:
        iqr_val = float(np.percentile(samples, 75) - np.percentile(samples, 25))
    else:
        iqr_val = float(np.max(samples) - np.min(samples))          # degenerate fallback

    diffs    = np.abs(np.diff(samples))
    mafd_val = float(np.mean(diffs))                                # 5
    mdfd_val = float(np.median(diffs))                              # 6
    sdfd_val = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0  # 7
    maxd_val = float(np.max(diffs))                                 # 8

    return np.array(
        [[std_val, mad_val, p2p_val, iqr_val,
          mafd_val, mdfd_val, sdfd_val, maxd_val]],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Model loader (cached per process)
# ---------------------------------------------------------------------------

_pipeline_cache: dict[str, object] = {}


def _load_pipeline(model_path: Path) -> object:
    """Load and cache the scikit-learn pipeline from *model_path*."""
    key = str(model_path.resolve())
    if key not in _pipeline_cache:
        if not model_path.exists():
            raise FileNotFoundError(
                f"V6 model artefact not found at: {model_path}\n"
                "Run src/v6_final_test_evaluation.py to generate it."
            )
        _pipeline_cache[key] = joblib.load(model_path)
    return _pipeline_cache[key]


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------

def _validate(samples: object) -> np.ndarray:
    """
    Validate and coerce input to a 1-D float64 numpy array.

    Raises InferenceInputError for:
      - empty input
      - non-numeric input
      - NaN or infinite values
      - fewer than MIN_SAMPLES valid samples
    """
    # 1. Reject empty
    if samples is None:
        raise InferenceInputError("Input is None — provide a P-TPT sample array.")

    # 2. Coerce to numpy
    try:
        arr = np.asarray(samples, dtype=np.float64).ravel()
    except (TypeError, ValueError) as exc:
        raise InferenceInputError(
            f"Input could not be converted to a numeric array: {exc}"
        ) from exc

    # 3. Reject empty after coercion
    if arr.size == 0:
        raise InferenceInputError(
            "Input array is empty. Provide at least "
            f"{MIN_SAMPLES} P-TPT samples for a valid prediction."
        )

    # 4. Reject NaN
    n_nan = int(np.isnan(arr).sum())
    if n_nan > 0:
        raise InferenceInputError(
            f"Input contains {n_nan} NaN value(s). "
            "Imputation is not performed — supply clean sensor data."
        )

    # 5. Reject infinite
    n_inf = int(np.isinf(arr).sum())
    if n_inf > 0:
        raise InferenceInputError(
            f"Input contains {n_inf} infinite value(s). "
            "Imputation is not performed — supply clean sensor data."
        )

    # 6. Reject insufficient samples
    if arr.size < MIN_SAMPLES:
        raise InferenceInputError(
            f"Input has only {arr.size} sample(s); "
            f"minimum required is {MIN_SAMPLES}. "
            "Provide a 10-minute window (ideally 600 samples at 1 Hz)."
        )

    return arr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def predict(
    samples: Union[list, np.ndarray],
    model_path: Union[str, Path, None] = None,
) -> dict:
    """
    Classify a 10-minute P-TPT sensor window as NORMAL or FLOW_INSTABILITY.

    Parameters
    ----------
    samples : array-like of float
        Raw 1-Hz P-TPT pressure readings for a single 10-minute window.
        Must contain at least ``MIN_SAMPLES`` (60) finite, non-NaN values.
        No imputation is performed; pass clean data only.

    model_path : str | Path | None, optional
        Path to the ``3w_v6_compact_final.joblib`` pipeline artefact.
        Defaults to ``models/3w_v6_compact_final.joblib`` relative to the
        repository root.

    Returns
    -------
    dict with keys:
        prediction       : "NORMAL" or "FLOW_INSTABILITY"
        risk_probability : float — predicted probability of FLOW_INSTABILITY
        threshold        : 0.50 (fixed; not tuned on the test set)
        model_version    : "V6 Compact"

    Raises
    ------
    InferenceInputError
        If input is invalid (empty, non-numeric, contains NaN/Inf,
        or has fewer than MIN_SAMPLES samples).
    FileNotFoundError
        If the model artefact cannot be found at model_path.

    Notes
    -----
    **AI risk signal — not an autonomous safety decision.**
    This output is intended to support human situational awareness only.
    It has not been validated for production safety deployment.
    See docs/v6_model_card.md for full limitations.
    """
    # Resolve model path
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH

    # Validate input
    arr = _validate(samples)

    # Load pipeline (cached)
    pipeline = _load_pipeline(path)

    # Compute features
    X = _compute_features(arr)

    # Predict
    prob_fi = float(pipeline.predict_proba(X)[0, 1])
    label   = FI_LABEL if prob_fi >= THRESHOLD else NORMAL_LABEL

    return {
        "prediction":       label,
        "risk_probability": round(prob_fi, 6),
        "threshold":        THRESHOLD,
        "model_version":    MODEL_VERSION,
    }


def feature_vector(samples: Union[list, np.ndarray]) -> dict:
    """
    Return the 8 computed feature values for the given window without
    running inference.  Useful for debugging and unit testing.

    Parameters
    ----------
    samples : array-like of float
        Raw P-TPT samples (same validation rules as ``predict``).

    Returns
    -------
    dict mapping each feature name to its computed float value.
    """
    arr = _validate(samples)
    X   = _compute_features(arr)
    return {name: float(X[0, i]) for i, name in enumerate(FEATURE_NAMES)}
