"""
test_v6_inference.py
====================
Pytest test suite for src/inference/v6_inference.py.

Covers:
  - Input validation (empty, None, non-numeric, NaN, Inf, too few samples)
  - Feature computation correctness against hand-computed values
  - predict() output contract (keys, types, value ranges)
  - Prediction direction (high-fluctuation → FI, flat signal → NORMAL)
  - feature_vector() helper
  - Threshold boundary behaviour
  - Model artefact not-found error
"""
from __future__ import annotations

import math
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.inference.v6_inference import (
    DEFAULT_MODEL_PATH,
    FEATURE_NAMES,
    FI_LABEL,
    MIN_SAMPLES,
    MODEL_VERSION,
    NORMAL_LABEL,
    THRESHOLD,
    InferenceInputError,
    _compute_features,
    _validate,
    feature_vector,
    predict,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

RNG = np.random.default_rng(42)

def _flat_signal(n: int = 600, value: float = 1e7) -> np.ndarray:
    """Perfectly flat signal — zero fluctuation."""
    return np.full(n, value, dtype=np.float64)


def _noisy_signal(n: int = 600, std: float = 100_000.0) -> np.ndarray:
    """High-fluctuation signal — clearly FI-like."""
    return RNG.normal(loc=1e7, scale=std, size=n)


def _minimal_signal(n: int = MIN_SAMPLES) -> np.ndarray:
    """Exactly the minimum number of samples."""
    return RNG.normal(loc=1e7, scale=50_000.0, size=n)


# ---------------------------------------------------------------------------
# 1. Input validation — InferenceInputError cases
# ---------------------------------------------------------------------------

class TestValidation:

    def test_none_input(self):
        with pytest.raises(InferenceInputError, match="None"):
            _validate(None)

    def test_empty_list(self):
        with pytest.raises(InferenceInputError, match="empty"):
            _validate([])

    def test_empty_ndarray(self):
        with pytest.raises(InferenceInputError, match="empty"):
            _validate(np.array([]))

    def test_non_numeric_strings(self):
        with pytest.raises(InferenceInputError, match="numeric"):
            _validate(["a", "b", "c"] * 200)

    def test_non_numeric_mixed(self):
        with pytest.raises(InferenceInputError, match="numeric"):
            _validate([1.0, "bad", 3.0] * 200)

    def test_nan_single(self):
        arr = _flat_signal(600)
        arr[300] = np.nan
        with pytest.raises(InferenceInputError, match="NaN"):
            _validate(arr)

    def test_nan_multiple(self):
        arr = _flat_signal(600)
        arr[[10, 20, 30]] = np.nan
        with pytest.raises(InferenceInputError, match="NaN"):
            _validate(arr)

    def test_inf_positive(self):
        arr = _flat_signal(600)
        arr[0] = np.inf
        with pytest.raises(InferenceInputError, match="infinite"):
            _validate(arr)

    def test_inf_negative(self):
        arr = _flat_signal(600)
        arr[0] = -np.inf
        with pytest.raises(InferenceInputError, match="infinite"):
            _validate(arr)

    def test_too_few_samples_zero(self):
        with pytest.raises(InferenceInputError, match="empty"):
            _validate(np.array([]))

    def test_too_few_samples_below_min(self):
        with pytest.raises(InferenceInputError, match="minimum"):
            _validate(np.ones(MIN_SAMPLES - 1))

    def test_exactly_min_samples_passes(self):
        arr = _minimal_signal(MIN_SAMPLES)
        result = _validate(arr)
        assert result.shape == (MIN_SAMPLES,)

    def test_full_window_passes(self):
        arr = _flat_signal(600)
        result = _validate(arr)
        assert result.shape == (600,)

    def test_list_input_coerced(self):
        lst = [float(i) for i in range(MIN_SAMPLES, MIN_SAMPLES + 100)]
        result = _validate(lst)
        assert isinstance(result, np.ndarray)
        assert result.dtype == np.float64

    def test_2d_input_flattened(self):
        arr_2d = np.ones((60, 10), dtype=float)
        result = _validate(arr_2d)
        assert result.ndim == 1
        assert result.shape == (600,)


# ---------------------------------------------------------------------------
# 2. Feature computation correctness
# ---------------------------------------------------------------------------

class TestFeatureComputation:

    def test_flat_signal_zero_std(self):
        """Perfectly flat signal → std=0, mad=0, p2p=0, iqr=0, all diffs=0."""
        arr = _flat_signal(600, value=5e6)
        X = _compute_features(arr)
        assert X.shape == (1, 8)
        # std, mad, p2p, iqr, mean_diff, median_diff, std_diff, max_diff all 0
        np.testing.assert_allclose(X[0], np.zeros(8), atol=1e-6)

    def test_feature_count(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        assert X.shape == (1, 8)

    def test_feature_names_count(self):
        assert len(FEATURE_NAMES) == 8

    def test_all_non_negative_for_noisy(self):
        """All 8 features must be >= 0 for any valid signal (they are all measures
        of dispersion or absolute change)."""
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        # std, mad, p2p, iqr, mean|diff|, median|diff|, std|diff|, max|diff| are >= 0
        assert np.all(X >= -1e-10), f"Negative feature(s): {X}"

    def test_std_matches_numpy(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected_std = np.std(arr, ddof=1)
        assert abs(X[0, 0] - expected_std) < 1e-6

    def test_mad_matches_manual(self):
        arr = _noisy_signal(300)
        X = _compute_features(arr)
        expected_mad = np.median(np.abs(arr - np.median(arr)))
        assert abs(X[0, 1] - expected_mad) < 1e-6

    def test_peak_to_peak_matches_manual(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = arr.max() - arr.min()
        assert abs(X[0, 2] - expected) < 1e-6

    def test_iqr_matches_manual(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = np.percentile(arr, 75) - np.percentile(arr, 25)
        assert abs(X[0, 3] - expected) < 1e-6

    def test_mean_abs_first_diff(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = np.mean(np.abs(np.diff(arr)))
        assert abs(X[0, 4] - expected) < 1e-6

    def test_median_abs_first_diff(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = np.median(np.abs(np.diff(arr)))
        assert abs(X[0, 5] - expected) < 1e-6

    def test_std_first_diff(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = np.std(np.abs(np.diff(arr)), ddof=1)
        assert abs(X[0, 6] - expected) < 1e-6

    def test_max_abs_first_diff(self):
        arr = _noisy_signal(600)
        X = _compute_features(arr)
        expected = np.max(np.abs(np.diff(arr)))
        assert abs(X[0, 7] - expected) < 1e-6

    def test_high_fluctuation_larger_than_flat(self):
        """Every feature for a high-fluctuation signal must exceed the flat signal."""
        flat  = _flat_signal(600)
        noisy = _noisy_signal(600, std=200_000.0)
        X_flat  = _compute_features(flat)
        X_noisy = _compute_features(noisy)
        # All 8 features must be strictly larger for the noisy signal
        assert np.all(X_noisy > X_flat + 1e-6), (
            f"Expected noisy > flat for all features.\n"
            f"noisy: {X_noisy}\nflat: {X_flat}"
        )

    def test_minimal_samples_computes(self):
        arr = _minimal_signal(MIN_SAMPLES)
        X = _compute_features(arr)
        assert X.shape == (1, 8)
        assert np.all(np.isfinite(X))


# ---------------------------------------------------------------------------
# 3. feature_vector() helper
# ---------------------------------------------------------------------------

class TestFeatureVector:

    def test_returns_dict_with_all_names(self):
        arr = _noisy_signal(600)
        fv = feature_vector(arr)
        assert isinstance(fv, dict)
        assert set(fv.keys()) == set(FEATURE_NAMES)

    def test_values_match_compute_features(self):
        arr = _noisy_signal(600)
        fv = feature_vector(arr)
        X  = _compute_features(arr)
        for i, name in enumerate(FEATURE_NAMES):
            assert abs(fv[name] - X[0, i]) < 1e-10

    def test_validation_applied(self):
        with pytest.raises(InferenceInputError):
            feature_vector([])


# ---------------------------------------------------------------------------
# 4. predict() — output contract
# ---------------------------------------------------------------------------

class TestPredictOutputContract:
    """Tests that use the real model artefact (skipped if artefact missing)."""

    pytestmark = pytest.mark.skipif(
        not DEFAULT_MODEL_PATH.exists(),
        reason="Model artefact not found — run v6_final_test_evaluation.py first",
    )

    def test_returns_dict(self):
        result = predict(_noisy_signal(600))
        assert isinstance(result, dict)

    def test_required_keys(self):
        result = predict(_noisy_signal(600))
        assert set(result.keys()) == {
            "prediction", "risk_probability", "threshold", "model_version"
        }

    def test_prediction_is_valid_label(self):
        result = predict(_noisy_signal(600))
        assert result["prediction"] in (NORMAL_LABEL, FI_LABEL)

    def test_risk_probability_in_unit_interval(self):
        result = predict(_noisy_signal(600))
        p = result["risk_probability"]
        assert 0.0 <= p <= 1.0

    def test_threshold_value(self):
        result = predict(_noisy_signal(600))
        assert result["threshold"] == THRESHOLD

    def test_model_version(self):
        result = predict(_noisy_signal(600))
        assert result["model_version"] == MODEL_VERSION

    def test_prediction_consistent_with_probability(self):
        """label must match threshold applied to risk_probability."""
        for arr in [_flat_signal(600), _noisy_signal(600)]:
            result = predict(arr)
            if result["risk_probability"] >= THRESHOLD:
                assert result["prediction"] == FI_LABEL
            else:
                assert result["prediction"] == NORMAL_LABEL

    def test_flat_signal_predicts_normal(self):
        """A perfectly flat pressure signal has zero fluctuation — must be NORMAL."""
        result = predict(_flat_signal(600))
        assert result["prediction"] == NORMAL_LABEL
        assert result["risk_probability"] < THRESHOLD

    def test_very_high_fluctuation_predicts_fi(self):
        """Signal with std >> training FI std should score high FI probability."""
        result = predict(_noisy_signal(600, std=500_000.0))
        assert result["prediction"] == FI_LABEL
        assert result["risk_probability"] >= THRESHOLD

    def test_list_input_accepted(self):
        lst = _flat_signal(600).tolist()
        result = predict(lst)
        assert result["prediction"] == NORMAL_LABEL

    def test_minimal_samples_accepted(self):
        result = predict(_minimal_signal(MIN_SAMPLES))
        assert result["prediction"] in (NORMAL_LABEL, FI_LABEL)

    def test_risk_probability_is_float(self):
        result = predict(_flat_signal(600))
        assert isinstance(result["risk_probability"], float)

    def test_risk_probability_rounded_to_6dp(self):
        result = predict(_flat_signal(600))
        p = result["risk_probability"]
        # 6 decimal places max
        assert p == round(p, 6)


# ---------------------------------------------------------------------------
# 5. predict() — validation errors propagated
# ---------------------------------------------------------------------------

class TestPredictValidationPropagated:
    """These do not require the model artefact."""

    def test_none_raises(self):
        with pytest.raises(InferenceInputError):
            predict(None)

    def test_empty_raises(self):
        with pytest.raises(InferenceInputError):
            predict([])

    def test_nan_raises(self):
        arr = _flat_signal(600)
        arr[0] = np.nan
        with pytest.raises(InferenceInputError):
            predict(arr)

    def test_inf_raises(self):
        arr = _flat_signal(600)
        arr[0] = np.inf
        with pytest.raises(InferenceInputError):
            predict(arr)

    def test_too_few_raises(self):
        with pytest.raises(InferenceInputError):
            predict(np.ones(MIN_SAMPLES - 1))

    def test_non_numeric_raises(self):
        with pytest.raises(InferenceInputError):
            predict(["pressure", "value"] * 300)


# ---------------------------------------------------------------------------
# 6. Missing model artefact
# ---------------------------------------------------------------------------

class TestMissingModel:

    def test_missing_artefact_raises_file_not_found(self, tmp_path):
        arr = _flat_signal(600)
        with pytest.raises(FileNotFoundError, match="not found"):
            predict(arr, model_path=tmp_path / "nonexistent.joblib")


# ---------------------------------------------------------------------------
# 7. Threshold boundary
# ---------------------------------------------------------------------------

class TestThresholdBoundary:
    """Mock the pipeline to test exact threshold boundary behaviour."""

    def _mock_pipeline(self, prob: float):
        pipe = MagicMock()
        pipe.predict_proba.return_value = np.array([[1 - prob, prob]])
        return pipe

    def test_exactly_at_threshold_is_fi(self):
        with patch("src.inference.v6_inference._load_pipeline",
                   return_value=self._mock_pipeline(THRESHOLD)):
            result = predict(_flat_signal(600))
        assert result["prediction"] == FI_LABEL

    def test_just_below_threshold_is_normal(self):
        prob = THRESHOLD - 1e-7
        with patch("src.inference.v6_inference._load_pipeline",
                   return_value=self._mock_pipeline(prob)):
            result = predict(_flat_signal(600))
        assert result["prediction"] == NORMAL_LABEL

    def test_just_above_threshold_is_fi(self):
        prob = THRESHOLD + 1e-7
        with patch("src.inference.v6_inference._load_pipeline",
                   return_value=self._mock_pipeline(prob)):
            result = predict(_flat_signal(600))
        assert result["prediction"] == FI_LABEL

    def test_zero_probability_is_normal(self):
        with patch("src.inference.v6_inference._load_pipeline",
                   return_value=self._mock_pipeline(0.0)):
            result = predict(_flat_signal(600))
        assert result["prediction"] == NORMAL_LABEL
        assert result["risk_probability"] == 0.0

    def test_one_probability_is_fi(self):
        with patch("src.inference.v6_inference._load_pipeline",
                   return_value=self._mock_pipeline(1.0)):
            result = predict(_flat_signal(600))
        assert result["prediction"] == FI_LABEL
        assert result["risk_probability"] == 1.0
