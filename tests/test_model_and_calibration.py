"""Tests for pure-numpy models, calibration, CV metrics, and fairness auditing."""

from __future__ import annotations

import numpy as np

from fur_good.data import generate_synthetic_cohort
from fur_good.model import (
    IsotonicCalibrator,
    LogisticRegressionModel,
    PlattCalibrator,
    PureGBDTModel,
    expected_calibration_error,
    log_loss,
    roc_auc,
    stratified_kfold_indices,
    train_and_evaluate,
)


def test_stratified_kfold_preserves_class_balance_and_partitions() -> None:
    y = np.array([0] * 70 + [1] * 30)
    splits = stratified_kfold_indices(y, n_splits=5, seed=13)
    seen_val = []
    for tr, va in splits:
        assert len(np.intersect1d(tr, va)) == 0
        assert len(tr) + len(va) == len(y)
        assert abs(float(np.mean(y[va])) - 0.30) < 0.05
        seen_val.extend(va.tolist())
    assert sorted(seen_val) == list(range(len(y)))


def test_roc_auc_exact_and_tie_handling() -> None:
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_logreg_and_gbdt_fit_and_beat_prior() -> None:
    ds = generate_synthetic_cohort(n_samples=1200, seed=5)
    X, y = ds["X"], ds["y_long_stay"]
    tr, va = stratified_kfold_indices(y, n_splits=3, seed=5)[0]
    prior = np.full(len(va), float(np.mean(y[tr])))

    lr = LogisticRegressionModel(l2=3.0).fit(X[tr], y[tr])
    gb = PureGBDTModel(n_estimators=40, learning_rate=0.16, seed=5).fit(X[tr], y[tr])

    p_lr = lr.predict_proba(X[va])
    p_gb = gb.predict_proba(X[va])
    assert np.all((p_lr > 0.0) & (p_lr < 1.0))
    assert np.all((p_gb > 0.0) & (p_gb < 1.0))
    assert log_loss(y[va], p_lr) < log_loss(y[va], prior) - 0.08
    assert log_loss(y[va], p_gb) < log_loss(y[va], prior) - 0.06
    assert roc_auc(y[va], p_lr) > 0.78


def test_platt_and_isotonic_calibrators_reduce_miscalibration() -> None:
    rng = np.random.default_rng(21)
    y = rng.integers(0, 2, size=800)
    # Deliberately overconfident probabilities
    raw = np.where(y == 1, rng.uniform(0.55, 0.98, 800), rng.uniform(0.02, 0.45, 800))
    # Bias shift upward
    shifted = np.clip(raw * 0.65 + 0.30, 0.01, 0.99)
    ece_before = expected_calibration_error(y, shifted, n_bins=8)

    platt = PlattCalibrator().fit(shifted[:500], y[:500])
    iso = IsotonicCalibrator().fit(shifted[:500], y[:500])
    p_cal = platt.transform(shifted[500:])
    i_cal = iso.transform(shifted[500:])
    assert expected_calibration_error(y[500:], p_cal, n_bins=8) < ece_before
    assert expected_calibration_error(y[500:], i_cal, n_bins=8) < ece_before


def test_full_cv_pipeline_outputs_metrics_and_fairness_slices() -> None:
    ds = generate_synthetic_cohort(n_samples=1200, seed=42)
    res = train_and_evaluate(ds, n_splits=3, seed=42)
    m = res["metrics"]
    assert m["blend_platt_final"]["log_loss"] < m["dummy_prior"]["log_loss"] - 0.10
    assert m["blend_platt_final"]["roc_auc"] > 0.79
    assert m["blend_platt_final"]["brier"] < m["dummy_prior"]["brier"] - 0.04
    assert m["blend_platt_final"]["ece"] < 0.05
    assert len(res["reliability_bins"]) >= 4
    dims = {row["dimension"] for row in res["fairness_audit"]}
    assert {"Species", "Age Band", "Primary Coat", "Health"}.issubset(dims)


def test_explain_single_returns_sorted_attributions() -> None:
    ds = generate_synthetic_cohort(n_samples=600, seed=9)
    res = train_and_evaluate(ds, n_splits=3, seed=9)
    attrs = res["model"].explain_single(ds["X"][0])
    assert len(attrs) == ds["X"].shape[1]
    mags = [abs(a["prob_impact"]) for a in attrs]
    assert mags == sorted(mags, reverse=True)
