"""Tests for PetFinder.my schema extraction, text NLP signals, and data loading."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from fur_good.data import find_official_csv, generate_synthetic_cohort, load_petfinder_dataset
from fur_good.schema import (
    FEATURE_NAMES,
    extract_feature_matrix,
    extract_features,
    extract_text_signals,
    has_friendly_name,
)


def test_feature_count_and_finite_values() -> None:
    sample = {
        "Type": 1,
        "Age": 24,
        "Breed1": 307,
        "Color1": 1,
        "Vaccinated": 1,
        "Dewormed": 2,
        "Sterilized": 3,
        "Health": 1,
        "Quantity": 1,
        "Fee": 50,
        "PhotoAmt": 4,
        "VideoAmt": 1,
        "Name": "Kopi",
        "Description": (
            "Gentle friendly dog good with kids. Vaccinated and house trained. WhatsApp KL."
        ),
        "shelter_backlog_count": 12,
    }
    vec = extract_features(sample)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))
    assert vec[FEATURE_NAMES.index("is_black_coat")] == 1.0
    assert vec[FEATURE_NAMES.index("vaccinated_yes")] == 1.0
    assert vec[FEATURE_NAMES.index("has_multi_photos")] == 1.0
    assert vec[FEATURE_NAMES.index("has_video")] == 1.0
    assert vec[FEATURE_NAMES.index("has_name")] == 1.0


def test_missing_and_extreme_values_are_sanitized() -> None:
    dirty = {
        "Type": "bad",
        "Age": "9999",
        "Fee": "-50",
        "PhotoAmt": float("nan"),
        "VideoAmt": float("inf"),
        "Name": "   ",
        "Description": None,
        "Health": 99,
        "shelter_backlog_count": "",
    }
    vec = extract_features(dirty)
    assert vec.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(vec))
    assert math.isclose(vec[FEATURE_NAMES.index("age_log")], math.log1p(240.0), rel_tol=1e-9)
    assert vec[FEATURE_NAMES.index("fee_log")] == 0.0
    assert vec[FEATURE_NAMES.index("has_name")] == 0.0


def test_has_friendly_name_filters_stray_placeholders() -> None:
    for bad in ("", "  ", "No Name", "unnamed", "Stray", "cat", "N/A", "-"):
        assert not has_friendly_name(bad), f"Expected placeholder rejected: {bad!r}"
    for good in ("Oyen", "Kopi", "Luna", "Bobi Jr"):
        assert has_friendly_name(good), f"Expected real name accepted: {good!r}"


def test_text_signals_detect_buckets_and_sentiment() -> None:
    sparse = extract_text_signals("Urgent sick injured stray.")
    rich = extract_text_signals(
        "Gentle and playful indoor cat good with kids. Litter trained, vaccinated, "
        "rescued from market. WhatsApp Selangor for meetup."
    )
    assert rich["desc_specificity"] == 1.0
    assert rich["desc_sentiment"] > 0.0
    assert sparse["desc_specificity"] < 0.35
    assert sparse["desc_sentiment"] < 0.0


def test_synthetic_cohort_reproducible_and_matches_priors() -> None:
    c1 = generate_synthetic_cohort(n_samples=600, seed=7)
    c2 = generate_synthetic_cohort(n_samples=600, seed=7)
    assert c1["source"] == "synthetic_offline_validation"
    assert c1["X"].shape == (600, len(FEATURE_NAMES))
    assert np.array_equal(c1["X"], c2["X"])
    assert np.array_equal(c1["y_long_stay"], c2["y_long_stay"])
    # Published class 4 prior is ~27.99%.
    long_stay_rate = float(np.mean(c1["y_long_stay"]))
    assert 0.24 <= long_stay_rate <= 0.32


def test_official_csv_loader_detects_and_parses(tmp_path: Path) -> None:
    csv_path = tmp_path / "train.csv"
    headers = [
        "PetID", "Type", "Name", "Age", "Breed1", "Breed2", "Gender", "Color1",
        "MaturitySize", "FurLength", "Vaccinated", "Dewormed", "Sterilized",
        "Health", "Quantity", "Fee", "State", "RescuerID", "VideoAmt", "PhotoAmt",
        "Description", "AdoptionSpeed",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(headers)
        for i in range(60):
            w.writerow([
                f"ID-{i}", 1 if i % 2 == 0 else 2, "Milo", 3 + i, 307, 0, 1, 1 if i % 3 == 0 else 3,
                2, 1, 1, 1, 2, 1, 1, 0, 41326, f"R{i % 5}", 0, 3,
                "Friendly healthy pet good with kids.", 4 if i % 4 == 0 else 2,
            ])

    assert find_official_csv([tmp_path]) == csv_path
    loaded = load_petfinder_dataset(data_dir=tmp_path)
    assert loaded["source"] == "official_kaggle_csv"
    assert loaded["X"].shape == (60, len(FEATURE_NAMES))
    assert loaded["listings"][0]["shelter_backlog_count"] == 12.0


def test_empty_matrix_returns_zero_rows() -> None:
    empty = extract_feature_matrix([])
    assert empty.shape == (0, len(FEATURE_NAMES))


def test_missing_data_dir_falls_back_to_synthetic(tmp_path: Path) -> None:
    loaded = load_petfinder_dataset(data_dir=tmp_path / "nonexistent", n_synthetic=120, seed=11)
    assert loaded["source"] == "synthetic_offline_validation"
    assert len(loaded["listings"]) == 120
