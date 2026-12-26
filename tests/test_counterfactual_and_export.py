"""Tests for counterfactual uplift recommendations, JSON bundle export, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from fur_good.cli import main as cli_main
from fur_good.counterfactual import recommend_uplifts
from fur_good.data import generate_synthetic_cohort
from fur_good.export_browser_model import (
    MAX_BUNDLE_BYTES,
    export_browser_model,
    predict_from_artifact,
)
from fur_good.model import train_and_evaluate


def test_counterfactual_improves_incomplete_high_risk_listing() -> None:
    ds = generate_synthetic_cohort(n_samples=1200, seed=42)
    res = train_and_evaluate(ds, n_splits=3, seed=42)
    sparse_pet = {
        "PetID": "HIGH-1",
        "Type": 1,
        "Name": "",
        "Age": 84,
        "Breed1": 307,
        "Color1": 1,
        "Gender": 1,
        "MaturitySize": 3,
        "FurLength": 1,
        "Vaccinated": 3,
        "Dewormed": 3,
        "Sterilized": 2,
        "Health": 2,
        "Quantity": 1,
        "Fee": 300,
        "State": 41326,
        "PhotoAmt": 0,
        "VideoAmt": 0,
        "shelter_backlog_count": 30,
        "Description": "Urgent dog needs home.",
    }
    report = recommend_uplifts(res["model"], sparse_pet)
    assert report["base_risk"] > 0.55
    assert report["combined_risk"] < report["base_risk"]
    assert report["combined_risk_drop"] > 0.15
    assert len(report["recommendations"]) >= 4
    assert report["fundraising_goal_myr"] > 200
    assert any(item["risk_drop"] > 0 for item in report["recommendations"])


def test_complete_listing_yields_minimal_uplifts() -> None:
    ds = generate_synthetic_cohort(n_samples=900, seed=42)
    res = train_and_evaluate(ds, n_splits=3, seed=42)
    complete_pet = {
        "PetID": "LOW-1",
        "Type": 2,
        "Name": "Oyen",
        "Age": 3,
        "Breed1": 265,
        "Color1": 3,
        "Gender": 1,
        "MaturitySize": 1,
        "FurLength": 1,
        "Vaccinated": 1,
        "Dewormed": 1,
        "Sterilized": 1,
        "Health": 1,
        "Quantity": 1,
        "Fee": 50,
        "State": 41326,
        "PhotoAmt": 6,
        "VideoAmt": 1,
        "shelter_backlog_count": 5,
        "Description": (
            "Gentle and playful indoor tabby kitten, affectionate with kids and calm cats. "
            "Litter trained and vet checkup done, vaccinated, dewormed, sterilized card ready. "
            "Rescued safe in foster care in Selangor. WhatsApp to arrange weekend meetup location."
        ),
    }
    report = recommend_uplifts(res["model"], complete_pet)
    assert len(report["recommendations"]) == 0
    assert report["combined_risk"] == report["base_risk"]
    assert report["fundraising_goal_myr"] == 60


def test_export_bundle_respects_size_budget_and_roundtrips(tmp_path: Path) -> None:
    ds = generate_synthetic_cohort(n_samples=1000, seed=42)
    res = train_and_evaluate(ds, n_splits=3, seed=42)
    out = tmp_path / "adoptability_model.json"
    info = export_browser_model(res, ds, output_path=out)
    assert info["size_bytes"] < MAX_BUNDLE_BYTES
    assert info["quantization_max_abs_diff"] < 1e-4

    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert len(artifact["parity_vectors"]) == 20
    for vec in artifact["parity_vectors"]:
        pred = predict_from_artifact(artifact, vec["input"])
        assert abs(pred["p_calibrated"] - vec["expected_p_calibrated"]) < 1e-9


def test_cli_export_and_score_smoke(tmp_path: Path, capsys) -> None:
    out_model = tmp_path / "model.json"
    rc = cli_main([
        "export",
        "--n-synthetic", "600",
        "--n-splits", "3",
        "--seed", "42",
        "--output", str(out_model),
    ])
    assert rc == 0
    assert out_model.is_file()
    payload = json.loads(capsys.readouterr().out)
    assert payload["export"]["size_bytes"] < MAX_BUNDLE_BYTES

    listing_file = tmp_path / "pet.json"
    listing_file.write_text(
        json.dumps({"Type": 1, "Age": 72, "Color1": 1, "PhotoAmt": 1, "Description": "Shy dog."}),
        encoding="utf-8",
    )
    rc2 = cli_main(["score", "--listing", str(listing_file), "--n-synthetic", "500"])
    assert rc2 == 0
    score_out = json.loads(capsys.readouterr().out)
    assert 0.0 < score_out["base_risk"] < 1.0
