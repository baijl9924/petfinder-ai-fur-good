"""Zero-cost compiler exporting trained model & parity vectors into compact JSON (< 35 KB)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from fur_good.counterfactual import COUNTERFACTUAL_CATALOG
from fur_good.schema import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    get_nlp_config,
)

MAX_BUNDLE_BYTES = 35 * 1024


def _round_num(value: float, digits: int = 6) -> float:
    rounded = round(float(value), digits)
    return 0.0 if rounded == -0.0 else rounded


def _round_tree(node: list[Any] | float, digits: int = 6) -> list[Any] | float:
    if not isinstance(node, list):
        return _round_num(node, digits)
    return [
        int(node[0]),
        _round_num(node[1], 6),
        _round_tree(node[2], digits),
        _round_tree(node[3], digits),
    ]


def _sigmoid_scalar(z: float) -> float:
    if z > 30.0:
        z = 30.0
    elif z < -30.0:
        z = -30.0
    return 1.0 / (1.0 + math.exp(-z))


def _logit_scalar(p: float) -> float:
    c = 1e-6 if p < 1e-6 else (1.0 - 1e-6 if p > 1.0 - 1e-6 else p)
    return math.log(c / (1.0 - c))


def _eval_tree_scalar(node: list[Any] | float, x: list[float]) -> float:
    cur: Any = node
    while isinstance(cur, list):
        cur = cur[2] if x[cur[0]] <= cur[1] else cur[3]
    return float(cur)


def extract_features_from_artifact(
    artifact: dict[str, Any], listing: dict[str, Any]
) -> list[float]:
    """Reference feature extraction reading NLP vocab directly from compiled JSON."""
    nlp = artifact["nlp"]
    buckets: dict[str, list[str]] = nlp["specificity_buckets"]
    pos_words = set(nlp["positive_words"])
    neg_words = set(nlp["negative_words"])
    mixed_ids = set(nlp["mixed_breed_ids"])
    unnamed = set(nlp["unnamed_tokens"])

    def safe_float(val: Any, default: float = 0.0) -> float:
        if val is None or val == "":
            return default
        try:
            num = float(val)
        except (TypeError, ValueError):
            return default
        return num if math.isfinite(num) else default

    def safe_int(val: Any, default: int = 0) -> int:
        return int(round(safe_float(val, float(default))))

    def clip(v: float, lo: float, hi: float) -> float:
        return lo if v < lo else (hi if v > hi else v)

    pet_type = safe_int(listing.get("Type", 1), 1)
    age = clip(safe_float(listing.get("Age", 6), 6.0), 0.0, 240.0)
    breed1 = safe_int(listing.get("Breed1", 307), 307)
    breed2 = safe_int(listing.get("Breed2", 0), 0)
    color1 = safe_int(listing.get("Color1", 2), 2)
    gender = safe_int(listing.get("Gender", 1), 1)
    maturity = safe_int(listing.get("MaturitySize", 2), 2)
    fur = safe_int(listing.get("FurLength", 1), 1)
    vaccinated = safe_int(listing.get("Vaccinated", 3), 3)
    dewormed = safe_int(listing.get("Dewormed", 3), 3)
    sterilized = safe_int(listing.get("Sterilized", 3), 3)
    health = safe_int(listing.get("Health", 1), 1)
    quantity = clip(safe_float(listing.get("Quantity", 1), 1.0), 1.0, 30.0)
    fee = clip(safe_float(listing.get("Fee", 0), 0.0), 0.0, 2000.0)
    photo_amt = clip(safe_float(listing.get("PhotoAmt", 1), 1.0), 0.0, 30.0)
    video_amt = clip(safe_float(listing.get("VideoAmt", 0), 0.0), 0.0, 10.0)
    backlog = clip(safe_float(listing.get("shelter_backlog_count", 5), 5.0), 0.0, 200.0)

    health_risk = {1: 0.0, 0: 0.5, 2: 1.0, 3: 2.0}.get(health, 0.5)

    name_norm = re.sub(r"\s+", " ", str(listing.get("Name", "") or "").strip().lower())
    valid_name = (
        name_norm not in unnamed
        and len(name_norm) >= 2
        and any(c.isalpha() for c in name_norm)
    )
    has_name = 1.0 if valid_name else 0.0

    desc_norm = re.sub(r"\s+", " ", str(listing.get("Description", "") or "").strip().lower())
    tokens = re.findall(r"[a-z]+", desc_norm)
    tok_set = set(tokens)
    hits = 0
    for kws in buckets.values():
        if any((kw in desc_norm) if " " in kw else (kw in tok_set) for kw in kws):
            hits += 1
    specificity = hits / float(len(buckets)) if buckets else 0.0
    pos_hits = sum(1 for t in tokens if t in pos_words)
    neg_hits = sum(1 for t in tokens if t in neg_words)
    sentiment = (pos_hits - neg_hits) / (pos_hits + neg_hits + 2.0)

    return [
        1.0 if pet_type == 2 else 0.0,
        math.log1p(age),
        1.0 if age >= 60.0 else 0.0,
        1.0 if (breed1 in mixed_ids or breed2 > 0) else 0.0,
        1.0 if color1 == 1 else 0.0,
        1.0 if gender == 2 else 0.0,
        1.0 if maturity >= 3 else 0.0,
        1.0 if fur == 3 else 0.0,
        1.0 if vaccinated == 1 else 0.0,
        1.0 if vaccinated == 3 else 0.0,
        1.0 if dewormed == 1 else 0.0,
        1.0 if sterilized == 1 else 0.0,
        health_risk,
        1.0 if quantity > 1.0 else 0.0,
        math.log1p(fee),
        1.0 if fee >= 200.0 else 0.0,
        math.log1p(photo_amt),
        1.0 if photo_amt >= 3.0 else 0.0,
        1.0 if video_amt >= 1.0 else 0.0,
        has_name,
        math.log1p(min(len(tokens), 400)),
        specificity,
        sentiment,
        math.log1p(backlog),
    ]


def predict_from_artifact(artifact: dict[str, Any], listing: dict[str, Any]) -> dict[str, float]:
    """Run exact compiled-JSON inference matching docs/inference.js step for step."""
    x = extract_features_from_artifact(artifact, listing)
    lr = artifact["logreg"]
    z_sum = float(lr["bias"])
    for idx, val in enumerate(x):
        z_sum += (
            (val - float(lr["means"][idx])) / float(lr["stds"][idx])
        ) * float(lr["weights"][idx])
    p_lr = _sigmoid_scalar(z_sum)

    gb = artifact["gbdt"]
    raw_gb = float(gb["base_score"])
    lrate = float(gb["learning_rate"])
    for tree in gb["trees"]:
        raw_gb += lrate * _eval_tree_scalar(tree, x)
    p_gb = _sigmoid_scalar(raw_gb)

    alpha = float(artifact["alpha_gbdt"])
    p_blend = alpha * p_gb + (1.0 - alpha) * p_lr
    platt = artifact["platt"]
    p_cal = _sigmoid_scalar(float(platt["a"]) * _logit_scalar(p_blend) + float(platt["b"]))
    return {"p_logreg": p_lr, "p_gbdt": p_gb, "p_blend": p_blend, "p_calibrated": p_cal}


def build_sample_shelter_batch() -> list[dict[str, Any]]:
    """Curated 12-pet Malaysian shelter demo queue (includes 1 intentional duplicate pair)."""
    return [
        {
            "PetID": "PF-101", "Name": "", "Type": 1, "Age": 96, "Breed1": 307, "Breed2": 0,
            "Gender": 1, "Color1": 1, "MaturitySize": 3, "FurLength": 1,
            "Vaccinated": 3, "Dewormed": 3, "Sterilized": 2, "Health": 2,
            "Quantity": 1, "Fee": 250, "State": 41326, "PhotoAmt": 1, "VideoAmt": 0,
            "shelter_backlog_count": 32,
            "Description": (
                "Urgent older black dog rescued near market, recovering from minor injury."
            ),
        },
        {
            "PetID": "PF-102", "Name": "Kopi", "Type": 1, "Age": 72, "Breed1": 307, "Breed2": 0,
            "Gender": 2, "Color1": 1, "MaturitySize": 2, "FurLength": 1,
            "Vaccinated": 2, "Dewormed": 1, "Sterilized": 2, "Health": 1,
            "Quantity": 1, "Fee": 0, "State": 41401, "PhotoAmt": 1, "VideoAmt": 0,
            "shelter_backlog_count": 24,
            "Description": "Shy dog looking for home.",
        },
        {
            "PetID": "PF-103", "Name": "Oyen", "Type": 2, "Age": 3, "Breed1": 265, "Breed2": 0,
            "Gender": 1, "Color1": 3, "MaturitySize": 1, "FurLength": 1,
            "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "Health": 1,
            "Quantity": 1, "Fee": 50, "State": 41326, "PhotoAmt": 6, "VideoAmt": 1,
            "shelter_backlog_count": 8,
            "Description": (
                "Gentle and playful tabby kitten, affectionate with kids and calm cats. "
                "Litter trained and vet checkup completed, vaccinated and sterilized. "
                "Rescued safe in foster care. WhatsApp for weekend meetup in Selangor."
            ),
        },
        {
            "PetID": "PF-104", "Name": "Shadow", "Type": 2, "Age": 84, "Breed1": 266, "Breed2": 0,
            "Gender": 1, "Color1": 1, "MaturitySize": 2, "FurLength": 1,
            "Vaccinated": 3, "Dewormed": 3, "Sterilized": 3, "Health": 3,
            "Quantity": 1, "Fee": 0, "State": 41327, "PhotoAmt": 1, "VideoAmt": 0,
            "shelter_backlog_count": 28,
            "Description": (
                "Urgent senior black cat with injured hind leg needs immediate medical sponsorship."
            ),
        },
        {
            "PetID": "PF-105", "Name": "Mimi & Ciko", "Type": 2, "Age": 4, "Breed1": 266,
            "Breed2": 0,
            "Gender": 3, "Color1": 2, "MaturitySize": 1, "FurLength": 2,
            "Vaccinated": 2, "Dewormed": 1, "Sterilized": 2, "Health": 1,
            "Quantity": 2, "Fee": 100, "State": 41401, "PhotoAmt": 2, "VideoAmt": 0,
            "shelter_backlog_count": 16,
            "Description": "Two playful bonded siblings rescued from highway shoulder.",
        },
        {
            "PetID": "PF-106", "Name": "Luna", "Type": 1, "Age": 5, "Breed1": 109, "Breed2": 0,
            "Gender": 2, "Color1": 3, "MaturitySize": 3, "FurLength": 3,
            "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "Health": 1,
            "Quantity": 1, "Fee": 100, "State": 41326, "PhotoAmt": 5, "VideoAmt": 1,
            "shelter_backlog_count": 6,
            "Description": (
                "Friendly and calm family dog good with children and dogs. House trained, "
                "walks nicely on leash. Vaccinated, dewormed, sterilized with clinic card. "
                "Surrendered when owner moved. WhatsApp meetup in KL or Selangor."
            ),
        },
        {
            "PetID": "PF-107", "Name": "Stray", "Type": 1, "Age": 36, "Breed1": 307, "Breed2": 0,
            "Gender": 1, "Color1": 2, "MaturitySize": 3, "FurLength": 1,
            "Vaccinated": 3, "Dewormed": 2, "Sterilized": 2, "Health": 1,
            "Quantity": 1, "Fee": 300, "State": 41336, "PhotoAmt": 0, "VideoAmt": 0,
            "shelter_backlog_count": 21,
            "Description": "Adult brown dog found near factory gate. Need adopter fast.",
        },
        {
            "PetID": "PF-108", "Name": "Taro", "Type": 2, "Age": 10, "Breed1": 285, "Breed2": 0,
            "Gender": 2, "Color1": 7, "MaturitySize": 1, "FurLength": 3,
            "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "Health": 1,
            "Quantity": 1, "Fee": 120, "State": 41327, "PhotoAmt": 4, "VideoAmt": 0,
            "shelter_backlog_count": 10,
            "Description": (
                "Quiet affectionate indoor cat, litter trained, vet checkup done. "
                "Vaccinated and sterilized. Found safe in foster care in Penang."
            ),
        },
        {
            "PetID": "PF-109", "Name": "Bobi", "Type": 1, "Age": 18, "Breed1": 307, "Breed2": 0,
            "Gender": 1, "Color1": 5, "MaturitySize": 2, "FurLength": 1,
            "Vaccinated": 1, "Dewormed": 1, "Sterilized": 2, "Health": 1,
            "Quantity": 1, "Fee": 0, "State": 41330, "PhotoAmt": 3, "VideoAmt": 0,
            "shelter_backlog_count": 14,
            "Description": (
                "Sweet and loyal rescued boy, good with calm kids. House trained and healthy. "
                "Message WhatsApp for location visit."
            ),
        },
        {
            "PetID": "PF-110", "Name": "Puteh", "Type": 2, "Age": 6, "Breed1": 266, "Breed2": 0,
            "Gender": 2, "Color1": 7, "MaturitySize": 1, "FurLength": 2,
            "Vaccinated": 2, "Dewormed": 1, "Sterilized": 2, "Health": 2,
            "Quantity": 1, "Fee": 0, "State": 41324, "PhotoAmt": 2, "VideoAmt": 0,
            "shelter_backlog_count": 19,
            "Description": (
                "Gentle white kitten recovering from minor ringworm treatment, almost healthy."
            ),
        },
        {
            "PetID": "PF-111", "Name": "Kuro", "Type": 2, "Age": 42, "Breed1": 266, "Breed2": 0,
            "Gender": 1, "Color1": 1, "MaturitySize": 2, "FurLength": 1,
            "Vaccinated": 1, "Dewormed": 1, "Sterilized": 1, "Health": 1,
            "Quantity": 1, "Fee": 0, "State": 41401, "PhotoAmt": 4, "VideoAmt": 1,
            "shelter_backlog_count": 9,
            "Description": (
                "Calm manja black cat who loves window naps. Litter trained and good for "
                "indoor apartment. Vaccinated, dewormed, sterilized with clinic card. WhatsApp KL."
            ),
        },
        # Intentional near-duplicate listing to demonstrate anti-abuse spam/duplicate screening.
        {
            "PetID": "PF-112-DUP", "Name": "Stray Copy", "Type": 1, "Age": 36, "Breed1": 307,
            "Breed2": 0,
            "Gender": 1, "Color1": 2, "MaturitySize": 3, "FurLength": 1,
            "Vaccinated": 3, "Dewormed": 2, "Sterilized": 2, "Health": 1,
            "Quantity": 1, "Fee": 300, "State": 41336, "PhotoAmt": 0, "VideoAmt": 0,
            "shelter_backlog_count": 21,
            "Description": "Adult brown dog found near factory gate. Need adopter fast.",
        },
    ]


def export_browser_model(
    result: dict[str, Any],
    dataset: dict[str, Any],
    output_path: Path | str,
    n_parity_vectors: int = 20,
    max_bytes: int = MAX_BUNDLE_BYTES,
) -> dict[str, Any]:
    """Serialize trained model & metadata into compact pure JSON for zero-cost browser inference."""
    ensemble = result["model"]
    lr = ensemble.logreg
    gb = ensemble.gbdt
    platt = ensemble.platt

    artifact: dict[str, Any] = {
        "schema_version": "1.0.0",
        "model_name": "FurGood Hybrid Calibrated Ensemble (L2 LogReg + Depth-2 GBDT + Platt)",
        "source": result["source"],
        "source_label": result["source_label"],
        "n_samples": result["n_samples"],
        "n_splits": result["n_splits"],
        "base_rate": result["base_rate"],
        "speed_distribution": result["speed_distribution"],
        "feature_names": FEATURE_NAMES,
        "feature_labels": [FEATURE_LABELS[name] for name in FEATURE_NAMES],
        "alpha_gbdt": _round_num(result["alpha_gbdt"], 4),
        "logreg": {
            "bias": _round_num(lr.bias, 6),
            "means": [_round_num(v, 5) for v in lr.means],
            "stds": [_round_num(v, 5) for v in lr.stds],
            "weights": [_round_num(v, 6) for v in lr.weights],
        },
        "gbdt": {
            "base_score": _round_num(gb.base_score, 6),
            "learning_rate": _round_num(gb.learning_rate, 5),
            "max_depth": gb.max_depth,
            "trees": [_round_tree(tree, 5) for tree in gb.trees],
        },
        "platt": {
            "a": _round_num(platt.a, 6),
            "b": _round_num(platt.b, 6),
        },
        "nlp": get_nlp_config(),
        "counterfactuals": COUNTERFACTUAL_CATALOG,
        "metrics": result["metrics"],
        "reliability_bins": result["reliability_bins"],
        "fairness_audit": result["fairness_audit"],
        "confusion_at_45": result["confusion_at_45"],
        "sample_batch": build_sample_shelter_batch(),
        "parity_vectors": [],
    }

    # Build deterministic parity vectors from sample batch + diverse dataset rows.
    listings = dataset["listings"]
    step = max(1, len(listings) // max(1, n_parity_vectors - 4))
    probe_listings: list[dict[str, Any]] = artifact["sample_batch"][:4]
    for i in range(0, len(listings), step):
        if len(probe_listings) >= n_parity_vectors:
            break
        probe_listings.append(listings[i])

    # Verify quantized JSON rounding drift stays negligible vs full-precision model.
    max_quant_drift = 0.0
    parity_vectors: list[dict[str, Any]] = []
    for row in probe_listings:
        clean_row = {k: v for k, v in row.items() if k != "AdoptionSpeed"}
        pred_json = predict_from_artifact(artifact, clean_row)
        x_full = np.asarray([extract_features_from_artifact(artifact, clean_row)], dtype=np.float64)
        p_full = float(ensemble.predict_proba(x_full)[0])
        max_quant_drift = max(max_quant_drift, abs(p_full - pred_json["p_calibrated"]))
        parity_vectors.append(
            {
                "input": clean_row,
                "expected_p_calibrated": round(pred_json["p_calibrated"], 12),
                "expected_p_logreg": round(pred_json["p_logreg"], 12),
                "expected_p_gbdt": round(pred_json["p_gbdt"], 12),
            }
        )
    artifact["parity_vectors"] = parity_vectors
    artifact["quantization_max_abs_diff"] = round(max_quant_drift, 8)

    # Trim sample_batch descriptions only if ever needed, then verify strict size budget.
    payload = json.dumps(artifact, separators=(",", ":"), ensure_ascii=True)
    size_bytes = len(payload.encode("utf-8"))
    if size_bytes > max_bytes:
        # Reduce parity vector verbosity while keeping >= 12 full vectors before raising.
        artifact["parity_vectors"] = artifact["parity_vectors"][:12]
        payload = json.dumps(artifact, separators=(",", ":"), ensure_ascii=True)
        size_bytes = len(payload.encode("utf-8"))
    if size_bytes > max_bytes:
        raise RuntimeError(
            f"Exported browser model exceeds budget: {size_bytes} bytes > {max_bytes} bytes"
        )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(payload, encoding="utf-8")

    return {
        "output_path": str(out),
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024.0, 2),
        "n_trees": len(gb.trees),
        "n_features": len(FEATURE_NAMES),
        "n_parity_vectors": len(artifact["parity_vectors"]),
        "quantization_max_abs_diff": max_quant_drift,
    }
