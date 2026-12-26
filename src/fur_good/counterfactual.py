"""Actionable zero-cost counterfactual uplift recommendations and micro-fundraising hints."""

from __future__ import annotations

from typing import Any

from fur_good.model import HybridEnsembleModel
from fur_good.schema import extract_features, has_friendly_name

# Declarative edit catalog shared identically with the browser JS engine.
COUNTERFACTUAL_CATALOG: list[dict[str, Any]] = [
    {
        "id": "add_photos",
        "title": "Upload 3+ daylight photos",
        "cost_myr": 0,
        "category": "media",
        "description": (
            "Add a clear face portrait, full-body shot, and a calm interaction photo "
            "in natural light."
        ),
        "patch": {"PhotoAmt_min": 4},
    },
    {
        "id": "add_video",
        "title": "Attach a 15-second phone video",
        "cost_myr": 0,
        "category": "media",
        "description": (
            "Film a short walking or greeting clip on any smartphone to verify temperament."
        ),
        "patch": {"VideoAmt_min": 1},
    },
    {
        "id": "give_name",
        "title": "Give the pet a memorable name",
        "cost_myr": 0,
        "category": "story",
        "description": (
            "Replace blank or generic labels like Stray with a short warm name adopters remember."
        ),
        "patch": {"Name_default": "Milo"},
    },
    {
        "id": "rich_bio",
        "title": "Complete 6-point shelter bio",
        "cost_myr": 0,
        "category": "story",
        "description": (
            "Cover temperament, kid/pet compatibility, litter/leash training, vet card, "
            "rescue story, and WhatsApp meetup info."
        ),
        "patch": {
            "Description_append": (
                " Gentle and affectionate indoors. Good with calm kids and other pets "
                "in an apartment. Litter and house trained. Vet checkup completed with "
                "record card ready. Rescued safely into foster care. Message via WhatsApp "
                "for weekend meetup location in Selangor."
            )
        },
    },
    {
        "id": "confirm_vaccinated",
        "title": "Confirm & display vaccination status",
        "cost_myr": 0,
        "category": "medical",
        "description": (
            "Update 'Not Sure' to 'Yes' once verified, or open a MYR 60 vaccine "
            "micro-goal if not yet vaccinated."
        ),
        "patch": {"Vaccinated": 1},
    },
    {
        "id": "confirm_dewormed",
        "title": "Confirm & display deworming status",
        "cost_myr": 0,
        "category": "medical",
        "description": "Tick Dewormed = Yes once treated (typical clinic cost MYR 20).",
        "patch": {"Dewormed": 1},
    },
    {
        "id": "confirm_sterilized",
        "title": "Confirm or crowdfund spay/neuter",
        "cost_myr": 0,
        "category": "medical",
        "description": (
            "Listing sterilization status sharply reduces long-stay risk; "
            "crowdfund MYR 160-240 if needed."
        ),
        "patch": {"Sterilized": 1},
    },
    {
        "id": "cap_high_fee",
        "title": "Rebalance high fee to vet-recovery tier",
        "cost_myr": 0,
        "category": "pricing",
        "description": (
            "Fees >= MYR 200 suppress inquiries; explain vet-cost recovery clearly "
            "or lower to <= MYR 100."
        ),
        "patch": {"Fee_max": 80},
    },
]


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        return float(val) if val not in (None, "") else default
    except (TypeError, ValueError):
        return default


def apply_counterfactual_edit(
    listing: dict[str, Any], edit: dict[str, Any]
) -> tuple[dict[str, Any], bool]:
    """Apply one catalog edit to a listing copy. Returns (patched_listing, changed)."""
    updated = dict(listing)
    patch = edit["patch"]
    changed = False

    if "PhotoAmt_min" in patch:
        cur = _safe_float(updated.get("PhotoAmt", 0), 0.0)
        target = float(patch["PhotoAmt_min"])
        if cur < target:
            updated["PhotoAmt"] = target
            changed = True
    if "VideoAmt_min" in patch:
        cur = _safe_float(updated.get("VideoAmt", 0), 0.0)
        target = float(patch["VideoAmt_min"])
        if cur < target:
            updated["VideoAmt"] = target
            changed = True
    if "Name_default" in patch and not has_friendly_name(updated.get("Name", "")):
        updated["Name"] = patch["Name_default"]
        changed = True
    if "Description_append" in patch:
        cur_desc = str(updated.get("Description", "") or "").strip()
        if len(cur_desc.split()) < 38:
            updated["Description"] = f"{cur_desc} {patch['Description_append']}".strip()
            changed = True
    for field in ("Vaccinated", "Dewormed", "Sterilized"):
        if field in patch and (
            int(round(_safe_float(updated.get(field, 3), 3.0))) != int(patch[field])
        ):
            updated[field] = int(patch[field])
            changed = True
    if "Fee_max" in patch:
        cur_fee = _safe_float(updated.get("Fee", 0), 0.0)
        cap = float(patch["Fee_max"])
        if cur_fee >= 200.0 and cur_fee > cap:
            updated["Fee"] = cap
            changed = True

    return updated, changed


def recommend_uplifts(
    model: HybridEnsembleModel,
    listing: dict[str, Any],
    catalog: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate zero-cost profile fixes individually and as a combined bundle."""
    edits = COUNTERFACTUAL_CATALOG if catalog is None else catalog
    x_base = extract_features(listing).reshape(1, -1)
    base_risk = float(model.predict_proba(x_base)[0])

    recommendations: list[dict[str, Any]] = []
    combined_listing = dict(listing)
    applied_any = False

    for edit in edits:
        patched, changed = apply_counterfactual_edit(listing, edit)
        if not changed:
            continue
        x_cf = extract_features(patched).reshape(1, -1)
        new_risk = float(model.predict_proba(x_cf)[0])
        risk_drop = base_risk - new_risk
        if risk_drop > 1e-4:
            recommendations.append(
                {
                    "id": edit["id"],
                    "title": edit["title"],
                    "category": edit["category"],
                    "cost_myr": edit["cost_myr"],
                    "description": edit["description"],
                    "new_risk": round(new_risk, 5),
                    "risk_drop": round(risk_drop, 5),
                    "est_days_saved": round(risk_drop * 82.0, 1),
                }
            )
            combined_listing, c_changed = apply_counterfactual_edit(combined_listing, edit)
            applied_any = applied_any or c_changed

    recommendations.sort(key=lambda item: item["risk_drop"], reverse=True)
    if applied_any:
        cf_x = extract_features(combined_listing).reshape(1, -1)
        combined_risk = float(model.predict_proba(cf_x)[0])
    else:
        combined_risk = base_risk

    # Suggested transparent micro-fundraising breakdown in MYR (PetFinder.my local context).
    funding_items: list[dict[str, Any]] = []
    if int(round(_safe_float(listing.get("Vaccinated", 3), 3))) != 1:
        funding_items.append({"item": "Core vaccination shot", "amount_myr": 60})
    if int(round(_safe_float(listing.get("Dewormed", 3), 3))) != 1:
        funding_items.append({"item": "Deworming & flea check", "amount_myr": 25})
    if int(round(_safe_float(listing.get("Sterilized", 3), 3))) != 1:
        pet_type = int(round(_safe_float(listing.get("Type", 1), 1)))
        funding_items.append(
            {"item": "Subsidized spay/neuter", "amount_myr": 160 if pet_type == 2 else 220}
        )
    health = int(round(_safe_float(listing.get("Health", 1), 1)))
    if health == 2:
        funding_items.append({"item": "Minor injury clinic care", "amount_myr": 140})
    elif health == 3:
        funding_items.append({"item": "Emergency vet treatment", "amount_myr": 420})
    if base_risk >= 0.45:
        funding_items.append({"item": "30-day food & foster litter", "amount_myr": 90})
    if not funding_items:
        funding_items.append({"item": "30-day shelter food & care", "amount_myr": 60})

    goal_myr = sum(item["amount_myr"] for item in funding_items)
    return {
        "base_risk": round(base_risk, 5),
        "combined_risk": round(combined_risk, 5),
        "combined_risk_drop": round(base_risk - combined_risk, 5),
        "recommendations": recommendations,
        "fundraising_goal_myr": goal_myr,
        "fundraising_goal_usd": round(goal_myr / 4.45, 2),
        "fundraising_items": funding_items,
    }
