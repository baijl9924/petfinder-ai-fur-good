"""Dataset loader for official Kaggle PetFinder.my files plus realistic offline generator."""

from __future__ import annotations

import csv
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from fur_good.schema import ADOPTION_SPEED_PRIORS, STATE_LABELS, extract_feature_matrix

DEFAULT_KAGGLE_CANDIDATES: tuple[Path, ...] = (
    Path("/kaggle/input/petfinder-ai-fur-good"),
    Path("/kaggle/input/petfinder-adoption-prediction"),
    Path("/kaggle/input/petfinder-ai-fur-good/train"),
    Path("/kaggle/input/petfinder-adoption-prediction/train"),
)

_DOG_NAMES = [
    "Bobi", "Milo", "Kopi", "Teh", "Lucky", "Bruno", "Kiko", "Choco",
    "Rocky", "Buddy", "Luna", "Pepper", "Simba", "Toby", "Biscuit", "Nala",
]
_CAT_NAMES = [
    "Momo", "Oyen", "Kiki", "Puteh", "Ciko", "Susu", "Mimi", "Taro",
    "Bola", "Lilo", "Cinnamon", "Pebble", "Kuro", "Nori", "Poppy", "Yuki",
]

_TEMPERAMENT_SNIPS = [
    "Gentle and calm indoors, loves quiet naps beside foster parents.",
    "Playful and affectionate once comfortable, very sweet temperament.",
    "Friendly with visitors and curious about new toys.",
    "Shy at first but docile and manja after two quiet days.",
]
_COMPAT_SNIPS = [
    "Gets along with gentle kids and calm cats in an apartment.",
    "Good with older dogs and family homes.",
    "Best as an indoor companion for a patient family.",
]
_TRAIN_SNIPS = [
    "Litter trained and sleeps calmly through the night.",
    "House trained and walks politely on a short leash.",
    "Crate trained and knows sit command.",
]
_MED_SNIPS = [
    "Vet checkup completed; vaccinated and dewormed record card ready.",
    "Sterilized at local clinic; clean ear and coat checkup.",
    "Microchip and follow-up vaccine schedule documented by clinic.",
]
_BACKSTORY_SNIPS = [
    "Rescued near a local market in Selangor and now safe in foster care.",
    "Found abandoned by the roadside and hand-raised by volunteer rescuers.",
    "Surrendered when owner relocated; healthy and well socialized.",
]
_LOGISTICS_SNIPS = [
    "Message via WhatsApp to arrange a weekend meetup and simple home check.",
    "Available for adoption interview in KL or Selangor location.",
]
_SPARSE_SNIPS = [
    "Looking for home.",
    "Urgent adoption needed.",
    "Rescue pet needs adopter.",
    "Found stray yesterday.",
    "",
]


def _read_csv_listings(csv_path: Path) -> tuple[list[dict[str, Any]], np.ndarray | None]:
    rows: list[dict[str, Any]] = []
    targets: list[int] = []
    has_target = False
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(dict(row))
            if "AdoptionSpeed" in row and row["AdoptionSpeed"] not in (None, ""):
                has_target = True
                targets.append(int(float(row["AdoptionSpeed"])))
    if not rows:
        raise ValueError(f"CSV file contains no rows: {csv_path}")

    rescuer_counts = Counter(str(r.get("RescuerID", "unknown")) for r in rows)
    for row in rows:
        rid = str(row.get("RescuerID", "unknown"))
        if not row.get("shelter_backlog_count"):
            row["shelter_backlog_count"] = float(rescuer_counts.get(rid, 1))

    y_speed = (
        np.asarray(targets, dtype=np.int64)
        if has_target and len(targets) == len(rows)
        else None
    )
    return rows, y_speed


def find_official_csv(search_paths: list[Path] | None = None) -> Path | None:
    """Locate an official PetFinder.my train.csv on disk or Kaggle input mounts."""
    candidates = list(search_paths) if search_paths is not None else list(DEFAULT_KAGGLE_CANDIDATES)
    for base in candidates:
        if base.is_file() and base.suffix.lower() == ".csv":
            return base
        for name in ("train.csv", "petfinder_train.csv"):
            candidate = base / name
            if candidate.is_file():
                return candidate
    return None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def generate_synthetic_cohort(
    n_samples: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Generate a realistic offline PetFinder.my-schema validation cohort.

    Clearly labeled as synthetic offline validation data calibrated to published
    PetFinder.my AdoptionSpeed class priors (0: 2.74%, 1: 20.61%, 2: 26.92%,
    3: 21.74%, 4: 27.99%) so the training, calibration, counterfactual, and
    browser-export pipeline can be verified reproducibly without scraping or
    bundling restricted competition datasets.
    """
    if n_samples < 50:
        raise ValueError("n_samples must be at least 50")
    rng = np.random.default_rng(seed)

    state_ids = list(STATE_LABELS.keys())
    state_probs = np.array(
        [0.02, 0.02, 0.36, 0.07, 0.03, 0.02, 0.02, 0.08, 0.02, 0.02, 0.01, 0.01, 0.30, 0.01, 0.01]
    )
    state_probs /= state_probs.sum()

    # Realistic shelter/rescuer caseload distribution (power-law-like).
    n_rescuers = max(30, n_samples // 14)
    rescuer_ids = [f"RES-{i:04d}" for i in range(n_rescuers)]
    rescuer_weights = rng.lognormal(mean=0.0, sigma=0.95, size=n_rescuers)
    rescuer_weights /= rescuer_weights.sum()

    dog_breeds = [307, 307, 307, 307, 109, 141, 179, 205, 218]
    cat_breeds = [266, 266, 266, 265, 264, 243, 254, 285, 292, 299]
    color_choices = [1, 2, 3, 4, 5, 6, 7]
    color_probs = [0.27, 0.23, 0.12, 0.07, 0.08, 0.08, 0.15]

    listings: list[dict[str, Any]] = []
    assigned_rescuers: list[str] = []

    for idx in range(n_samples):
        pet_type = 1 if rng.random() < 0.54 else 2  # ~54% dogs, ~46% cats
        is_cat = pet_type == 2

        # Right-skewed age in months (median ~4-6 mo, tail of adults & seniors).
        r_age = rng.random()
        if r_age < 0.45:
            age = int(rng.integers(1, 5))
        elif r_age < 0.72:
            age = int(rng.integers(5, 13))
        elif r_age < 0.90:
            age = int(rng.integers(13, 48))
        else:
            age = int(rng.integers(48, 156))

        breed1 = int(rng.choice(cat_breeds if is_cat else dog_breeds))
        breed2 = int(rng.choice([0, 0, 0, 307 if not is_cat else 266]))
        gender = int(rng.choice([1, 2, 3], p=[0.46, 0.44, 0.10]))
        color1 = int(rng.choice(color_choices, p=color_probs))
        color2 = int(rng.choice([0, 0, 2, 5, 7]))
        color3 = int(rng.choice([0, 0, 0, 7]))
        mat_probs = [0.30, 0.49, 0.18, 0.03] if is_cat else [0.16, 0.52, 0.28, 0.04]
        maturity = int(rng.choice([1, 2, 3, 4], p=mat_probs))
        fur = int(rng.choice([1, 2, 3], p=[0.58, 0.34, 0.08]))

        # Older pets are more likely to be vaccinated/sterilized, though many stay unknown.
        if age >= 12:
            vaccinated = int(rng.choice([1, 2, 3], p=[0.52, 0.24, 0.24]))
            dewormed = int(rng.choice([1, 2, 3], p=[0.60, 0.18, 0.22]))
            sterilized = int(rng.choice([1, 2, 3], p=[0.42, 0.33, 0.25]))
        else:
            vaccinated = int(rng.choice([1, 2, 3], p=[0.30, 0.44, 0.26]))
            dewormed = int(rng.choice([1, 2, 3], p=[0.48, 0.30, 0.22]))
            sterilized = int(rng.choice([1, 2, 3], p=[0.10, 0.68, 0.22]))

        health = int(rng.choice([1, 2, 3, 0], p=[0.915, 0.055, 0.015, 0.015]))
        quantity = 1 if gender != 3 else int(rng.integers(2, 6))
        if quantity == 1 and rng.random() < 0.08:
            quantity = int(rng.integers(2, 4))

        fee_draw = rng.random()
        if fee_draw < 0.80:
            fee = 0
        elif fee_draw < 0.93:
            fee = int(rng.choice([30, 50, 80, 100, 120, 150]))
        else:
            fee = int(rng.choice([200, 250, 300, 450, 600]))

        photo_amt = int(np.clip(rng.poisson(lam=3.1), 0, 16))
        video_amt = int(rng.choice([0, 1, 2], p=[0.84, 0.13, 0.03]))
        state = int(rng.choice(state_ids, p=state_probs))
        rescuer_id = str(rng.choice(rescuer_ids, p=rescuer_weights))
        assigned_rescuers.append(rescuer_id)

        if rng.random() < 0.14:
            name = "" if rng.random() < 0.65 else str(rng.choice(["No Name", "Unnamed", "Stray"]))
        else:
            pool = _CAT_NAMES if is_cat else _DOG_NAMES
            name = f"{rng.choice(pool)}"

        # Build realistic text description correlated with volunteer thoroughness.
        thoroughness = rng.random()
        parts: list[str] = []
        if thoroughness < 0.22:
            parts.append(str(rng.choice(_SPARSE_SNIPS)))
        else:
            if rng.random() < thoroughness:
                parts.append(str(rng.choice(_TEMPERAMENT_SNIPS)))
            if rng.random() < thoroughness * 0.85:
                parts.append(str(rng.choice(_COMPAT_SNIPS)))
            if rng.random() < thoroughness * 0.65:
                parts.append(str(rng.choice(_TRAIN_SNIPS)))
            if vaccinated == 1 or sterilized == 1 or rng.random() < thoroughness * 0.5:
                parts.append(str(rng.choice(_MED_SNIPS)))
            if rng.random() < thoroughness * 0.75:
                parts.append(str(rng.choice(_BACKSTORY_SNIPS)))
            if rng.random() < thoroughness * 0.60:
                parts.append(str(rng.choice(_LOGISTICS_SNIPS)))
        if health == 3:
            parts.append("Urgent medical care needed for severe injured leg.")
        elif health == 2:
            parts.append("Recovering from minor ringworm treatment, vet check done.")
        description = " ".join(p for p in parts if p).strip()

        listings.append(
            {
                "PetID": f"SYN-{idx:05d}",
                "Type": pet_type,
                "Name": name,
                "Age": age,
                "Breed1": breed1,
                "Breed2": breed2,
                "Gender": gender,
                "Color1": color1,
                "Color2": color2,
                "Color3": color3,
                "MaturitySize": maturity,
                "FurLength": fur,
                "Vaccinated": vaccinated,
                "Dewormed": dewormed,
                "Sterilized": sterilized,
                "Health": health,
                "Quantity": quantity,
                "Fee": fee,
                "State": state,
                "RescuerID": rescuer_id,
                "VideoAmt": video_amt,
                "PhotoAmt": photo_amt,
                "Description": description,
            }
        )

    rescuer_counts = Counter(assigned_rescuers)
    for row in listings:
        row["shelter_backlog_count"] = float(rescuer_counts[row["RescuerID"]])

    # Generate latent adoption wait-time score from realistic domain effects + interactions
    # calibrated so class quantiles match published PetFinder.my AdoptionSpeed priors.
    X = extract_feature_matrix(listings)
    # Column map matches schema.FEATURE_NAMES
    is_cat = X[:, 0]
    age_log = X[:, 1]
    is_senior = X[:, 2]
    is_mixed = X[:, 3]
    is_black = X[:, 4]
    is_female = X[:, 5]
    is_large = X[:, 6]
    is_long = X[:, 7]
    vacc_yes = X[:, 8]
    vacc_unk = X[:, 9]
    deworm_yes = X[:, 10]
    ster_yes = X[:, 11]
    health_risk = X[:, 12]
    is_group = X[:, 13]
    fee_log = X[:, 14]
    high_fee = X[:, 15]
    photo_log = X[:, 16]
    multi_photo = X[:, 17]
    has_video = X[:, 18]
    has_name = X[:, 19]
    desc_wlog = X[:, 20]
    desc_spec = X[:, 21]
    desc_sent = X[:, 22]
    backlog_log = X[:, 23]

    latent = (
        -0.34 * is_cat
        + 0.42 * age_log
        + 0.58 * is_senior
        + 0.34 * is_mixed
        + 0.22 * is_black
        + 0.08 * is_female
        + 0.26 * is_large
        - 0.24 * is_long
        - 0.46 * vacc_yes
        + 0.32 * vacc_unk
        - 0.28 * deworm_yes
        - 0.40 * ster_yes
        + 0.72 * health_risk
        + 0.30 * is_group
        + 0.08 * fee_log
        + 0.52 * high_fee
        - 0.48 * photo_log
        - 0.28 * multi_photo
        - 0.34 * has_video
        - 0.28 * has_name
        - 0.14 * desc_wlog
        - 0.72 * desc_spec
        - 0.38 * desc_sent
        + 0.32 * backlog_log
        # Realistic nonlinear interaction terms captured better by GBDT than linear alone.
        + 0.55 * (high_fee * (age_log > math.log1p(12)).astype(np.float64))
        + 0.65 * (health_risk * (photo_log < math.log1p(2)).astype(np.float64))
        + 0.42 * ((backlog_log > math.log1p(18)).astype(np.float64) * (1.0 - ster_yes))
        - 0.36 * (is_cat * multi_photo * (desc_spec >= 0.5).astype(np.float64))
        + 0.48 * (is_black * (photo_log < math.log1p(2)).astype(np.float64))
        + rng.normal(loc=0.0, scale=1.18, size=n_samples)
    )

    # Map latent score to 5 ordinal AdoptionSpeed buckets matching published priors.
    cum = np.cumsum([ADOPTION_SPEED_PRIORS[k] for k in range(4)])
    thresholds = np.quantile(latent, cum)
    y_speed = np.digitize(latent, thresholds).astype(np.int64)
    y_long_stay = (y_speed == 4).astype(np.int64)

    for idx, row in enumerate(listings):
        row["AdoptionSpeed"] = int(y_speed[idx])

    return {
        "listings": listings,
        "X": X,
        "y_speed": y_speed,
        "y_long_stay": y_long_stay,
        "source": "synthetic_offline_validation",
        "source_label": (
            f"Offline synthetic validation cohort ({n_samples:,} PetFinder.my-schema listings "
            "calibrated to published AdoptionSpeed class priors)"
        ),
    }


def load_petfinder_dataset(
    data_dir: Path | str | None = None,
    n_synthetic: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Load official Kaggle PetFinder.my CSV when present; otherwise fall back honestly."""
    search_paths = [Path(data_dir)] if data_dir is not None else None
    csv_path = find_official_csv(search_paths)
    if csv_path is None:
        return generate_synthetic_cohort(n_samples=n_synthetic, seed=seed)

    listings, y_speed = _read_csv_listings(csv_path)
    X = extract_feature_matrix(listings)
    if y_speed is None:
        raise ValueError(f"Found CSV without AdoptionSpeed target column: {csv_path}")
    y_long_stay = (y_speed == 4).astype(np.int64)
    return {
        "listings": listings,
        "X": X,
        "y_speed": y_speed,
        "y_long_stay": y_long_stay,
        "source": "official_kaggle_csv",
        "source_label": f"Official PetFinder.my dataset ({csv_path}, {len(listings):,} rows)",
    }
