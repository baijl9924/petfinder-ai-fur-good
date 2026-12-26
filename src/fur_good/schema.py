"""PetFinder.my schema metadata, domain vocabularies, and deterministic feature extraction."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

ADOPTION_SPEED_PRIORS: dict[int, float] = {
    0: 0.0274,  # Same day
    1: 0.2061,  # 1-7 days
    2: 0.2692,  # 8-30 days
    3: 0.2174,  # 31-90 days
    4: 0.2799,  # 100+ days / unadopted
}

# Approximate midpoint days used only for plain-language wait-time estimates.
ADOPTION_SPEED_DAYS: dict[int, float] = {
    0: 0.5,
    1: 4.0,
    2: 19.0,
    3: 60.0,
    4: 120.0,
}

PET_TYPES: dict[int, str] = {1: "Dog", 2: "Cat"}
GENDERS: dict[int, str] = {1: "Male", 2: "Female", 3: "Mixed Group"}
YES_NO_UNKNOWN: dict[int, str] = {1: "Yes", 2: "No", 3: "Not Sure"}
HEALTH_LABELS: dict[int, str] = {
    0: "Not Specified",
    1: "Healthy",
    2: "Minor Injury",
    3: "Serious Injury",
}
MATURITY_LABELS: dict[int, str] = {
    0: "Not Specified",
    1: "Small",
    2: "Medium",
    3: "Large",
    4: "Extra Large",
}
FUR_LABELS: dict[int, str] = {
    0: "Not Specified",
    1: "Short",
    2: "Medium",
    3: "Long",
}
COLOR_LABELS: dict[int, str] = {
    1: "Black",
    2: "Brown",
    3: "Golden",
    4: "Yellow",
    5: "Cream",
    6: "Gray",
    7: "White",
}
STATE_LABELS: dict[int, str] = {
    41324: "Melaka",
    41325: "Kedah",
    41326: "Selangor",
    41327: "Penang",
    41330: "Perak",
    41332: "Negeri Sembilan",
    41335: "Pahang",
    41336: "Johor",
    41342: "Sarawak",
    41345: "Sabah",
    41361: "Terengganu",
    41367: "Kelantan",
    41401: "Kuala Lumpur",
    41415: "Labuan",
    41428: "Putrajaya",
}

COMMON_BREEDS: dict[int, str] = {
    0: "Unknown",
    109: "Golden Retriever",
    141: "Labrador Retriever",
    179: "Poodle",
    205: "Shih Tzu",
    218: "Terrier Mix",
    243: "Domestic Long Hair",
    254: "Calico",
    264: "Domestic Medium Hair",
    265: "Domestic Short Hair (Tabby)",
    266: "Domestic Short Hair",
    285: "Persian",
    292: "Siamese",
    299: "Tabby",
    307: "Mixed Breed",
}

MIXED_BREED_IDS = frozenset({0, 266, 265, 264, 243, 307})

# Keyword buckets shared identically with the browser JS extractor via model JSON.
SPECIFICITY_BUCKETS: dict[str, list[str]] = {
    "temperament": [
        "gentle", "calm", "playful", "shy", "friendly", "sweet", "affectionate",
        "quiet", "energetic", "curious", "docile", "manja", "jinak",
    ],
    "compatibility": [
        "kids", "children", "dogs", "cats", "family", "apartment", "indoor",
        "older", "budak", "kucing", "anjing",
    ],
    "training": [
        "litter", "toilet", "house trained", "housetrained", "potty", "leash",
        "crate", "command", "sit", "trained", "pasir",
    ],
    "medical": [
        "vaccinated", "vaccine", "dewormed", "sterilized", "spayed", "neutered",
        "vet", "clinic", "checkup", "microchip", "vaksin", "mandul",
    ],
    "backstory": [
        "rescued", "stray", "foster", "found", "abandoned", "surrendered",
        "shelter", "highway", "market", "selamat",
    ],
    "logistics": [
        "whatsapp", "sms", "meetup", "location", "visit", "adoption fee",
        "home check", "interview", "selangor", "kl", "penang", "johor",
    ],
}

POSITIVE_WORDS: list[str] = [
    "friendly", "sweet", "gentle", "happy", "healthy", "playful", "loving",
    "affectionate", "calm", "cute", "smart", "loyal", "adorable", "safe",
    "cheerful", "curious", "soft", "warm", "trained", "ready", "manja", "sihat",
]

NEGATIVE_WORDS: list[str] = [
    "urgent", "injured", "sick", "blind", "amputee", "trauma", "fearful",
    "aggressive", "bite", "severe", "critical", "dying", "euthanasia",
    "ringworm", "parvo", "mange", "fracture", "emergency", "sakit", "cedera",
]

UNNAMED_TOKENS = frozenset({
    "", "no name", "noname", "unnamed", "none", "n/a", "na", "nil",
    "unknown", "stray", "puppy", "kitten", "cat", "dog", "-", ".",
})

FEATURE_NAMES: list[str] = [
    "is_cat",
    "age_log",
    "is_senior",
    "is_mixed_breed",
    "is_black_coat",
    "is_female",
    "is_large_maturity",
    "is_long_fur",
    "vaccinated_yes",
    "vaccinated_unknown",
    "dewormed_yes",
    "sterilized_yes",
    "health_risk",
    "is_group_listing",
    "fee_log",
    "high_fee_flag",
    "photo_log",
    "has_multi_photos",
    "has_video",
    "has_name",
    "desc_word_log",
    "desc_specificity",
    "desc_sentiment",
    "backlog_log",
]

FEATURE_LABELS: dict[str, str] = {
    "is_cat": "Species (Cat vs Dog)",
    "age_log": "Age (log months)",
    "is_senior": "Senior pet (5+ yrs)",
    "is_mixed_breed": "Mixed / local breed",
    "is_black_coat": "Black primary coat",
    "is_female": "Female pet",
    "is_large_maturity": "Large adult size",
    "is_long_fur": "Long coat",
    "vaccinated_yes": "Vaccinated (confirmed)",
    "vaccinated_unknown": "Vaccination unlisted/unsure",
    "dewormed_yes": "Dewormed (confirmed)",
    "sterilized_yes": "Spayed/neutered (confirmed)",
    "health_risk": "Health / injury severity",
    "is_group_listing": "Multi-pet group listing",
    "fee_log": "Adoption fee (log MYR)",
    "high_fee_flag": "High fee (>= MYR 200)",
    "photo_log": "Photo count (log)",
    "has_multi_photos": "3+ photos uploaded",
    "has_video": "Short video attached",
    "has_name": "Friendly pet name given",
    "desc_word_log": "Bio length (log words)",
    "desc_specificity": "Bio detail coverage (0-6)",
    "desc_sentiment": "Bio warmth / urgency tone",
    "backlog_log": "Shelter active caseload",
}

_TOKEN_RE = re.compile(r"[a-z]+")


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None or value == "":
        return default
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(num):
        return default
    return num


def _safe_int(value: Any, default: int = 0) -> int:
    return int(round(_safe_float(value, float(default))))


def _clip(value: float, low: float, high: float) -> float:
    return low if value < low else (high if value > high else value)


def _normalize_text(text: Any) -> str:
    if text is None:
        return ""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def has_friendly_name(name: Any) -> bool:
    norm = _normalize_text(name)
    if norm in UNNAMED_TOKENS:
        return False
    return len(norm) >= 2 and any(ch.isalpha() for ch in norm)


def extract_text_signals(
    description: Any,
    specificity_buckets: dict[str, list[str]] | None = None,
    positive_words: list[str] | None = None,
    negative_words: list[str] | None = None,
) -> dict[str, float]:
    """Extract deterministic zero-API text features matching the browser JS engine."""
    buckets = SPECIFICITY_BUCKETS if specificity_buckets is None else specificity_buckets
    pos_list = POSITIVE_WORDS if positive_words is None else positive_words
    neg_list = NEGATIVE_WORDS if negative_words is None else negative_words

    norm = _normalize_text(description)
    tokens = _TOKEN_RE.findall(norm)
    word_count = len(tokens)
    token_set = set(tokens)

    hits = 0
    for keywords in buckets.values():
        matched = False
        for kw in keywords:
            if " " in kw:
                if kw in norm:
                    matched = True
                    break
            elif kw in token_set:
                matched = True
                break
        if matched:
            hits += 1
    specificity = hits / float(len(buckets)) if buckets else 0.0

    pos_hits = sum(1 for tok in tokens if tok in pos_list)
    neg_hits = sum(1 for tok in tokens if tok in neg_list)
    denom = pos_hits + neg_hits + 2.0
    sentiment = (pos_hits - neg_hits) / denom

    return {
        "word_count": float(word_count),
        "desc_word_log": math.log1p(min(word_count, 400)),
        "desc_specificity": specificity,
        "desc_sentiment": sentiment,
    }


def extract_features(listing: dict[str, Any]) -> np.ndarray:
    """Convert a single raw PetFinder.my-schema listing dict into a float64 vector."""
    pet_type = _safe_int(listing.get("Type", 1), 1)
    age = _clip(_safe_float(listing.get("Age", 6.0), 6.0), 0.0, 240.0)
    breed1 = _safe_int(listing.get("Breed1", 307), 307)
    breed2 = _safe_int(listing.get("Breed2", 0), 0)
    color1 = _safe_int(listing.get("Color1", 2), 2)
    gender = _safe_int(listing.get("Gender", 1), 1)
    maturity = _safe_int(listing.get("MaturitySize", 2), 2)
    fur = _safe_int(listing.get("FurLength", 1), 1)
    vaccinated = _safe_int(listing.get("Vaccinated", 3), 3)
    dewormed = _safe_int(listing.get("Dewormed", 3), 3)
    sterilized = _safe_int(listing.get("Sterilized", 3), 3)
    health = _safe_int(listing.get("Health", 1), 1)
    quantity = _clip(_safe_float(listing.get("Quantity", 1.0), 1.0), 1.0, 30.0)
    fee = _clip(_safe_float(listing.get("Fee", 0.0), 0.0), 0.0, 2000.0)
    photo_amt = _clip(_safe_float(listing.get("PhotoAmt", 1.0), 1.0), 0.0, 30.0)
    video_amt = _clip(_safe_float(listing.get("VideoAmt", 0.0), 0.0), 0.0, 10.0)
    backlog = _clip(
        _safe_float(listing.get("shelter_backlog_count", 5.0), 5.0), 0.0, 200.0
    )

    health_map = {1: 0.0, 0: 0.5, 2: 1.0, 3: 2.0}
    health_risk = health_map.get(health, 0.5)

    text_sig = extract_text_signals(listing.get("Description", ""))

    vec = np.array(
        [
            1.0 if pet_type == 2 else 0.0,
            math.log1p(age),
            1.0 if age >= 60.0 else 0.0,
            1.0 if (breed1 in MIXED_BREED_IDS or breed2 > 0) else 0.0,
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
            1.0 if has_friendly_name(listing.get("Name", "")) else 0.0,
            text_sig["desc_word_log"],
            text_sig["desc_specificity"],
            text_sig["desc_sentiment"],
            math.log1p(backlog),
        ],
        dtype=np.float64,
    )
    return vec


def extract_feature_matrix(listings: list[dict[str, Any]]) -> np.ndarray:
    """Convert a list of raw PetFinder.my listings into shape (n, n_features)."""
    if not listings:
        return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
    return np.vstack([extract_features(row) for row in listings])


def get_nlp_config() -> dict[str, Any]:
    """Return shared NLP vocabulary config for deterministic browser export."""
    return {
        "specificity_buckets": SPECIFICITY_BUCKETS,
        "positive_words": POSITIVE_WORDS,
        "negative_words": NEGATIVE_WORDS,
        "mixed_breed_ids": sorted(MIXED_BREED_IDS),
        "unnamed_tokens": sorted(UNNAMED_TOKENS),
    }
