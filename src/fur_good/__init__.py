"""FurGood Copilot: zero-cost adoption-risk & counterfactual fundraising ML pipeline."""

__version__ = "1.0.0"

from fur_good.counterfactual import recommend_uplifts
from fur_good.data import generate_synthetic_cohort, load_petfinder_dataset
from fur_good.model import train_and_evaluate
from fur_good.schema import FEATURE_NAMES, extract_features

__all__ = [
    "FEATURE_NAMES",
    "__version__",
    "extract_features",
    "generate_synthetic_cohort",
    "load_petfinder_dataset",
    "recommend_uplifts",
    "train_and_evaluate",
]
