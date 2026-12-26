"""CLI entry point for FurGood Copilot training, evaluation, and browser model export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fur_good.counterfactual import recommend_uplifts
from fur_good.data import load_petfinder_dataset
from fur_good.export_browser_model import export_browser_model
from fur_good.model import train_and_evaluate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fur-good",
        description="Zero-cost PetFinder.my adoption risk and counterfactual fundraising CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export", help="Train, evaluate via CV, and export browser JSON model.")
    exp.add_argument(
        "--data-dir", type=str, default=None, help="Optional official Kaggle CSV path."
    )
    exp.add_argument(
        "--n-synthetic", type=int, default=3000, help="Offline synthetic sample count."
    )
    exp.add_argument("--n-splits", type=int, default=5, help="Stratified CV folds.")
    exp.add_argument("--seed", type=int, default=42, help="Random seed.")
    exp.add_argument(
        "--output",
        type=str,
        default="docs/model/adoptability_model.json",
        help="Destination path for compiled JSON model.",
    )

    ev = sub.add_parser("evaluate", help="Run stratified CV evaluation and print JSON summary.")
    ev.add_argument("--data-dir", type=str, default=None)
    ev.add_argument("--n-synthetic", type=int, default=3000)
    ev.add_argument("--n-splits", type=int, default=5)
    ev.add_argument("--seed", type=int, default=42)

    sc = sub.add_parser("score", help="Score a single JSON listing file with counterfactual fixes.")
    sc.add_argument("--listing", type=str, required=True, help="Path to listing JSON object.")
    sc.add_argument("--data-dir", type=str, default=None)
    sc.add_argument("--n-synthetic", type=int, default=3000)
    sc.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export":
        ds = load_petfinder_dataset(
            data_dir=args.data_dir, n_synthetic=args.n_synthetic, seed=args.seed
        )
        res = train_and_evaluate(ds, n_splits=args.n_splits, seed=args.seed)
        info = export_browser_model(res, ds, output_path=args.output)
        summary = {
            "source": res["source"],
            "n_samples": res["n_samples"],
            "alpha_gbdt": res["alpha_gbdt"],
            "metrics": res["metrics"],
            "export": info,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "evaluate":
        ds = load_petfinder_dataset(
            data_dir=args.data_dir, n_synthetic=args.n_synthetic, seed=args.seed
        )
        res = train_and_evaluate(ds, n_splits=args.n_splits, seed=args.seed)
        summary = {
            "source": res["source"],
            "n_samples": res["n_samples"],
            "base_rate": res["base_rate"],
            "alpha_gbdt": res["alpha_gbdt"],
            "metrics": res["metrics"],
            "fairness_audit": res["fairness_audit"],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "score":
        listing = json.loads(Path(args.listing).read_text(encoding="utf-8"))
        ds = load_petfinder_dataset(
            data_dir=args.data_dir, n_synthetic=args.n_synthetic, seed=args.seed
        )
        res = train_and_evaluate(ds, n_splits=5, seed=args.seed)
        report = recommend_uplifts(res["model"], listing)
        print(json.dumps(report, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
