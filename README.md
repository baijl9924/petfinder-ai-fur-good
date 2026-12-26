# FurGood Copilot

Zero-cost browser ML shelter triage, counterfactual listing coach, and adoption micro-fundraising studio built for the **PetFinder.my - AI Fur Good** Kaggle Hackathon.

Live app ($0.00/mo static GitHub Pages, offline PWA): https://baijl9924.github.io/petfinder-ai-fur-good/

Competition page: https://www.kaggle.com/competitions/petfinder-ai-fur-good

License: MIT (code)

## What It Does

Animal shelters and independent rescuers often operate with old phones, limited staff time, and zero budget for cloud GPUs or paid LLM APIs. FurGood Copilot puts the full ML triage, profile-improvement, and fundraising-card workflow inside a static site backed by a `< 35 KB` compiled JSON model (`docs/model/adoptability_model.json`).

- Urgent Pet Triage ranks shelter intake batches (sample 12-pet Malaysian cohort or local CSV upload that never leaves the browser) by calibrated long-stay risk (`AdoptionSpeed == 4`, 100+ days unadopted) and runs client-side anti-abuse screening for near-duplicate listings, high adoption fees, missing vet-receipt context, and shelter caseload overload.
- Profile Coach runs live client-side inference (`< 0.2 ms` per pet) with per-feature attribution bars and an interactive zero-cost fix checklist (adding daylight photos, attaching a 15-second phone video, naming unnamed strays, completing a 6-point bio, confirming vaccination/deworming/sterilization records, and rebalancing fees >= MYR 200).
- Share & Fundraise generates plain-language English and Bahasa Melayu adoption bios, itemized MYR/USD vet-and-food micro-fundraising goals, downloadable 1080x1350 PNG social cards (with optional local photo upload that stays on-device), and a clearly labeled simulated DuitNow/Stripe pledge preview with honeypot, interaction-timing, and rate-limit anti-bot checks.
- Cost & Transparency displays unit economics per 1,000 active monthly users (`$0.00/mo` hosting and inference), runs an in-browser Python-vs-JS parity check across 20 validation vectors, plots the 8-bin calibration curve, and audits fairness across species, age band, primary coat color, and health status.

## Honest Validation Notice

This repository does not redistribute restricted Kaggle competition CSV files or scraped PetFinder.my pages. Default packaged metrics come from a reproducible 3,000-listing offline synthetic cohort calibrated to published PetFinder.my `AdoptionSpeed` class priors (`0: 2.74%`, `1: 20.61%`, `2: 26.92%`, `3: 21.74%`, `4: 27.99%`).

The companion notebook (`notebooks/petfinder_ai_fur_good.ipynb`) and CLI (`fur-good export`) automatically detect official `/kaggle/input/petfinder-ai-fur-good/` or `/kaggle/input/petfinder-adoption-prediction/` datasets when attached, retrain the same pipeline, benchmark optional scikit-learn and LightGBM references, and regenerate `docs/model/adoptability_model.json`.

## 5-Fold Stratified CV Results (Offline Synthetic Cohort, n=3,000)

| Model | LogLoss | ROC-AUC | PR-AUC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy Prior Baseline | 0.59295 | 0.50000 | 0.28579 | 0.20160 | 0.00000 |
| Logistic Regression (Unreg) | 0.42870 | 0.83846 | 0.69345 | 0.13850 | 0.01332 |
| L2 Logistic Regression | 0.42843 | 0.83858 | 0.69350 | 0.13842 | 0.01249 |
| Pure Depth-2 GBDT (64 trees) | 0.44932 | 0.82323 | 0.66895 | 0.14479 | 0.03289 |
| Hybrid Blend (alpha=0.15, raw) | 0.42804 | 0.83893 | 0.69459 | 0.13806 | 0.01875 |
| Hybrid Blend + Isotonic | 0.43348 | 0.83570 | 0.68975 | 0.13833 | 0.01661 |
| Hybrid Blend + Platt (Exported) | 0.42826 | 0.83874 | 0.69446 | 0.13810 | 0.02278 |

Fairness slice calibration gaps (`mean_pred - base_rate`) stay within `-0.0061` to `+0.0046` across Dogs, Cats, Young (0-6 mo), Adult (7-59 mo), Senior (60+ mo), Black Coat, Non-Black Coat, Healthy, and Injury/Unspecified slices.

## Quickstart

```bash
pip install -e ".[dev]"
python -m fur_good.cli export --n-synthetic 3000 --n-splits 5 --seed 42 --output docs/model/adoptability_model.json
pytest -v
node tests/test_js_parity.mjs
```

To retrain against an official local PetFinder.my `train.csv`:

```bash
python -m fur_good.cli export --data-dir /path/to/petfinder-csv --output docs/model/adoptability_model.json
```

To rebuild the Kaggle notebook JSON:

```bash
python scripts/build_notebook.py
```

## Architecture & Repository Layout

```
src/fur_good/
  schema.py                 24 PetFinder.my tabular + text features and shared NLP lexicon
  data.py                   Official Kaggle CSV auto-loader + calibrated synthetic generator
  model.py                  Pure-numpy IRLS LogReg, Depth-2 GBDT, Platt/Isotonic, fairness audit
  counterfactual.py         Zero-cost profile uplift engine and MYR micro-fundraising goals
  export_browser_model.py   Zero-cost JSON compiler (< 35 KB) with parity vectors
  cli.py                    CLI commands: export, evaluate, score
docs/
  index.html, styles.css    Accessible static shelter app (no external CDN, light/dark modes)
  inference.js              Pure ES module mirrored 1-to-1 with Python and tested in Node
  app.js                    Queue, coach, bilingual EN/BM card generator, simulated pledge UI
  model/adoptability_model.json
  manifest.webmanifest, sw.js
notebooks/petfinder_ai_fur_good.ipynb
tests/
  test_schema_and_data.py
  test_model_and_calibration.py
  test_counterfactual_and_export.py
  test_js_parity.mjs
```

## Limitations

- Packaged benchmarks reflect the offline synthetic validation cohort until plugged into official Kaggle competition CSVs.
- Counterfactual recommendations reflect observational feature correlations, not guaranteed causal adoption speed changes.
- In-browser anti-abuse screening (honeypot, interaction timing, duplicate Jaccard hash, rate limiter) models the client layer only; production fundraising requires server-side bot challenges, payment webhooks, and verified clinic receipts.
