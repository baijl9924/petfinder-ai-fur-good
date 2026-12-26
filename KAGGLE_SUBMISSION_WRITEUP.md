# FurGood Copilot: Zero-Cost Shelter Triage, Uplift Coaching, and Micro-Fundraising

Submission for **PetFinder.my - AI Fur Good** (Main Track, Budget Deployment Award, Community Engagement Award).

Live demo ($0.00/mo static GitHub Pages): https://baijl9924.github.io/petfinder-ai-fur-good/

Public MIT repository: https://github.com/baijl9924/petfinder-ai-fur-good

Kaggle notebook: `notebooks/petfinder_ai_fur_good.ipynb` (attached under Project Files)

## Problem and Core Idea

Rescuers and small shelters on PetFinder.my rarely fail because donors refuse to care. They stall because senior, black-coat, under-photographed, or injured animals sink in crowded feeds without a clear medical cost breakdown or shareable card, while staff lack engineering budgets to host GPUs or pay recurring LLM API bills.

FurGood Copilot turns a static browser page into an end-to-end triage, listing-optimization, and micro-fundraising studio that runs entirely on the volunteer's phone from a compiled sub-35 KB JSON model. Zero backend server, zero GPU, zero paid API keys, and zero CSV data leaving the rescuer's device.

## Data Science and Modeling

The target is calibrated **Long-Stay Risk** (`AdoptionSpeed == 4`, unadopted after 100+ days). Feature extraction builds 24 interpretable features directly from the standard PetFinder.my schema (`Type`, `Age`, `Breed1`, `Breed2`, `Gender`, `Color1`, `MaturitySize`, `FurLength`, `Vaccinated`, `Dewormed`, `Sterilized`, `Health`, `Quantity`, `Fee`, `State`, `PhotoAmt`, `VideoAmt`, `Name`, `Description`, and rescuer active caseload `shelter_backlog_count` derived from `RescuerID` frequency). Text features use a deterministic, shared English and Malay keyword lexicon covering six adoption-readiness buckets (temperament, compatibility, training, medical, backstory, logistics) plus normalized sentiment polarity and word count. No external embeddings or network calls are needed at inference time.

Because restricted competition CSVs cannot be bundled in a public GitHub repo, default packaged benchmarks run on a reproducible 3,000-listing offline synthetic validation cohort calibrated to published PetFinder.my `AdoptionSpeed` class priors (`0: 2.74%`, `1: 20.61%`, `2: 26.92%`, `3: 21.74%`, `4: 27.99%`). The companion notebook and CLI auto-detect `/kaggle/input/petfinder-ai-fur-good/` and `/kaggle/input/petfinder-adoption-prediction/`, retrain the identical pipeline, benchmark optional scikit-learn and LightGBM references, and regenerate the browser JSON artifact.

Across stratified 5-fold cross-validation (`seed=42`, offline synthetic validation cohort), a pure-numpy convex blend of L2 Logistic Regression (solved via damped Newton-Raphson IRLS) and a compact 64-tree depth-2 GBDT (`alpha=0.15`) outperforms every single base model on ranking and proper scoring rules:

| Model | LogLoss | ROC-AUC | PR-AUC | Brier | ECE |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dummy Prior Baseline | 0.59295 | 0.50000 | 0.28579 | 0.20160 | 0.00000 |
| Logistic Regression (Unreg) | 0.42870 | 0.83846 | 0.69345 | 0.13850 | 0.01332 |
| L2 Logistic Regression | 0.42843 | 0.83858 | 0.69350 | 0.13842 | 0.01249 |
| Pure Depth-2 GBDT (64 trees) | 0.44932 | 0.82323 | 0.66895 | 0.14479 | 0.03289 |
| Hybrid Blend (alpha=0.15, raw) | 0.42804 | 0.83893 | 0.69459 | 0.13806 | 0.01875 |
| Hybrid Blend + Isotonic | 0.43348 | 0.83570 | 0.68975 | 0.13833 | 0.01661 |
| Hybrid Blend + Platt (Exported) | 0.42826 | 0.83874 | 0.69446 | 0.13810 | 0.02278 |

Calibration and fairness auditing evaluate base rate, mean predicted risk, calibration gap, AUC, and recall at threshold `0.45` across Dogs, Cats, Young (0-6 mo), Adult (7-59 mo), Senior (60+ mo), Black Coat, Non-Black Coat, Healthy, and Injury/Unspecified slices. Calibration gaps stay between `-0.0061` and `+0.0046` on every slice, confirming that urgent seniors (`58.2%` base rate, `81.5%` recall) and injured pets (`45.3%` base rate, `73.8%` recall) are surfaced equitably for sponsorship rather than buried.

Instead of stopping at risk prediction, the counterfactual coach simulates eight zero-cost listing edits (adding 3+ daylight photos, attaching a 15-second phone video, naming unnamed strays, completing the 6-point bio, confirming vaccination/deworming/sterilization records, and capping fees >= MYR 200). On sample senior black dog `Kopi` (`PF-102`), completing the bio and adding daylight photos lowers modeled long-stay risk from `94.7%` to `41.4%` (`-53.2 pp`).

## Fundraising Loop, Who Pays, and Anti-Abuse Safeguards

Money flows from everyday pet lovers and local micro-sponsors directly toward itemized veterinary and 30-day care expenses tied to high-risk pets (for example: MYR 60 core vaccination, MYR 25 deworming, MYR 160-220 subsidized spay/neuter, MYR 140-420 injury clinic care, and MYR 90 foster food). When a volunteer clicks through to Share & Fundraise, the app generates a bilingual English or Bahasa Melayu bio and a high-contrast 1080x1350 PNG card tailored to WhatsApp Status, Instagram, and Facebook, turning everyday sharing into targeted micro-sponsorships.

Payment integration is explicitly **simulated only** in this demo (clearly badged `SIMULATED ONLY` beside DuitNow, ToyyibPay, and Stripe Malaysia flow copy). No real charges or payouts occur. In production, verified Malaysian shelters and rescuers receive payouts directly via existing PetFinder.my or gateway escrow settlement after clinic invoice verification.

To protect community engagement and fundraising integrity against spam or duplicate-card gaming, FurGood Copilot integrates two layers of safeguards:
- Queue-level screening flags near-duplicate listings (normalized token Jaccard similarity >= `0.72` matching species, age band, and state), high adoption fees (`>= MYR 200`), serious-injury appeals lacking photos (`verify vet receipt before fundraising`), and shelter backlog overload (`>= 25` pets).
- Pledge-flow demo controls enforce a hidden honeypot input, minimum human interaction timing (`>= 800 ms`), explicit confirmation checkbox, and a 3-per-minute client cooldown. In production, these must be paired with server-side Cloudflare Turnstile challenges, rate-limiting WAF rules, payment webhook signatures, and clinic-verified disbursement receipts.

## User Experience, Reliability, and Exact Browser Parity

The static app ships with zero external CDNs, responsive container-query tables that collapse into mobile cards at 390px, WAI-ARIA tabbed navigation with `hidden="until-found"` search support, light and dark color schemes, keyboard focus outlines, and an offline service worker (`docs/sw.js`). Volunteer photos added to adoption cards are read strictly via local `FileReader` memory and never uploaded.

To guarantee the live demo executes the exact model validated in Python, `export_browser_model.py` compiles the standardized L2 Logistic Regression weights, 64 compact depth-2 tree arrays, Platt parameters, NLP lexicon, and 20 validation vectors into `docs/model/adoptability_model.json` (28.39 KB). The shared ES module `docs/inference.js` is tested in both Node.js (`tests/test_js_parity.mjs`) and the live Transparency tab, matching Python outputs within IEEE-754 rounding (`max_abs_diff < 1e-6`, observed `4.79e-13`) at `< 0.3 ms` average latency per pet.

## Operating Cost and Unit Economics

Per 1,000 active monthly shelter volunteers and donors:

| Architecture | Hosting / mo | Inference / mo | Total / mo |
| --- | ---: | ---: | ---: |
| FurGood Static Browser ML (GitHub Pages) | $0.00 | $0.00 | $0.00 |
| Cloud CPU API + Managed DB | $15.00 | $12.00 | $27.00 |
| Hosted Vision / LLM API Chain | $25.00 | $85-$215 | $110-$240 |

Assuming a conservative `1.5%` sponsor conversion among 1,000 monthly visitors at an average pledge of MYR 35 (~USD 7.85), gross fundraising reaches roughly MYR 525 (~USD 118/mo) with **$0.00** hosting and inference overhead prior to standard payment gateway fees. Even a tiny shelter processing ten MYR 50 vaccine sponsorships a month nets 100% after gateway fees rather than losing donations to server bills.

## Honest Limitations and 3-Minute Demo Outline

- Default evaluation uses a calibrated synthetic cohort until run on the official Kaggle dataset inside `notebooks/petfinder_ai_fur_good.ipynb`.
- Model features are tabular plus deterministic lexicon signals; photo framing/lighting quality is not yet scored via a browser CNN/WebGPU model.
- Counterfactual risk drops reflect observational correlations in listing metadata rather than randomized causal lifts.

Suggested 3-minute YouTube walkthrough outline:
- `0:00-0:30`: Problem statement and why `$0.00/mo` browser ML matters for small shelters.
- `0:30-1:10`: Urgent Triage queue sorting, mobile card view, and duplicate-listing alert (`PF-107` / `PF-112-DUP`).
- `1:10-1:55`: Profile Coach live attribution bars and checking off zero-cost fixes on `Kopi` (`94.7% -> 41.4%`).
- `1:55-2:30`: Share & Fundraise bilingual EN/BM bio, itemized MYR goal, anti-bot simulated pledge, and PNG card download.
- `2:30-3:00`: Cost & Transparency tab showing live `20/20` Python-vs-JS parity, CV table, calibration curve, and fairness audit.
