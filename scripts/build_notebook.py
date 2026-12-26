"""Generate the self-contained Kaggle notebook notebooks/petfinder_ai_fur_good.ipynb."""

from __future__ import annotations

import json
from pathlib import Path


def _md(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in source.splitlines()],
    }


def _code(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in source.splitlines()],
    }


def build_notebook(out_path: Path) -> None:
    cells = [
        _md(
            "# FurGood Copilot: Zero-Cost Shelter Triage, Counterfactual Uplift & Micro-Fundraising\n\n"
            "This notebook powers the open-source MIT submission **FurGood Copilot** for "
            "**PetFinder.my - AI Fur Good**.\n\n"
            "- Live `$0.00/mo` Static Shelter Web App: https://baijl9924.github.io/petfinder-ai-fur-good/\n"
            "- Source Repository (MIT): https://github.com/baijl9924/petfinder-ai-fur-good\n\n"
            "It automatically detects official Kaggle CSV inputs under "
            "`/kaggle/input/petfinder-ai-fur-good/` or `/kaggle/input/petfinder-adoption-prediction/`. "
            "When run offline without restricted competition files attached, it falls back honestly to a "
            "reproducible 3,000-listing synthetic cohort calibrated to published PetFinder.my "
            "`AdoptionSpeed` class priors (0: 2.74%, 1: 20.61%, 2: 26.92%, 3: 21.74%, 4: 27.99%)."
        ),
        _code(
            "import importlib.util\n"
            "import json\n"
            "import math\n"
            "import pathlib\n"
            "import shutil\n"
            "import subprocess\n"
            "import sys\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n\n"
            "if importlib.util.find_spec('fur_good') is None:\n"
            "    local_src = pathlib.Path('../src').resolve()\n"
            "    if local_src.is_dir():\n"
            "        sys.path.insert(0, str(local_src))\n"
            "    else:\n"
            "        subprocess.check_call([\n"
            "            sys.executable, '-m', 'pip', 'install', '-q',\n"
            "            'git+https://github.com/baijl9924/petfinder-ai-fur-good.git'\n"
            "        ])\n\n"
            "from fur_good.data import load_petfinder_dataset\n"
            "from fur_good.model import train_and_evaluate\n"
            "from fur_good.counterfactual import recommend_uplifts\n"
            "from fur_good.export_browser_model import export_browser_model\n"
            "from fur_good.schema import FEATURE_NAMES\n"
            "print('Loaded fur_good with', len(FEATURE_NAMES), 'features')"
        ),
        _md(
            "## 1. Load Data (Auto-Detect Official Kaggle Input or Offline Validation Cohort)\n\n"
            "Target variable: binary **Long-Stay Risk** (`AdoptionSpeed == 4`, unadopted after 100+ days). "
            "Highlighting high-risk animals helps under-resourced shelters direct daylight photos, "
            "sterilization micro-goals, and social-card promotion where wait times are longest."
        ),
        _code(
            "dataset = load_petfinder_dataset(n_synthetic=3000, seed=42)\n"
            "print('Source:', dataset['source'])\n"
            "print('Label :', dataset['source_label'])\n"
            "print('Matrix:', dataset['X'].shape, '| Long-stay rate:', round(float(dataset['y_long_stay'].mean()), 4))\n\n"
            "counts = [int((dataset['y_speed'] == k).sum()) for k in range(5)]\n"
            "for k, c in enumerate(counts):\n"
            "    print(f'  AdoptionSpeed={k}: {c:4d} ({100.0 * c / len(dataset[\"y_speed\"]):.2f}%)')"
        ),
        _code(
            "# Figure 1: AdoptionSpeed distribution and Long-Stay risk by photo count bucket\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))\n"
            "labels = ['0: Same day', '1: 1-7d', '2: 8-30d', '3: 31-90d', '4: 100+d']\n"
            "colors = ['#155c37', '#2b7a57', '#6a9e87', '#d98c3a', '#a12026']\n"
            "axes[0].bar(labels, counts, color=colors)\n"
            "axes[0].set_title('AdoptionSpeed Class Distribution')\n"
            "axes[0].set_ylabel('Listings')\n"
            "axes[0].tick_params(axis='x', rotation=18)\n\n"
            "photos = np.array([float(r.get('PhotoAmt', 0) or 0) for r in dataset['listings']])\n"
            "y_ls = dataset['y_long_stay']\n"
            "buckets = [('0', photos == 0), ('1', photos == 1), ('2', photos == 2), ('3-4', (photos >= 3) & (photos <= 4)), ('5+', photos >= 5)]\n"
            "b_labels = [b[0] for b in buckets if b[1].sum() > 0]\n"
            "b_rates = [100.0 * float(y_ls[b[1]].mean()) for b in buckets if b[1].sum() > 0]\n"
            "axes[1].bar(b_labels, b_rates, color='#0e4d45')\n"
            "axes[1].set_title('Observed Long-Stay Risk by Photo Count')\n"
            "axes[1].set_xlabel('Uploaded Photos')\n"
            "axes[1].set_ylabel('Long-Stay Rate (%)')\n"
            "axes[1].set_ylim(0, max(b_rates) + 12)\n"
            "for i, val in enumerate(b_rates):\n"
            "    axes[1].text(i, val + 1.5, f'{val:.1f}%', ha='center', fontsize=9)\n\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        _md(
            "## 2. Stratified 5-Fold CV: Baselines, Hybrid Blend & Calibration\n\n"
            "We benchmark a pure-numpy stack (Zero-server compile target) across Dummy Prior, "
            "unregularized Logistic Regression, L2 Logistic Regression (IRLS), compact depth-2 GBDT "
            "(64 trees), convex blend, out-of-fold Isotonic regression, and out-of-fold Platt scaling. "
            "When scikit-learn or LightGBM are installed (e.g., on Kaggle kernels), reference metrics "
            "appear automatically in the same table."
        ),
        _code(
            "result = train_and_evaluate(dataset, n_splits=5, seed=42)\n"
            "print('Selected GBDT blend weight alpha:', result['alpha_gbdt'])\n"
            "print(f\"{'Model':<24} {'LogLoss':>9} {'ROC-AUC':>9} {'PR-AUC':>9} {'Brier':>9} {'ECE':>9}\")\n"
            "print('-' * 74)\n"
            "for name, m in result['metrics'].items():\n"
            "    print(f\"{name:<24} {m['log_loss']:9.5f} {m['roc_auc']:9.5f} {m['pr_auc']:9.5f} {m['brier']:9.5f} {m['ece']:9.5f}\")"
        ),
        _code(
            "# Figure 2: Cross-validation LogLoss and ROC-AUC comparison\n"
            "m_names = list(result['metrics'].keys())\n"
            "loglosses = [result['metrics'][k]['log_loss'] for k in m_names]\n"
            "aucs = [result['metrics'][k]['roc_auc'] for k in m_names]\n\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))\n"
            "y_pos = np.arange(len(m_names))\n"
            "axes[0].barh(y_pos, loglosses, color=['#8a928f' if k == 'dummy_prior' else '#0e4d45' for k in m_names])\n"
            "axes[0].set_yticks(y_pos)\n"
            "axes[0].set_yticklabels(m_names)\n"
            "axes[0].invert_yaxis()\n"
            "axes[0].set_xlabel('OOF LogLoss (lower is better)')\n"
            "axes[0].set_title('5-Fold CV LogLoss')\n\n"
            "axes[1].barh(y_pos, aucs, color=['#8a928f' if k == 'dummy_prior' else '#b45309' for k in m_names])\n"
            "axes[1].set_yticks(y_pos)\n"
            "axes[1].set_yticklabels(m_names)\n"
            "axes[1].invert_yaxis()\n"
            "axes[1].set_xlabel('OOF ROC-AUC (higher is better)')\n"
            "axes[1].set_xlim(0.45, max(aucs) + 0.06)\n"
            "axes[1].set_title('5-Fold CV ROC-AUC')\n\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        _code(
            "# Figure 3: Reliability diagram (Platt-calibrated final ensemble)\n"
            "bins = result['reliability_bins']\n"
            "mp = [b['mean_pred'] for b in bins]\n"
            "ob = [b['obs_rate'] for b in bins]\n"
            "fig, ax = plt.subplots(figsize=(6.2, 5.2))\n"
            "ax.plot([0, 1], [0, 1], '--', color='#5f6c68', label='Ideal calibration')\n"
            "ax.plot(mp, ob, '-o', color='#0e4d45', linewidth=2.5, markersize=7, label='FurGood Ensemble (Platt)')\n"
            "ax.set_xlabel('Mean predicted long-stay probability')\n"
            "ax.set_ylabel('Observed long-stay rate')\n"
            "ax.set_title(f\"Reliability Curve (ECE = {result['metrics']['blend_platt_final']['ece']:.4f})\")\n"
            "ax.legend()\n"
            "ax.grid(alpha=0.25)\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        _md(
            "## 3. Counterfactual Uplift Coaching & Fairness Slice Audit\n\n"
            "Rather than leaving shelters with a bare risk score, we compute exact counterfactual "
            "probability drops for zero-cost listing edits (adding daylight photos, attaching a 15-second "
            "phone video, naming unnamed strays, writing a 6-point bio, confirming vaccine/deworming/"
            "sterilization records, and capping extreme fees). We also audit calibration equity across "
            "species, age band, primary coat color (Black vs Non-Black), and health status."
        ),
        _code(
            "senior_black_dog = {\n"
            "    'PetID': 'DEMO-01', 'Name': '', 'Type': 1, 'Age': 84, 'Breed1': 307, 'Breed2': 0,\n"
            "    'Gender': 1, 'Color1': 1, 'MaturitySize': 3, 'FurLength': 1,\n"
            "    'Vaccinated': 3, 'Dewormed': 3, 'Sterilized': 2, 'Health': 2,\n"
            "    'Quantity': 1, 'Fee': 250, 'State': 41326, 'PhotoAmt': 1, 'VideoAmt': 0,\n"
            "    'shelter_backlog_count': 28,\n"
            "    'Description': 'Urgent older black dog needs home.',\n"
            "}\n"
            "uplift = recommend_uplifts(result['model'], senior_black_dog)\n"
            "print(f\"Base risk: {uplift['base_risk']*100:.1f}% -> Combined free-fix risk: {uplift['combined_risk']*100:.1f}% (drop {uplift['combined_risk_drop']*100:.1f} pp)\")\n"
            "print(f\"Suggested micro-fundraising goal: MYR {uplift['fundraising_goal_myr']} (~USD {uplift['fundraising_goal_usd']})\")\n"
            "for rec in uplift['recommendations']:\n"
            "    print(f\"  - {rec['title']:<42} -{rec['risk_drop']*100:5.1f} pp (~{rec['est_days_saved']:.0f}d faster)\")\n\n"
            "# Figure 4: Counterfactual drop bars & Fairness calibration gaps\n"
            "fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))\n"
            "r_titles = [r['title'][:28] for r in uplift['recommendations']]\n"
            "r_drops = [r['risk_drop'] * 100.0 for r in uplift['recommendations']]\n"
            "axes[0].barh(np.arange(len(r_titles)), r_drops, color='#155c37')\n"
            "axes[0].set_yticks(np.arange(len(r_titles)))\n"
            "axes[0].set_yticklabels(r_titles)\n"
            "axes[0].invert_yaxis()\n"
            "axes[0].set_xlabel('Risk reduction (percentage points)')\n"
            "axes[0].set_title('Zero-Cost Counterfactual Fixes (DEMO-01)')\n\n"
            "slices = result['fairness_audit']\n"
            "s_labels = [s['slice'] for s in slices]\n"
            "s_gaps = [s['cal_gap'] * 100.0 for s in slices]\n"
            "axes[1].barh(np.arange(len(s_labels)), s_gaps, color=['#b45309' if g > 0 else '#0e4d45' for g in s_gaps])\n"
            "axes[1].axvline(0, color='#333333', linewidth=1)\n"
            "axes[1].set_yticks(np.arange(len(s_labels)))\n"
            "axes[1].set_yticklabels(s_labels)\n"
            "axes[1].invert_yaxis()\n"
            "axes[1].set_xlabel('Calibration gap (mean pred - base rate, pp)')\n"
            "axes[1].set_title('Fairness Slice Audit (Calibration Gap)')\n\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        _md(
            "## 4. Zero-Cost Browser Model Compilation (`< 35 KB` JSON) & Parity Check\n\n"
            "Exports the trained L2 LogReg, 64 depth-2 GBDT trees, Platt calibrator, shared NLP "
            "lexicon rules, counterfactual catalog, fairness audit, and 20 Python-vs-JS validation vectors "
            "into a single static JSON artifact served from GitHub Pages at `$0.00/mo`."
        ),
        _code(
            "out_json = pathlib.Path('/kaggle/working/adoptability_model.json') if pathlib.Path('/kaggle/working').is_dir() else pathlib.Path('../tmp/nb_adoptability_model.json')\n"
            "export_info = export_browser_model(result, dataset, output_path=out_json)\n"
            "print(json.dumps(export_info, indent=2))\n"
            "assert export_info['size_bytes'] < 35 * 1024, 'Bundle exceeded 35 KB limit!'\n\n"
            "node_bin = shutil.which('node')\n"
            "parity_script = pathlib.Path('../tests/test_js_parity.mjs')\n"
            "if node_bin and parity_script.is_file():\n"
            "    proc = subprocess.run([node_bin, str(parity_script)], capture_output=True, text=True, check=True)\n"
            "    print('Node JS Parity Check:')\n"
            "    print(proc.stdout)\n"
            "else:\n"
            "    print('Skipping Node check (run tests/test_js_parity.mjs locally or in CI).')"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "cells": cells,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2), encoding="utf-8")
    print(f"Wrote {out_path} ({len(cells)} cells)")


if __name__ == "__main__":
    build_notebook(Path("notebooks/petfinder_ai_fur_good.ipynb"))
