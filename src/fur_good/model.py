"""Pure-numpy ML models, calibration, stratified CV, and fairness slice auditing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from fur_good.schema import FEATURE_NAMES

EPS = 1e-12


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob, 1e-7, 1.0 - 1e-7)
    y = y_true.astype(np.float64)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    diff = y_prob.astype(np.float64) - y_true.astype(np.float64)
    return float(np.mean(diff * diff))


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact rank-based ROC-AUC with average tie handling."""
    y = y_true.astype(np.int64)
    pos = int(np.sum(y == 1))
    neg = int(np.sum(y == 0))
    if pos == 0 or neg == 0:
        return 0.5
    order = np.argsort(y_prob, kind="mergesort")
    sorted_p = y_prob[order]
    sorted_y = y[order]

    ranks = np.empty(len(y), dtype=np.float64)
    i = 0
    n = len(y)
    while i < n:
        j = i + 1
        while j < n and sorted_p[j] == sorted_p[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[sorted_y == 1]))
    auc = (pos_rank_sum - pos * (pos + 1) / 2.0) / float(pos * neg)
    return float(auc)


def average_precision(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    pos = int(np.sum(y == 1))
    if pos == 0:
        return 0.0
    order = np.argsort(-y_prob, kind="mergesort")
    sorted_y = y[order]
    tp = np.cumsum(sorted_y == 1).astype(np.float64)
    denom = np.arange(1, len(y) + 1, dtype=np.float64)
    precision = tp / denom
    return float(np.sum(precision[sorted_y == 1]) / float(pos))


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> float:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    n = len(y_true)
    if n == 0:
        return 0.0
    ece = 0.0
    for idx in range(n_bins):
        lo, hi = edges[idx], edges[idx + 1]
        if idx == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        ece += (count / float(n)) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> list[dict[str, float]]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (y_prob >= lo) & (y_prob <= hi if idx == n_bins - 1 else y_prob < hi)
        count = int(np.sum(mask))
        if count == 0:
            continue
        bins.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": float(count),
                "mean_pred": round(float(np.mean(y_prob[mask])), 4),
                "obs_rate": round(float(np.mean(y_true[mask])), 4),
            }
        )
    return bins


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "log_loss": round(log_loss(y_true, y_prob), 5),
        "roc_auc": round(roc_auc(y_true, y_prob), 5),
        "pr_auc": round(average_precision(y_true, y_prob), 5),
        "brier": round(brier_score(y_true, y_prob), 5),
        "ece": round(expected_calibration_error(y_true, y_prob), 5),
    }


def stratified_kfold_indices(
    y: np.ndarray, n_splits: int = 5, seed: int = 42
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splits without requiring scikit-learn."""
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2")
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0].copy()
        rng.shuffle(idx)
        for offset, row_idx in enumerate(idx):
            folds[offset % n_splits].append(int(row_idx))
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        val_idx = np.sort(np.asarray(folds[k], dtype=np.int64))
        mask = np.ones(len(y), dtype=bool)
        mask[val_idx] = False
        splits.append((all_idx[mask], val_idx))
    return splits


class LogisticRegressionModel:
    """L2-regularized logistic regression solved with damped Newton-Raphson (IRLS)."""

    def __init__(self, l2: float = 2.0, max_iter: int = 25, tol: float = 1e-8) -> None:
        self.l2 = l2
        self.max_iter = max_iter
        self.tol = tol
        self.means: np.ndarray = np.zeros(0)
        self.stds: np.ndarray = np.ones(0)
        self.weights: np.ndarray = np.zeros(0)
        self.bias: float = 0.0

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X - self.means) / self.stds

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegressionModel":
        X_f = X.astype(np.float64)
        y_f = y.astype(np.float64)
        self.means = np.mean(X_f, axis=0)
        stds = np.std(X_f, axis=0)
        self.stds = np.where(stds < 1e-8, 1.0, stds)

        Z = self._standardize(X_f)
        n, d = Z.shape
        Design = np.hstack([np.ones((n, 1), dtype=np.float64), Z])
        theta = np.zeros(d + 1, dtype=np.float64)
        reg = np.diag([0.0] + [self.l2] * d)

        for _ in range(self.max_iter):
            p = sigmoid(Design @ theta)
            w = np.clip(p * (1.0 - p), 1e-6, 0.25)
            grad = Design.T @ (p - y_f) + reg @ theta
            hess = (Design * w[:, None]).T @ Design + reg + 1e-9 * np.eye(d + 1)
            step = np.linalg.solve(hess, grad)
            theta_next = theta - step
            # Simple backtracking if penalized loss worsens
            p_clip = np.clip(p, 1e-9, 1.0 - 1e-9)
            loss_cur = float(
                -np.sum(y_f * np.log(p_clip) + (1.0 - y_f) * np.log(1.0 - p_clip))
                + 0.5 * self.l2 * float(np.dot(theta[1:], theta[1:]))
            )
            alpha = 1.0
            while alpha > 1e-3:
                cand = theta - alpha * step
                p_c = np.clip(sigmoid(Design @ cand), 1e-9, 1.0 - 1e-9)
                loss_c = float(
                    -np.sum(y_f * np.log(p_c) + (1.0 - y_f) * np.log(1.0 - p_c))
                    + 0.5 * self.l2 * float(np.dot(cand[1:], cand[1:]))
                )
                if loss_c <= loss_cur + 1e-9:
                    theta_next = cand
                    break
                alpha *= 0.5
            delta = float(np.max(np.abs(theta_next - theta)))
            theta = theta_next
            if delta < self.tol:
                break

        self.bias = float(theta[0])
        self.weights = theta[1:].copy()
        return self

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        return self._standardize(X.astype(np.float64)) @ self.weights + self.bias

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logit(X))

    def feature_contributions(self, x: np.ndarray) -> np.ndarray:
        """Exact standardized log-odds contribution per feature."""
        z = (x.astype(np.float64) - self.means) / self.stds
        return z * self.weights


def _best_split(
    X: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    reg_lambda: float,
    min_child_hess: float,
    max_thresholds: int = 12,
) -> tuple[int, float, float] | None:
    g_sum = float(np.sum(g))
    h_sum = float(np.sum(h))
    parent_score = (g_sum * g_sum) / (h_sum + reg_lambda)
    best_gain = 1e-5
    best_feat = -1
    best_thr = 0.0

    n_feat = X.shape[1]
    for f in range(n_feat):
        col = X[:, f]
        uniq = np.unique(col)
        if len(uniq) <= 1:
            continue
        if len(uniq) <= max_thresholds + 1:
            thresholds = 0.5 * (uniq[:-1] + uniq[1:])
        else:
            qs = np.linspace(0.08, 0.92, max_thresholds)
            mids = 0.5 * (uniq[:-1] + uniq[1:])
            q_idx = np.unique(np.clip((qs * (len(mids) - 1)).astype(np.int64), 0, len(mids) - 1))
            thresholds = mids[q_idx]
        for thr in thresholds:
            left = col <= thr
            hl = float(np.sum(h[left]))
            hr = h_sum - hl
            if hl < min_child_hess or hr < min_child_hess:
                continue
            gl = float(np.sum(g[left]))
            gr = g_sum - gl
            gain = 0.5 * (
                (gl * gl) / (hl + reg_lambda)
                + (gr * gr) / (hr + reg_lambda)
                - parent_score
            )
            if gain > best_gain:
                best_gain = gain
                best_feat = f
                best_thr = float(thr)

    if best_feat < 0:
        return None
    return best_feat, best_thr, best_gain


class PureGBDTModel:
    """Compact depth-2 gradient boosted decision trees for pure-numpy & JSON export."""

    def __init__(
        self,
        n_estimators: int = 64,
        learning_rate: float = 0.16,
        max_depth: int = 2,
        reg_lambda: float = 4.0,
        min_child_hess: float = 8.0,
        subsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.reg_lambda = reg_lambda
        self.min_child_hess = min_child_hess
        self.subsample = subsample
        self.seed = seed
        self.base_score: float = 0.0
        self.trees: list[dict[str, Any]] = []

    def _build_node(
        self,
        X: np.ndarray,
        g: np.ndarray,
        h: np.ndarray,
        depth: int,
    ) -> list[Any] | float:
        g_sum = float(np.sum(g))
        h_sum = float(np.sum(h))
        leaf_val = -g_sum / (h_sum + self.reg_lambda)
        if depth >= self.max_depth or len(g) < 20:
            return float(leaf_val)
        split = _best_split(X, g, h, self.reg_lambda, self.min_child_hess, max_thresholds=16)
        if split is None:
            return float(leaf_val)
        feat, thr, _gain = split
        left_mask = X[:, feat] <= thr
        return [
            int(feat),
            float(thr),
            self._build_node(X[left_mask], g[left_mask], h[left_mask], depth + 1),
            self._build_node(X[~left_mask], g[~left_mask], h[~left_mask], depth + 1),
        ]

    @staticmethod
    def _eval_tree(node: list[Any] | float, X: np.ndarray) -> np.ndarray:
        out = np.empty(X.shape[0], dtype=np.float64)

        def _fill(n: list[Any] | float, idx: np.ndarray) -> None:
            if not isinstance(n, list):
                out[idx] = float(n)
                return
            left_flag = X[idx, int(n[0])] <= float(n[1])
            if np.any(left_flag):
                _fill(n[2], idx[left_flag])
            if np.any(~left_flag):
                _fill(n[3], idx[~left_flag])

        _fill(node, np.arange(X.shape[0]))
        return out

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PureGBDTModel":
        X_f = X.astype(np.float64)
        y_f = y.astype(np.float64)
        rng = np.random.default_rng(self.seed)
        pos_rate = float(np.clip(np.mean(y_f), 1e-4, 1.0 - 1e-4))
        self.base_score = float(math.log(pos_rate / (1.0 - pos_rate)))
        raw = np.full(len(y_f), self.base_score, dtype=np.float64)
        self.trees = []

        n = len(y_f)
        sub_n = max(40, int(round(self.subsample * n)))
        for _ in range(self.n_estimators):
            p = sigmoid(raw)
            g = p - y_f
            h = np.clip(p * (1.0 - p), 1e-4, 0.25)
            idx = (
                rng.choice(n, size=sub_n, replace=False)
                if self.subsample < 0.999
                else np.arange(n)
            )
            tree = self._build_node(X_f[idx], g[idx], h[idx], depth=0)
            self.trees.append(tree)
            raw = raw + self.learning_rate * self._eval_tree(tree, X_f)
        return self

    def predict_logit(self, X: np.ndarray) -> np.ndarray:
        X_f = X.astype(np.float64)
        raw = np.full(X_f.shape[0], self.base_score, dtype=np.float64)
        for tree in self.trees:
            raw = raw + self.learning_rate * self._eval_tree(tree, X_f)
        return raw

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return sigmoid(self.predict_logit(X))


class PlattCalibrator:
    """Two-parameter out-of-fold Platt scaling: sigmoid(a * logit(p) + b)."""

    def __init__(self, l2: float = 0.05) -> None:
        self.a: float = 1.0
        self.b: float = 0.0
        self.l2 = l2

    def fit(self, raw_probs: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        s = logit(raw_probs)
        y_f = y.astype(np.float64)
        theta = np.array([1.0, 0.0], dtype=np.float64)
        Design = np.column_stack([s, np.ones_like(s)])
        reg = np.diag([self.l2, 0.0])
        prior = np.array([1.0, 0.0], dtype=np.float64)
        for _ in range(25):
            p = sigmoid(Design @ theta)
            w = np.clip(p * (1.0 - p), 1e-6, 0.25)
            grad = Design.T @ (p - y_f) + reg @ (theta - prior)
            hess = (Design * w[:, None]).T @ Design + reg + 1e-8 * np.eye(2)
            step = np.linalg.solve(hess, grad)
            theta -= step
            if float(np.max(np.abs(step))) < 1e-9:
                break
        self.a = float(theta[0])
        self.b = float(theta[1])
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        return sigmoid(self.a * logit(raw_probs) + self.b)


class IsotonicCalibrator:
    """Pool-Adjacent-Violators isotonic regression calibrator for comparison."""

    def __init__(self) -> None:
        self.xs: np.ndarray = np.array([0.0, 1.0])
        self.ys: np.ndarray = np.array([0.0, 1.0])

    def fit(self, raw_probs: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        order = np.argsort(raw_probs, kind="mergesort")
        px = raw_probs[order].astype(np.float64)
        py = y[order].astype(np.float64)

        # Group identical prediction values first.
        blocks_sum: list[float] = []
        blocks_cnt: list[float] = []
        blocks_max_x: list[float] = []
        for x_val, y_val in zip(px, py):
            if blocks_max_x and x_val == blocks_max_x[-1]:
                blocks_sum[-1] += float(y_val)
                blocks_cnt[-1] += 1.0
            else:
                blocks_sum.append(float(y_val))
                blocks_cnt.append(1.0)
                blocks_max_x.append(float(x_val))

            while len(blocks_sum) >= 2:
                m1 = blocks_sum[-2] / blocks_cnt[-2]
                m2 = blocks_sum[-1] / blocks_cnt[-1]
                if m1 <= m2:
                    break
                blocks_sum[-2] += blocks_sum[-1]
                blocks_cnt[-2] += blocks_cnt[-1]
                blocks_max_x[-2] = blocks_max_x[-1]
                blocks_sum.pop()
                blocks_cnt.pop()
                blocks_max_x.pop()

        self.xs = np.asarray(blocks_max_x, dtype=np.float64)
        self.ys = np.clip(np.asarray(blocks_sum) / np.asarray(blocks_cnt), 1e-4, 1.0 - 1e-4)
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        return np.interp(raw_probs, self.xs, self.ys)


class HybridEnsembleModel:
    """Convex probability blend of L2 LogReg and depth-2 GBDT with Platt calibration."""

    def __init__(
        self,
        logreg: LogisticRegressionModel,
        gbdt: PureGBDTModel,
        alpha_gbdt: float,
        platt: PlattCalibrator,
    ) -> None:
        self.logreg = logreg
        self.gbdt = gbdt
        self.alpha_gbdt = float(alpha_gbdt)
        self.platt = platt

    def predict_raw_blend(self, X: np.ndarray) -> np.ndarray:
        p_lr = self.logreg.predict_proba(X)
        p_gb = self.gbdt.predict_proba(X)
        return self.alpha_gbdt * p_gb + (1.0 - self.alpha_gbdt) * p_lr

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.platt.transform(self.predict_raw_blend(X))

    def explain_single(self, x: np.ndarray) -> list[dict[str, Any]]:
        """Per-feature additive attribution combining linear log-odds & finite-diff GBDT check."""
        x_2d = x.reshape(1, -1)
        lr_contrib = self.logreg.feature_contributions(x)
        base_p = float(self.predict_proba(x_2d)[0])

        # Also evaluate exact model marginal vs zero/mean baseline for GBDT awareness.
        baseline = self.logreg.means.copy()
        items: list[dict[str, Any]] = []
        for idx, name in enumerate(FEATURE_NAMES):
            cf = x.copy()
            cf[idx] = baseline[idx]
            cf_p = float(self.predict_proba(cf.reshape(1, -1))[0])
            delta_p = base_p - cf_p
            items.append(
                {
                    "feature": name,
                    "value": round(float(x[idx]), 4),
                    "lr_log_odds": round(float(lr_contrib[idx]), 4),
                    "prob_impact": round(float(delta_p), 5),
                }
            )
        items.sort(key=lambda item: abs(item["prob_impact"]), reverse=True)
        return items


def compute_fairness_audit(
    listings: list[dict[str, Any]],
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.45,
) -> list[dict[str, Any]]:
    """Audit calibration and ranking equity across key pet demographic slices."""
    slices: list[tuple[str, str, np.ndarray]] = []

    types = np.array([int(float(r.get("Type", 1))) for r in listings])
    ages = np.array([float(r.get("Age", 6)) for r in listings])
    colors = np.array([int(float(r.get("Color1", 2))) for r in listings])
    healths = np.array([int(float(r.get("Health", 1))) for r in listings])

    slices.append(("Species", "Dogs", types == 1))
    slices.append(("Species", "Cats", types == 2))
    slices.append(("Age Band", "Young (0-6 mo)", ages <= 6))
    slices.append(("Age Band", "Adult (7-59 mo)", (ages > 6) & (ages < 60)))
    slices.append(("Age Band", "Senior (60+ mo)", ages >= 60))
    slices.append(("Primary Coat", "Black Coat", colors == 1))
    slices.append(("Primary Coat", "Non-Black Coat", colors != 1))
    slices.append(("Health", "Healthy", healths == 1))
    slices.append(("Health", "Injury / Unspecified", healths != 1))

    rows: list[dict[str, Any]] = []
    for dim, label, mask in slices:
        count = int(np.sum(mask))
        if count < 10:
            continue
        yt = y_true[mask]
        yp = y_prob[mask]
        base = float(np.mean(yt))
        pred = float(np.mean(yp))
        preds_bin = (yp >= threshold).astype(np.int64)
        pos_cnt = int(np.sum(yt == 1))
        recall = float(np.sum((preds_bin == 1) & (yt == 1)) / pos_cnt) if pos_cnt > 0 else 0.0
        rows.append(
            {
                "dimension": dim,
                "slice": label,
                "count": count,
                "base_rate": round(base, 4),
                "mean_pred": round(pred, 4),
                "cal_gap": round(pred - base, 4),
                "roc_auc": round(roc_auc(yt, yp), 4),
                "recall_at_45": round(recall, 4),
            }
        )
    return rows


def compare_optional_ml_backends(
    X: np.ndarray, y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]
) -> dict[str, dict[str, float]]:
    """Run optional sklearn/lightgbm reference models when available (e.g., on Kaggle)."""
    results: dict[str, dict[str, float]] = {}
    try:
        from sklearn.linear_model import LogisticRegression as SkLogReg
        from sklearn.preprocessing import StandardScaler

        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            scaler = StandardScaler().fit(X[tr])
            clf = SkLogReg(C=0.5, max_iter=500).fit(scaler.transform(X[tr]), y[tr])
            oof[va] = clf.predict_proba(scaler.transform(X[va]))[:, 1]
        results["sklearn_logreg_ref"] = compute_metrics(y, oof)
    except Exception:
        pass

    try:
        import lightgbm as lgb

        oof = np.zeros(len(y), dtype=np.float64)
        for tr, va in splits:
            clf = lgb.LGBMClassifier(
                n_estimators=120,
                learning_rate=0.05,
                num_leaves=15,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbose=-1,
            )
            clf.fit(X[tr], y[tr])
            oof[va] = clf.predict_proba(X[va])[:, 1]
        results["lightgbm_ref"] = compute_metrics(y, oof)
    except Exception:
        pass
    return results


def train_and_evaluate(
    dataset: dict[str, Any],
    n_splits: int = 5,
    seed: int = 42,
    alpha_candidates: tuple[float, ...] = (0.0, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 1.0),
) -> dict[str, Any]:
    """Run stratified K-fold CV across baselines, calibration methods, and final ensemble."""
    X: np.ndarray = dataset["X"]
    y: np.ndarray = dataset["y_long_stay"]
    listings: list[dict[str, Any]] = dataset["listings"]
    splits = stratified_kfold_indices(y, n_splits=n_splits, seed=seed)

    oof_dummy = np.zeros(len(y), dtype=np.float64)
    oof_lr_unreg = np.zeros(len(y), dtype=np.float64)
    oof_lr = np.zeros(len(y), dtype=np.float64)
    oof_gbdt = np.zeros(len(y), dtype=np.float64)

    for fold_idx, (tr, va) in enumerate(splits):
        oof_dummy[va] = float(np.mean(y[tr]))

        lr_unreg = LogisticRegressionModel(l2=1e-4).fit(X[tr], y[tr])
        oof_lr_unreg[va] = lr_unreg.predict_proba(X[va])

        lr = LogisticRegressionModel(l2=3.0).fit(X[tr], y[tr])
        oof_lr[va] = lr.predict_proba(X[va])

        gbdt = PureGBDTModel(
            n_estimators=64,
            learning_rate=0.16,
            max_depth=2,
            reg_lambda=4.0,
            min_child_hess=8.0,
            subsample=0.85,
            seed=seed + fold_idx,
        ).fit(X[tr], y[tr])
        oof_gbdt[va] = gbdt.predict_proba(X[va])

    # Select blend weight alpha minimizing OOF log loss.
    best_alpha = 0.5
    best_loss = float("inf")
    for alpha in alpha_candidates:
        blend = alpha * oof_gbdt + (1.0 - alpha) * oof_lr
        loss = log_loss(y, blend)
        if loss < best_loss:
            best_loss = loss
            best_alpha = alpha

    oof_blend_raw = best_alpha * oof_gbdt + (1.0 - best_alpha) * oof_lr

    # Nested-fold evaluation for Platt and Isotonic calibrators to prevent leakage.
    oof_platt = np.zeros(len(y), dtype=np.float64)
    oof_iso = np.zeros(len(y), dtype=np.float64)
    for tr, va in splits:
        platt_k = PlattCalibrator().fit(oof_blend_raw[tr], y[tr])
        oof_platt[va] = platt_k.transform(oof_blend_raw[va])
        iso_k = IsotonicCalibrator().fit(oof_blend_raw[tr], y[tr])
        oof_iso[va] = iso_k.transform(oof_blend_raw[va])

    # Fit final artifacts on full dataset + out-of-fold Platt calibrator.
    final_lr = LogisticRegressionModel(l2=3.0).fit(X, y)
    final_gbdt = PureGBDTModel(
        n_estimators=64,
        learning_rate=0.16,
        max_depth=2,
        reg_lambda=4.0,
        min_child_hess=8.0,
        subsample=0.85,
        seed=seed,
    ).fit(X, y)
    final_platt = PlattCalibrator().fit(oof_blend_raw, y)
    ensemble = HybridEnsembleModel(
        logreg=final_lr,
        gbdt=final_gbdt,
        alpha_gbdt=best_alpha,
        platt=final_platt,
    )

    metrics = {
        "dummy_prior": compute_metrics(y, oof_dummy),
        "logreg_unreg": compute_metrics(y, oof_lr_unreg),
        "logreg_l2": compute_metrics(y, oof_lr),
        "pure_gbdt_d2": compute_metrics(y, oof_gbdt),
        "blend_uncalibrated": compute_metrics(y, oof_blend_raw),
        "blend_isotonic": compute_metrics(y, oof_iso),
        "blend_platt_final": compute_metrics(y, oof_platt),
    }
    optional_refs = compare_optional_ml_backends(X, y, splits)
    metrics.update(optional_refs)

    # Error analysis summary: top high-confidence misses & slice fairness audit.
    fairness = compute_fairness_audit(listings, y, oof_platt, threshold=0.45)
    rel_bins = reliability_curve(y, oof_platt, n_bins=8)

    preds_bin = (oof_platt >= 0.45).astype(np.int64)
    tp = int(np.sum((preds_bin == 1) & (y == 1)))
    fp = int(np.sum((preds_bin == 1) & (y == 0)))
    tn = int(np.sum((preds_bin == 0) & (y == 0)))
    fn = int(np.sum((preds_bin == 0) & (y == 1)))

    # AdoptionSpeed class distribution summary
    y_speed = dataset["y_speed"]
    speed_dist = {
        str(k): round(float(np.mean(y_speed == k)), 4)
        for k in range(5)
    }

    return {
        "model": ensemble,
        "alpha_gbdt": best_alpha,
        "n_splits": n_splits,
        "n_samples": int(len(y)),
        "base_rate": round(float(np.mean(y)), 4),
        "speed_distribution": speed_dist,
        "metrics": metrics,
        "oof_predictions": oof_platt,
        "oof_raw_blend": oof_blend_raw,
        "reliability_bins": rel_bins,
        "fairness_audit": fairness,
        "confusion_at_45": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "source": dataset["source"],
        "source_label": dataset["source_label"],
    }
