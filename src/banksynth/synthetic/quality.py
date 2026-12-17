"""Quality of a synthetic fraud set, measured against the real TRAIN frauds.

Five families of checks, each with a gate fixed in configs/j1.yaml BEFORE the
experiments are run:

| family        | metric                                                     | better |
|---------------|------------------------------------------------------------|--------|
| validity      | raw cells outside the train domain (before repair)         | lower  |
| fidelity      | mean KS (numeric), mean TVD (categorical), correlation gap | lower  |
| detectability | C2ST: AUC of a classifier separating real from synthetic   | ~0.5   |
| diversity     | internal duplicates, rare categories reproduced            | -      |
| privacy       | exact copies of train rows, DCR synthetic vs holdout       | -      |

DCR (distance to closest record): for each synthetic row, the distance to its
nearest real TRAIN fraud. It is compared to the same distance for real frauds
the generator never saw (holdout). If synthetic rows sit much closer to the
training rows than unseen real rows do, the generator is copying.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from banksynth.synthetic.schema import TableSchema


def fidelity(real: pd.DataFrame, synth: pd.DataFrame, schema: TableSchema) -> dict:
    ks = {c: ks_2samp(real[c].astype(float), synth[c].astype(float)).statistic for c in schema.numeric}
    tvd = {}
    for c in schema.discrete + schema.categorical:
        p = real[c].astype(str).value_counts(normalize=True)
        q = synth[c].astype(str).value_counts(normalize=True)
        tvd[c] = 0.5 * p.subtract(q, fill_value=0).abs().sum()
    num = schema.numeric
    corr_gap = float(np.nanmean(np.abs(real[num].astype(float).corr(method="spearman").to_numpy()
                                       - synth[num].astype(float).corr(method="spearman").to_numpy())))
    return {
        "ks_mean": float(np.mean(list(ks.values()))),
        "ks_max": float(np.max(list(ks.values()))),
        "ks_worst_col": max(ks, key=ks.get),
        "tvd_mean": float(np.mean(list(tvd.values()))),
        "tvd_max": float(np.max(list(tvd.values()))),
        "corr_gap": corr_gap,
    }


def _ordinal(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    out = df[schema.numeric + schema.discrete].astype(float).copy()
    for c in schema.categorical:
        out[c] = pd.Categorical(df[c].astype(str), categories=schema.levels[c]).codes
    return out


def c2st_auc(real: pd.DataFrame, synth: pd.DataFrame, schema: TableSchema, seed: int = 0,
             n_max: int = 5000) -> float:
    """Classifier two-sample test: 0.5 = indistinguishable, 1.0 = trivially detected."""
    from lightgbm import LGBMClassifier

    n = min(len(real), len(synth), n_max)
    r = _ordinal(real.sample(n, random_state=seed), schema)
    s = _ordinal(synth.sample(n, random_state=seed), schema)
    X = pd.concat([r, s], ignore_index=True)
    y = np.r_[np.zeros(n), np.ones(n)]
    clf = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=31, random_state=seed,
                         verbose=-1)
    proba = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed),
                              method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


def diversity(real: pd.DataFrame, synth: pd.DataFrame, schema: TableSchema) -> dict:
    cols = schema.numeric + schema.discrete + schema.categorical
    dup = float(synth[cols].astype(str).duplicated().mean())
    covered, total = 0, 0
    for c in schema.discrete + schema.categorical:
        freq = real[c].astype(str).value_counts(normalize=True)
        rare = freq[freq < 0.01].index                # categories under 1 % of the real frauds
        total += len(rare)
        covered += len(set(rare) & set(synth[c].astype(str).unique()))
    return {"duplicate_rate": dup,
            "rare_levels_covered": covered, "rare_levels_total": total,
            "rare_coverage": covered / total if total else 1.0}


class _Embedding:
    """Numeric columns -> empirical rank in [0, 1] (train), categories -> one-hot / sqrt(2)."""

    def __init__(self, train: pd.DataFrame, schema: TableSchema):
        self.schema = schema
        self.sorted = {c: np.sort(train[c].astype(float).to_numpy()) for c in schema.numeric}

    def __call__(self, df: pd.DataFrame) -> np.ndarray:
        parts = [np.searchsorted(self.sorted[c], df[c].astype(float).to_numpy()) / len(self.sorted[c])
                 for c in self.schema.numeric]
        mats = [np.column_stack(parts)] if parts else []
        for c in self.schema.discrete + self.schema.categorical:
            lv = np.array([str(x) for x in self.schema.levels[c]])
            mats.append((df[c].astype(str).to_numpy()[:, None] == lv[None]).astype(float) / np.sqrt(2))
        return np.hstack(mats)


def privacy(train: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame, schema: TableSchema,
            seed: int = 0, n_max: int = 2000) -> dict:
    cols = schema.numeric + schema.discrete + schema.categorical
    train_keys = set(pd.util.hash_pandas_object(train[cols].astype(str), index=False))
    synth_keys = pd.util.hash_pandas_object(synth[cols].astype(str), index=False)
    exact = int(synth_keys.isin(train_keys).sum())

    emb = _Embedding(train, schema)
    nn = NearestNeighbors(n_neighbors=1).fit(emb(train))
    s = synth.sample(min(n_max, len(synth)), random_state=seed)
    h = holdout.sample(min(n_max, len(holdout)), random_state=seed)
    d_s = nn.kneighbors(emb(s))[0][:, 0]
    d_h = nn.kneighbors(emb(h))[0][:, 0]
    return {
        "exact_copies": exact,
        "dcr_synth_median": float(np.median(d_s)),
        "dcr_holdout_median": float(np.median(d_h)),
        "dcr_ratio": float(np.median(d_s) / np.median(d_h)),
        # share of synthetic rows closer to train than 95 % of unseen real rows
        "dcr_too_close_rate": float(np.mean(d_s < np.quantile(d_h, 0.05))),
    }


def evaluate(train_frauds: pd.DataFrame, synth: pd.DataFrame, holdout_frauds: pd.DataFrame,
             schema: TableSchema, invalid_rate: float = float("nan"), seed: int = 0) -> dict:
    out = {"invalid_rate": invalid_rate}
    out.update(fidelity(train_frauds, synth, schema))
    out["c2st_auc"] = c2st_auc(train_frauds, synth, schema, seed)
    out.update(diversity(train_frauds, synth, schema))
    out.update(privacy(train_frauds, synth, holdout_frauds, schema, seed))
    return out


def apply_gates(metrics: dict, gates: dict) -> tuple[bool, list[str]]:
    """Return (accepted, failed gate names). Gates come from configs/j1.yaml."""
    failed = []
    if metrics["invalid_rate"] > gates["max_invalid_rate"]:
        failed.append("validity")
    if metrics["ks_mean"] > gates["max_ks_mean"] or metrics["tvd_mean"] > gates["max_tvd_mean"]:
        failed.append("fidelity")
    if metrics["c2st_auc"] > gates["max_c2st_auc"]:
        failed.append("detectability")
    if metrics["duplicate_rate"] > gates["max_duplicate_rate"]:
        failed.append("diversity")
    if metrics["exact_copies"] > gates["max_exact_copies"] or metrics["dcr_ratio"] < gates["min_dcr_ratio"]:
        failed.append("privacy")
    return not failed, failed
