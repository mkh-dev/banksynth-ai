"""J1 experiments (M2): synthetic frauds vs simple rebalancing, measured on real data.

Experiments
-----------
E1a  no rebalancing                       (baseline)
E1b  class weights                        (baseline)
E2   + SMOTE-NC frauds                    (baseline, interpolation)
E3   + generated frauds (GC, CTGAN, TVAE, TabDDPM) at 0.5x, 1x, 2x the real frauds
E4   train on synthetic, test on real (TSTR) vs train on real, same size (TRTR)

Protocol for every run: fit on TRAIN (months 0-5, plus synthetic rows if any),
threshold at 5 % FPR on VALIDATION (month 6), one evaluation on TEST (month 7).
Generators only ever see TRAIN rows.
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from banksynth.data.split import Split, temporal_split
from banksynth.evaluation.metrics import classification_report_at, threshold_at_fpr
from banksynth.synthetic.schema import NATIVE_CATEGORICAL, TARGET, TIME

FEATURE_EXCLUDE = [TARGET, TIME]


def load_split(cfg: dict, path: Path) -> Split:
    df = pd.read_parquet(path)
    for c in NATIVE_CATEGORICAL:
        df[c] = df[c].astype("category")
    d = cfg["data"]
    return temporal_split(df, TIME, d["train_months"], d["valid_months"], d["test_months"], target=TARGET)


def features(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in FEATURE_EXCLUDE]


def make_detector(cfg: dict, seed: int, class_weight: bool = False):
    from lightgbm import LGBMClassifier

    return LGBMClassifier(**cfg["detector"], class_weight="balanced" if class_weight else None,
                          random_state=seed, n_jobs=-1, verbose=-1)


def fpr_ratio_age(y: np.ndarray, scores: np.ndarray, thr: float, age: np.ndarray) -> dict:
    """Predictive equality between applicants under 50 and 50+ (grouping of the BAF paper)."""
    legit = y == 0
    flag = scores > thr
    young = flag[legit & (age < 50)].mean()
    old = flag[legit & (age >= 50)].mean()
    return {"fpr_under50": float(young), "fpr_50plus": float(old),
            "fpr_ratio_age": float(min(young, old) / max(young, old)) if max(young, old) > 0 else np.nan}


def fit_and_score(cfg: dict, train: pd.DataFrame, split: Split, seed: int,
                  class_weight: bool = False) -> tuple[dict, np.ndarray]:
    """Fit a detector on `train`, threshold on validation, evaluate once on test."""
    cols = features(split.train)
    t0 = time.perf_counter()
    det = make_detector(cfg, seed, class_weight)
    det.fit(train[cols], train[TARGET].to_numpy())
    fit_s = time.perf_counter() - t0
    s_va = det.predict_proba(split.valid[cols])[:, 1]
    thr = threshold_at_fpr(split.valid[TARGET].to_numpy(), s_va, cfg["target_fpr"])
    s_te = det.predict_proba(split.test[cols])[:, 1]
    y_te = split.test[TARGET].to_numpy()
    res = classification_report_at(y_te, s_te, thr)
    res["recall_at_5fpr"] = res.pop("recall")
    res.update(fpr_ratio_age(y_te, s_te, thr, split.test["customer_age"].to_numpy()))
    res.update(threshold=thr, detector_fit_seconds=round(fit_s, 2), train_rows=len(train),
               train_frauds=int(train[TARGET].sum()))
    return res, s_te


@contextmanager
def energy_tracker(enabled: bool = True):
    """CodeCarbon, offline, France grid. On a Mac without sudo, CPU power is
    estimated from the processor's TDP: values are ESTIMATES, not measurements."""
    box = {"energy_kwh": np.nan, "co2_kg": np.nan}
    if not enabled:
        yield box
        return
    try:
        from codecarbon import OfflineEmissionsTracker
        tracker = OfflineEmissionsTracker(country_iso_code="FRA", save_to_file=False,
                                          log_level="error", measure_power_secs=5)
        tracker.start()
    except Exception:  # codecarbon missing or failing: never block an experiment
        yield box
        return
    try:
        yield box
    finally:
        co2 = tracker.stop()
        data = tracker.final_emissions_data
        box["energy_kwh"] = float(getattr(data, "energy_consumed", np.nan))
        box["co2_kg"] = float(co2) if co2 is not None else np.nan


class ResultStore:
    """Append-only CSV so an interrupted run restarts where it stopped (--resume)."""

    def __init__(self, path: Path, keys: list[str]):
        self.path, self.keys = path, keys
        self.df = pd.read_csv(path) if path.exists() else pd.DataFrame()

    def done(self, **key) -> bool:
        if self.df.empty:
            return False
        mask = np.ones(len(self.df), bool)
        for k, v in key.items():
            mask &= self.df[k].astype(str).to_numpy() == str(v)
        return bool(mask.any())

    def add(self, row: dict) -> None:
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.df.to_csv(self.path, index=False)


def save_json(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
