"""One interface for every way of creating extra fraud rows.

    gen = make_generator("ctgan", schema, seed=0, epochs=300)
    gen.fit(train_frauds)            # TRAIN rows only
    synth = gen.sample(5000)         # same columns and dtypes as train_frauds

Generators compared (J1):
- smotenc        : interpolation between neighbouring frauds (classic baseline, not generative AI)
- gaussiancopula : statistical model, marginals + Gaussian copula (SDV)
- ctgan          : conditional GAN for tables (Xu et al., 2019, SDV)
- tvae           : variational autoencoder for tables (Xu et al., 2019, SDV)
- tabddpm_mn     : TabDDPM (Kotelnikov et al., 2023): Gaussian + multinomial diffusion, our implementation
- tabddpm        : ablation, categories diffused as Gaussian one-hot vectors
"""

from __future__ import annotations

import random
import time
import warnings

import numpy as np
import pandas as pd

from banksynth.synthetic.schema import TARGET, TableSchema, from_generator_frame, to_generator_frame

GENERATORS = ("smotenc", "gaussiancopula", "ctgan", "tvae", "tabddpm", "tabddpm_mn")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


class Generator:
    name = "base"

    def __init__(self, schema: TableSchema, seed: int = 0, **params):
        self.schema, self.seed, self.params = schema, seed, params
        self.fit_seconds = self.sample_seconds = float("nan")

    def fit(self, real: pd.DataFrame) -> "Generator":
        self._template = real
        t0 = time.perf_counter()
        _seed_everything(self.seed)
        self._fit(to_generator_frame(real, self.schema))
        self.fit_seconds = time.perf_counter() - t0
        return self

    def sample(self, n: int) -> pd.DataFrame:
        t0 = time.perf_counter()
        _seed_everything(self.seed + 10_000)
        raw = self._sample(n)
        self.sample_seconds = time.perf_counter() - t0
        self.invalid_rate = raw_invalid_rate(raw, self.schema)
        return from_generator_frame(raw.reset_index(drop=True), self.schema, self._template)

    def _fit(self, data: pd.DataFrame) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def _sample(self, n: int) -> pd.DataFrame:  # pragma: no cover - interface
        raise NotImplementedError


class SMOTENCGenerator(Generator):
    """SMOTE-NC used as a generator: new frauds interpolated between real frauds.

    SMOTE-NC needs two classes; its neighbours are searched among the minority
    rows only, so a small random set of legitimate rows is enough as the
    'other' class and does not change the generated frauds.
    """

    name = "smotenc"

    def _fit(self, data: pd.DataFrame) -> None:
        self._data = data

    def _sample(self, n: int) -> pd.DataFrame:
        from imblearn.over_sampling import SMOTENC

        data = self._data
        cats = self.schema.generator_categorical
        cols = list(data.columns)
        enc = data.copy()
        codes = {}
        for c in cats:
            enc[c], codes[c] = pd.factorize(enc[c])
        n_real = len(enc)
        dummy = enc.sample(n=min(n_real, 1000), random_state=self.seed)  # placeholder majority
        X = pd.concat([enc, dummy], ignore_index=True)
        y = np.r_[np.ones(n_real, int), np.zeros(len(dummy), int)]
        sm = SMOTENC(categorical_features=[cols.index(c) for c in cats],
                     sampling_strategy={1: n_real + n},
                     k_neighbors=self.params.get("k_neighbors", 5), random_state=self.seed)
        Xr, _ = sm.fit_resample(X, y)
        new = Xr.iloc[len(X):].reset_index(drop=True)
        for c in cats:
            new[c] = codes[c][new[c].astype(int).to_numpy()]
        return new


class SDVGenerator(Generator):
    """Gaussian Copula, CTGAN and TVAE from the SDV library."""

    def __init__(self, kind: str, schema: TableSchema, seed: int = 0, **params):
        super().__init__(schema, seed, **params)
        self.kind = self.name = kind

    def _fit(self, data: pd.DataFrame) -> None:
        from sdv.metadata import Metadata
        from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer

        # Column types are declared explicitly (no auto-detection, which differs between SDV versions).
        columns = {c: {"sdtype": "categorical" if c in self.schema.generator_categorical else "numerical"}
                   for c in data.columns}
        metadata = Metadata.load_from_dict({"tables": {"baf": {"columns": columns}}})
        if self.kind == "gaussiancopula":
            synth = GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True,
                                              default_distribution=self.params.get("distribution", "beta"))
        elif self.kind == "ctgan":
            synth = CTGANSynthesizer(metadata, epochs=self.params.get("epochs", 300),
                                     batch_size=self.params.get("batch_size", 500),
                                     enable_gpu=False, verbose=False)
        elif self.kind == "tvae":
            synth = TVAESynthesizer(metadata, epochs=self.params.get("epochs", 300),
                                    batch_size=self.params.get("batch_size", 500), enable_gpu=False)
        else:
            raise ValueError(self.kind)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            synth.fit({"baf": data})  # SDV 2.x: one table, passed as a dict
        self._synth = synth

    def _sample(self, n: int) -> pd.DataFrame:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # SDV samples with a FIXED internal seed unless told otherwise: without this
            # line every seed of Gaussian Copula gives the very same rows (bug seen in TP05).
            self._synth._set_random_state(self.seed + 10_000)
            out = self._synth.sample(num_rows=n)
        return next(iter(out.values())) if isinstance(out, dict) else out


class TabDDPMGenerator(Generator):
    """tabddpm    : categorical columns diffused as Gaussian one-hot vectors (simplified)
    tabddpm_mn : multinomial diffusion for categorical columns, as in the TabDDPM paper"""

    def __init__(self, schema: TableSchema, seed: int = 0, multinomial: bool = False, **params):
        super().__init__(schema, seed, **params)
        self.multinomial = multinomial
        self.name = "tabddpm_mn" if multinomial else "tabddpm"

    def _fit(self, data: pd.DataFrame) -> None:
        from banksynth.synthetic.tabddpm import MultinomialTabDDPM, TabDDPM

        p = self.params
        cls = MultinomialTabDDPM if self.multinomial else TabDDPM
        self._model = cls(self.schema.generator_categorical, T=p.get("T", 1000),
                              n_iter=p.get("n_iter", 10_000), batch_size=p.get("batch_size", 1024),
                              lr=p.get("lr", 1e-3), seed=self.seed, verbose=p.get("verbose", False))
        self._model.fit(data)

    def _sample(self, n: int) -> pd.DataFrame:
        return self._model.sample(n, steps=self.params.get("sample_steps"), seed=self.seed + 10_000)

    @property
    def loss_history(self) -> list[float]:
        return self._model.loss_history


def raw_invalid_rate(raw: pd.DataFrame, schema: TableSchema) -> float:
    """Share of generated cells outside the train domain BEFORE post-processing.

    Post-processing always returns a valid table (clipping, known levels), so
    this number tells how much repair a generator needed.
    """
    bad = total = 0
    for col in schema.numeric:
        v = pd.to_numeric(raw[col], errors="coerce")
        lo, hi = schema.bounds[col]
        bad += int((v.isna() | (v < lo - 1e-9) | (v > hi + 1e-9)).sum())
        total += len(v)
    for col in schema.discrete + schema.categorical:
        levels = {str(x) for x in schema.levels[col]}
        bad += int((~raw[col].astype(str).isin(levels)).sum())
        total += len(raw)
    return bad / max(total, 1)


def make_generator(name: str, schema: TableSchema, seed: int = 0, **params) -> Generator:
    if name == "smotenc":
        return SMOTENCGenerator(schema, seed, **params)
    if name in ("gaussiancopula", "ctgan", "tvae"):
        return SDVGenerator(name, schema, seed, **params)
    if name in ("tabddpm", "tabddpm_mn"):
        return TabDDPMGenerator(schema, seed, multinomial=name == "tabddpm_mn", **params)
    raise ValueError(f"Unknown generator '{name}'. Choose among {GENERATORS}.")


def frauds_only(train: pd.DataFrame) -> pd.DataFrame:
    return train[train[TARGET] == 1].reset_index(drop=True)
