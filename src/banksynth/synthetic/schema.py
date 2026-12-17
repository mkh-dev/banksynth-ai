"""Column roles of the BAF table, shared by every generator.

Generators learn on the feature columns only. `month` is not generated (it is
the split key, never a detector feature) and `device_fraud_count` is constant
in BAF Base, so it is re-attached as is.

Some integer columns have very few values (age by decade, income decile,
proposed credit limit, binary flags). They are modelled as categories by the
generators, then cast back to their original numeric type, so a generator can
never produce an age of 37.5 or a flag equal to 0.4.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

TARGET = "fraud_bool"
TIME = "month"
CONSTANT = ["device_fraud_count"]
NATIVE_CATEGORICAL = ["payment_type", "employment_status", "housing_status", "source", "device_os"]
MAX_DISCRETE_LEVELS = 12  # numeric columns with at most this many values are treated as categories


@dataclass
class TableSchema:
    """What a generator needs to know to fit and to give back a valid BAF table."""

    numeric: list[str]
    discrete: list[str]                      # numeric in BAF, modelled as categories
    categorical: list[str]                   # strings in BAF
    dtypes: dict[str, str]
    bounds: dict[str, tuple[float, float]]
    integer: list[str]
    levels: dict[str, list] = field(default_factory=dict)
    with_target: bool = False

    @property
    def columns(self) -> list[str]:
        cols = self.numeric + self.discrete + self.categorical
        return cols + ([TARGET] if self.with_target else [])

    @property
    def generator_categorical(self) -> list[str]:
        """Columns handled as categories by the generators."""
        return self.discrete + self.categorical + ([TARGET] if self.with_target else [])


def infer_schema(train: pd.DataFrame, with_target: bool = False) -> TableSchema:
    """Read the roles and the valid domain of each column from TRAIN only."""
    skip = {TARGET, TIME, *CONSTANT}
    numeric, discrete, categorical, integer = [], [], [], []
    bounds, levels, dtypes = {}, {}, {}
    for col in train.columns:
        if col in skip:
            continue
        s = train[col]
        dtypes[col] = str(s.dtype)
        if col in NATIVE_CATEGORICAL or isinstance(s.dtype, pd.CategoricalDtype) or s.dtype == object:
            categorical.append(col)
            levels[col] = sorted(map(str, s.dropna().unique()))
            continue
        if s.nunique() <= MAX_DISCRETE_LEVELS:
            discrete.append(col)
            levels[col] = sorted(s.dropna().unique().tolist())
        else:
            numeric.append(col)
        if pd.api.types.is_integer_dtype(s):
            integer.append(col)
        bounds[col] = (float(s.min()), float(s.max()))
    if with_target:
        dtypes[TARGET] = str(train[TARGET].dtype)
        levels[TARGET] = [0, 1]
    return TableSchema(numeric, discrete, categorical, dtypes, bounds, integer, levels, with_target)


def to_generator_frame(df: pd.DataFrame, schema: TableSchema) -> pd.DataFrame:
    """Table given to a generator: discrete and string columns as strings."""
    out = df[schema.columns].copy()
    for col in schema.generator_categorical:
        out[col] = out[col].astype(str)
    return out


def _parse_level(value, levels: list):
    """Map a generated string back to the original level (e.g. '0.1' -> 0.1)."""
    for lv in levels:
        if str(lv) == str(value):
            return lv
    return np.nan


def from_generator_frame(gen: pd.DataFrame, schema: TableSchema, template: pd.DataFrame) -> pd.DataFrame:
    """Give generated rows the exact columns, types and domain of the real table.

    - discrete columns: unknown levels become NaN, then the most frequent level;
    - numeric columns: clipped to the train range, rounded when integer;
    - month and constant columns: re-attached (month drawn from the train months).
    """
    out = pd.DataFrame(index=range(len(gen)))
    for col in schema.numeric:
        lo, hi = schema.bounds[col]
        values = pd.to_numeric(gen[col], errors="coerce").astype(float)
        values = values.fillna(template[col].median()).clip(lo, hi)
        out[col] = np.round(values) if col in schema.integer else values
    for col in schema.discrete + ([TARGET] if schema.with_target else []):
        lv = schema.levels[col]
        mapped = gen[col].map(lambda v, lv=lv: _parse_level(v, lv))
        mode = template[col].mode().iloc[0]
        out[col] = mapped.fillna(mode)
    for col in schema.categorical:
        valid = set(schema.levels[col])
        values = gen[col].astype(str).where(gen[col].astype(str).isin(valid))
        out[col] = values.fillna(str(template[col].mode().iloc[0]))
    rng = np.random.default_rng(0)
    out[TIME] = rng.choice(template[TIME].to_numpy(), size=len(out))
    for col in CONSTANT:
        if col in template:
            out[col] = template[col].iloc[0]
    if not schema.with_target and TARGET in template:
        out[TARGET] = 1
    # Same column order and dtypes as the real data.
    out = out[[c for c in template.columns if c in out.columns]]
    for col in out.columns:
        if isinstance(template[col].dtype, pd.CategoricalDtype):
            out[col] = pd.Categorical(out[col].astype(str), categories=template[col].cat.categories)
        else:
            out[col] = out[col].astype(template[col].dtype)
    return out
