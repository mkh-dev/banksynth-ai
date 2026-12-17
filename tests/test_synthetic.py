"""Generators, quality gates and the toy diffusion, on fake BAF-like data (fast)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from banksynth.data.fake import make_fake_baf
from banksynth.synthetic.generators import frauds_only, make_generator
from banksynth.synthetic.quality import apply_gates, evaluate
from banksynth.synthetic.schema import TARGET, infer_schema

GATES = dict(max_invalid_rate=0.05, max_ks_mean=0.15, max_tvd_mean=0.10, max_c2st_auc=0.90,
             max_duplicate_rate=0.01, max_exact_copies=0, min_dcr_ratio=0.8)


@pytest.fixture(scope="module")
def data():
    df = make_fake_baf(n_rows=30_000, fraud_rate=0.05, seed=0)
    train, holdout = df[df.month <= 5], df[df.month == 6]
    return train, frauds_only(train), frauds_only(holdout), infer_schema(train)


def test_schema_roles(data):
    train, _, _, schema = data
    assert "customer_age" in schema.discrete          # 9 values: modelled as a category
    assert "payment_type" in schema.categorical
    assert "name_email_similarity" in schema.numeric
    assert TARGET not in schema.columns and "month" not in schema.columns


@pytest.mark.parametrize("name,params", [
    ("smotenc", {}),
    ("gaussiancopula", {}),
    ("tvae", {"epochs": 1}),
    ("tabddpm", {"n_iter": 30, "T": 20}),
])
def test_generator_contract(data, name, params):
    train, fr, _, schema = data
    gen = make_generator(name, schema, seed=0, **params).fit(fr)
    out = gen.sample(300)
    assert list(out.columns) == list(fr.columns)
    assert (out.dtypes == fr.dtypes).all()
    assert out[TARGET].eq(1).all()
    assert out.isna().sum().sum() == 0
    for col in schema.numeric:
        lo, hi = schema.bounds[col]
        assert out[col].between(lo, hi).all(), col
    assert set(out["customer_age"]) <= set(fr["customer_age"])
    assert 0 <= gen.invalid_rate <= 1


def test_tabddpm_reproducible(data):
    _, fr, _, schema = data
    a = make_generator("tabddpm", schema, seed=3, n_iter=20, T=10).fit(fr).sample(50)
    b = make_generator("tabddpm", schema, seed=3, n_iter=20, T=10).fit(fr).sample(50)
    pd.testing.assert_frame_equal(a, b)


def test_quality_flags_copies(data):
    _, fr, holdout, schema = data
    copies = fr.sample(500, random_state=0)
    m = evaluate(fr, copies, holdout, schema, invalid_rate=0.0)
    assert m["exact_copies"] == 500
    assert m["dcr_synth_median"] == 0
    ok, failed = apply_gates(m, GATES)
    assert not ok and "privacy" in failed


def test_quality_real_vs_real_is_indistinguishable(data):
    _, fr, holdout, schema = data
    m = evaluate(fr, holdout, holdout, schema, invalid_rate=0.0)
    assert m["c2st_auc"] < 0.65


def test_toy_forward_process_variance():
    from banksynth.synthetic.toy_diffusion import ToyDDPM
    m = ToyDDPM(T=100)
    x0 = np.zeros((20_000, 2))
    xt = m.q_sample(x0, 99, np.random.default_rng(0))
    assert abs(xt.var() - (1 - m.abar[99])) < 0.02
    assert m.abar[-1] < 0.01          # x_T is (almost) pure noise


def test_seeds_give_different_samples(data):
    """Regression test: SDV used to ignore the seed at sampling time."""
    _, fr, _, schema = data
    a = make_generator("gaussiancopula", schema, seed=0).fit(fr).sample(200)
    b = make_generator("gaussiancopula", schema, seed=1).fit(fr).sample(200)
    c = make_generator("gaussiancopula", schema, seed=0).fit(fr).sample(200)
    assert not a.equals(b)
    pd.testing.assert_frame_equal(a, c)


def test_multinomial_tabddpm_contract(data):
    _, fr, _, schema = data
    gen = make_generator("tabddpm_mn", schema, seed=0, n_iter=30, T=20).fit(fr)
    out = gen.sample(200)
    assert (out.dtypes == fr.dtypes).all() and out.isna().sum().sum() == 0
    assert gen.invalid_rate == 0          # categories are sampled, never out of domain


def test_multinomial_posterior_is_a_distribution():
    import torch
    from banksynth.synthetic.tabddpm import MultinomialTabDDPM
    xt = torch.nn.functional.one_hot(torch.tensor([0, 2, 1]), 3).float()
    x0 = torch.softmax(torch.randn(3, 3), 1)
    p = MultinomialTabDDPM._posterior(xt, x0, torch.tensor(0.9), torch.tensor(0.5), 3)
    assert torch.allclose(p.sum(1), torch.ones(3)) and (p >= 0).all()
