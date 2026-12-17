"""DDPM from scratch on two fraud variables, with an ablation on T and the schedule.

    python scripts/run_toy_diffusion.py

Variables: name_email_similarity and credit_risk_score of the real TRAIN frauds.
Reference: the same columns for frauds the model never saw (validation month).
Baselines: a 2D Gaussian fitted on the train frauds, and the train sample itself
(a reference, not a floor: month 6 drifts from months 0-5).

Outputs: experiments/j1/toy_diffusion.csv and assets/j1/toy_diffusion_*.png
"""

from __future__ import annotations

import time

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from banksynth.config import load_config, resolve
from banksynth.j1 import load_split
from banksynth.synthetic.toy_diffusion import ToyDDPM, sliced_wasserstein

COLS = ["name_email_similarity", "credit_risk_score"]


def main() -> int:
    cfg = load_config("configs/j1.yaml")
    split = load_split(cfg, resolve(cfg["data"]["path"]))
    train = split.train.loc[split.train.fraud_bool == 1, COLS].to_numpy(float)
    ref = split.valid.loc[split.valid.fraud_bool == 1, COLS].to_numpy(float)
    rng = np.random.default_rng(0)
    out_dir = resolve("assets/j1")
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    gauss = rng.multivariate_normal(train.mean(0), np.cov(train.T), size=len(train))
    rows.append({"model": "real train sample (reference)", "T": None, "schedule": None,
                 "swd_vs_unseen": sliced_wasserstein(train, ref)})
    rows.append({"model": "2D Gaussian", "T": None, "schedule": None,
                 "swd_vs_unseen": sliced_wasserstein(gauss, ref)})

    best = None
    for schedule in ("linear", "cosine"):
        for T in (50, 200, 1000):
            for seed in (0, 1, 2):
                t0 = time.perf_counter()
                m = ToyDDPM(T=T, schedule=schedule, n_iter=6000, seed=seed).fit(train)
                fit_s = time.perf_counter() - t0
                t1 = time.perf_counter()
                samples = m.sample(len(train))
                rows.append({"model": "DDPM", "T": T, "schedule": schedule, "seed": seed,
                             "swd_vs_unseen": sliced_wasserstein(samples, ref),
                             "credit_score_out_of_range": float(np.mean((samples[:, 1] < -170) | (samples[:, 1] > 389))),
                             "similarity_out_of_range": float(np.mean((samples[:, 0] < 0) | (samples[:, 0] > 1))),
                             "fit_seconds": round(fit_s, 1), "sample_seconds": round(time.perf_counter() - t1, 2),
                             "final_loss": float(np.mean(m.losses[-10:]))})
                print(rows[-1], flush=True)
                if (T, schedule, seed) == (200, "linear", 0):
                    best = m

    df = pd.DataFrame(rows)
    df.to_csv(resolve("experiments/j1/toy_diffusion.csv"), index=False)
    print(df.groupby(["model", "T", "schedule"], dropna=False)["swd_vs_unseen"].agg(["mean", "std"]))

    # Figure 1: forward noising of the real data, and reverse denoising of the model.
    samples, path = best.sample(len(train), return_path=True)
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.6), sharex=False)
    T = best.T
    for ax, t in zip(axes[0], [0, T // 4, T // 2, 3 * T // 4, T - 1]):
        xt = best.q_sample((train - best.mu) / best.sd, t, rng) * best.sd + best.mu
        ax.scatter(xt[:, 0], xt[:, 1], s=1, alpha=0.3, color="#2a6fdb")
        ax.set_title(f"forward  t = {t}")
    for ax, t in zip(axes[1], sorted(path, reverse=True)):
        ax.scatter(path[t][:, 0], path[t][:, 1], s=1, alpha=0.3, color="#d9480f")
        ax.set_title(f"reverse  t = {t}")
    for ax in axes.ravel():
        ax.set_xlabel(COLS[0], fontsize=8)
        ax.set_ylabel(COLS[1], fontsize=8)
    fig.suptitle("DDPM from scratch on two BAF fraud variables (T = 200, linear schedule)")
    fig.tight_layout()
    fig.savefig(out_dir / "toy_diffusion_process.png", dpi=130)

    # Figure 2: real unseen frauds vs Gaussian vs DDPM.
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), sharex=True, sharey=True)
    for ax, (name, pts, col) in zip(axes, [("real frauds, unseen month 6", ref, "#333333"),
                                            ("2D Gaussian baseline", gauss, "#868e96"),
                                            ("DDPM samples", samples, "#d9480f")]):
        ax.scatter(pts[:, 0], pts[:, 1], s=1.5, alpha=0.35, color=col)
        ax.set_title(name)
        ax.set_xlabel(COLS[0])
    axes[0].set_ylabel(COLS[1])
    fig.tight_layout()
    fig.savefig(out_dir / "toy_diffusion_comparison.png", dpi=130)
    print("figures saved in", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
