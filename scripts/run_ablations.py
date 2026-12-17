"""TabDDPM ablations (dossier v3, section 08), 5 seeds per configuration.

    python scripts/run_j1.py generate --generators tabddpm_mn   # main model, saved
    python scripts/run_j1.py detect                              # tunes and freezes the detector
    python scripts/run_ablations.py                              # this script (resumable)

Questions:
- number of diffusion steps:        T = 1000 (main) vs T = 100
- training length:                  2,000 vs 10,000 (main) vs 30,000 iterations
- quantity generated:               +100 % vs +500 % frauds (main model)
- sampling steps (Green AI lever):  1,000 vs 100 strided steps (main model, no retraining)

Each row: quality of the set (same checks as the main benchmark) and the detector trained
on real data + the set (threshold on validation, one evaluation on test).
Output: experiments/j1/ablations.csv
"""

from __future__ import annotations

import json
import sys

import pandas as pd
import torch

from banksynth.config import load_config, resolve
from banksynth.j1 import ResultStore, energy_tracker, fit_and_score, load_split
from banksynth.synthetic.generators import frauds_only, make_generator, raw_invalid_rate
from banksynth.synthetic.quality import evaluate
from banksynth.synthetic.schema import TARGET, from_generator_frame, infer_schema


def main() -> int:
    cfg = load_config("configs/j1.yaml")
    a = cfg["ablations"]
    out = resolve(cfg["output_dir"])
    cfg["detector_tuned"] = json.loads((out / "detector_tuning.json").read_text())["best"]
    split = load_split(cfg, resolve(cfg["data"]["path"]))
    train_fr, holdout_fr = frauds_only(split.train), frauds_only(split.valid)
    schema = infer_schema(split.train)
    n_real = len(train_fr)
    store = ResultStore(out / "ablations.csv", ["config", "seed"])
    gen_name = a["generator"]
    base = dict(cfg["generators"][gen_name])

    def record(config, seed, synth, invalid, fit_s, sample_s, energy, ratio=1.0, **extra):
        if store.done(config=config, seed=seed):
            return
        q = evaluate(train_fr, synth.iloc[:n_real], holdout_fr, schema, invalid, seed)
        train = pd.concat([split.train, synth.iloc[: int(ratio * n_real)]], ignore_index=True)
        res, _ = fit_and_score(cfg, train, split, seed)
        store.add({"config": config, "seed": seed, "ratio": ratio, **extra, "fit_seconds": fit_s,
                   "sample_seconds": sample_s, "energy_kwh_est": energy,
                   **{k: q[k] for k in ("ks_mean", "tvd_mean", "corr_gap", "c2st_auc", "duplicate_rate",
                                         "exact_copies", "dcr_ratio")},
                   **{k: res[k] for k in ("val_pr_auc", "val_recall_at_5fpr", "pr_auc", "recall_at_5fpr",
                                         "precision", "fpr_ratio_age")}})
        print(f"{config:12s} seed={seed} KS={q['ks_mean']:.3f} C2ST={q['c2st_auc']:.3f} "
              f"PR-AUC={res['pr_auc']:.4f} recall={res['recall_at_5fpr']:.4f} fit={fit_s:.0f}s "
              f"sample={sample_s:.0f}s", flush=True)

    def sample_from(model, n, steps, seed):
        import time
        t0 = time.perf_counter()
        raw = model.sample(n, steps=steps, seed=seed + 10_000)
        return (from_generator_frame(raw, schema, train_fr), raw_invalid_rate(raw, schema),
                time.perf_counter() - t0)

    for seed in a["seeds"]:
        # 1) main model, re-sampled: quantity (+500 %) and number of sampling steps
        mpath = resolve(f"data/synthetic/j1/model_{gen_name}_seed{seed}.pt")
        if not mpath.exists():
            print(f"[missing] {mpath.name}: run `run_j1.py generate --generators {gen_name}` first")
            continue
        model = torch.load(mpath, weights_only=False)
        main_fit = model.fit_seconds
        for steps in a["sample_steps"]:
            for ratio in (a["quantity_ratios"] if steps == base["T"] else [1.0]):
                config = f"main_steps{steps}_x{ratio:g}"
                if store.done(config=config, seed=seed):
                    continue
                with energy_tracker() as e:
                    synth, inv, s_sec = sample_from(model, int(ratio * n_real), steps, seed)
                record(config, seed, synth, inv, main_fit, s_sec, e["energy_kwh"], ratio=ratio,
                       T=base["T"], n_iter=base["n_iter"], sample_steps=steps)
        # 2) retrained variants: number of diffusion steps and training length
        for name, params in a["configs"].items():
            if name == "main" or store.done(config=name, seed=seed):
                continue
            p = {**base, **params}
            g = make_generator(gen_name, schema, seed=seed, **p)
            with energy_tracker() as e:
                g.fit(train_fr)
                synth = g.sample(n_real)
            record(name, seed, synth, g.invalid_rate, g.fit_seconds, g.sample_seconds, e["energy_kwh"],
                   T=p["T"], n_iter=p["n_iter"], sample_steps=p["T"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
