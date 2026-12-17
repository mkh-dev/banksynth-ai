"""J1 benchmark (M2): generators, quality gates, augmentation (E1-E3) and TSTR (E4).

Usage
-----
    python scripts/prepare_data.py                     # once: Base.csv -> Base.parquet
    python scripts/run_j1.py generate                  # train the 5 generators x 5 seeds, quality checks
    python scripts/run_j1.py detect                    # E1a, E1b, E2, E3 x ratios x seeds
    python scripts/run_j1.py tstr                      # E4: train on synthetic, test on real
    python scripts/analyse_j1.py                       # tables, H1 decision, figures

Every stage is resumable: finished items are skipped. Options:
    --seeds 0 1   --generators tvae tabddpm   --quick (tiny settings, pipeline check only)

Outputs in experiments/j1/: quality.csv, runs.csv, tstr.csv, generator_logs/*.json.
Synthetic sets go to data/synthetic/ (not versioned: CC BY-NC-SA data).

macOS note: PyTorch ships its own OpenMP runtime; LightGBM from pip links Homebrew's libomp.
Both in one process can crash (exit 139) or hang. Fix used for the reported runs:
    install_name_tool -change @rpath/libomp.dylib <site-packages>/torch/lib/libomp.dylib \
        <site-packages>/lightgbm/lib/lib_lightgbm.dylib && codesign -f -s - <same file>
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
import pandas as pd

from banksynth.config import load_config, resolve
import json

from banksynth.j1 import ResultStore, energy_tracker, fit_and_score, load_split, save_json, tune_detector
from banksynth.synthetic.generators import frauds_only, make_generator
from banksynth.synthetic.quality import apply_gates, evaluate
from banksynth.synthetic.schema import TARGET, infer_schema


def _quick(cfg: dict) -> dict:
    cfg["generators"] = {"smotenc": {}, "gaussiancopula": {}, "ctgan": {"epochs": 2},
                         "tvae": {"epochs": 2}, "tabddpm": {"n_iter": 200, "T": 100}}
    cfg["tstr"]["generators"] = {"gaussiancopula": {}, "tabddpm": {"n_iter": 200, "T": 100}}
    cfg["detector"]["n_estimators"] = 50
    cfg["output_dir"] = cfg["output_dir"] + "_quick"
    return cfg


def synth_path(gen: str, seed: int, quick: bool, kind: str = "frauds"):
    suffix = "_quick" if quick else ""
    return resolve(f"data/synthetic/j1{suffix}/{kind}_{gen}_seed{seed}.parquet")


def stage_generate(cfg, split, seeds, gens, quick):
    out = resolve(cfg["output_dir"])
    store = ResultStore(out / "quality.csv", ["generator", "seed"])
    train_fr = frauds_only(split.train)
    holdout_fr = frauds_only(split.valid)
    schema = infer_schema(split.train)
    n_max = int(max(cfg["ratios"]) * len(train_fr))
    n_eval = int(cfg["main_ratio"] * len(train_fr))
    for seed in seeds:
        for gen in gens:
            path = synth_path(gen, seed, quick)
            if store.done(generator=gen, seed=seed) and path.exists():
                print(f"[skip] {gen} seed={seed}")
                continue
            params = cfg["generators"][gen]
            g = make_generator(gen, schema, seed=seed, **params)
            with energy_tracker() as e:
                g.fit(train_fr)
                synth = g.sample(n_max)
            path.parent.mkdir(parents=True, exist_ok=True)
            synth.to_parquet(path, index=False)
            t0 = time.perf_counter()
            q = evaluate(train_fr, synth.iloc[:n_eval], holdout_fr, schema, g.invalid_rate, seed)
            ok, failed = apply_gates(q, cfg["gates"])
            row = {"generator": gen, "seed": seed, "n_synth": n_max, **q, "accepted": ok,
                   "failed_gates": "|".join(failed), "fit_seconds": round(g.fit_seconds, 1),
                   "sample_seconds": round(g.sample_seconds, 1),
                   "quality_seconds": round(time.perf_counter() - t0, 1),
                   "energy_kwh_est": e["energy_kwh"], "co2_kg_est": e["co2_kg"], "params": str(params)}
            store.add(row)
            if gen in ("tabddpm", "tabddpm_mn"):
                import torch  # keep the trained model: the ablations re-sample from it
                torch.save(g._model, synth_path(gen, seed, quick, kind="model").with_suffix(".pt"))
                save_json({"loss_every_100_it": g.loss_history},
                          out / "generator_logs" / f"{gen}_seed{seed}_loss.json")
            print(f"{gen:15s} seed={seed} fit={g.fit_seconds:6.1f}s KS={q['ks_mean']:.3f} "
                  f"TVD={q['tvd_mean']:.3f} C2ST={q['c2st_auc']:.3f} DCR={q['dcr_ratio']:.2f} "
                  f"copies={q['exact_copies']} -> {'ACCEPTED' if ok else 'rejected: ' + ','.join(failed)}",
                  flush=True)


def stage_detect(cfg, split, seeds, gens, quick):
    out = resolve(cfg["output_dir"])
    store = ResultStore(out / "runs.csv", ["experiment", "generator", "ratio", "seed"])
    scores_dir = out / "scores"
    scores_dir.mkdir(parents=True, exist_ok=True)
    n_real = int(split.train[TARGET].sum())
    tuned = out / "detector_tuning.json"
    if not tuned.exists():
        save_json(tune_detector(cfg, split, n_trials=3 if quick else 20), tuned)
    cfg["detector_tuned"] = json.loads(tuned.read_text())["best"]
    print("detector params (frozen for every strategy):", cfg["detector_tuned"], flush=True)
    legit = split.train[split.train[TARGET] == 0]

    def run(experiment, generator, ratio, seed, train, class_weight=False):
        key = dict(experiment=experiment, generator=generator, ratio=ratio, seed=seed)
        if store.done(**key):
            return
        res, s_te = fit_and_score(cfg, train, split, seed, class_weight)
        store.add({**key, **res})
        np.save(scores_dir / f"{experiment}_{generator}_{ratio}_seed{seed}.npy", s_te.astype(np.float32))
        print(f"{experiment:4s} {generator:15s} r={ratio:<4} seed={seed} PR-AUC={res['pr_auc']:.4f} "
              f"recall@5%FPR={res['recall_at_5fpr']:.4f} ({res['detector_fit_seconds']:.0f}s)", flush=True)

    for seed in seeds:
        run("E1a", "none", 0.0, seed, split.train)
        run("E1b", "class_weight", 0.0, seed, split.train, class_weight=True)
        for gen in gens:
            path = synth_path(gen, seed, quick)
            if not path.exists():
                print(f"[missing] {path.name}: run the generate stage first")
                continue
            synth = pd.read_parquet(path)
            for ratio in cfg["ratios"]:
                extra = synth.iloc[: int(ratio * n_real)]
                train = pd.concat([split.train, extra], ignore_index=True)
                run("E2" if gen == "smotenc" else "E3", gen, ratio, seed, train)
            if gen != "smotenc":
                # E4 (cahier des charges 12.1): synthetic frauds ONLY + real legitimate rows
                train = pd.concat([legit, synth.iloc[:n_real]], ignore_index=True)
                run("E4", gen, 1.0, seed, train)


def stage_tstr(cfg, split, seeds, quick):
    """E4: generators learn (features + fraud_bool) on a stratified train sample."""
    out = resolve(cfg["output_dir"])
    store = ResultStore(out / "tstr.csv", ["generator", "seed"])
    t = cfg["tstr"]
    for seed in seeds:
        fr = frauds_only(split.train)
        legit = split.train[split.train[TARGET] == 0].sample(t["n_legit"], random_state=seed)
        real = pd.concat([fr, legit], ignore_index=True).sample(frac=1, random_state=seed)
        real = real.reset_index(drop=True)
        schema = infer_schema(split.train, with_target=True)
        if not store.done(generator="real_TRTR", seed=seed):
            res, _ = fit_and_score(cfg, real, split, seed)
            store.add({"generator": "real_TRTR", "seed": seed, **res})
            print(f"TRTR seed={seed} PR-AUC={res['pr_auc']:.4f} recall={res['recall_at_5fpr']:.4f}", flush=True)
        for gen, params in t["generators"].items():
            if store.done(generator=gen, seed=seed):
                continue
            g = make_generator(gen, schema, seed=seed, **params)
            with energy_tracker() as e:
                g.fit(real)
                synth = g.sample(len(real))
            synth.to_parquet(synth_path(gen, seed, quick, kind="joint"), index=False)
            res, _ = fit_and_score(cfg, synth, split, seed)
            store.add({"generator": gen, "seed": seed, **res, "synth_fraud_rate": float(synth[TARGET].mean()),
                       "real_fraud_rate": float(real[TARGET].mean()), "fit_seconds": round(g.fit_seconds, 1),
                       "energy_kwh_est": e["energy_kwh"]})
            print(f"TSTR {gen:15s} seed={seed} PR-AUC={res['pr_auc']:.4f} recall={res['recall_at_5fpr']:.4f} "
                  f"fraud_rate={synth[TARGET].mean():.3f} fit={g.fit_seconds:.0f}s", flush=True)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["generate", "detect", "tstr", "all"],
                   help="tstr = optional joint-table variant of E4 (not in the main benchmark)")
    p.add_argument("--config", default="configs/j1.yaml")
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--generators", nargs="+")
    p.add_argument("--quick", action="store_true", help="tiny settings to check the pipeline")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    if a.quick:
        cfg = _quick(cfg)
    seeds = a.seeds or cfg["seeds"]
    gens = a.generators or list(cfg["generators"])
    split = load_split(cfg, resolve(cfg["data"]["path"]))
    print(split.summary(TARGET).to_string(index=False), flush=True)
    if a.stage in ("generate", "all"):
        stage_generate(cfg, split, seeds, gens, a.quick)
    if a.stage in ("detect", "all"):
        stage_detect(cfg, split, seeds, gens, a.quick)
    if a.stage == "tstr":
        stage_tstr(cfg, split, a.seeds or cfg["tstr"]["seeds"], a.quick)
    return 0


if __name__ == "__main__":
    sys.exit(main())
