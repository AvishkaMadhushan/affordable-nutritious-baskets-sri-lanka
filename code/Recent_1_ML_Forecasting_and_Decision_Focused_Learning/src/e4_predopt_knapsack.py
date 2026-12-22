"""
E4 - Partial re-run of the official Mandi et al. (2024) benchmark code (predopt-benchmarks-main)
on its Knapsack problem (SEMO energy-price data, Trainer/Data.npz, capacity = 60).

The repo's own driver (Knapsack/testknapsack.py) cannot run unmodified on Python 3.12
(it imports distutils.util.strtobool, removed in 3.12) and loops 10 seeds x 11 configurations.
This script reproduces that driver's loop *exactly* for the capacity-60 entries of the repo's
config.json (same model classes, same hyper-parameters, same data module, same Lightning
Trainer/ModelCheckpoint usage, scheduler=True as in Knapsack/readme.md), with these changes:
  * all 10 seeds (0-9) as in the repo driver; the (config, seed) runs are executed in parallel
    processes (one Lightning run per process, 1 torch thread each) instead of sequentially
  * num_workers = 0 (Windows multiprocessing)
  * DCOL (cvxpylayers QP relaxation) is skipped when cvxpylayers/diffcp cannot be installed
    (no Windows wheel for Python 3.12); everything else is the repo's code.
Outputs: outputs/knapsack/knapsack_cap60_results.csv  (test_regret = mean relative regret).
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import warnings

import numpy as np
import pandas as pd

from common import OUT, PREDOPT

warnings.filterwarnings("ignore")
KDIR = PREDOPT / "Knapsack"
ODIR = OUT / "knapsack"
SEEDS = [int(s) for s in os.environ.get("KNAP_SEEDS", "0,1,2,3,4,5,6,7,8,9").split(",")]
N_JOBS = int(os.environ.get("KNAP_JOBS", "14"))
MAX_EPOCHS = int(os.environ.get("KNAP_EPOCHS", "35"))     # repo default (testknapsack.py)
SKIP = set(x for x in os.environ.get("KNAP_SKIP", "").split(",") if x)


def cvxpylayers_available() -> bool:
    try:
        import cvxpylayers.torch  # noqa: F401
        return True
    except Exception:
        return False


def stub_cvxpylayers():
    """Trainer/comb_solver.py imports cvxpylayers at module level, but only DCOL uses it.
    diffcp (a cvxpylayers dependency) has no Windows wheel for Python 3.12 and needs a C++ compiler,
    so when it is missing we register a stub module and skip DCOL. Repo code is not modified."""
    import types
    if cvxpylayers_available():
        return
    m = types.ModuleType("cvxpylayers"); mt = types.ModuleType("cvxpylayers.torch")

    class CvxpyLayer:  # noqa: D401
        def __init__(self, *a, **k):
            raise ImportError("cvxpylayers unavailable (diffcp not installable on this machine)")
    mt.CvxpyLayer = CvxpyLayer; m.torch = mt
    sys.modules["cvxpylayers"] = m; sys.modules["cvxpylayers.torch"] = mt


def run_one(cfg, seed):
    """One (config, seed) run of the repo's testknapsack.py loop body. Returns a result row."""
    os.chdir(KDIR)                                         # repo uses relative 'Trainer/Data.npz'
    if str(KDIR) not in sys.path:
        sys.path.insert(0, str(KDIR))
    import random
    import warnings as _w; _w.filterwarnings("ignore")
    import logging; logging.getLogger("lightning.pytorch").setLevel(logging.ERROR)
    logging.getLogger("pytorch_lightning").setLevel(logging.ERROR)
    stub_cvxpylayers()
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning import loggers as pl_loggers
    from Trainer import PO_models
    from Trainer.data_utils import KnapsackDataModule
    torch.set_num_threads(1)
    params = dict(cfg)
    modelname = params.pop("model"); capacity = params.pop("capacity")
    tag = modelname + ("_" + params["loss"] if "loss" in params else "")
    args = {"lr": 1e-3, "batch_size": 128, "max_epochs": MAX_EPOCHS, "scheduler": True, "num_workers": 0,
            "lambda_val": 1., "sigma": 1., "num_samples": 1, "temperature": 1., "nb_iterations": 1, "k": 10,
            "nb_samples": 1, "beta": 10., "mu": 10., "thr": 1e-6, "damping": 1e-8, "tau": 1e-8,
            "growth": 0.05, "loss": ""}                  # = testknapsack.py argparse defaults
    args.update(params)
    modelcls = getattr(PO_models, modelname)
    tmp = ODIR / "_lightning_tmp"
    pl.seed_everything(seed, verbose=False); torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    torch.use_deterministic_algorithms(True)
    ckpt_dir = tmp / f"ckpt_{tag}_seed{seed}"
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    # monitor is commented out in the repo's testknapsack.py -> last-epoch checkpoint is used
    ckpt = ModelCheckpoint(dirpath=str(ckpt_dir), filename="model-{epoch:02d}-{val_regret:.8f}")
    g = torch.Generator(); g.manual_seed(seed)
    data = KnapsackDataModule(capacity=capacity, batch_size=args["batch_size"], generator=g, seed=seed,
                              num_workers=0)
    weights, n_items = data.weights, data.n_items
    kw = {k: v for k, v in args.items() if k not in ("batch_size", "max_epochs", "num_workers")}
    extra = {"init_cache": torch.from_numpy(data.train_df.sol)} if modelname == "CachingPO" else {}
    model = modelcls(weights, capacity, n_items, seed=seed, **extra, **kw)
    trainer = pl.Trainer(max_epochs=args["max_epochs"], min_epochs=1, callbacks=[ckpt],
                         logger=pl_loggers.CSVLogger(str(tmp / "logs"), name=tag, version=seed),
                         enable_progress_bar=False, enable_model_summary=False, accelerator="cpu")
    t1 = time.time()
    try:
        trainer.fit(model, datamodule=data)
        model = modelcls.load_from_checkpoint(ckpt.best_model_path, weights=weights, capacity=capacity,
                                              n_items=n_items, seed=seed, **extra, **kw)
        val = trainer.validate(model, datamodule=data, verbose=False)[0]
        test = trainer.test(model, datamodule=data, verbose=False)[0]
    except Exception as e:                                 # record failures instead of hiding them
        return {"config": tag, "model": modelname, "seed": seed, "capacity": capacity, "error": repr(e)[:300]}
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    return {"config": tag, "model": modelname, "seed": seed, "capacity": capacity,
            **{k: v for k, v in params.items()}, **test, **val, "train_seconds": time.time() - t1}


def check_complete(res: pd.DataFrame, n_expected: int, out_csv) -> bool:
    """True only if every expected run finished. Otherwise the saved results are left untouched,
    the partial table is written next to them as *_INCOMPLETE.csv, and the caller exits with an error
    (a full disk once made 31 of 100 runs fail, and the old code still replaced the complete results)."""
    bad = res[res["error"].notna()] if "error" in res else res.iloc[0:0]
    if len(bad) == 0 and len(res) == n_expected:
        return True
    partial = out_csv.with_name(out_csv.stem + "_INCOMPLETE.csv")
    res.to_csv(partial, index=False)
    if len(bad):
        print("FAILED runs:\n", bad[["config", "seed", "error"]].to_string(index=False))
    print(f"ERROR: {len(res) - len(bad)} of {n_expected} runs finished. The saved results in {out_csv.parent} "
          f"were NOT replaced; the partial table is in {partial.name}. Free disk space and re-run.", flush=True)
    return False


def main():
    from joblib import Parallel, delayed
    skip = set(SKIP)
    if not cvxpylayers_available():
        skip.add("DCOL")
        print("cvxpylayers/diffcp not installed -> DCOL skipped", flush=True)
    configs = [c for c in json.load(open(KDIR / "config.json")) if c["capacity"] == 60 and c["model"] not in skip]
    out_csv = ODIR / "knapsack_cap60_results.csv"
    t0 = time.time()
    jobs = [(cfg, seed) for cfg in configs for seed in SEEDS]
    print(f"{len(jobs)} runs ({len(configs)} configs x {len(SEEDS)} seeds), {N_JOBS} parallel, "
          f"max_epochs={MAX_EPOCHS}", flush=True)
    rows = Parallel(n_jobs=N_JOBS, backend="loky", verbose=10)(delayed(run_one)(c, s) for c, s in jobs)
    res = pd.DataFrame(rows)
    if not check_complete(res, len(jobs), out_csv):
        sys.exit(1)
    res.to_csv(out_csv, index=False)
    summ = res.groupby("config").agg(test_rel_regret_mean=("test_regret", "mean"),
                                     test_rel_regret_sd=("test_regret", "std"),
                                     test_mse_mean=("test_mse", "mean"), n_seeds=("seed", "nunique"),
                                     train_seconds_mean=("train_seconds", "mean")).sort_values(
        "test_rel_regret_mean")
    summ.to_csv(ODIR / "knapsack_cap60_summary.csv")
    print(summ.round(4).to_string())
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
