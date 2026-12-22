"""Orchestration: each function is one stage, executed inside an immutable Run directory."""
from __future__ import annotations
from pathlib import Path

import numpy as np
import pandas as pd

from .config.schema import RunConfig
from .data.splits import load_ledger, split_hash
from .evaluation.paired import evaluate_pairs
from .evaluation.pools import FeatherPools
from .provenance.hashing import sha256_file
from .provenance.run import Run
from .representations.base import RawRepresentation
from .representations.pca import PCABasis, load_pca
from .representations.sae import SAERepresentation, load_topk
from .statistics.paired import contrast_family
from .visualization import figures


def _device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def _load(path):  # natural activations
    return np.load(path, mmap_mode="r")


def build_representations(cfg: RunConfig, device: str | None = None) -> dict:
    device = device or _device()
    basis = load_pca(cfg.pca.artifact, cfg.pca.artifact_sha256)
    mean = np.load(cfg.sae.training_mean)
    s = cfg.sae
    kw = dict(input_dim=s.input_dim, width=s.dictionary_width, top_k=s.top_k, device=device, version=s.version)
    m123, _ = load_topk(s.primary_checkpoint, **kw)
    m42, _ = load_topk(s.replicate_checkpoint, **kw)
    reps = {"raw_384": RawRepresentation(), f"pca_{cfg.pca.primary_components}": basis.view(cfg.pca.primary_components)}
    for k in cfg.pca.sensitivity_components:
        reps[f"pca_{k}"] = basis.view(k)
    reps["sae_seed123"] = SAERepresentation(m123, mean, "sae_seed123", device)
    reps["sae_seed42"] = SAERepresentation(m42, mean, "sae_seed42", device)
    return reps


def open_pools(cfg: RunConfig) -> FeatherPools:
    ledger = load_ledger(cfg.stimuli.split_manifest)
    dirs = {r: Path(cfg.paths.feather_activations) / d for r, d in cfg.paths.feather_role_dirs.items()}
    return FeatherPools(dirs, ledger)


def run_fit_pca(cfg: RunConfig, run_root: str) -> Path:
    """Fit a NEW pooled PCA on natural TRAIN activations (the pilot PCA is never refit)."""
    Xtr = np.asarray(_load(Path(cfg.paths.natural_activations) / "train" / "pooled_activations.npy"))
    Xva = np.asarray(_load(Path(cfg.paths.natural_activations) / "validation" / "pooled_activations.npy"))
    run = Run(run_root, "pca", cfg.model_dump())
    basis = PCABasis.fit(Xtr, cfg.pca.fitted_components)
    basis.save(run.path("basis"))
    ks = [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 160, 192, 256, 320, 384]
    tab = pd.DataFrame(basis.retention_table(Xva, [k for k in ks if k <= cfg.pca.fitted_components]))
    tab.to_csv(run.path("component_retention.csv"), index=False)
    figures.pca_retention_figure(tab, run.path("figures", "pca_retention"))
    run.close({"fit_samples": len(Xtr)})
    return run.dir


def run_train_sae(cfg: RunConfig, run_root: str, seed: int, width: int | None, top_k: int | None) -> Path:
    from .training.train_topk import train_topk
    mean = np.load(cfg.sae.training_mean)
    Xtr = np.asarray(_load(Path(cfg.paths.natural_activations) / "train" / "pooled_activations.npy")) - mean
    Xva = np.asarray(_load(Path(cfg.paths.natural_activations) / "validation" / "pooled_activations.npy")) - mean
    run = Run(run_root, f"topk_seed{seed}", {**cfg.model_dump(), "train_seed": seed})
    res = train_topk(cfg.sae, Xtr, Xva, run.path("model"), seed, width, top_k, _device())
    run.close(res)
    return run.dir


def run_evaluate(cfg: RunConfig, run_root: str) -> tuple[Path, pd.DataFrame, pd.DataFrame]:
    """Development first, then primary evaluation. Reserve rows are never touched."""
    reps = build_representations(cfg)
    pools = open_pools(cfg)
    ev = cfg.evaluation
    run = Run(run_root, "eval", cfg.model_dump(), extra={
        "split_sha256": split_hash(pools.ledger), "pca_sha256": sha256_file(cfg.pca.artifact),
        "sae_checkpoint_sha256": {"seed123": sha256_file(cfg.sae.primary_checkpoint),
                                  "seed42": sha256_file(cfg.sae.replicate_checkpoint)}})
    out = {}
    for split in (ev.development_split, ev.primary_split):
        ids, acts = pools.rows(split)
        stim, pair = evaluate_pairs(split, ids, acts, reps, run_meta={"run_id": run.run_id,
                                    "experiment_id": cfg.experiment.id})
        stim.to_csv(run.path("tables", f"{split}_stimulus_metrics.csv"), index=False)
        pair.to_csv(run.path("tables", f"{split}_paired_metrics.csv"), index=False)
        out[split] = (ids, pair)
    ids, pair = out[ev.primary_split]
    contrasts = contrast_family(pair, ids, [r for r in reps], ev.bootstrap_resamples, ev.bootstrap_seed)
    contrasts.to_csv(run.path("tables", "primary_paired_contrasts_bootstrap.csv"), index=False)
    figures.paired_distance_figure(pair, "distance_l2", list(reps), run.path("figures", "primary_l2_paired"))
    figures.contrast_forest(contrasts, run.path("figures", "primary_contrast_forest"))
    l2 = pair.pivot_table(index=["representation", "stimulus_id"], columns="metamer_condition", values="distance_l2")
    run.close({"n_primary": len(ids), "n_contrasts": len(contrasts),
               "l2_standard_gt_adversarial": {r: int((l2.loc[r].standard > l2.loc[r].adversarial).sum()) for r in reps},
               "max_holm_p": float(contrasts.wilcoxon_p_holm.max()),
               "note": "Model-representation findings only; no human behaviour was loaded."})
    return run.dir, pair, contrasts


def run_nullspace(cfg: RunConfig, run_root: str, split: str = "development", n_pairs: int = 5000) -> Path:
    """Readout fit on natural train, C chosen on natural validation, then applied frozen to one Feather split.
    Needs activations only (no PCA/SAE artifacts). Development is the default; reserve rows stay guarded."""
    from .evaluation import nullspace as ns
    root = Path(cfg.paths.natural_activations)
    X, y = {}, {}
    for s in ("train", "validation"):
        X[s] = np.asarray(_load(root / s / "pooled_activations.npy"))
        y[s] = pd.read_csv(root / s / "metadata.csv").class_wnid.to_numpy()
        if len(X[s]) != len(y[s]):
            raise ValueError(f"{s}: {len(X[s])} activation rows but {len(y[s])} labels")
    pools = open_pools(cfg)
    ids, acts = pools.rows(split)
    readout = ns.fit_readout(X["train"], y["train"], X["validation"], y["validation"])
    ev = cfg.evaluation
    run = Run(run_root, f"nullspace_{split}", {**cfg.model_dump(), "nullspace": {"split": split, "n_pairs": n_pairs,
              "Cs": list(ns.DEFAULT_CS)}}, extra={"split_sha256": split_hash(pools.ledger)})
    table = ns.evaluate_nullspace(readout, ids, acts)
    tabs = {"readout_selection": readout.selection, "shift_split": table,
            "summary": ns.condition_summary(table, ev.bootstrap_resamples, ev.bootstrap_seed),
            "contrasts": ns.nullspace_contrasts(table, ids, ev.bootstrap_resamples, ev.bootstrap_seed),
            "shared_shift": ns.shared_shift_table(readout, acts),
            "dominant_channel": ns.dominant_channel_table(X["train"], ids, acts),
            "references": ns.reference_table(readout, X["validation"], y["validation"], n_pairs, ev.bootstrap_seed)}
    for name, t in tabs.items():
        t.to_csv(run.path("tables", f"{name}.csv"), index=False)
    np.savez(run.path("readout", "readout.npz"), weights=readout.weights, intercept=readout.intercept,
             classes=readout.classes.astype(str), basis=readout.basis)
    figures.nullspace_figure(table, tabs["references"], run.path("figures", "nullspace"))
    run.close({"split": split, "n_sources": len(ids), "readout_C": readout.C, "readout_rank": readout.rank,
               "readout_validation_accuracy": float(readout.selection.validation_accuracy.max()),
               "note": "Null/potent are relative to this natural-image class readout, not to human perception."})
    return run.dir
