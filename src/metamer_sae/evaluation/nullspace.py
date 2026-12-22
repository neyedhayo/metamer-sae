"""Null-space test: how much of a source->metamer shift can a linear object readout see?

A multinomial logistic readout ``logits = W x + b`` is fit on natural TRAIN activations only. Softmax ignores a
constant added to every logit, so only the class-centred weights matter. Their row space (rank <= classes - 1) is the
*potent* subspace; its orthogonal complement is the *null* space. Moving x inside the null space leaves every class
probability unchanged. "Null" is always relative to THIS readout, not to human perception.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..statistics.paired import bootstrap_mean_ci, holm_bonferroni, paired_test_summary

DEFAULT_CS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
CONDITIONS = ("standard", "adversarial")


@dataclass
class LinearReadout:
    weights: np.ndarray      # (classes, D), centred over classes
    intercept: np.ndarray    # (classes,), centred over classes
    classes: np.ndarray
    C: float
    selection: pd.DataFrame  # validation accuracy per candidate C
    basis: np.ndarray        # (rank, D), orthonormal rows spanning the potent subspace

    @classmethod
    def from_weights(cls, W, b, classes, C=np.nan, selection=None, tol=1e-8) -> LinearReadout:
        W, b = np.asarray(W, np.float64), np.asarray(b, np.float64)
        W, b = W - W.mean(0), b - b.mean()
        _, s, Vt = np.linalg.svd(W, full_matrices=False)
        if not s[0] > 0:
            raise ValueError("readout has no class-discriminating weights")
        return cls(W, b, np.asarray(classes), float(C), selection if selection is not None else pd.DataFrame(),
                   Vt[s > tol * s[0]])

    @property
    def rank(self) -> int:
        return len(self.basis)

    def logits(self, X) -> np.ndarray:
        return np.asarray(X, np.float64) @ self.weights.T + self.intercept

    def predict(self, X) -> np.ndarray:
        return self.classes[self.logits(X).argmax(1)]

    def split(self, D) -> tuple[np.ndarray, np.ndarray]:
        """Orthogonal decomposition D = potent + null."""
        D = np.asarray(D, np.float64)
        potent = (D @ self.basis.T) @ self.basis
        return potent, D - potent


def fit_readout(X, y, X_val, y_val, Cs=DEFAULT_CS, max_iter=2000) -> LinearReadout:
    """Natural images only. Channels are standardised for the fit, then weights are mapped back to raw units.
    C is chosen on natural validation accuracy (ties go to the stronger penalty)."""
    from sklearn.linear_model import LogisticRegression
    X, X_val = np.asarray(X, np.float64), np.asarray(X_val, np.float64)
    if X.shape[1] != X_val.shape[1]:
        raise ValueError("train and validation dimensions differ")
    mu, sd = X.mean(0), X.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    rows, best = [], None
    for C in sorted(Cs):
        m = LogisticRegression(C=C, max_iter=max_iter).fit((X - mu) / sd, y)
        if len(m.classes_) < 3:
            raise ValueError("the readout needs at least three classes")
        acc = float(m.score((X_val - mu) / sd, y_val))
        rows.append({"C": C, "validation_accuracy": acc, "converged": bool(np.max(m.n_iter_) < max_iter)})
        if best is None or acc > best[0]:
            best = (acc, C, m)
    _, C, m = best
    W = m.coef_ / sd
    return LinearReadout.from_weights(W, m.intercept_ - W @ mu, m.classes_, C, pd.DataFrame(rows))


def shift_metrics(readout: LinearReadout, base, moved) -> pd.DataFrame:
    """One row per shift. ``readout_gain`` is the centred-logit change per unit of shift length."""
    base, moved = np.asarray(base, np.float64), np.asarray(moved, np.float64)
    if not (np.isfinite(base).all() and np.isfinite(moved).all()):
        raise ValueError("activations contain missing or non-finite values")
    D = moved - base
    potent, null = readout.split(D)
    length = np.linalg.norm(D, axis=1)
    if (length == 0).any():
        raise ValueError("zero-length shift")
    change = np.linalg.norm(D @ readout.weights.T, axis=1)
    before = readout.predict(base)
    return pd.DataFrame({
        "shift_l2": length, "potent_l2": np.linalg.norm(potent, axis=1), "null_l2": np.linalg.norm(null, axis=1),
        "potent_energy_fraction": (potent ** 2).sum(1) / length ** 2,
        "logit_change_l2": change, "readout_gain": change / length,
        "prediction_before": before, "prediction_after": readout.predict(moved),
        "prediction_changed": before != readout.predict(moved)})


def natural_pairs(y, n_pairs=5000, seed=20261119) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Index pairs of natural images: same class and different class."""
    y, rng = np.asarray(y), np.random.default_rng(seed)
    i, j = rng.integers(0, len(y), (2, n_pairs * 40))
    same = (y[i] == y[j]) & (i != j)
    diff = y[i] != y[j]
    return {"natural_same_class": (i[same][:n_pairs], j[same][:n_pairs]),
            "natural_different_class": (i[diff][:n_pairs], j[diff][:n_pairs])}


def reference_table(readout: LinearReadout, X_val, y_val, n_pairs=5000, seed=20261119) -> pd.DataFrame:
    """Yardsticks: random directions of any orientation, and real differences between natural images.
    Natural differences are the fair comparison, because activations do not fill all D dimensions evenly."""
    X_val = np.asarray(X_val, np.float64)
    rng = np.random.default_rng(seed)
    R = rng.standard_normal((n_pairs, X_val.shape[1]))
    zero = np.zeros_like(R)
    tabs = {"random_direction": shift_metrics(readout, zero, R / np.linalg.norm(R, axis=1, keepdims=True))}
    for name, (i, j) in natural_pairs(y_val, n_pairs, seed).items():
        tabs[name] = shift_metrics(readout, X_val[i], X_val[j])
    return pd.DataFrame([{"reference": k, "n": len(t), **{f"{c}_{q}": float(getattr(t[c], q)())
                          for c in ("potent_energy_fraction", "readout_gain") for q in ("mean", "median")}}
                         for k, t in tabs.items()])


def evaluate_nullspace(readout: LinearReadout, ids, acts: dict[str, np.ndarray]) -> pd.DataFrame:
    """One row per source and condition; the source is the paired unit."""
    out = []
    for c in CONDITIONS:
        t = shift_metrics(readout, acts["source"], acts[c])
        t.insert(0, "stimulus_id", list(ids)); t.insert(1, "metamer_condition", c)
        out.append(t)
    return pd.concat(out, ignore_index=True)


def shared_shift_table(readout: LinearReadout, acts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Split of the MEAN shift over sources (the direction every metamer has in common)."""
    rows = []
    for c in CONDITIONS:
        D = np.asarray(acts[c], np.float64) - np.asarray(acts["source"], np.float64)
        m = D.mean(0)
        t = shift_metrics(readout, np.zeros((1, len(m))), m[None]).iloc[0]
        rows.append({"metamer_condition": c, "energy_along_mean_shift": float(m @ m / (D ** 2).sum(1).mean()),
                     "mean_shift_l2": float(t.shift_l2), "mean_shift_potent_energy_fraction": float(t.potent_energy_fraction),
                     "mean_shift_readout_gain": float(t.readout_gain)})
    return pd.DataFrame(rows)


def dominant_channel_table(X_train, ids, acts: dict[str, np.ndarray]) -> pd.DataFrame:
    """Raw L2 with and without the channel of largest natural TRAIN variance, one row per source and condition.
    A single high-variance channel can dominate raw L2, PCA and any "shared direction"."""
    var = np.asarray(X_train, np.float64).var(0)
    k = int(var.argmax())
    out = []
    for c in CONDITIONS:
        D = np.asarray(acts[c], np.float64) - np.asarray(acts["source"], np.float64)
        total = (D ** 2).sum(1)
        out.append(pd.DataFrame({"stimulus_id": list(ids), "metamer_condition": c, "channel": k,
                                 "channel_share_of_natural_variance": var[k] / var.sum(), "channel_shift": D[:, k],
                                 "channel_share_of_squared_shift": D[:, k] ** 2 / total, "shift_l2": np.sqrt(total),
                                 "shift_l2_without_channel": np.linalg.norm(np.delete(D, k, axis=1), axis=1)}))
    return pd.concat(out, ignore_index=True)


NULLSPACE_CONTRASTS = {
    "potent_l2": "Positive: standard shifts are longer in the directions the readout uses.",
    "null_l2": "Positive: standard shifts are longer in the directions the readout ignores.",
    "potent_energy_fraction": "Positive: a larger SHARE of the standard shift is visible to the readout.",
    "logit_change_l2": "Positive: standard metamers change the class scores more.",
    "readout_gain": "Positive: standard shifts change the class scores more per unit of length.",
}


def nullspace_contrasts(table: pd.DataFrame, ids, n_boot=10000, seed=20261119) -> pd.DataFrame:
    """Paired standard - adversarial contrasts; the source is the unit. Holm runs over these contrasts only."""
    rows = []
    for col, note in NULLSPACE_CONTRASTS.items():
        w = table.pivot(index="stimulus_id", columns="metamer_condition", values=col).loc[list(ids)]
        rows.append(paired_test_summary(w.standard, w.adversarial, f"{col} (standard − adversarial)", note,
                                        "standard", "adversarial", n_boot, seed))
    df = pd.DataFrame(rows).rename(columns={"n_standard_farther": "n_standard_larger"})
    df["wilcoxon_p_holm"] = holm_bonferroni(df.wilcoxon_p_two_sided)
    return df


def condition_summary(table: pd.DataFrame, n_boot=10000, seed=20261119) -> pd.DataFrame:
    rows = []
    for c, g in table.groupby("metamer_condition", sort=False):
        for col in ("shift_l2", *NULLSPACE_CONTRASTS):
            lo, hi = bootstrap_mean_ci(g[col], n_boot, seed)
            rows.append({"metamer_condition": c, "metric": col, "n": len(g), "mean": float(g[col].mean()),
                         "bootstrap_95ci_low": lo, "bootstrap_95ci_high": hi})
        rows.append({"metamer_condition": c, "metric": "prediction_changed", "n": len(g),
                     "mean": float(g.prediction_changed.mean())})
    return pd.DataFrame(rows)
