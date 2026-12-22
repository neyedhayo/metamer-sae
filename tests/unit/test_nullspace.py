import numpy as np
import pytest

from metamer_sae.evaluation.nullspace import (
    LinearReadout,
    condition_summary,
    dominant_channel_table,
    evaluate_nullspace,
    fit_readout,
    nullspace_contrasts,
    reference_table,
    shared_shift_table,
    shift_metrics,
)

D, K = 20, 4


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


@pytest.fixture
def readout(rng):
    return LinearReadout.from_weights(rng.normal(size=(K, D)), rng.normal(size=K), np.arange(K))


def natural(rng, n):
    """Classes differ only on the first three axes; the other axes are pure nuisance."""
    centres = np.zeros((K, D)); centres[1, 0] = centres[2, 1] = centres[3, 2] = 6
    y = np.arange(n) % K
    return centres[y] + rng.normal(size=(n, D)), y


def test_split_is_an_orthogonal_decomposition(readout, rng):
    d = rng.normal(size=(7, D)); potent, null = readout.split(d)
    assert readout.rank == K - 1
    assert np.allclose(potent + null, d) and np.allclose((potent * null).sum(1), 0)
    m = shift_metrics(readout, np.zeros_like(d), d)
    assert np.allclose(m.potent_l2 ** 2 + m.null_l2 ** 2, m.shift_l2 ** 2)


def test_null_moves_keep_probabilities_and_potent_moves_carry_them(readout, rng):
    x, d = rng.normal(size=(5, D)), 50 * rng.normal(size=(5, D))
    potent, null = readout.split(d)
    assert np.allclose(softmax(readout.logits(x + null)), softmax(readout.logits(x)))
    assert np.allclose(readout.logits(x + potent), readout.logits(x + d))
    assert not shift_metrics(readout, x, x + null).prediction_changed.any()


def test_a_shift_common_to_all_logits_is_null(rng):
    W = rng.normal(size=(K, D)); common = rng.normal(size=D)
    a = LinearReadout.from_weights(W, np.zeros(K), np.arange(K))
    b = LinearReadout.from_weights(W + common, np.zeros(K), np.arange(K))
    d = rng.normal(size=(3, D))
    assert np.allclose(a.split(d)[0], b.split(d)[0])


def test_random_directions_match_rank_over_dimension(readout, rng):
    X, y = natural(rng, 400)
    ref = reference_table(readout, X, y, n_pairs=4000).set_index("reference")
    assert np.isclose(ref.potent_energy_fraction_mean["random_direction"], (K - 1) / D, atol=0.01)


def test_fit_recovers_discriminative_axes_in_raw_units(rng):
    scale = np.linspace(0.1, 10, D)      # unequal channel scales must not leak into the mapped-back weights
    X, y = natural(rng, 2000); Xv, yv = natural(rng, 400)
    r = fit_readout(X * scale, y, Xv * scale, yv, Cs=(1e-2, 1e-1))
    assert (r.predict(Xv * scale) == yv).mean() > 0.95 and len(r.selection) == 2
    signal, nuisance = np.zeros((1, D)), np.zeros((1, D)); signal[0, 0] = nuisance[0, 10] = 1
    gain = lambda v: shift_metrics(r, np.zeros((1, D)), v * scale).logit_change_l2[0]
    assert gain(signal) > 10 * gain(nuisance)


def test_pipeline_separates_null_from_potent_conditions(readout, rng):
    """Standard moves farther, but only in the null space: raw L2 and readout change must disagree."""
    src = rng.normal(size=(12, D)); potent, null = readout.split(rng.normal(size=(12, D)))
    acts = {"source": src, "standard": src + 10 * null, "adversarial": src + potent}
    ids = list(range(100, 112)); t = evaluate_nullspace(readout, ids, acts)
    c = nullspace_contrasts(t, ids, n_boot=200).set_index("contrast").mean_paired_difference
    w = t.pivot(index="stimulus_id", columns="metamer_condition", values="shift_l2")
    assert (w.standard > w.adversarial).all()
    assert c["null_l2 (standard − adversarial)"] > 0 > c["logit_change_l2 (standard − adversarial)"]
    s = shared_shift_table(readout, acts).set_index("metamer_condition").mean_shift_potent_energy_fraction
    assert np.isclose(s.standard, 0, atol=1e-9) and np.isclose(s.adversarial, 1)
    assert set(condition_summary(t, n_boot=100).metamer_condition) == {"standard", "adversarial"}


def test_zero_shift_is_rejected(readout):
    with pytest.raises(ValueError):
        shift_metrics(readout, np.ones((1, D)), np.ones((1, D)))


def test_missing_rows_are_rejected(readout):
    with pytest.raises(ValueError, match="missing"):
        shift_metrics(readout, np.zeros((1, D)), np.full((1, D), np.nan))


def test_dominant_channel_is_found_on_natural_data_and_removed(rng):
    X = rng.normal(size=(500, D)); X[:, 7] *= 30
    src = np.zeros((2, D)); std = src.copy(); std[:, 7] = 4; std[:, 0] = 3
    t = dominant_channel_table(X, [1, 2], {"source": src, "standard": std, "adversarial": std / 2})
    s = t[t.metamer_condition == "standard"]
    assert (t.channel == 7).all() and np.allclose(s.shift_l2, 5) and np.allclose(s.shift_l2_without_channel, 3)
    assert np.allclose(s.channel_share_of_squared_shift, 16 / 25)
