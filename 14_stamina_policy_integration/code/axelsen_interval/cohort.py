"""Fit the conditional return model from aggregated stroke counts."""

import numpy as np


def counts_for(r):
    k = r.state_i.to_numpy(int) % 256
    a = r.action_index.to_numpy(int)
    z = r.zone.to_numpy(int)
    prev = r.prev.to_numpy(int)
    use = z >= 0
    cnt = np.zeros((256, 8, 8), int)
    tar = np.zeros((256, 8, 8, 16), int)
    np.add.at(cnt, (k, prev, a), 1)
    np.add.at(tar, (k[use], prev[use], a[use], z[use]), 1)
    return cnt, tar


def fit_one(cnt, alphas):
    prior = cnt.sum(axis=(0, 1), keepdims=True) + 0.5
    prior /= prior.sum(-1, keepdims=True)
    for n, alpha in zip((1, 16, 256), alphas):
        counts = cnt.reshape((-1, n) + cnt.shape[1:]).sum(axis=0)
        prior = (counts + alpha * prior[np.arange(n) % len(prior)]) / (
            counts.sum(-1, keepdims=True) + alpha
        )
    return prior


def refit(cnt, tar):
    pi = fit_one(cnt, [1, 5, 200])
    target = fit_one(tar, [80, 20, 200])
    np.testing.assert_allclose((pi[..., None] * target).sum((2, 3)), 1.0, atol=1e-13)
    return pi, target


def profile(exclude_overlap=False):
    from pathlib import Path

    prefix = "excluded" if exclude_overlap else "all"
    with np.load(Path(__file__).with_name("counts.npz"), allow_pickle=False) as data:
        return data[prefix + "_shots"], data[prefix + "_zones"]
