"""Smoke test frozen artifacts, data contracts, and the archived opponent."""

from arena import *


def check_inputs(m):
    d = ready(m)
    q = events(m, "test")
    f = q[q.stroke_no >= 5]
    h = f.state_i.to_numpy(int) % 256
    a = f.action_index.to_numpy(int)
    z = f.prev.to_numpy(int)
    p = d.joint.reshape(256, 8, 8, 16).sum(-1)[h, z]
    assert len(f) == 6144 and (z == 6).sum() == 761 and ((z == 6) & (a == 6)).sum() == 1
    logloss = -np.log(p[np.arange(len(f)), a]).mean()
    assert round(logloss, 3) == 1.062
    print(m, "smash", p[z == 6, 6].mean(), "logloss", logloss)
    assert len(set(q.match_id) & set(events(m, "train").match_id)) == 0
    assert np.allclose(estimate(q).cdf[:, :, -1], 1.0)
    arr = path(d, q, MAIN)
    assert np.isclose(
        1.0 - arr[-1][q.terminal.astype(bool)].mean(),
        0.06499023457605027 if m == "M0" else 0.2657986926737178,
    )
    for seed in SEEDS:
        for mode in ["CQL", "CQL_high", "BC"]:
            net = load_net(m, mode, seed)
            assert torch.isfinite(net(torch.zeros((3, 64)))).all()
    if (R / f"{m}_scores.csv").exists():
        net = load_net(m, "CQL_high", 42)
        u = simulate(d, estimate(q), prepare_cases(m, make_cases(m, "test")), net)
        ref = pd.read_csv(R / f"{m}_scores.csv")
        score = ref[
            (ref.environment == "test_refit") & (ref.method == "CQL_high") & (ref.seed == 42)
        ].score.item()
        assert abs(u[:, 0].mean() - score) < 0.0002


if __name__ == "__main__":
    for m in ["M0", "M3"]:
        check_inputs(m)
    print("Verified")
