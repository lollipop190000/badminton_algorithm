from paths_ax import *
import os
import json


def evaluate():
    os.chdir(here)
    set_num_threads(5)
    d = ready("M0")
    tab, ht = gettab(d)
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test", 50))
    gp = read_p(d, "generic")
    u = rollout(d, env, cases, gp, ht, tab)
    print("generic reference", stats(u)["score"])
    assert np.isclose(stats(u)["score"], 0.8064583333333333)
    personal(d)
    env.cdf = d.cdf.copy()
    p = read_p(d)
    # Payoffs and opening recommendations of two policies against the SAME personalized opponent.
    rec = {}
    logs = []
    for name, policy in [("Axelsen", p), ("General", gp)]:
        q = rollout(d, env, cases, policy, ht, tab)
        rec[name] = q
        logs.append(dict(method=name, seed=0, **stats(q)))
        print(name, logs[-1], flush=True)
    ix = pd.DataFrame(
        {
            k: np.concatenate([c[k].to_numpy() for c in cases])
            for k in (
                "rally_id",
                "match_id",
                "opening_state",
                "opening_incoming",
                "focal",
            )
        }
    )
    assert len(ix) == 40800 and ix.rally_id.nunique() == 816
    for tag, arr in rec.items():
        ix[tag] = arr[:, 3].astype(int)
        ix[tag + "_score"] = arr[:, 0]
    assert ix.groupby("rally_id")[["General", "Axelsen"]].nunique().max().max() == 1
    first = (
        ix.drop_duplicates("rally_id")
        .drop(columns=["Axelsen_score", "General_score"])
        .copy()
    )
    first["shot_diff"] = first.Axelsen // 16 != first.General // 16
    first["zone_diff"] = first.Axelsen % 16 != first.General % 16
    first["zone_only"] = first.zone_diff & ~first.shot_diff
    first["shot_only"] = first.shot_diff & ~first.zone_diff
    first["both_diff"] = first.shot_diff & first.zone_diff
    first["changed"] = first.zone_diff | first.shot_diff
    first["n_support"] = [
        d.obs[i, u] for i, u in zip(first.opening_state, first.Axelsen)
    ]
    first["against_profile_match"] = first.match_id.isin(
        json.loads((AX_SOURCE / "profile_matches.json").read_text())
    )
    first.to_csv("openings816.csv", index=False)
    sel = [
        "changed",
        "shot_diff",
        "zone_diff",
        "zone_only",
        "shot_only",
        "both_diff",
        "against_profile_match",
    ]
    print(
        "changes",
        first[sel].sum().to_dict(),
        first[first.against_profile_match].match_id.nunique(),
    )
    ix.to_csv("mc_paths.csv.gz", index=False)
    print("paired", (ix.Axelsen_score - ix.General_score).mean(), flush=True)
    for method in ["BC", "CQL", "CQL_high"]:
        for seed in [42, 43, 44, 45, 46]:
            net = network()
            net.load_state_dict(
                torch.load(
                    recorded / f"M0_{method}_{seed}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            )
            net.eval()
            x = rollout(d, env, cases, net, None, tab)
            logs.append(dict(method=method, seed=seed, **stats(x)))
    z = pd.DataFrame(logs)
    z.to_csv("policy_eval.csv", index=False)
    print(z.groupby("method").score.agg(["mean", "min", "max"]))
    # Same evaluation, with no depletion on unseen continuations.
    h0 = d.obs == 0
    alt = tuple(x.copy() for x in tab)
    for w in alt:
        w[..., h0] = 0.0
    scores = []
    for name, policy in [("Axelsen", p), ("General", gp)]:
        q = rollout(d, env, cases, policy, ht, alt)
        scores.append(dict(method=name, **stats(q)))
    pd.DataFrame(scores).to_csv("seen_only.csv", index=False)
    print("seen only", [f["score"] for f in scores])


if __name__ == "__main__":
    evaluate()
