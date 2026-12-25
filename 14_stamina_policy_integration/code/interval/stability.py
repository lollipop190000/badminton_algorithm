from metrics import *


def replay(names):
    set_num_threads(4)
    d = ready("M0")
    env, rr = held(d, "test")
    cases = prepare_cases("M0", make_cases("M0", "test"))
    rows = []
    for name in names:
        arg, p, tab, ht = load_result(d, name)
        for k in range(5):
            r = stats(rollout(d, env, cases, p, ht, tab, offset=k * 819043))
            rows.append(dict(model=name, rep=k, offset=k * 819043, **r))
            print(name, k, round(r["score"], 6), flush=True)
        del tab, p, ht
    pd.DataFrame(rows).to_csv(out / ("seeds_" + names[0] + ".csv"), index=False)
    print(pd.DataFrame(rows).groupby("model").score.agg(["mean", "std"]))


if __name__ == "__main__":
    replay(sys.argv[1:])
