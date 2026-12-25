from metrics import *


def summary():
    d = ready("M0")
    tab = risk(d, "integrated", 1.5, 1.30)
    old = risk(d, "base")
    rows = []
    for part in ["train", "validation", "test"]:
        rr = real(read_ledger(part), d)
        f = rr.df.copy()
        g = f.groupby("rally_id").action_index
        is_hc = f.action_index.eq(4)
        linked = is_hc & g.shift(2).eq(3)
        exact = linked & g.shift(1).eq(7)
        repeated = linked & (linked.groupby(f.rally_id).cumsum() >= 2)
        original = at(old, 1, rr.h, rr.u, rr.sh, rr.sr)[1]
        proposed = at(tab, 1, rr.h, rr.u, rr.sh, rr.sr)[1]
        for key, mask in [
            ("all_high", is_hc),
            ("hairpin_any_high", linked),
            ("hairpin_under_high", exact),
            ("second_or_later_pair", repeated),
        ]:
            for j in [-1, 0, 1, 2]:
                ix = mask.to_numpy() & ((rr.sr == j) if j >= 0 else True)
                rows.append(
                    dict(
                        split=part,
                        sequence=key,
                        prior_stage=j,
                        n=int(ix.sum()),
                        matches=f.loc[ix, "match_id"].nunique(),
                        original=original[ix].mean() if ix.any() else np.nan,
                        proposed=proposed[ix].mean() if ix.any() else np.nan,
                    )
                )
    df = pd.DataFrame(rows)
    df.to_csv(out / "sequences.csv", index=False)
    stages = [
        dict(stage=k, old=case(old, (12, 13, 2, 4, 4, k)), new=case(tab, (12, 13, 2, 4, 4, k)))
        for k in range(3)
    ]
    pd.DataFrame(stages).to_csv(out / "case_stages.csv", index=False)
    print(df.query('prior_stage in [-1,2] and split!="train"').to_string(index=False))
    print(stages)


if __name__ == "__main__":
    summary()
