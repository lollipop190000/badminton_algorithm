"""Recover the original Axelsen events, match the archived profile and refit the contextual one."""

from pathlib import Path
import sys, json, hashlib, csv, io, zipfile, tempfile
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
g = here.parents[2]
src = g / "03_cql_v2_policy"
sys.path[:0] = [str(g / ".runtime"), str(src / "code/scripts")]
import prepare_axelsen_profile as orig
from src.estimate_markov_q import MID_RALLY_ACTIONS
from src.estimate_parity_markov import build_parity_events
from src.merge_datasets import canonicalize_dataset

ax = src / "results/runs/20261202-axelsen-opponent-comparison"
meta = json.loads((ax / "profile_provenance.json").read_text())
shots = list(MID_RALLY_ACTIONS)


def get_events(raw_folder):
    with io.BytesIO() as bio:
        with zipfile.ZipFile(bio, "w", zipfile.ZIP_DEFLATED) as z:
            for rec in csv.DictReader(
                (ax / "file_checksums.csv").open(encoding="utf8")
            ):
                path = rec["archive_path"]
                if not path.endswith(".csv"):
                    continue
                data = (raw_folder / path).read_bytes()
                assert hashlib.sha256(data).hexdigest() == rec["sha256"]
                z.writestr(orig.ARCHIVE_ROOT + path, data)
            for key in ("matches.csv", "file_checksums.csv"):
                z.writestr(orig.ARCHIVE_ROOT + key, (ax / key).read_bytes())
        bio.seek(0)
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            orig.unpack_data(bio, root)
            frames = []
            for ds in orig.DATASETS:
                f, audit = canonicalize_dataset(ds, root / ds)
                f = f[
                    ~f.rally_id.isin(
                        f.loc[~f.actual_rally_winner.isin(["A", "B"]), "rally_id"]
                    )
                ]
                frames.append(f)
    f = pd.concat(frames, ignore_index=True)
    assert set(f.match_id) == set(meta["matches"])
    keys = ["match_id", "set_id", "rally_id", "stroke_no"]
    x = build_parity_events(f, "axelsen").events.merge(
        f[keys + ["player_A", "player_B"]], on=keys, validate="one_to_one"
    )
    is_a = x.player_A.str.contains("AXELSEN", case=False)
    assert (is_a ^ x.player_B.str.contains("AXELSEN", case=False)).all()
    x = x[is_a == x.hitter.eq("A")].copy()
    print("archival events", len(x), "continuing", (x.terminal == 0).sum(), flush=True)
    assert len(x) == 4340 and (x.terminal == 0).sum() == 3938
    pi, target, _ = orig.parameters(x)
    stored = np.load(ax / "profile.npz")
    for k, a in (("pi", pi), ("target", target)):
        np.testing.assert_allclose(a, stored[k], rtol=0, atol=1e-13)
    # Same eligibility convention as 7.8. Hitter and incoming stroke within one rally.
    prev = f[keys + ["shot_type_standardized", "terminal", "hitter"]].rename(
        columns={
            "shot_type_standardized": "prev_type",
            "terminal": "prev_end",
            "hitter": "prev_hitter",
        }
    )
    prev.stroke_no += 1
    r = x[x.stroke_no >= 5].merge(prev, on=keys, how="left", validate="one_to_one")
    assert (
        r.prev_end.eq(0).all()
        and r.prev_hitter.ne(r.hitter).all()
        and r.prev_type.isin(shots).all()
    )
    r["prev"] = r.prev_type.map(dict(zip(shots, range(8))))
    r["zone"] = r.next_zone.where(r.terminal.eq(0), 0).astype(int) - 1
    r = r[keys + ["state_i", "prev", "action_index", "zone", "terminal"]].copy()
    assert r.match_id.nunique() == 20
    print(
        "contextual profile", len(r), "continuing", sum(r.zone >= 0), shots, flush=True
    )
    return r


if __name__ == "__main__":
    from cohort import counts_for, profile

    if len(sys.argv) != 2:
        raise SystemExit(
            "Run after python run.py prepare, with the extracted dataset root as argument."
        )
    raw_folder = Path(sys.argv[1]).resolve()
    events = get_events(raw_folder)
    tests = pd.read_parquet(
        g
        / "14_stamina_policy_integration/results/runs/20261125-opening-cost-ledger-codex/ledger_opening.parquet",
        columns=["split", "match_id"],
    )
    ids = tests[tests.split == "test"].match_id.unique()
    assert len(ids) == 15
    for reduced in [False, True]:
        data = events[~events.match_id.isin(ids)] if reduced else events
        for new, orig_count in zip(counts_for(data), profile(reduced)):
            np.testing.assert_array_equal(new, orig_count)
    print("Both count tensors verified against the original CSVs.")
