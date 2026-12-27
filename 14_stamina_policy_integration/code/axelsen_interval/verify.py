"""Check the six paths, matched policy scores and exclusion analysis."""

from pathlib import Path
import hashlib
import json
import argparse
import numpy as np
import pandas as pd
from cohort import profile, refit

src = Path(__file__).resolve().parent
stored = src.parents[1] / "results/runs/20261226-axelsen-interval"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(folder=stored):
    full, small = profile(), profile(True)
    for samples, expected in [(full, (3967, 3613)), (small, (2713, 2477))]:
        if tuple(int(x.sum()) for x in samples) != expected:
            raise ValueError("Stroke count mismatch")
        pi, target = refit(*samples)
        np.testing.assert_allclose(pi.sum(-1), 1.0, atol=1e-12, rtol=0)
        np.testing.assert_allclose(target.sum(-1), 1.0, atol=1e-12, rtol=0)
    paths = read(folder / "ax.json")
    assert len(paths) == 6
    ref = read(stored / "ax.json")
    for row, r in zip(paths, ref):
        assert row["history"] == r["history"] and row["first"] == r["first"]
        assert len(row["responses"]) == 3
        for v, a in zip(row["responses"], r["responses"]):
            assert v["shot"] == a["shot"] and v["next"] == a["next"]
            np.testing.assert_allclose(v["p"], a["p"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(row["arrival6"], r["arrival6"], atol=1e-12, rtol=0)
    t = pd.read_csv(
        folder / ("recommendations.csv" if folder == stored else "openings816.csv")
    )
    assert len(t) == 816
    changed = t.Axelsen != t.General
    zone_only = changed & (t.Axelsen // 16 == t.General // 16)
    assert int(changed.sum()) == 238 and int(zone_only.sum()) == 204
    results = pd.read_csv(folder / "policy_eval.csv")
    assert len(results) == 17 and results.n.eq(40800).all()
    refpol = pd.read_csv(stored / "policy_eval.csv")
    pd.testing.assert_frame_equal(
        results, refpol, check_exact=False, rtol=0, atol=1e-10
    )
    alt = read(folder / "checks.json")
    orig = read(stored / "checks.json")
    for key in [
        "bootstrap",
        "score14",
        "generic14",
        "change14",
        "zonly14",
        "n14",
        "cont14",
    ]:
        np.testing.assert_allclose(alt[key], orig[key], rtol=0, atol=1e-10)
    scores = results.groupby("method").score.mean()
    assert scores.Axelsen > scores.General and alt["score14"] < alt["generic14"]
    if folder != stored:
        pd.testing.assert_frame_equal(
            pd.read_csv(folder / "seen_only.csv"),
            pd.read_csv(stored / "seen_only.csv"),
            rtol=0,
            atol=1e-10,
        )
        pd.testing.assert_frame_equal(
            t.drop(columns=["rally_id", "match_id"]),
            pd.read_csv(stored / "recommendations.csv"),
            rtol=0,
            atol=1e-10,
        )
        with (folder / "value.npy").open("rb") as fp:
            h = hashlib.file_digest(fp, "sha256").hexdigest()
        print(
            "Bitwise grid match on this platform:",
            h == read(src / "settings.json")["grid_sha256"],
        )
    print(
        "Verified 6 sequences, 816 recommendations, 17 policy rows and overlap sensitivity."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=stored)
    check(parser.parse_args().output.resolve())
