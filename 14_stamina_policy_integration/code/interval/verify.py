"""Strict replay check for fixed-version CPU runs."""

from pathlib import Path
import os, sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def verify(path, ref, models):
    key = ["split", "model"]
    fields = [
        "score",
        "early",
        "long",
        "natural",
        "opponent",
        "unsupported",
        "hc",
        "uc",
        "hi_risk",
        "n_99",
        "n_hi99",
        "n",
        "n_rallies",
        "old_policy_new_rule",
    ]

    def selected(f):
        z = pd.read_csv(f)
        z = z[z.model.isin(models)]
        assert (
            set(z.model) == set(models)
            and set(z.split) == {"test", "validation"}
            and len(z) == 2 * len(models)
        )
        return z.set_index(key).sort_index()[fields]

    a = selected(path / "main_replay.csv")
    b = selected(ref / "main.csv")
    pd.testing.assert_frame_equal(a, b, atol=1e-9, rtol=1e-9, check_dtype=False)
    for name in ["case_stages.csv", "sequences.csv", "time_errors.csv"]:
        pd.testing.assert_frame_equal(
            pd.read_csv(path / name), pd.read_csv(ref / name), atol=1e-9, rtol=1e-9, check_dtype=False
        )
    print("Verified", models)


if __name__ == "__main__":
    verify(
        Path(os.environ["INTERVAL_RUN"]) / "results",
        HERE.parents[1] / "results/runs/20261225-interval-short",
        sys.argv[1:],
    )
