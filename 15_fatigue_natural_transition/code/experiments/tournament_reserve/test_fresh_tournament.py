"""Synthetic checks for the sealed fresh label gate and exact cluster quantiles."""

from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

import fresh_tournament as fresh


class FreshGateTest(unittest.TestCase):
    def test_exact_cluster_bootstrap_equals_ordered_draw_enumeration(self):
        counts = np.array([12, 5, 2])
        sums = np.array([.10, -.08, -.01])
        bounds = fresh.exact_cluster_bounds(sums, counts, .91)
        ordered = sorted(
            sum(sums[i] for i in draw) / sum(counts[i] for i in draw)
            for draw in product(range(3), repeat=3)
        )
        np.testing.assert_allclose(bounds, [ordered[2], ordered[24]])

    def test_preflight_metadata_has_no_label_and_subset_reader_excludes_extra_match(self):
        full = (*fresh.FRESH_IDS, "other")
        rows = pd.DataFrame({
            "match_id": full, "set_id": 1, "rally_id": range(1, 10), "stroke_no": 1,
            "shot": "serve", "actor_a": True, "event": ["C2"] * 8 + ["must-not-return"],
        })
        with TemporaryDirectory() as temp:
            labels, predictor = (Path(temp) / path for path in ("labels.parquet", "predictors.parquet"))
            rows.to_parquet(labels, index=False)
            rows.drop(columns="event").to_parquet(predictor, index=False)
            table = fresh.verify_tables(labels, predictor)
            self.assertEqual(sum(table["scorable_rows"].values()), 8)
            self.assertFalse(table["event_column_read"])
            observed = fresh.join_confirmed_labels(labels, predictor)
            self.assertEqual(set(observed.match_id), set(fresh.FRESH_IDS))
            self.assertEqual(set(observed.event), {"C2"})


if __name__ == "__main__":
    unittest.main()
