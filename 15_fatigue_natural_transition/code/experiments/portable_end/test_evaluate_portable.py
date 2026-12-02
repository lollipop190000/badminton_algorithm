"""Checks for the prespecified portable-model comparisons."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

try:
    import evaluate_portable as portable
except ModuleNotFoundError as error:
    if error.name != "evaluate_portable":
        raise
    portable = None


class PortableEvaluationTest(unittest.TestCase):
    def test_exact_match_sensitivity_respects_unequal_contact_counts(self):
        self.assertIsNotNone(portable, "portable evaluator is not implemented")
        difference = np.array([-1., .25, .25, .25])
        matches = np.array(["small", "large", "large", "large"])
        summary, ledger = portable.match_comparison(difference, matches, exact=True)
        self.assertAlmostEqual(summary["delta"], -0.0625)
        self.assertEqual(summary["sign_p_one_sided"], 0.75)
        self.assertEqual(summary["sign_flip_p_one_sided"], 0.5)
        self.assertEqual(summary["sign_flip_assignments"], 4)
        by_match = {entry["match_id"]: entry for entry in ledger}
        self.assertAlmostEqual(by_match["small"]["leave_one_out_delta"], 0.25)
        self.assertAlmostEqual(by_match["large"]["leave_one_out_delta"], -1.0)

    def test_fresh_interval_uses_the_prespecified_quantile_and_match_signs(self):
        self.assertIsNotNone(portable, "portable evaluator is not implemented")
        difference = np.linspace(-.003, -.002, 9)
        matches = [f"m{index}" for index in range(9)]
        result, _ = portable.match_comparison(
            difference, matches, upper_quantile=0.9875, exact=True
        )
        self.assertAlmostEqual(result["delta"], -0.0025)
        self.assertEqual(result["upper_quantile"], 0.9875)
        self.assertEqual(result["sign_p_one_sided"], 1 / 512)
        self.assertEqual(result["sign_flip_p_one_sided"], 1 / 512)
        self.assertLess(result["ci_high"], 0.0)

    def test_confirmation_refuses_failed_development_freeze_before_opening_sources(self):
        self.assertIsNotNone(portable, "portable evaluator is not implemented")
        with TemporaryDirectory() as directory:
            out = Path(directory)
            freeze = out / "selection_frozen.json"
            freeze.write_text('{"development_gate":{"met":false}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Development gate failed"):
                portable.confirm(out, portable.common.file_digest(freeze), None)

    def test_untyped_contact_bounds_take_best_and_worst_per_row(self):
        self.assertIsNotNone(portable, "portable evaluator is not implemented")
        typed = np.array([-.2, -.1, -.2])
        by_action = np.array([[-.4, .3], [.1, -.7]])
        summary, lower, upper = portable.partial_bounds(typed, by_action)
        self.assertEqual(summary["strokes"], 5)
        self.assertEqual(summary["untyped_strokes"], 2)
        np.testing.assert_allclose(lower, [-.4, -.7])
        np.testing.assert_allclose(upper, [.1, .3])
        self.assertAlmostEqual(summary["lower_delta_nll"], -.32)
        self.assertAlmostEqual(summary["upper_delta_nll"], -.02)


if __name__ == "__main__":
    unittest.main()
