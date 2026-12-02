"""Tests for the predeclared improvement thresholds in the mechanics comparison."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import evaluate_mechanics as mechanics
except ModuleNotFoundError as error:
    if error.name != "evaluate_mechanics":
        raise
    mechanics = None


class MechanicsEvaluationTest(unittest.TestCase):
    def test_stroke_weighted_reference_loss_sets_relative_minimum(self):
        self.assertIsNotNone(mechanics, "mechanics evaluator is not implemented")
        for reference, delta, upper, passed in [
            (.50, -.010, -.004, True),
            (.50, -.0099, -.004, False),
            (.50, -.013, .0001, False),
            (.01, -.0009, -.0001, False),
        ]:
            with self.subTest(reference=reference, delta=delta, upper=upper):
                result = mechanics.effect_gate(
                    {"delta": delta, "ci_high": upper}, reference, relative_minimum=.02
                )
                self.assertEqual(result["met"], passed)
                self.assertAlmostEqual(result["relative_improvement"], -delta / reference)

    def test_failed_development_freeze_stops_before_loading_confirmatory_sources(self):
        self.assertIsNotNone(mechanics)
        with TemporaryDirectory() as temporary:
            out = Path(temporary)
            checkpoint = out / "selection_frozen.json"
            checkpoint.write_text('{"development_gate":{"met":false}}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Development gate failed"):
                mechanics.confirm(out, mechanics.common.file_digest(checkpoint))


if __name__ == "__main__":
    unittest.main()
