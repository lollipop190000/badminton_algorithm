"""Include topic 15's standalone experiments in the usual assembled research test entry point."""

from pathlib import Path
import subprocess
import sys
import unittest


class RallyEndExperimentTests(unittest.TestCase):
    def test_experiment_suites(self):
        relative = Path("15_fatigue_natural_transition/code/experiments")
        root = next(path for path in Path(__file__).resolve().parents if (path / relative).is_dir())
        for folder in ("movement_end", "portable_end", "contact_zone", "contact_offset",
                       "stroke_mechanics", "budget_replay", "fatigue_reserve", "fatigue_context",
                       "observed_reserve", "laboratory_reserve", "capacity_challenge",
                       "long_rally_recovery", "tournament_reserve", "pose_recovery", "integrated_rally",
                       "receiver_arrival"):
            with self.subTest(experiment=folder):
                result = subprocess.run(
                    [sys.executable, "-m", "unittest", "discover", "-v"],
                    cwd=root / relative / folder, capture_output=True, text=True,
                    encoding="utf-8", errors="replace",
                )
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
