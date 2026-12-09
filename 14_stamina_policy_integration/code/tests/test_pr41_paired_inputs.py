"""Exercise file verification and resume through the paired-rollout entry point."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from scripts import compare_pr41_rallies_p50 as paired
from src.incoming_rollout import Case
from src.stamina_environment import StaminaKernel


class PairedInputsTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.args = SimpleNamespace(model='M0_v2', grid=self.root/'grid.npy',
                                    profile=self.root/'profile.npz', out=self.root/'out')
        self.penalty = self.root/'results/runs/20261209-response-strengths-v1/calibration/high/penalties.npz'
        self.penalty.parent.mkdir(parents=True)
        np.savez(self.penalty, context=np.zeros((16, 8, 8)))
        np.savez(self.args.profile, shot_labels=paired.MID_RALLY_ACTIONS,
                 pi=np.full((256, 8, 8), 1/8), target=np.full((256, 8, 8, 16), 1/16))
        self.array = np.zeros((2, 2, 65536, 1))
        np.save(self.args.grid, self.array)
        self.metadata = dict(model='M0_v2', strength='high', policy='incoming', opponent_pr=41,
                             budget_quantiles=[50, 50], total_budgets=[5., 5.], shape=list(self.array.shape),
                             dtype='float64', attempts=[{'solver_residual': 0.}],
                             raw_sha256=paired.digest(self.args.grid), profile_sha256=paired.digest(self.args.profile),
                             penalty_sha256=paired.digest(self.penalty))
        self.save_metadata()
        def constant(value, shape):
            return np.broadcast_to(value, shape)
        hit = constant(1., (2, 4096, 8))
        action = constant(1., (2, 4096, 8, 16))
        costs = SimpleNamespace(cost_a=action, cost_b=action, terminal_a=hit, terminal_b=hit,
                                metadata={'fingerprint': 'test'})
        kernel = StaminaKernel(costs, constant(1/128, (2, 4096, 128)), constant(True, (4096, 128)),
                               constant(1, (4096, 128)), hit, hit * 0., np.zeros(8), np.zeros(8))
        entries = pd.DataFrame(dict(match_id=[1, 2], set_id=1, rally_id=1, state_i=2, incoming=1,
                                    opening_A=0., opening_B=0.))
        case = Case(11, 50, 50, 1, 5., 5., entries, {}, self.args.grid)
        self.checkpoint_hash = 'a' * 64
        def checkpoint(*args):
            return (lambda history, *rest: np.zeros(len(history), dtype=int)), self.checkpoint_hash
        for key, value in dict(TOPIC=self.root, build_environments=lambda *_: (None, None, {'C': kernel}, None),
                               load_ledger=lambda *_: None, StrengthCohort=lambda *_: None,
                               pairs_for_grid=lambda *_: [case], checkpoint_policy=checkpoint).items():
            self.enterContext(patch.object(paired, key, value))
        self.marker = self.args.out/'rollout/incoming/condition_11.json'

    def save_metadata(self):
        (self.root/'grid.json').write_text(json.dumps(self.metadata))

    def test_rejects_same_shape_grid_with_different_bytes(self):
        np.save(self.args.grid, self.array + 1.)
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            paired.run(self.args)
        self.assertFalse(self.args.out.exists())

    def test_resumes_identical_inputs_but_rejects_model_or_checkpoint_changes(self):
        paired.run(self.args)
        result = (self.args.out/'paired.json').read_bytes()
        with patch.object(paired, 'run_case', side_effect=AssertionError('recomputed a verified shard')):
            paired.run(self.args)
            self.assertEqual((self.args.out/'paired.json').read_bytes(), result)
            self.checkpoint_hash = 'b' * 64
            with self.assertRaisesRegex(ValueError, 'inputs'):
                paired.run(self.args)
            self.checkpoint_hash = 'a' * 64
            self.metadata['model'] = self.args.model = 'M3_v2'
            self.save_metadata()
            with self.assertRaisesRegex(ValueError, 'inputs'):
                paired.run(self.args)
        self.assertEqual((self.args.out/'paired.json').read_bytes(), result)

    def test_refuses_unverifiable_legacy_marker(self):
        paired.run(self.args)
        record = json.loads(self.marker.read_text())
        record.pop('run_inputs', None)
        self.marker.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'inputs'):
            paired.run(self.args)
