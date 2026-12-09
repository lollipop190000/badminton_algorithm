import unittest

import numpy as np
import pandas as pd

from src.incoming_cql_train import append_shot, replay_shots


class IncomingCQLTest(unittest.TestCase):
    def setUp(self):
        self.raw = pd.DataFrame(dict(match_id=1, set_id=1, rally_id=1, stroke_no=[3,4,5,6],
            hitter=['A','B','A','B'], shot_type_standardized=['smash','drive','drop','defensive_shot'],
            shot_target_zone=[1,2,3,4]))
        self.rows = pd.DataFrame(dict(match_id=1,set_id=1,rally_id=1,stroke_no=[4,4,6],
            parity=[0,0,0],state_i=[0,0,2],next_state_i=[2,2,2],done=[False,False,True],
            macro_hits=[2,2,1],action_id=[17,17,3]))

    def test_next_context_uses_reply_and_terminal_context_is_empty(self):
        previous, following = replay_shots(self.raw,self.rows)
        np.testing.assert_array_equal(previous,[6,6,2])
        np.testing.assert_array_equal(following,[2,2,-1])
        encoded = append_shot(np.zeros((3,53),np.float32),following)
        self.assertEqual(encoded.shape,(3,61))
        np.testing.assert_array_equal(encoded[:,-8:].sum(1),[1,1,0])

    def test_replay_rejects_wrong_receiver_or_same_player_reply(self):
        bad = self.raw.copy()
        bad.loc[2,'hitter']='B'
        with self.assertRaises(ValueError):
            replay_shots(bad,self.rows)
