import unittest

import numpy as np
import pandas as pd
import pytest

from src.rare_response_training import SHOTS, response_tables


class RareResponseTrainingTests(unittest.TestCase):
    def test_global_rarity_threshold_and_zone_denominators(self):
        incoming = np.repeat(np.arange(len(SHOTS)), 1000)
        actual = np.zeros_like(incoming)
        actual[0], actual[1:3] = 1, 2
        receipts = pd.DataFrame(dict(match_id=1, set_id=1, rally_id=np.arange(len(incoming)),
                                     stroke_no=4, split='train', incoming=incoming,
                                     actual=actual, receive_zone=1))
        pairs, zones = response_tables(receipts)
        assert (len(pairs), len(zones)) == (64, 1024)
        selected = pairs.query('incoming_index == 0').set_index('response_index')
        assert selected.loc[1, 'rare'] and not selected.loc[1, 'unobserved']
        assert not selected.loc[2, 'rare']
        assert selected.loc[3, 'rare'] and selected.loc[3, 'unobserved']
        assert zones.loc[zones.receive_zone.eq(2), 'zone_rate'].isna().all()
        assert len(receipts) == pairs.observed_count.sum() == zones.zone_observed_count.sum()
        with pytest.raises(ValueError, match='unique linked training'):
            response_tables(pd.concat([receipts, receipts.iloc[:1]]))
