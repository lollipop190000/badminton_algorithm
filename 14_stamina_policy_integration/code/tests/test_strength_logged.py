"""Regression checks for paired, per-reception budget and model comparisons."""
from itertools import product
import unittest

import numpy as np
import pandas as pd

from src.strength_logged_summary import action_field, POLICIES, analyze_model, compare_costs, weights_and_bootstrap


def data():
    rows=[]
    for p,q in product((25,50,75,90),repeat=2):
        for split in ('validation','test'):
            for stroke in range(8):
                if stroke==2 and (p<50 or q<50):
                    continue
                row=dict(match_id=split+str(stroke%2),set_id=1,rally_id=str(stroke),stroke_no=4,
                         p_focal=p,p_other=q,split=split,parity=1,state_i=stroke,incoming=stroke,
                         receive_zone=stroke+1,actual=stroke)
                for key in POLICIES:
                    # Incoming gets every shot right at high and middle strength.
                    shot=stroke if key[0]=='incoming' and key[1]!='low' else (stroke+1)%8
                    row[action_field(key)]=shot*16
                rows.append(row)
    return pd.DataFrame(rows)


class StrengthLoggedTests(unittest.TestCase):
    def test_one_reception_has_weight_one_despite_different_budget_counts(self):
        frame=data().query("split=='test'").reset_index(drop=True)
        weight,_,_=weights_and_bootstrap(frame)
        np.testing.assert_allclose(pd.Series(weight).groupby(frame.rally_id).sum(),1.)

    def test_adjacent_strength_contrast_is_paired(self):
        wide=data()
        rates,contrasts,_=analyze_model('M0_v2',wide,{'low':.01,'middle':.02,'high':.04})
        a=pd.DataFrame(rates).query("response=='match' and policy=='incoming' and strength=='high'")
        self.assertEqual(len(a),4)
        self.assertTrue(a.unique_receipts.eq(8).all())
        self.assertTrue(a.rate.eq(1.).all())
        delta=pd.DataFrame(contrasts).query("response=='match' and left_policy=='incoming' and left_strength=='middle' and right_policy=='incoming' and right_strength=='low'")
        np.testing.assert_allclose(delta[['delta','low','high']],1.)

    def test_cost_comparison_intersects_strokes_and_budget_pairs(self):
        wide=data()
        m3=wide.loc[wide.actual.ne(1)&(wide.p_focal!=25)].copy()
        out=pd.DataFrame(compare_costs({'M0_v2':wide,'M3_v2':m3})).query("response=='match'")
        self.assertTrue(out.unique_receipts.eq(7).all())
        np.testing.assert_allclose(out[['delta','low','high']],0.)
        np.testing.assert_allclose(out[['model_shot_agreement','model_action_agreement']],1.)


if __name__=='__main__':
    unittest.main()
