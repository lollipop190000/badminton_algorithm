import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd

from src.incoming_observed import link_receipts, fit_priors, calibration_thresholds
from src.incoming_logged_summary import analyze


class ObservedResponses(unittest.TestCase):
    def raw(self):
        return pd.DataFrame(dict(match_id='m',set_id=1,rally_id=['a']*4+['b']*3,
            stroke_no=[1,2,3,4,1,2,4],terminal=[0,0,0,1,0,0,1],
            hitter=['A','B','A','B','B','B','A'],
            shot_type_standardized=['short_service','drop','under_clear','smash','long_service','drop','drive'],
            shot_target_zone=[2,8,5,0,12,4,2],split='train'))

    def test_terminal_receipt_kept_and_bad_links_rejected(self):
        linked=link_receipts(self.raw().sample(frac=1,random_state=4))
        self.assertEqual(linked.stroke_no.tolist(),[2,3,4])
        self.assertEqual(linked.receive_zone.tolist(),[2,8,5])
        self.assertEqual(linked.actual.tolist(),[2,7,6])

    def test_positive_smoothed_distributions_and_no_budget_duplicates(self):
        linked=link_receipts(self.raw())
        counts,zone,context=fit_priors(linked)
        self.assertEqual(counts.sum(),3)
        for p in (zone,context):
            np.testing.assert_allclose(p.sum(axis=-1),1)
            self.assertTrue((p>0).all())
        with self.assertRaises(ValueError):
            fit_priors(pd.concat([linked,linked]))
        with self.assertRaises(ValueError):
            fit_priors(linked.assign(split='test'))

    def test_switch_threshold_ignores_unsupported_alternatives(self):
        q=np.array([[.7,.6,-np.inf],[.7,.6,-np.inf]])
        d=np.array([[2.,1.,0.],[0.,1.,2.]])
        result=calibration_thresholds(q,d)
        self.assertAlmostEqual(result[0],.1)
        self.assertTrue(np.isinf(result[1]))

    def test_paired_hit_weighting_and_probability_matrix(self):
        with TemporaryDirectory() as folder:
            out=Path(folder)
            (out/'logged').mkdir()
            for policy in ('baseline','zone','incoming'):
                rows=[]
                for a,b,split in product((25,50,75,90),(25,50,75,90),('validation','test')):
                    for shot in range(8):
                        rows.append(dict(match_id=f'{split}:{shot}',set_id=1,rally_id='r',stroke_no=4,
                            p_focal=a,p_other=b,split=split,receive_zone=shot+1,incoming=shot,actual=shot,
                            predicted=shot if policy=='incoming' else (shot+1)%8,policy=policy))
                pd.DataFrame(rows).to_parquet(out/'logged'/f'{policy}.parquet')
            analyze(out)
            rates=pd.read_csv(out/'logged_accuracy_and_responses.csv')
            accuracy=rates.query("policy=='incoming' and response=='match'")
            self.assertEqual(len(accuracy),4)
            self.assertTrue(accuracy.unique_receipts.eq(8).all())
            self.assertTrue(accuracy.rate.eq(1.).all())


if __name__=='__main__':
    unittest.main()
