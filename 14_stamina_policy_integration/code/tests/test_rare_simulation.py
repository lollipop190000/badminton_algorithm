import unittest

import numpy as np

from src.rare_simulation import ReceivingTrace


class RareSimulationTests(unittest.TestCase):
    def test_receiving_shot_updates_from_opponent_when_another_trial_has_ended(self):
        class Scripted:
            def step(self, i, r, a, b, actions, u, da, db):
                return {'reason': np.where(actions == 17, 0, -1)}

        trace = ReceivingTrace(Scripted(), np.array([6, 2]), 1)
        def step(states, parities, actions):
            x=np.zeros(len(actions))
            trace.step(np.array(states),np.array(parities),x,x,np.array(actions),x,x,x)
        step([0,2],[1,1],[17,64])
        step([0],[0],[101])
        step([5],[1],[17])
        hits=trace.table().to_pandas()
        assert hits.trial.tolist()==[0,1,1,1]
        assert hits.previous_shot.tolist()==[6,2,4,6]
        assert hits.receiving_zone.tolist()==[1,3,1,6]
        assert hits.controlled.tolist()==[True,True,False,True]
        assert hits.stroke_no.tolist()==[4,4,5,6]

    def test_unequal_seed_support_keeps_equal_seed_average_and_count_pooled_rate_separate(self):
        import pandas as pd
        from src.rare_sim_tables import combine_seeds
        frame=pd.DataFrame({'group':['one','one'],'seed':[42,43],'count':[1,0],'denominator':[1,3],'rate':[1.,0.]})
        row=combine_seeds(frame,['group']).iloc[0]
        assert row['count']==1 and row.denominator==4 and row.rate==.25
        assert row.seed_mean_rate==.5 and row.n_seeds==2
