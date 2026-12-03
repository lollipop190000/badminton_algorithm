import unittest
import numpy as np
from common import trajectory,context,TOP,ROOT,frozen,simulate
from reference import reference
from core import advance

class DiagnosticsTest(unittest.TestCase):
    def test_reference_rest_and_moving_cap(self):
        e,s,ok=reference(100,3,0,2,100,10,4)
        self.assertAlmostEqual(s,10-7*np.exp(-.8),places=10)
        for case in [(100,1,4,2,100,10,5),(10,100,10,1,10,100,2)]:
            _,s,_=reference(*case);_,s2=advance(*case,steps=4096)
            self.assertLess(abs(s-s2)/case[5],1e-7)
    def test_pre_event_causality(self):
        c=np.array([[5.,3.],[8.,9.],[6.,6.]])
        new=np.array([True,False,False]);valid=np.ones(3,dtype=bool);t=np.ones(3)
        e,s=trajectory(new,c,t,valid,100.,10.,4.)
        altered=c.copy();altered[1:]*=20
        ep,sp=trajectory(new,altered,t,valid,100.,10.,4.)
        np.testing.assert_equal(s[1],sp[1]);self.assertFalse(np.allclose(s[2],sp[2]))
    def test_demand_can_miss_moving_cap_shortage(self):
        # Initial S covers net demand, but early cap loss removes usable resource.
        case=(1.,100.,90.,1.,1.,100.,1.)
        self.assertTrue(max(case[2]-case[6]*case[3],0)<=case[1])
        self.assertFalse(reference(*case)[2])
    def test_fair_monte_carlo_scores(self):
        import pandas as pd
        from montecarlo import metrics
        cr,bs,fc,fb=metrics(np.array([[1,3]]),np.array([[0,1]]),pd.DataFrame(dict(winner=[0],length=[2])))
        self.assertAlmostEqual(cr[0],.5);self.assertAlmostEqual(fc[0],0.)
        self.assertAlmostEqual(bs[0],.25);self.assertAlmostEqual(fb[0],0.)
    @unittest.skipUnless((ROOT/'.inputs18/stroke_loads.parquet').exists(),'pinned inputs not materialized')
    def test_recorded_synthetic_paths_match_original_simulator(self):
        from identifiability import generate
        ex=context(ROOT/'.inputs18');s=ex.cohort[ex.cohort.split.eq('train')].head(3)
        for model in [1,2,3]:
            theta=frozen()['models'][['','M-Logistic','M-Additional','M-Calibrated'][model]]
            ts,la,lb,latent,_,_=ex.fit(model,theta)
            args=(s.row.to_numpy(int),s.state.to_numpy(int),s.hitter.to_numpy(int),ex.c,ex.dt,ts,model,ex.base,ex.policy,ex.ch,ex.cr,ex.times,ex.starts,ex.sizes,latent,la,lb)
            a,censored=generate(*args,713)
            lens,wins=simulate(*args,1,713,512,32)
            self.assertEqual(censored,0)
            for i in range(len(s)):
                path=a[a[:,0]==i];self.assertEqual(len(path)-3,lens[i,0])
                last=path[-1];winner=int(last[4]) if last[5]==1 else 1-int(last[4])
                self.assertEqual(winner,wins[i,0])

if __name__=='__main__':unittest.main()
