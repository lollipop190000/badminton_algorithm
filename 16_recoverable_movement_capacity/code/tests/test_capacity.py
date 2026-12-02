import importlib.util
from pathlib import Path
import sys,unittest
import numpy as np
import pandas as pd

SRC=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(SRC))
from capacity import Parameters,advance,kernel,calibrated_base
from data_audit import classify


class CapacityPhysicsTests(unittest.TestCase):
    def test_boundary_equality_and_zero_demands(self):
        p=Parameters(100,4,60)
        _,_,ok,margin=advance(100,4,0,4,0,p)
        self.assertTrue(ok);self.assertEqual(margin,0)
        self.assertTrue(advance(0,0,0,0,0,p)[2])
        self.assertTrue(advance(0,1,0,1,0,p)[2])

    def test_future_recovery_cannot_rescue_now(self):
        p=Parameters(100,10,1)
        self.assertFalse(advance(100,1,0,2,100,p)[2])

    def test_known_exponential_and_no_recovery(self):
        p=Parameters(100,10,30,variant='recovery')
        _,sn,_,_=advance(100,3,0,1,30,p)
        self.assertAlmostEqual(float(sn),10-8/np.e)
        q=Parameters(100,10,30,variant='no_recovery')
        self.assertEqual(float(advance(100,3,0,1,30,q)[1]),2)

    def test_normalized_capacity_scale_is_unidentified(self):
        a=advance(100,3,1,2,1,Parameters(100,10,30))
        b=advance(100,21,1,14,1,Parameters(100,70,30))
        self.assertEqual(bool(a[2]),bool(b[2]));self.assertAlmostEqual(float(b[1]/a[1]),7)

    def test_probability_mass_and_restored_baseline(self):
        q=np.array([.2,.5]);w,l,qn,moved=kernel(.2,.1,q,[2,4],3)
        self.assertAlmostEqual(w+l+qn.sum(),1);self.assertAlmostEqual(moved,.5)
        w,l,qn,moved=kernel(.2,.1,q,[2,4],100)
        np.testing.assert_array_equal(qn,q);self.assertEqual(w,.2);self.assertEqual(moved,0)

    def test_calibrated_family_is_observationally_identical(self):
        for r in [.8,.9,1.]:
            w,l,q=calibrated_base(.2,.1,.7,r)
            self.assertAlmostEqual(w+q*(1-r),.2);self.assertAlmostEqual(q*r,.7)

    def test_error_and_judgement_labels_never_positive(self):
        f=pd.DataFrame(dict(terminal=[1]*6,hitter=['A']*6,actual_rally_winner=['B','B','A','A','A','B'],
            lose_reason_category=['out_error','net_error','other','opponent_winner_by_landing','out_error','opponent_winner_by_landing'],
            lose_reason_raw=['出界','掛網','對手落地判斷失誤','對手落地致勝','出界','對手落地致勝']))
        self.assertEqual(classify(f).tolist(),['L','L','M','U','X','X'])


class CapacityBellmanTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec('numba'),'Reproduction environment requires numba')
    def test_exact_two_role_absorbing_solution(self):
        from policy import solve
        k=dict(event=np.array([[[.2,.3,.5]]]),receive=np.ones((1,1,16))/16,
            support=np.ones((1,1),bool),empirical=np.ones((1,1)),shots=['test'])
        ids=np.zeros((2,16,1,16,3,1,4),np.int32);wt=np.zeros(ids.shape);wt[...,0]=1
        trans=(ids,wt,np.ones((16,1,16,3,1),bool),np.array([100.]),np.array([10.]))
        v,g,diag=solve(k,trans,Parameters(100,10,60),tol=1e-12)
        self.assertAlmostEqual(v[0,0,0,0],(.3+.5*.2)/(1-.25),places=10)
        self.assertAlmostEqual(v[0,0,0,0]+v[1,0,0,0],1,places=10)
        self.assertLess(diag['residual'],1e-12)


if __name__=='__main__':unittest.main()
