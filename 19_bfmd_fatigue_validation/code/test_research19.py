"""Numerical, causal, accounting and leakage invariants for research19."""
import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from data import causal_kinematics
from engine import *
from core import advance, additional, calibrated


class NumericalTests(unittest.TestCase):
    def test_infeasible_candidate_has_explicit_penalty(self):
        from fit import objective_value
        self.assertEqual(objective_value(None,[{}],np.ones(3)),1e8)

    def test_scalar_matches_original_core(self):
        for c,t,pc in [(20.,1.,4.),(2.,1.,20.),(30.,.5,60.),(200.,2.,.1)]:
            a=update(400.,30.,c,t,500.,80.,pc,32)
            b=advance(400.,30.,c,t,500.,80.,pc,steps=32)
            np.testing.assert_allclose(a,b,rtol=1e-12,atol=1e-12)

    def test_causal_filter_prefix_invariant(self):
        rng=np.random.default_rng(19);x=np.cumsum(rng.normal(size=(100,2))*.01,axis=0)
        a=causal_kinematics(x)
        x[60:]+=1000
        b=causal_kinematics(x)
        for key in ('power','speed','tang','normal','x'):
            np.testing.assert_allclose(a[key][:60],b[key][:60],equal_nan=True)

    def test_moving_cap_feasibility_exposes_shortfall(self):
        # Gross demand <= initial S can still fail due to the shrinking cap.
        found=False
        for e0 in (1.,3.,10.):
            for pc in (.1,1.,3.):
                for c in np.linspace(1,20,30):
                    s0=10.;s=8.
                    if max(c-pc,0)<=s and not raw_feasible(e0,s,c,1.,e0,s0,pc):found=True
        self.assertTrue(found)

    def test_fair_scores_are_ensemble_unbiased(self):
        rng=np.random.default_rng(10);values=[]
        for _ in range(1000):
            wins=(rng.random((1,16))>.3).astype(np.int8)
            _,_,r=metrics(np.array([[.2,.3,.5]+[0.]*9]),np.array([0]),np.array([-1]),np.ones((1,16),int),wins,np.array([1]),np.array([0]))
            values.append(r['winner_brier'][0])
        self.assertLess(abs(np.mean(values)-.49),.015)


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d,cls.fc,cls.off=load();names=sorted(cls.d.match.unique());cls.tr=cls.d.match.isin(names[2:]).to_numpy()
        cls.ex=Context(cls.d,cls.fc,cls.off,cls.tr,~cls.tr,1,4)

    def test_joint_donors_are_training_only(self):
        self.assertTrue(self.tr[self.ex.donors].all())
        used=self.ex.donor_source[self.ex.donor_source>=0]
        self.assertTrue(self.tr[used].all())

    def test_imputation_preserves_frame_total_and_never_zeros_missing(self):
        for i in np.flatnonzero(~self.d.terminal.to_numpy())[::19]:
            lo,hi=self.off[i:i+2]
            np.testing.assert_allclose(self.ex.frames[lo:hi].sum(0),self.ex.cost[i,:2],rtol=1e-10,atol=1e-9)
        self.assertTrue(np.isfinite(self.ex.cost[~self.d.terminal.to_numpy(),:2]).all())

    def test_prefix_physics_never_uses_next_interval(self):
        theta=np.r_[self.ex.scales,[1,1]]
        e,s,_=replay(self.ex.new,self.ex.h,self.ex.terminal,self.ex.cost,self.ex.dt,self.ex.frames,self.off,theta,1)
        i=int(self.ex.rows[10]);changed=self.ex.cost.copy();changed[i,:2]*=100
        ee,ss,_=replay(self.ex.new,self.ex.h,self.ex.terminal,changed,self.ex.dt,self.ex.frames,self.off,theta,1)
        np.testing.assert_array_equal(e[:i+1],ee[:i+1]);np.testing.assert_array_equal(s[:i+1],ss[:i+1])

    def test_logistic_train_mean_WLQ_preserved(self):
        theta,ep,sp,la,lb,lat,_=self.ex.fit(np.r_[self.ex.scales,[2.,3.]],1)
        counts=np.bincount(self.ex.groups[self.tr&self.d.valid_event.to_numpy()],minlength=G)
        for g in np.flatnonzero(counts>=3)[::7]:
            ix=self.ex.flat[self.ex.voff[g]:self.ex.voff[g+1]]
            p=predict(ix,self.ex.groups,self.ex.h,ep,sp,theta,1,1,self.ex.base,la,lb,lat,self.ex.donors,self.ex.cost,self.ex.dt,self.ex.frames,self.off)
            np.testing.assert_allclose(p.mean(0),self.ex.base[g],atol=2e-8)

    def test_null_models_equal_natural(self):
        theta=np.r_[self.ex.scales*1e6,[0.,0.]]
        expected=self.ex.evaluate(theta,0)
        for model in (1,2,3):
            got=self.ex.evaluate(theta,model)
            for key in expected:self.assertAlmostEqual(got[key],expected[key],places=9)


if __name__=='__main__':unittest.main()
