import unittest
import numpy as np
from core import *

class TestCore(unittest.TestCase):
    def test_rest_exact(self):
        e,s=advance(100,3,0,2,100,10,4)
        self.assertAlmostEqual(e,100)
        self.assertAlmostEqual(s,10-7*np.exp(-.8),places=12)
    def test_high_and_zero(self):
        e,s=advance(100,10,30,1,100,10,5)
        self.assertEqual(s,0)
        self.assertEqual(demand(5,1,5),0)
        self.assertTrue(feasible(5,np.array([1.]),0,5)[0])
    def test_cp(self):
        e,s=advance(100,10,5,1,100,10,5)
        self.assertAlmostEqual(s,10*np.exp(-.05))
    def test_intermediate_cap(self):
        e,s=advance(10,100,10,1,10,100,2)
        self.assertLessEqual(s,100*np.exp(-1))
        e1,s1=advance(10,100,5,.5,10,100,2)
        e2,s2=advance(e1,s1,5,.5,10,100,2)
        self.assertAlmostEqual(s,s2,places=10)
    def test_convergence(self):
        a=[advance(100,1,4,2,100,10,5,steps=n)[1] for n in (8,16,32,128,512)]
        self.assertLess(abs(a[2]-a[-1]),abs(a[0]-a[-1]))
        self.assertLess(abs(a[3]-a[-1]),1e-5)
    def test_probability(self):
        p=np.array([.1,.2,.3,.4]); r=np.array([.5,1.])
        np.testing.assert_allclose(additional(p,r),[.1,.35,.15,.4])
        with self.assertRaises(ValueError):calibrated(p,r,np.array([.1,1]))
        np.testing.assert_allclose(calibrated(p,r,np.array([.8,1.])),[.1,.3125,.1875,.4])
    def test_mean_preservation(self):
        p=np.array([.1,.2,.3,.4]); h=np.linspace(0,1,17)
        a,b=fit_logistic_group(p,h,h[::-1],2,3)
        out=logistic(np.tile(p,(len(h),1)),h,h[::-1],2,3,a,b)
        np.testing.assert_allclose(out.mean(0),p,atol=1e-12)
        rs=np.array([[.8,1.],[1.,.9]])
        got=calibrated(np.tile(p,(2,1)),rs,np.tile(rs.mean(0),(2,1)))
        np.testing.assert_allclose(got.mean(0),p,atol=1e-12)
    def test_zero_beta(self):
        p=np.array([.1,.2,.3,.4]); h=np.array([0.,.9]); a,b=fit_logistic_group(p,h,h,0,0)
        np.testing.assert_allclose(logistic(np.tile(p,(2,1)),h,h,0,0,a,b),np.tile(p,(2,1)))
    def test_donor(self):
        t=np.array([1.,2.,3.]); ok=feasible(10,t,0,4)
        np.testing.assert_array_equal(ok,[False,False,True]);self.assertEqual(success_time(t,ok,.9),3)
    def test_scoring(self):
        p=np.array([[.1,.2,.3,.4]])
        out=scores(p,[2],[0]);self.assertAlmostEqual(out['stroke_nll'],-np.log(.7));self.assertAlmostEqual(out['joint_nll'],-np.log(.3))
        self.assertAlmostEqual(crps_samples([1,3],2),.5)
    def test_boundary(self):
        for p in (np.array([1.,0.,0.]),np.array([0.,1.,0.]),np.array([0.,0.,1.])):
            a,b=fit_logistic_group(p,[.1,.9],[.3,.5],2,2)
            np.testing.assert_allclose(logistic(np.tile(p,(2,1)),np.array([.1,.9]),np.array([.3,.5]),2,2,a,b),np.tile(p,(2,1)))

if __name__=='__main__':unittest.main()
