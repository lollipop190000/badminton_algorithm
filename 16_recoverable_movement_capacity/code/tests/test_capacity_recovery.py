"""Scientific regression tests for recovery ordering and supplementary scenarios."""
from pathlib import Path
import sys,unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from capacity import Parameters,advance,ceiling
from fitting import replay
from continuous_capacity import simultaneous
from policy import project


class RecoveryScenarioTests(unittest.TestCase):
    def test_continuous_constant_intensity_closed_form_and_zero_recovery(self):
        # dS/dt=(10-S)/30-0.1, equilibrium=7, starting at3.
        end,ok=simultaneous(3,10,3,30,30)
        self.assertAlmostEqual(end,7-4/np.e);self.assertTrue(ok)
        self.assertEqual(simultaneous(3,10,3,30,30,rho=0),(0.,True))
        self.assertFalse(simultaneous(3,10,4,30,30,rho=0)[1])

    def test_positive_nonlinear_ceiling_at_empty_long_resource(self):
        for power in [.5,1,2]:
            p=Parameters(100,8,30,ceiling_power=power)
            self.assertEqual(float(ceiling(0,p)),2)
            self.assertTrue(advance(0,2,0,2,0,p)[2])
            self.assertTrue(advance(0,0,0,0,30,p)[2])

    def test_replay_matches_independent_scalar_updates_with_intensity(self):
        n=6;cL=np.tile([.4,.8],(n,1));b=np.tile([.3,.6],(n,1));shot=np.zeros((n,2));dt=np.array([.5,2,8,.5,2,8.])
        new=np.array([True,False,False,True,False,False]);hit=np.arange(n)%2;valid=np.ones(n,dtype=bool)
        p=Parameters(100,8,30,intensity_scale=.7,ceiling_power=2.)
        es,ss,m=replay(new,hit,cL,b,shot,dt,valid,p.E0,p.S0,p.tau,p.floor,3,p.intensity_scale,p.ceiling_power,.7)
        E=np.ones(2)*100;S=np.ones(2)*5.6
        for i in range(n):
            if new[i]:E[:]=100;S[:]=5.6
            np.testing.assert_allclose(es[i],E,atol=1e-12);np.testing.assert_allclose(ss[i],S,atol=1e-12)
            E,S,ok,margin=advance(E,S,cL[i],b[i],dt[i],p)
            np.testing.assert_allclose(m[i],margin,atol=1e-12)

    def test_grid_projection_conserves_mass_at_ceiling_and_floor(self):
        p=Parameters(100,8,30,ceiling_power=2)
        for E in [0,30,100]:
            for fraction in [0,.4,1]:
                ids,weights=project(E,float(ceiling(E,p))*fraction,p,3,7)
                self.assertAlmostEqual(weights.sum(),1);self.assertTrue((weights>=0).all())
                self.assertTrue(((ids>=0)&(ids<21)).all())


if __name__=='__main__':unittest.main()
