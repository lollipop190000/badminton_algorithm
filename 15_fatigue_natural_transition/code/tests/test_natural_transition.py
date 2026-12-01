import sys
from pathlib import Path
import unittest
import numpy as np
import pandas as pd

SOURCE=Path(__file__).resolve().parents[1]/'src'
sys.path.insert(0,str(SOURCE))
from natural_physics import workload_update,required_time,reception_probability,zone_probabilities,integrate_events,shuttle_flight
from natural_policy import solve,simulate,NEXT,hierarchical_kernel
from natural_transition import clock_table,per_row_loss


class NaturalPhysicsTest(unittest.TestCase):
    def test_exact_workload_semigroup_and_zero_load(self):
        full=workload_update(3.,12.,2.,5.)
        half=workload_update(workload_update(3.,6.,1.,5.),6.,1.,5.)
        self.assertAlmostEqual(full,half,places=13)
        self.assertAlmostEqual(workload_update(4.,0.,5.,5.),4/np.e)
        with self.assertRaises(ValueError):workload_update(1,2,0,5)

    def test_reach_boundary_monotonicity(self):
        a,v=4.,6.;dc=v*v/(2*a)
        self.assertAlmostEqual(float(required_time(dc,a,v,.2)),v/a+.2)
        d=np.linspace(0,10,100)
        p=reception_probability(d,1.,a,v,.2,.1)
        self.assertTrue((np.diff(p)<=0).all())
        self.assertTrue((reception_probability(d,2.,a,v,.2,.1)>=p).all())

    def test_zone_mass_covariance_scaling_boundary_risk(self):
        cov=np.diag([.2**2,.3**2])
        center=zone_probabilities([0,0],cov)
        corner=zone_probabilities([2.5,3.2],cov)
        self.assertAlmostEqual(center.sum(),1.,places=12)
        self.assertGreater(corner[-1],center[-1])
        self.assertGreater(zone_probabilities([2.5,3.2],cov,4.)[-1],corner[-1])
        with self.assertRaises(ValueError):zone_probabilities([0,0],[[1,2],[2,1]])

    def test_event_mass_with_out_interception(self):
        g=zone_probabilities([2.3,2.5],np.diag([.3,.4]))
        for outprob in [0.,.5,1.]:
            l,w,q=integrate_events(.1,g,np.full(16,.8),outprob,np.ones(16)/16)
            self.assertAlmostEqual(l+w+q.sum(),1.,places=12)

    def test_drag_and_gravity_flight(self):
        t,z=shuttle_flight([0,0,2],[10,0,0],.005,.6,.003,1.2)
        self.assertLess(abs(z[-1,2]),1e-8)
        self.assertLess(z[-1,0],10*np.sqrt(4/9.81))
        self.assertTrue((np.diff(t)>0).all())


class NaturalPolicyTest(unittest.TestCase):
    def toy(self):
        e=np.tile([[.1,.2,.7],[.2,.3,.5]],(4096,1,1))
        k=np.zeros((4096,2,16));k[:,:,0]=1.
        return dict(event=e,receive=k,shots=['a','b']),np.full((4096,2),.5),np.ones((4096,2),bool)

    def test_exact_two_role_solution(self):
        kernel,pi,support=self.toy();v,p,d=solve(kernel,pi,support,policy=pi)
        # h=.25+.6*b ; b=.15+.6*h.
        exact=(.25+.6*.15)/(1-.6**2)
        self.assertAlmostEqual(v[0,0],exact,places=8)
        self.assertLess(abs(v[0]+v[1]-1).max(),1e-8)
        self.assertLess(d['residual'],1e-9)

    def test_optimizer_supported_and_mc(self):
        kernel,pi,support=self.toy();v,p,d=solve(kernel,pi,support)
        self.assertTrue(np.all((v>=0)&(v<=1)))
        s=simulate(kernel,p,pi,np.zeros(30000,int),np.zeros(30000,int),123,200)
        self.assertEqual(int(s['censored'].sum()),0)
        se=np.sqrt(v[0,0]*(1-v[0,0])/30000)
        self.assertLess(abs(s['won'].mean()-v[0,0]),4*se)

    def test_censor_never_assigned_loss(self):
        kernel,pi,support=self.toy();kernel['event'][:]=[0,0,1]
        s=simulate(kernel,pi,pi,np.zeros(100,int),np.zeros(100,int),123,5)
        self.assertTrue(s['censored'].all());self.assertTrue((s['terminal_kind']==-1).all())

    def test_history_transition(self):
        i=(2-1)*256+(3-1)*16+4-1
        self.assertEqual(NEXT[i,5-1],(3-1)*256+(4-1)*16+5-1)

    def test_metadata_clocks(self):
        x=np.arange(1000)*300.
        f=pd.DataFrame(dict(match_id=['a']*1000+['b']*1000,frame_num=np.r_[x,x],time_s=np.r_[x/25,x/30]))
        c=clock_table(f).set_index('match_id')
        self.assertEqual(c.at['a','fps'],25);self.assertEqual(c.at['b','fps'],30)


if __name__=='__main__':unittest.main()
