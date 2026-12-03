"""Scientific contracts: replacement, endpoints, chronology, interpolation, A view."""
import unittest,sys,json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve();sys.path.insert(0,str(HERE.parents[1]))
from src.capacity_terminal import TOPIC,PRIOR,KEY,RALLY
from src.capacity_terminal.model import Parameters,ceiling,advance,replacement,replay_arrays,timing_rows,DemandCDF,replay

class ReplayIsolationTests(unittest.TestCase):
    def test_observed_replay_does_not_change_later_common_replay(self):
        f=pd.DataFrame(dict(match_id=['m']*3,set_id=[1]*3,rally_id=[1]*3,
            hitter=['A','B','A'],B_req=[2.]*3,B_req_H=[1.]*3,L_req=[1.]*3,
            cL_req_H=[10.]*3,dt_req=[.2,.3,.4],dt=[2.,3.,4.],
            B_A=[.8]*3,B_B=[.9]*3,cL_A=[11.]*3,cL_B=[12.]*3,
            cshot_A=[1.,0.,1.],cshot_B=[0.,1.,0.],valid=[True]*3,
            interval_valid=[True]*3,**{'class':['C','C','U']}))
        original=f.copy(deep=True);p=Parameters(100.,8.,1.)
        before=replay(f,p)[1]
        replay(f,p,'observed_assisted')
        after=replay(f,p)[1]
        pd.testing.assert_frame_equal(f,original)
        np.testing.assert_array_equal(before,after)
from src.capacity_terminal.numerics import bracket,project,interpolate,step
from src.capacity_terminal.demand import transfer

class ReplacementTests(unittest.TestCase):
    def setUp(self):self.p=np.array([.2,.3,.5]);self.b=np.array([1.,2.,4.])
    def test_mass(self):
        w,l,q=replacement(.1,self.p,self.b,2);self.assertAlmostEqual(w+l+q.sum(),1)
    def test_equal_threshold_succeeds(self):self.assertAlmostEqual(replacement(.1,self.p,self.b,2)[2][1],.27)
    def test_all_success_W_zero(self):self.assertEqual(replacement(.1,self.p,self.b,5)[0],0)
    def test_all_failure(self):self.assertAlmostEqual(replacement(.1,self.p,self.b,0)[0],.9)
    def test_L_preserved(self):self.assertEqual(replacement(.1,self.p,self.b,2)[1],.1)
    def test_monotonic(self):self.assertTrue(np.all(np.diff([replacement(.1,self.p,self.b,s)[0] for s in [0,1,2,4,8]])<=0))
    def test_zero_demand_at_zero_resource(self):self.assertEqual(replacement(.2,np.array([1.]),np.array([0.]),0)[0],0)

class ResourceTests(unittest.TestCase):
    def setUp(self):self.p=Parameters(100,10,2)
    def test_E_subtraction(self):self.assertAlmostEqual(advance(100,10,5,2,1,self.p)[0],95)
    def test_current_feasibility(self):self.assertFalse(advance(100,1,0,2,100,self.p)[2])
    def test_equal_feasible(self):self.assertTrue(advance(100,2,0,2,1,self.p)[2])
    def test_positive_E0_floor(self):self.assertEqual(ceiling(0,self.p),2.5)
    def test_no_forced_E0_loss(self):self.assertTrue(advance(0,1,0,.5,1,self.p)[2])
    def test_f0_zero_cap(self):
        p=Parameters(100,10,2,0);self.assertEqual(ceiling(0,p),0);self.assertFalse(advance(0,0,0,.1,1,p)[2])
    def test_resource_bounds(self):
        e,s,_=advance(3,2,50,20,1,self.p);self.assertGreaterEqual(s,0);self.assertLessEqual(s,ceiling(e,self.p))
    def test_recovery_removed(self):
        p=Parameters(100,10,2,.25,'no_recovery');self.assertAlmostEqual(advance(100,8,1,3,100,p)[1],5)
    def test_static_capacity(self):
        p=Parameters(100,10,2,.25,'static');self.assertEqual(advance(100,8,1,3,1,p)[1],10)
    def test_recovery_increases_S(self):
        a=advance(100,4,1,2,0,self.p)[1];b=advance(100,4,1,2,2,self.p)[1];self.assertGreater(b,a)
    def test_opening_cost_paid(self):
        n=4;new=np.array([True,False,False,False]);h=np.array([0,1,0,1]);cl=np.ones((n,2));b=cl.copy();shot=np.zeros((n,2));shot[np.arange(n),h]=2
        E,S,m=replay_arrays(new,h,cl,b,shot,np.ones(n),np.ones(n,dtype=bool),100.,10.,2.,.25,3)
        np.testing.assert_allclose(E[3],[93,95]);self.assertTrue(np.all(S[3]<10))
    def test_swing_once(self):
        E,S,m=replay_arrays(np.array([True,False]),np.array([0,1]),np.zeros((2,2)),np.zeros((2,2)),np.array([[2.,0],[0,3.]]),np.ones(2),np.ones(2,dtype=bool),100.,10.,2.,.25,3)
        self.assertEqual(E[1,0],98)

class InterpolationTests(unittest.TestCase):
    def setUp(self):self.p=Parameters(100,10,2);self.e=np.array([0.,.7,.9,1]);self.s=np.array([0.,.2,.65,1])
    def test_nonuniform_bracket(self):
        i,w=bracket(self.e,.8);self.assertEqual(i,1);self.assertAlmostEqual(w,.5)
    def test_upper_boundary(self):
        i,w=bracket(self.e,1.);self.assertEqual(i,2);self.assertEqual(w,1)
    def test_lower_boundary(self):self.assertEqual(bracket(self.e,-1)[1],0)
    def test_weights_nonnegative(self):self.assertTrue((project(83.,4.,self.p,self.e,self.s)[1]>=0).all())
    def test_weights_sum(self):self.assertAlmostEqual(project(83.,4.,self.p,self.e,self.s)[1].sum(),1)
    def test_grid_point_exact(self):
        ids,w=project(90.,.65*ceiling(90.,self.p),self.p,self.e,self.s);self.assertEqual(w.max(),1);self.assertEqual(ids[w.argmax()],2*4+2)
    def test_zero_ceiling_project(self):
        p=Parameters(100,10,2,0);ids,w=project(0.,0.,p,self.e,self.s);self.assertAlmostEqual(w.sum(),1);self.assertFalse(np.isnan(w).any())
    def test_four_dimensional_affine(self):
        ev=np.repeat(self.e,len(self.s));sv=np.tile(self.s,len(self.e));v=2*ev[:,None]+3*sv[:,None]+4*ev[None,:]+5*sv[None,:]
        E=np.array([83.,96.]);S=np.array([.44,.81])*ceiling(E,self.p)
        self.assertAlmostEqual(interpolate(v,E,S,self.p,self.e,self.s),2*.83+3*.44+4*.96+5*.81)
    def test_four_dimensional_weights(self):
        _,a=project(83.,4.,self.p,self.e,self.s);_,b=project(73.,5.,self.p,self.e,self.s);self.assertAlmostEqual(np.outer(a,b).sum(),1)
    def test_uniform_special_case(self):
        ids,w=project(50.,.5*ceiling(50,self.p),self.p,np.linspace(0,1,3),np.linspace(0,1,3));self.assertEqual(ids[w.argmax()],4)

class TerminalTimeTests(unittest.TestCase):
    def frame(self,cls='U'):
        f=pd.DataFrame(dict(match_id=['m']*4,set_id=[1]*4,rally_id=['r']*4,stroke_no=[1,2,3,4],split=['test']*4,**{'class':['C','C','C',cls]},shot_type_standardized=['smash']*4,receiver=['P']*4));return f
    def test_first_deficit(self):self.assertEqual(timing_rows(self.frame(),np.array([1.,-1,2,-3]),np.ones(4,bool),'m','x')[0]['first_deficit'],2)
    def test_exact_terminal(self):self.assertTrue(timing_rows(self.frame(),np.array([1.,1,1,-1]),np.ones(4,bool),'m','x')[0]['exact'])
    def test_no_fake_future(self):
        r=timing_rows(self.frame(),np.ones(4),np.ones(4,bool),'m','x')[0];self.assertIsNone(r['first_deficit']);self.assertTrue(r['missed'])
    def test_missing_terminal(self):self.assertFalse(timing_rows(self.frame(),np.ones(4),np.array([1,1,1,0],bool),'m','x')[0]['estimated'])
    def test_L_separate(self):self.assertEqual(timing_rows(self.frame('L'),np.ones(4),np.ones(4,bool),'m','x')[0]['terminal_class'],'L')
    def test_error_sign(self):self.assertEqual(timing_rows(self.frame(),np.array([1.,1,-1,-1]),np.ones(4,bool),'m','x')[0]['error'],-1)

class BellmanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.e=np.broadcast_to([.2,.3,.5],(4096,8,3)).copy();cls.dest=np.zeros((4096,8,16));cls.dest[:,:,0]=1
        cls.support=np.zeros((4096,8),bool);cls.support[:,0]=True;cls.pi=np.zeros((4096,8));cls.pi[:,0]=1
        cls.ih=np.zeros((16,8,16,1,1,1,4),np.int32);cls.wh=np.zeros_like(cls.ih,dtype=float);cls.wh[...,0]=1
        cls.ir=np.zeros((16,8,16,1,1,4),np.int32);cls.wr=np.zeros_like(cls.ir,dtype=float);cls.wr[...,0]=1
        cls.success=np.full((16,8,16,1),.6);cls.fixed=np.empty((0,0,0,0))
    def go(self,v,mode):return step(v,self.e,self.dest,self.support,self.pi,self.ih,self.wh,self.ir,self.wr,self.success,mode,self.fixed)
    def test_fixed_A_turn(self):
        v=np.empty((2,4096,1,1));v[0]=.4;v[1]=.7;vv,q=self.go(v,2);self.assertAlmostEqual(vv[0,0,0,0],.8*(.4+.6*.7));self.assertAlmostEqual(vv[1,0,0,0],.2+.8*.6*.4)
    def test_W0_removed(self):
        v=np.zeros((2,4096,1,1));vv,q=self.go(v,2);self.assertAlmostEqual(vv[0,0,0,0],.8*.4)
    def test_additive_control(self):
        v=np.zeros((2,4096,1,1));vv,q=self.go(v,1);self.assertAlmostEqual(vv[0,0,0,0],.3+.5*.4)
    def test_analytic_absorbing_value(self):
        v=np.zeros((2,4096,1,1))
        for _ in range(35):v,q=self.go(v,2)
        expected=(.32+.48*.2)/(1-.48**2);self.assertAlmostEqual(v[0,0,0,0],expected,places=9);self.assertAlmostEqual(v[0,0,0,0]+v[1,0,0,0],1,places=9)

class DataContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out=TOPIC/'results/runs/20261202-replace-recovery-v1'
        if not cls.out.exists():cls.out=TOPIC/'results/runs/20261202-replace-v1'
        cls.f=pd.read_parquet(cls.out/'estimated_stroke_demands.parquet') if (cls.out/'estimated_stroke_demands.parquet').exists() else None
    def test_frozen_transfer_positive(self):
        L,B=transfer(np.array([1.,2.]),np.array([.5,1.]),np.array(['receiver','hitter']),np.array(['smash','drop']));self.assertTrue(np.all(L>0));self.assertTrue(np.all(B>0))
    def test_pattern_state_update(self):self.assertEqual(((17*16)+4-1)%4096,275)
    def test_table_B_identity(self):
        if self.f is None:self.skipTest('run outputs unavailable')
        self.assertTrue(self.f.table_B_R.dropna().ge(0).all());self.assertGreater(self.f[self.f['class'].eq('U')].B_req.notna().mean(),.9)
    def test_observed_columns_unchanged(self):
        if self.f is None:self.skipTest('run outputs unavailable')
        old=pd.read_parquet(PRIOR/'stroke_loads.parquet').sort_values(KEY).reset_index(drop=True)
        pd.testing.assert_frame_equal(self.f[old.columns],old,check_dtype=False)
    def test_train_only_donors(self):
        path=self.out/'joint_demand_donors.parquet'
        if not path.exists():self.skipTest('run outputs unavailable')
        self.assertEqual(set(pd.read_parquet(path).source_split),{'train'})
    def test_failure_not_forced_above_capacity(self):
        if self.f is None:self.skipTest('run outputs unavailable')
        u=self.f[self.f['class'].eq('U')];np.testing.assert_allclose(u.B_req,u.table_B_R.fillna(u.donor_B_mean),equal_nan=True)
    def test_terminal_observed_B_remains_missing(self):
        if self.f is None:self.skipTest('run outputs unavailable')
        self.assertTrue(self.f.loc[self.f['class'].eq('U'),['B_A','B_B']].isna().all().all())
    def test_replay_with_readonly_pandas_views(self):
        if self.f is None:self.skipTest('run outputs unavailable')
        from src.capacity_terminal.model import replay
        E,S,m,aa=replay(self.f.head(4),Parameters(10000,8,1))
        self.assertTrue(np.isfinite(E).all());self.assertTrue(np.isfinite(S).all())
    def test_terminal_and_success_table_mapping_parity(self):
        from src.capacity_terminal import ENERGY
        from src.capacity_terminal.demand import map_table
        q=pd.DataFrame(dict(state=[17,17,17],hitter=['A','A','B'],shot_type_standardized=['smash']*3,next_zone=[4]*3,**{'class':['C','U','U']}))
        mapped=map_table(q)
        t=pd.read_parquet(ENERGY/'C_M3_v2.parquet',filters=[('i','==',17),('j','==',275),('s','==','smash')])
        expected=[]
        for parity,player in [(1,'B'),(1,'B'),(0,'A')]:
            row=t[t.r.eq(parity)&t.player.eq(player)].iloc[0];expected.append(2.117928286058064*row.C_movement_J_per_kg/19.985-row.estimated_L_m)
        np.testing.assert_allclose(mapped['table_B_R'],expected);self.assertEqual(mapped['table_B_R'][0],mapped['table_B_R'][1])

class ContinuousSimulationTests(unittest.TestCase):
    def test_independent_analytic_absorption(self):
        from src.capacity_terminal.analysis import sim
        e=np.broadcast_to([.2,.3,.5],(4096,8,3)).copy();K=np.zeros((4096,8,16));K[:,:,0]=1
        support=np.zeros((4096,8),bool);support[:,0]=True;pi=np.zeros((4096,8));pi[:,0]=1
        loads=np.zeros((16,8,16,11,5));loads[...,4]=1
        loggrid=np.linspace(np.log(.001),0,64);cdf=np.broadcast_to(np.exp(loggrid),(16,8,16,64)).copy()
        q=np.zeros((4096,8,4,4));grid=np.array([0.,1.]);aq=np.zeros((4096,8));heur=np.zeros((3,4096))
        n=5000;initial=np.tile([0.,0,1,1,.6,.6],(n,1));uniforms=np.random.default_rng(91853).random((101,n,7))
        w,length,kind=sim(e,K,K,support,pi,loads,cdf,loggrid,q,grid,grid,aq,heur,initial,uniforms,1.,.6,1.,.25,0,2,0)
        F=np.interp(np.log(.6),loggrid,np.exp(loggrid));cont=.8*F;expected=(.8*(1-F)+cont*.2)/(1-cont**2)
        self.assertEqual(int((kind<0).sum()),0);self.assertLess(abs(w.mean()-expected),4*w.std(ddof=1)/np.sqrt(n))


class BinaryArtifactTests(unittest.TestCase):
    def test_split_reconstruct_preserves_every_byte(self):
        import tempfile
        from src.capacity_terminal.artifacts import package,array_path
        with tempfile.TemporaryDirectory(prefix='capacity-array-test-') as directory:
            out=Path(directory);p=out/'test.npz'
            np.savez_compressed(p,value=np.arange(1000,dtype=float).reshape(20,50))
            original=p.read_bytes();package(out,threshold=100,part_size=173)
            self.assertFalse(p.exists())
            array_path(out,p.name).unlink()
            self.assertEqual(array_path(out,p.name).read_bytes(),original)
    def test_replaced_checkpoint_reconstructs_latest_iteration(self):
        import tempfile
        from src.capacity_terminal.artifacts import package,array_path
        with tempfile.TemporaryDirectory(prefix='capacity-resume-test-') as directory:
            out=Path(directory);p=out/'grid_checkpoint.npz'
            np.savez_compressed(p,value=np.arange(1000,dtype=float),iteration=26)
            package(out,threshold=100,part_size=173)
            np.savez_compressed(p,value=np.arange(1000,dtype=float)+1,iteration=51)
            package(out,threshold=100,part_size=173)
            target=array_path(out,p.name);target.unlink()
            loaded=np.load(array_path(out,p.name))
            self.assertEqual(int(loaded['iteration']),51)
            np.testing.assert_array_equal(loaded['value'],np.arange(1000,dtype=float)+1)
    def test_corrupt_part_rejected_after_cache_removal(self):
        import tempfile
        from src.capacity_terminal.artifacts import package,array_path
        with tempfile.TemporaryDirectory(prefix='capacity-corrupt-test-') as directory:
            out=Path(directory);p=out/'test.npz'
            np.savez_compressed(p,value=np.arange(1000,dtype=float))
            package(out,threshold=100,part_size=173)
            target=array_path(out,p.name);target.unlink()
            next(out.glob('*.part000')).write_bytes(b'bad')
            with self.assertRaises(ValueError):array_path(out,p.name)


if __name__=='__main__':unittest.main()
