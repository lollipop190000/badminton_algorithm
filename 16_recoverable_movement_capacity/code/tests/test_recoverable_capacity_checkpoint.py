from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=next(p for p in Path(__file__).resolve().parents if (p/"PUBLICATION_MANIFEST.json").is_file())
sys.path.insert(0,str(ROOT/"16_recoverable_movement_capacity/code/src"))
from recoverable_capacity_checkpoint import Parameters,advance,kernel,calibrated_base,classify_terminal

class RecoverableCapacityCheckpointTests(unittest.TestCase):
    def test_equality_and_zero_resources_are_not_losses(self):
        p=Parameters(100,4,60)
        self.assertTrue(advance(100,4,0,4,0,p)[2])
        self.assertTrue(advance(0,0,0,0,0,p)[2])
        self.assertTrue(advance(0,1,0,1,0,p)[2])
    def test_future_recovery_cannot_rescue_current_demand(self):
        self.assertFalse(advance(100,1,0,2,100,Parameters(100,10,1))[2])
    def test_exact_recovery_and_no_recovery(self):
        _,s,_,_=advance(100,3,0,1,30,Parameters(100,10,30,variant="recovery"))
        self.assertAlmostEqual(float(s),10-8/np.e)
        _,s,_,_=advance(100,3,0,1,30,Parameters(100,10,30,variant="no_recovery"))
        self.assertEqual(float(s),2)
    def test_resource_scale_invariance(self):
        a=advance(100,3,1,2,1,Parameters(100,10,30))
        b=advance(100,21,1,14,1,Parameters(100,70,30))
        self.assertEqual(bool(a[2]),bool(b[2]))
        self.assertAlmostEqual(float(b[1]/a[1]),7)
    def test_probability_mass_and_disabled_limit(self):
        q=np.array([.2,.5])
        w,l,qn,moved=kernel(.2,.1,q,[2,4],3)
        self.assertAlmostEqual(w+l+qn.sum(),1)
        self.assertAlmostEqual(moved,.5)
        w,l,qn,moved=kernel(.2,.1,q,[2,4],100)
        np.testing.assert_array_equal(qn,q)
        self.assertEqual(w,.2)
        self.assertEqual(moved,0)
    def test_observational_nonidentification(self):
        for r in [.8,.9,1.]:
            w,l,q=calibrated_base(.2,.1,.7,r)
            self.assertAlmostEqual(w+q*(1-r),.2)
            self.assertAlmostEqual(q*r,.7)
    def test_terminal_error_and_judgement_mapping(self):
        self.assertEqual(classify_terminal(True,"A","B","出界","out_error"),"L")
        self.assertEqual(classify_terminal(True,"A","A","對手落地判斷失誤","other"),"M")
        self.assertEqual(classify_terminal(True,"A","A","對手落地致勝","opponent_winner_by_landing"),"U")
        self.assertEqual(classify_terminal(True,"A","B","對手落地致勝","opponent_winner_by_landing"),"X")
        self.assertEqual(classify_terminal(True,"A","A","出界","out_error"),"X")

if __name__=="__main__": unittest.main()
