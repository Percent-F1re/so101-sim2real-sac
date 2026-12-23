import json,unittest
from pathlib import Path
import numpy as np
from src.soarm101_adaptive_home import AdaptiveHomeDescent
from src.soarm101_home_clearance import JAW_MARGIN_M,clearance
from src.return_supervisor_v65 import ReturnSettings

S=ReturnSettings(retreat_m=.06,retreat_speed_m_s=.05,return_speed_m_s=.05,max_reference_lead_m=.008,home_tol_m=.004,home_speed_m_s=.012,settle_samples=3)
LOW=np.array([.19,-.12,.112]);HIGH=np.array([.33,.12,.24]);HOME=np.array([.237,.019,.170]);DT=.04

def replay(row):
    h,r,home=(np.array(row[k]) for k in ('hand_xyz','ref_xyz','home_xyz'))
    old_delta=np.stack([np.zeros(3),r-h,home-h]);old_min=old_delta.min(0);old_max=old_delta.max(0)
    trials=[]
    def check(hand,ref,goal,kind):
        delta=np.stack([np.zeros(3),ref-hand,goal-hand]);dmin=delta.min(0);dmax=delta.max(0)
        # Every unlogged mesh was already clear: new translated sweep must be
        # a subset of its original sweep. The recorded blocked mesh bounds
        # already include 5 mm; no reduction of margin is allowed.
        if np.any(dmin<old_min-1e-10) or np.any(dmax>old_max+1e-10):raise AssertionError('candidate sweep not subset')
        gaps=[]
        for g in row['blocked_geoms']:
            lo=np.asarray(g['lower_m'])-old_min+dmin;hi=np.asarray(g['upper_m'])-old_max+dmax
            q=clearance(lo,hi,row['cube_lower'],row['cube_upper'],.1);gaps.append(q)
        reason='table_clearance' if any(q['table_block'] for q in gaps) else 'cube_overlap' if any(q['cube_overlap'] for q in gaps) else 'clear'
        trials.append(dict(kind=kind,goal_offset_mm=1000*float(goal[2]-home[2]),reason=reason,min_gap_mm=min(q['cube_clearance_mm'] for q in gaps)))
        return reason
    d=AdaptiveHomeDescent(home,LOW,HIGH,S,DT).update(h,[0,0,.02],h,check)
    return d,trials

class AdaptiveTests(unittest.TestCase):
    def test_all_historical_first_probes(self):
        rows=json.loads((Path(__file__).parent/'fixtures/adaptive_home_replay.json').read_text())
        self.assertEqual(len(rows),15)
        for row in rows:
            with self.subTest(seed=row['seed']):
                d,trials=replay(row);self.assertIsNotNone(d.reference,trials);self.assertFalse(d.done);self.assertEqual(trials[-1]['reason'],'clear')
                self.assertLessEqual(np.linalg.norm(d.reference-np.array(row['hand_xyz'])),.008+1e-10)
    def test_intermediate_goal_not_home(self):
        a=AdaptiveHomeDescent(HOME,LOW,HIGH,S,DT);h=HOME+[0,0,.03]
        d=a.update(h,[0,0,0],h,lambda h,r,g,k:'clear' if g[2]>=HOME[2]+.008-1e-10 else 'cube_overlap')
        self.assertFalse(d.done);self.assertAlmostEqual(d.goal[2]-HOME[2],.008);self.assertLessEqual(np.linalg.norm(d.reference-h),.002+1e-10)
    def test_original_tolerance_and_streak(self):
        a=AdaptiveHomeDescent(HOME,LOW,HIGH,S,DT);h=HOME+[0,0,.0035];ok=lambda *args:'clear'
        self.assertFalse(a.update(h,[0,0,.02],h,ok).done)
        self.assertFalse(a.update(h,[0,0,0],h,ok).done);self.assertFalse(a.update(h,[0,0,0],h,ok).done);self.assertTrue(a.update(h,[0,0,0],h,ok).done)
        self.assertFalse(a.update(HOME+[0,0,.0041],[0,0,0],h,ok).done)
    def test_no_fresh_or_table_block_stops(self):
        h=HOME+[0,0,.03]
        for reason in ('no_fresh_camera','table_clearance','jaw_not_open','invalid_geometry'):
            a=AdaptiveHomeDescent(HOME,LOW,HIGH,S,DT);calls=[]
            def check(*args):calls.append(args);return reason
            d=a.update(h,[0,0,0],h,check);self.assertIsNone(d.reference);self.assertEqual(d.reason,reason);self.assertEqual(len(calls),1)
    def test_actual_overlap_never_accepted(self):
        a=AdaptiveHomeDescent(HOME,LOW,HIGH,S,DT);h=HOME+[0,0,.002]
        d=a.update(h,[0,0,0],h,lambda *args:'cube_overlap');self.assertIsNone(d.reference);self.assertFalse(d.done)
    def test_synthetic_replan_after_camera_recovers(self):
        a=AdaptiveHomeDescent(HOME,LOW,HIGH,S,DT);h=HOME+[0,0,.04];ref=h.copy()
        for _ in range(100):
            def check(p,r,g,kind):
                floor=HOME[2]+(.0035 if p[2]>HOME[2]+.018 else .0004)
                return 'clear' if min(p[2],r[2],g[2])>=floor else 'cube_overlap'
            d=a.update(h,[0,0,0],ref,check);self.assertIsNotNone(d.reference)
            if d.done:break
            ref=d.reference;h=ref.copy() # ideal tracking, not a MuJoCo test
        self.assertTrue(d.done);self.assertLessEqual(np.linalg.norm(h-HOME),S.home_tol_m)
    def test_cli_opt_in(self):
        import argparse
        from src.common import env_args
        p=argparse.ArgumentParser();env_args(p);self.assertEqual(p.parse_args([]).home_descent_mode,'nominal');self.assertEqual(p.parse_args(['--home-descent-mode','adaptive']).home_descent_mode,'adaptive')

if __name__=='__main__':unittest.main()
