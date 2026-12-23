import argparse, unittest
import numpy as np
from src.common import env_args, finish_args, contract
from src.soarm101_observation import VisionTracker, robot_features
from src.task import release_gate

class TransferMargin(unittest.TestCase):
    def test_margin_delays_observed_history_only(self):
        nominal=VisionTracker(); margin=VisionTracker(transfer_margin_m=.002)
        for i,p in enumerate(([.238,0,.12],*([[.238,0,.15]]*4),[.238,-.036,.15],[.238,-.038,.15])):
            r=robot_features(np.zeros(5),np.zeros(5),np.zeros(5),p,[0,0,0],p,.038,0,0)
            for t in (nominal,margin):
                obs,s=t.update(p,r,np.eye(3),np.zeros(3),[.238,-.05],(i+1)*.04)
                self.assertEqual(bool(obs[41]),t.transfer)
            if i==5:
                self.assertTrue(nominal.transfer);self.assertFalse(margin.transfer);self.assertTrue(margin.lift)
            if i==6:self.assertTrue(margin.transfer)
    def test_stale_never_creates_transfer(self):
        t=VisionTracker(transfer_margin_m=.002)
        for i,p in enumerate(([.238,0,.12],*([[.238,0,.15]]*4),[.238,-.039,.15])):
            r=robot_features(np.zeros(5),np.zeros(5),np.zeros(5),p,[0,0,0],p,.038,0,0)
            t.update(p if i<5 else None,r,np.eye(3),np.zeros(3),[.238,-.05],(i+1)*.04)
        self.assertTrue(t.lift);self.assertFalse(t.transfer)
    def test_cli_and_contract(self):
        p=argparse.ArgumentParser();env_args(p)
        self.assertEqual(contract(finish_args(p.parse_args([])))['rgb_transfer_margin_mm'],0)
        a=finish_args(p.parse_args(['--observation','rgb','--rgb-transfer-margin-mm','2']))
        self.assertEqual(contract(a)['rgb_transfer_margin_mm'],2)
        with self.assertRaises(ValueError):finish_args(p.parse_args(['--rgb-transfer-margin-mm','2']))
        with self.assertRaises(ValueError):VisionTracker(transfer_margin_m=.006)
    def test_release_gate_requires_transfer(self):
        o=np.zeros(46);o[27:30]=[.238,-.05,.12];o[39:41]=1
        self.assertFalse(release_gate(o,'camera',1,[.238,-.05],.12));o[41]=1
        self.assertTrue(release_gate(o,'camera',1,[.238,-.05],.12))
