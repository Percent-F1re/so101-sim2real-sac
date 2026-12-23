import unittest,json
from pathlib import Path
import numpy as np
import cv2
from src.soarm101_fixed_cube import FixedCubeEstimator,FIXED_SOURCE,FIXED_CENTER_ERROR_M
from src.soarm101_vision import CameraView
from src.soarm101_observation import VisionTracker,robot_features

LOW=np.array([.19,-.12,.09]);HIGH=np.array([.33,.12,.24]);ROOT=Path(__file__).parent/'fixtures/fixed_return'

def sample(i=0):
    c=json.loads((ROOT/'samples.json').read_text())[i];im=cv2.cvtColor(cv2.imread(str(ROOT/c['image'])),cv2.COLOR_BGR2RGB)
    return c,CameraView(im,np.array(c['K']),np.array(c['origin']),np.array(c['R']))

def render(view,p,half=.02):
    from itertools import product
    verts=np.array(list(product([-half,half],repeat=3)))+p
    cam=(verts-view.origin)@view.R_wc;uv=cam@view.K.T;uv=uv[:,:2]/uv[:,2:];rgb=np.zeros_like(view.rgb);cv2.fillConvexPoly(rgb,cv2.convexHull(np.rint(uv).astype(np.int32)),(10,35,240));return CameraView(rgb,view.K,view.origin,view.R_wc)

class TestFixedReturn(unittest.TestCase):
    def test_recorded_images(self):
        for i in range(4):
            c,v=sample(i);est=FixedCubeEstimator();est.stereo(c['anchor']);p=est.estimate(v,LOW,HIGH)
            self.assertIsNotNone(p,est.last);self.assertTrue(np.all(np.abs(p-c['truth'])<=FIXED_CENTER_ERROR_M));np.testing.assert_array_equal(est.estimate(v,LOW,HIGH),p)
    def test_requires_anchor_and_current_image(self):
        c,v=sample();est=FixedCubeEstimator();self.assertIsNone(est.estimate(v,LOW,HIGH));est.stereo(c['anchor']);self.assertIsNotNone(est.estimate(v,LOW,HIGH));blank=CameraView(np.zeros_like(v.rgb),v.K,v.origin,v.R_wc);self.assertIsNone(est.estimate(blank,LOW,HIGH));est.reset();self.assertIsNone(est.estimate(v,LOW,HIGH))
    def test_occluded_and_wrong_scale(self):
        c,v=sample();est=FixedCubeEstimator();est.stereo(c['anchor']);p=np.array(c['truth']);wrong=render(v,p,half=.010);self.assertIsNone(est.estimate(wrong,LOW,HIGH));im=v.rgb.copy();im[:,150:157]=0;bad=CameraView(im,v.K,v.origin,v.R_wc);self.assertIsNone(est.estimate(bad,LOW,HIGH))
    def test_free_height_not_table_projection(self):
        c,v=sample();est=FixedCubeEstimator();p=np.array(c['truth'])+[0,0,.025];est.stereo(p);v=render(v,p);z=est.estimate(v,LOW,HIGH);self.assertIsNotNone(z,est.last);self.assertGreater(z[2],.135)
    def test_mono_cannot_create_lift_or_transfer(self):
        tr=VisionTracker();r=robot_features(np.zeros(5),np.zeros(5),np.zeros(5),[.24,.05,.19],[0,0,0],[.24,.05,.19],.096,1,0)
        self.assertIsNone(tr.update([.24,.05,.12],r,np.eye(3),np.zeros(3),[.24,.05],.04,measurement_source=FIXED_SOURCE));self.assertFalse(tr.lift);self.assertFalse(tr.transfer)
    def test_fresh_dwell_and_missing_revoke(self):
        tr=VisionTracker();tr.lift=True;tr.transfer=True;r=robot_features(np.zeros(5),np.zeros(5),np.zeros(5),[.24,.05,.19],[0,0,0],[.24,.05,.19],.096,1,0)
        for i in range(1,17):
            _,s=tr.update([.24,.05,.12],r,np.eye(3),np.zeros(3),[.24,.05],.04*i,measurement_source=FIXED_SOURCE)
            if i==1:self.assertFalse(s['online_success'])
        self.assertTrue(s['online_success']);self.assertEqual(s['source'],FIXED_SOURCE)
        _,s=tr.update(None,r,np.eye(3),np.zeros(3),[.24,.05],.68,measurement_source=FIXED_SOURCE);self.assertFalse(s['online_success']);self.assertNotEqual(s['source'],FIXED_SOURCE)
    def test_cli_opt_in(self):
        import argparse
        from src.common import env_args
        p=argparse.ArgumentParser();env_args(p);self.assertEqual(p.parse_args([]).rgb_return_vision,'stereo');self.assertEqual(p.parse_args(['--rgb-return-vision','fixed-cube']).rgb_return_vision,'fixed-cube')
