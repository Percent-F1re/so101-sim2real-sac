"""No MuJoCo, hardware, weights or graphics needed for these checks."""
import argparse,json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
import xml.etree.ElementTree as ET
from src.real_alignment import ARM_NAMES,ORIGINAL_HOME,rotated_xml,check_scene_pair,home_config
from tools.install_real_alignment import transform
from src.common import SCENE,scene_digest,contract,env_args,finish_args

class TestAlignment(unittest.TestCase):
    def test_guarded_edit(self):
        self.assertEqual(transform('x=1', [('x=1','x=2')]),'x=2')
        with self.assertRaises(ValueError):transform('x=1\nx=1',[('x=1','x=2')])
    def test_candidate_xml_fk(self):
        # Independent analytic FK, no collision/dynamics claim.
        def fk(text,q):
            root=ET.fromstring(text);body=root.find('.//body[@name="base"]');p=np.zeros(3);R=np.eye(3)
            def add(node):
                nonlocal p,R
                p=p+R@np.fromstring(node.get('pos','0 0 0'),sep=' ')
                wxyz=np.fromstring(node.get('quat','1 0 0 0'),sep=' ');R=R@Rotation.from_quat(wxyz[[1,2,3,0]]).as_matrix()
            add(body)
            for name,a in zip(ARM_NAMES,q):
                body=next(b for b in body.findall('body') if b.find(f'joint[@name="{name}"]') is not None);add(body);R=R@Rotation.from_rotvec([0,0,a]).as_matrix()
            add(body.find('site[@name="so101_grasp_tcp"]'));return p,R
        text=SCENE.read_text(encoding='utf8');p,R=fk(text,ORIGINAL_HOME)
        self.assertTrue(np.allclose(p,[.23675426,.01947202,.17004602],atol=1e-7))
        new=rotated_xml(text);q=np.deg2rad([-3.90450313,-33.15919852,41.63941390,58.95026535,-91.44071021]);p2,R2=fk(new,q)
        self.assertLess(np.linalg.norm(p-p2)*1000,.2)
        self.assertGreater(np.dot(R[:,2],R2[:,2]),.999)
        self.assertAlmostEqual(np.rad2deg(np.arctan2(R2[1,0],R2[0,0])),90,places=1)
    def test_home_contract_opt_in(self):
        p=argparse.ArgumentParser();env_args(p);a=finish_args(p.parse_args([]));self.assertNotIn('home_arm_rad',contract(a))
        with tempfile.TemporaryDirectory() as t:
            cfg=Path(t)/'home.json';cfg.write_text(json.dumps(dict(schema='so101_alignment_home_v1',simulation_home_validated=True,scene_sha256=scene_digest(SCENE),joint_names=list(ARM_NAMES),home_arm_rad=ORIGINAL_HOME.tolist())))
            a.home_config=str(cfg);self.assertEqual(contract(a)['home_arm_rad'],ORIGINAL_HOME.tolist());a.protocol='legacy-rgb'
            with self.assertRaises(ValueError):home_config(a)
            a.protocol='custom';cfg.write_text('{}')
            with self.assertRaises(ValueError):home_config(a)
if __name__=='__main__':unittest.main()
