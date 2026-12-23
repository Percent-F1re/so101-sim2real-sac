import json,unittest
from pathlib import Path
import numpy as np
from src.soarm101_home_clearance import cube_bounds,swept_bounds,clearance,RGB_CENTER_ERROR_M

class HomeClearance(unittest.TestCase):
    def test_recorded_checks(self):
        # Original jaw AABBs already include the full 5 mm margin.
        data=json.loads((Path(__file__).parent/'fixtures/home_descent_replay.json').read_text())
        results=[]
        for row in data:
            cl,cu=cube_bounds(row['cube_xyz'],.02,.1)
            checks=[clearance(g['lower_m'],g['upper_m'],cl,cu,.1) for g in row['geoms']]
            self.assertFalse(any(x['table_block'] or x['cube_overlap'] for x in checks))
            if not row['accepted']:results.append((row['seed'],min(x['cube_clearance_mm'] for x in checks)))
        self.assertEqual(len(data),62);self.assertEqual([x[0] for x in results],[43001,43003])
        np.testing.assert_allclose([x[1] for x in results],[13.6236162583,13.5096278581],atol=1e-6)
    def test_rotated_airborne_or_supported_cube(self):
        rng=np.random.default_rng(2026);vertices=np.array(np.meshgrid(*[[-.02,.02]]*3)).reshape(3,-1).T
        for _ in range(500):
            R,_=np.linalg.qr(rng.normal(size=(3,3)));R[:,0]*=np.linalg.det(R)
            v=vertices@R.T
            c=np.array([.24,-.04,.1-v[:,2].min()+rng.uniform(-.001,.08)])
            error=rng.uniform(-RGB_CENTER_ERROR_M,RGB_CENTER_ERROR_M)
            for estimate,e in [(c,np.zeros(3)),(c+error,RGB_CENTER_ERROR_M)]:
                cl,cu=cube_bounds(estimate,.02,.1,center_error=e)
                self.assertTrue(np.all(v+c>=cl-1e-12));self.assertTrue(np.all(v+c<=cu+1e-12))
    def test_retains_margin(self):
        pts=np.array([[.22,-.04,.21],[.25,-.015,.23]])
        lo,hi=swept_bounds(pts,[.24,.02,.22],[.24,.02,.218],[.24,.02,.17]);np.testing.assert_allclose(lo,[.215,-.045,.155]);np.testing.assert_allclose(hi,[.255,-.01,.235])
    def test_real_overlap_blocked(self):
        lo,hi=cube_bounds([.24,-.04,.12],.02,.1)
        r=clearance([.23,-.05,.135],[.25,-.03,.16],lo,hi,.1);self.assertTrue(r['cube_overlap'])
        r=clearance([.23,-.05,.099],[.25,-.03,.16],lo,hi,.1);self.assertTrue(r['table_block'])
    def test_uncertainty_can_block(self):
        cl,cu=cube_bounds([.24,-.04,.12],.02,.1,center_error=RGB_CENTER_ERROR_M)
        self.assertAlmostEqual(cu[2],.151)
        self.assertTrue(clearance([.23,-.05,.149],[.25,-.03,.17],cl,cu,.1)['cube_overlap'])
    def test_invalid_geometry(self):
        for c in ([.24,0,.10],[.24,0,np.nan],[1,2]):
            with self.assertRaises(ValueError):cube_bounds(c,.02,.1)
        with self.assertRaises(ValueError):cube_bounds([.24,0,.12],.02,.1,center_error=[0,0,-.001])
        with self.assertRaises(ValueError):swept_bounds([],np.zeros(3),np.zeros(3),np.zeros(3))
    def test_airborne_not_forced_to_table(self):
        _,hi=cube_bounds([.24,0,.18],.02,.1)
        self.assertAlmostEqual(hi[2],.18+np.sqrt(3.)*.02)

if __name__=='__main__':unittest.main()
