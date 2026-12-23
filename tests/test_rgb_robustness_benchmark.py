"""Regression tests for the seven-profile RGB robustness benchmark."""
import argparse
import csv
import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from src.robustness import Disturbance, BENCHMARK_PROFILES, PROFILES
from src.common import env_args, finish_args
from src.evaluation_protocol import evaluation_args, parse_evaluation_args, audit_pairs


def sampled(profile, seed):
    rng=np.random.default_rng(seed)
    d=Disturbance(profile)
    lim=d.initial_xy_limit(.005)
    offset=rng.uniform(-lim,lim,2)
    d.reset(rng)
    nominal=np.array([.238,.05 if seed%2==0 else -.05])
    d.record_geometry(offset,nominal,nominal+d.target_offset)
    return d


class Benchmark(unittest.TestCase):
    def test_all_seeds_pairing_and_isolation(self):
        for seed in range(62000,62100):
            base=sampled('nominal',seed)
            for profile in BENCHMARK_PROFILES:
                d=sampled(profile,seed)
                self.assertEqual(d.report(),sampled(profile,seed).report())
                self.assertEqual(d.servo,1.)
                self.assertEqual(d.noise,0.)
                self.assertEqual(d.dropout,0.)
                self.assertFalse(d.push_active)
                if profile not in ('mass','combined_mild','combined_hard'):
                    self.assertEqual(d.mass,1.)
                if profile not in ('friction','combined_mild','combined_hard'):
                    self.assertEqual(d.friction,1.)
                if profile not in ('latency','combined_mild','combined_hard'):
                    self.assertEqual(d.delay,0)
                if profile=='object_xy':
                    np.testing.assert_allclose(d.initial_offset,np.array(base.initial_offset)*3,atol=1e-16)
                    self.assertLessEqual(max(abs(x) for x in d.initial_offset),.015)
                else:
                    self.assertEqual(d.initial_offset,base.initial_offset)
                if profile=='target_xy':
                    self.assertLessEqual(np.max(np.abs(d.target_offset)),.01)
                    np.testing.assert_allclose(np.array(d.commanded_target)-base.commanded_target,d.target_offset)
                    self.assertGreater(abs(d.commanded_target[1]),.0399)
                else:
                    self.assertEqual(d.commanded_target,base.commanded_target)
    def test_combined_severity_matched(self):
        for seed in range(62000,62100):
            mild,hard=(sampled(p,seed) for p in ('combined_mild','combined_hard'))
            for attr in ('mass','friction'):
                m,h=getattr(mild,attr),getattr(hard,attr)
                self.assertLessEqual(abs(m-1),.10+1e-12)
                self.assertLessEqual(abs(h-1),.30+1e-12)
                self.assertAlmostEqual(h-1,3*(m-1))
            self.assertEqual(mild.delay,1)
            self.assertIn(hard.delay,(3,4))
    def test_delay_fifo(self):
        for profile in ('latency','combined_mild','combined_hard'):
            d=sampled(profile,62000)
            seq=[np.array([k/10,0,0,-1.],np.float32) for k in range(8)]
            for i,a in enumerate(seq):
                expected=[0,0,0,1] if i<d.delay else seq[i-d.delay]
                np.testing.assert_array_equal(d.action(a),expected)
    def test_frozen_cli(self):
        p=argparse.ArgumentParser();env_args(p);evaluation_args(p,paired=True)
        p.add_argument('--profiles',nargs='+',choices=PROFILES)
        a=finish_args(parse_evaluation_args(p,['--protocol','legacy-rgb','--profiles',*BENCHMARK_PROFILES]))
        self.assertEqual(tuple(a.profiles),BENCHMARK_PROFILES)
        self.assertEqual(a.random_xy,.005);self.assertEqual(a.rgb_transfer_margin_mm,2.)
        self.assertTrue(a.online and a.return_home)
        self.assertEqual(a.qp_regularization_weight,.0003)
    def test_geometry_audit(self):
        a=SimpleNamespace(seed=62000,episodes=1,profiles=['target_xy'],task='pickplace',target_direction='both',protocol='legacy-rgb')
        with tempfile.TemporaryDirectory() as td,contextlib.redirect_stdout(io.StringIO()):
            out=Path(td)
            def write(controller,report):
                row=dict(seed=62000,direction=1,initial_truth_xyz='[0,0,0]',initial_observed_xyz='[0,0,0]',disturbance=json.dumps(report))
                with (out/f'{controller}_target_xy_episodes.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(row));w.writeheader();w.writerow(row)
            r=sampled('target_xy',62000).report()
            write('dls',r);write('qp',r);self.assertTrue(audit_pairs(out,a)['paired_fields_match'])
            write('qp',dict(r,target_xy_m=[0,0]))
            with self.assertRaises(RuntimeError):audit_pairs(out,a)
            write('qp',dict(r,target_xy_m=None))
            with self.assertRaises(RuntimeError):audit_pairs(out,a)


@unittest.skipUnless(all(importlib.util.find_spec(x) is not None for x in ('mujoco','gymnasium')), 'MuJoCo/Gymnasium not installed')
class EnvironmentGeometry(unittest.TestCase):
    def test_reset_positions_and_goal_site(self):
        from envs.soarm101_pickplace import SOArm101PickPlaceEnv,CUBE_START_XY
        for profile in ('nominal','object_xy','target_xy'):
            e=SOArm101PickPlaceEnv(task='pickplace',disturbance=profile)
            try:
                obs,_=e.reset(seed=62000,options={'target_y_sign':1})
                r=e.disturbance.report();d=sampled(profile,62000)
                np.testing.assert_allclose(r['initial_xy_offset_m'],d.initial_offset)
                np.testing.assert_allclose(e.target_xy,d.commanded_target)
                np.testing.assert_allclose(e.model.site_pos[e.target_site,:2],e.target_xy)
                np.testing.assert_allclose(obs[36:38],e.target_xy-obs[27:29],atol=1e-6)
            finally:e.close()
