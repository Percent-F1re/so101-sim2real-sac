"""Regression tests for the native RGB evaluation contract (no physics needed)."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch, Mock

from envs.evaluation_protocol import LEGACY_RGB, CUSTOM, LEGACY_RGB_ENV, validate_environment_protocol
from src.common import env_args, finish_args, make_env, scene_digest, SCENE
from src.evaluation_protocol import (evaluation_args, parse_evaluation_args, validate_frozen_checkpoint,
                                     audit_pairs, EXPECTED_MODEL_SHA256, EXPECTED_SCENE_SHA256)
from src import compare_controllers, eval_sac


def parse(argv=(), *, paired=True, checkpoint=True):
    p = argparse.ArgumentParser()
    env_args(p)
    evaluation_args(p, paired=paired, checkpoint=checkpoint)
    if paired:
        p.add_argument('--profiles', nargs='+', default=['nominal'])
    p.add_argument('--episodes', type=int, default=20)
    p.add_argument('--seed', type=int, default=61000)
    p.add_argument('--model', default='best_model.zip')
    return finish_args(parse_evaluation_args(p, list(argv)))


class EvaluationProtocol(unittest.TestCase):
    def test_matches_successful_pilot(self):
        expected = json.loads((Path(__file__).parent/'fixtures/legacy_rgb_pilot_args.json').read_text())
        for argv in (['--protocol','legacy-rgb'], ['--task','pickplace','--observation','rgb']):
            a = parse(argv)
            self.assertEqual(a.protocol, LEGACY_RGB)
            # Historical wrapper omitted the controller field from its JSON; all other
            # stable settings must match the actual successful Pilot configuration.
            self.assertEqual({k:getattr(a,k) for k in expected}, expected)
            self.assertEqual(a.controller,'dls')

    def test_state_and_lift_defaults_preserved(self):
        for argv in ([], ['--task','pickplace'], ['--observation','rgb']):
            a = parse(argv)
            self.assertEqual(a.protocol,CUSTOM)
            self.assertEqual(a.rgb_transfer_margin_mm,0.)
            self.assertEqual(a.qp_orientation_weight,.01)
            self.assertEqual(a.qp_regularization_weight,0.)
            self.assertFalse(a.online or a.return_home or a.trace or a.cross_observation)

    def test_custom_ablation_and_conflicts(self):
        a=parse(['--protocol','custom','--task','pickplace','--observation','rgb','--rgb-transfer-margin-mm','0'])
        self.assertEqual(a.rgb_transfer_margin_mm,0.)
        self.assertFalse(a.return_home)
        for flag in (['--rgb-transfer-margin-mm','0'],['--observation','state'],['--qp-regularization-weight','0'],['--no-retreat']):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse(['--protocol','legacy-rgb',*flag])

    def test_run_controls(self):
        a=parse(['--protocol','legacy-rgb','--seed','62000','--episodes','100','--profiles','nominal','mass','--no-trace','--device','cuda'])
        self.assertEqual((a.seed,a.episodes,a.profiles,a.trace,a.device),(62000,100,['nominal','mass'],False,'cuda'))
        self.assertTrue(parse(['--protocol','legacy-rgb','--controller','qp'],paired=False).cross_controller)
        self.assertFalse(parse(['--protocol','legacy-rgb'],paired=False).cross_controller)
        self.assertTrue(parse(['--protocol','legacy-rgb'],checkpoint=False).online)

    def test_make_env_contract_both_controllers(self):
        a=parse(['--protocol','legacy-rgb'])
        stub=types.ModuleType('envs.soarm101_pickplace')
        stub.SOArm101PickPlaceEnv=Mock()
        with patch.dict(sys.modules,{'envs.soarm101_pickplace':stub}):
            for controller in ('dls','qp'):
                make_env(a,controller=controller,online=a.online,home=a.return_home,disturbance='mass')
                kw=stub.SOArm101PickPlaceEnv.call_args.kwargs
                self.assertEqual(kw['controller'],controller)
                self.assertEqual(kw['disturbance'],'mass')
                self.assertEqual(kw['evaluation_protocol'],LEGACY_RGB)
                validate_environment_protocol(LEGACY_RGB,kw)
                self.assertEqual({k:kw[k] for k in LEGACY_RGB_ENV},dict(LEGACY_RGB_ENV))
                with self.assertRaises(ValueError):validate_environment_protocol(LEGACY_RGB,dict(kw,rgb_transfer_margin_m=0))

    def test_scene_digest_and_checkpoint_gate(self):
        self.assertEqual(scene_digest(SCENE),EXPECTED_SCENE_SHA256)
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'best_model.zip';p.write_bytes(b'fake checkpoint')
            p.with_suffix('.zip.json').write_text(json.dumps(dict(sha256=EXPECTED_MODEL_SHA256,config=dict(observation='state',controller='dls'))))
            a=parse(['--protocol','legacy-rgb','--model',str(p)])
            with self.assertRaisesRegex(ValueError,'checkpoint SHA-256 mismatch'):validate_frozen_checkpoint(a)
            with patch('src.common.sha',return_value=EXPECTED_MODEL_SHA256):
                validate_frozen_checkpoint(a)
                with patch('src.common.scene_digest',return_value='wrong'):
                    with self.assertRaisesRegex(ValueError,'scene/mesh'):validate_frozen_checkpoint(a)

    def test_pair_audit_multiple_profiles(self):
        a=parse(['--protocol','legacy-rgb','--episodes','2','--profiles','nominal','push'])
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            out=Path(td)
            def write(c, profile, bad=False, missing=False):
                with (out/f'{c}_{profile}_episodes.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=['seed','direction','initial_truth_xyz','initial_observed_xyz','disturbance']);w.writeheader()
                    for i in range(2):
                        w.writerow(dict(seed=a.seed+i,direction=1 if i==0 else -1,initial_truth_xyz='[1,2,3]',
                                        initial_observed_xyz='' if missing else '[2,2,3]' if bad else '[1,2,3]',
                                        disturbance=json.dumps(dict(profile=profile,push_applied=c=='qp'))))
            for c in ('dls','qp'):
                for prof in a.profiles:write(c,prof)
            self.assertTrue(audit_pairs(out,a)['paired_fields_match'])
            write('qp','push',bad=True)
            with self.assertRaises(RuntimeError):audit_pairs(out,a)
            self.assertEqual(json.loads((out/'pair_audit.json').read_text())['mismatches'][0]['profile'],'push')
            write('qp','push',missing=True);write('dls','push',missing=True)
            self.assertFalse(audit_pairs(out,a)['initial_observations_complete'])

    def test_canonical_compare_same_actor_entry(self):
        # Mock only simulator/checkpoint calls: real parser, output and loop.
        with tempfile.TemporaryDirectory() as td, contextlib.redirect_stdout(io.StringIO()):
            out=Path(td)/'out';actor=object();seen=[]
            def make(a,**kw):
                seen.append((a.controller,a.protocol,a.rgb_transfer_margin_mm,kw['online'],kw['home']))
                return Mock()
            def evaluate(m,env,a,episodes,seed,out,tag,trace):
                self.assertIs(m,actor);self.assertTrue(trace)
                return dict(unified_success_rate=1.)
            with patch.object(compare_controllers,'validate_frozen_checkpoint') as check, \
                 patch.object(compare_controllers,'load',return_value=(actor,{})) as load, \
                 patch.object(compare_controllers,'make_env',side_effect=make), \
                 patch.object(compare_controllers,'evaluate',side_effect=evaluate), \
                 patch.object(compare_controllers,'sha',return_value=EXPECTED_MODEL_SHA256), \
                 patch.object(compare_controllers,'audit_pairs') as audit:
                compare_controllers.main(['--protocol','legacy-rgb','--model','unused.zip','--out',str(out),'--episodes','100','--seed','62000'])
            check.assert_called_once();load.assert_called_once();audit.assert_called_once()
            self.assertEqual(seen,[('dls',LEGACY_RGB,2.,True,True),('qp',LEGACY_RGB,2.,True,True)])
            cfg=json.loads((out/'config.json').read_text());self.assertEqual(cfg['args']['protocol'],LEGACY_RGB)
            self.assertEqual(cfg['args']['episodes'],100);self.assertEqual(cfg['args']['seed'],62000)


if __name__=='__main__':unittest.main()
