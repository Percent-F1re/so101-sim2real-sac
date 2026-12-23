"""Native evaluation profiles and paired-run provenance/audit helpers."""
import csv
import json
from pathlib import Path
from envs.evaluation_protocol import CUSTOM, LEGACY_RGB, legacy_rgb_cli_defaults

EXPECTED_MODEL_SHA256 = 'ce2d5c2c54c5a4b78d32d62d59652063234edaed78566902710373039e8172a6'
EXPECTED_SCENE_SHA256 = '71ca921809c0b6fba80999b9b1a13a0b8c67dbd225fa8df1ade2eb97fe1a04bd'
EXPECTED_QP_ADAPTER = 'command_anchored_v124'


def evaluation_args(p, *, checkpoint=True, paired=False):
    """Shared evaluation-only flags. Training/tracking do not call this."""
    import argparse
    p.add_argument('--protocol', choices=('auto', LEGACY_RGB, CUSTOM), default='auto',
                   help='auto selects legacy-rgb for RGB PickPlace; custom retains raw defaults and allows ablations')
    p.add_argument('--online', action='store_true')
    p.add_argument('--return-home', action='store_true')
    p.add_argument('--trace', action=argparse.BooleanOptionalAction, default=False)
    if checkpoint:
        p.add_argument('--cross-observation', action='store_true')
        if not paired:
            p.add_argument('--cross-controller', action='store_true')


def parse_evaluation_args(p, argv=None):
    """Resolve defaults without silently overwriting explicit conflicting options.

    Profile settings are locked, apart from run controls (seed, episodes,
    output, trace, device, scene path with matching digest, disturbance).
    Use --protocol custom for experiments that vary the environment contract.
    """
    # Preliminary parse also validates required arguments and supports --help.
    probe = p.parse_args(argv)
    chosen = probe.protocol
    if chosen == 'auto':
        chosen = LEGACY_RGB if (probe.task, probe.observation) == ('pickplace', 'rgb') else CUSTOM
    if chosen == CUSTOM:
        probe.protocol = CUSTOM
        return probe
    required = legacy_rgb_cli_defaults()
    defaults = dict(required, device='cpu', trace=True)
    if hasattr(probe, 'cross_observation'):
        required['cross_observation'] = True
        defaults['cross_observation'] = True
    if hasattr(probe, 'cross_controller'):
        defaults['cross_controller'] = probe.controller == 'qp'
    # Parse a second time using profile defaults, keeping user-supplied flags.
    p.set_defaults(**defaults)
    a = p.parse_args(argv)
    a.protocol = LEGACY_RGB
    conflicts = [f'--{k.replace("_", "-")}={getattr(a,k)!r} (expected {v!r})'
                 for k,v in required.items() if getattr(a,k) != v]
    if conflicts:
        p.error('legacy-rgb protocol conflict: ' + '; '.join(conflicts) + '; use --protocol custom for ablations')
    return a


def validate_frozen_checkpoint(a):
    """Historical identity checks, only for the reproduced evaluation profile."""
    if a.protocol != LEGACY_RGB:
        return
    from src.common import sha, scene_digest
    from src.lerobot_qp_bridge import QP_ADAPTER
    p = Path(a.model)
    if sha(p) != EXPECTED_MODEL_SHA256:
        raise ValueError('legacy-rgb checkpoint SHA-256 mismatch; use the original frozen DLS State model or --protocol custom')
    meta = json.loads(p.with_suffix('.zip.json').read_text(encoding='utf8'))
    if meta.get('sha256') != EXPECTED_MODEL_SHA256:
        raise ValueError('legacy-rgb checkpoint sidecar SHA-256 mismatch')
    source = meta.get('config', {})
    if (source.get('controller'), source.get('observation')) != ('dls', 'state'):
        raise ValueError('legacy-rgb requires a DLS State source checkpoint')
    if scene_digest(a.scene) != EXPECTED_SCENE_SHA256:
        raise ValueError('legacy-rgb scene/mesh SHA-256 mismatch')
    if QP_ADAPTER != EXPECTED_QP_ADAPTER:
        raise ValueError(f'legacy-rgb QP adapter mismatch: {QP_ADAPTER}')


def audit_pairs(out, a):
    """Audit recorded initial conditions per profile; preserve failed episodes."""
    out = Path(out)
    fields = ('direction', 'initial_truth_xyz', 'initial_observed_xyz', 'disturbance')
    expected_seeds = set(range(a.seed, a.seed+a.episodes))
    mismatches, missing, record_errors = [], [], []
    for profile in a.profiles:
        records = {}
        for controller in ('dls', 'qp'):
            with (out/f'{controller}_{profile}_episodes.csv').open(newline='',encoding='utf8') as f:
                rows = list(csv.DictReader(f))
            by_seed = {int(r['seed']):r for r in rows}
            if len(rows) != a.episodes or set(by_seed) != expected_seeds:
                record_errors.append(dict(controller=controller, profile=profile, rows=len(rows),
                                          missing_seeds=sorted(expected_seeds-set(by_seed)),
                                          unexpected_seeds=sorted(set(by_seed)-expected_seeds)))
            records[controller] = by_seed
            for k,r in by_seed.items():
                if not r['initial_observed_xyz']:
                    missing.append(dict(controller=controller, profile=profile, seed=k))
                # New position/combination profiles must include the actual
                # commanded geometry. Historical audits remain readable.
                if profile in ('object_xy','target_xy','combined_mild','combined_hard'):
                    try:
                        geometry=json.loads(r['disturbance'])
                        if not all(isinstance(geometry.get(name),list) and len(geometry[name])==2
                                   for name in ('initial_xy_offset_m','target_xy_m','target_xy_offset_m')):
                            raise ValueError('missing commanded geometry')
                    except (ValueError,TypeError,AttributeError,KeyError):
                        record_errors.append(dict(controller=controller,profile=profile,seed=k,
                                                  error='missing commanded geometry in disturbance report'))
        for k in sorted(expected_seeds & records['dls'].keys() & records['qp'].keys()):
            d,q = records['dls'][k],records['qp'][k]
            direction = 1 if a.task=='lift' or a.target_direction=='positive' else -1 if a.target_direction=='negative' else (1 if (k-a.seed)%2==0 else -1)
            for field in fields:
                if field=='direction':
                    equal = d[field]==q[field]==str(direction)
                else:
                    dv = json.loads(d[field]) if d[field] else None
                    qv = json.loads(q[field]) if q[field] else None
                    if field=='disturbance':
                        # The report is written at episode end; push_applied is an
                        # outcome, not an initial condition (early termination may differ).
                        dv = {k:v for k,v in dv.items() if k!='push_applied'} if isinstance(dv,dict) else dv
                        qv = {k:v for k,v in qv.items() if k!='push_applied'} if isinstance(qv,dict) else qv
                    equal = dv==qv
                if not equal:
                    mismatches.append(dict(profile=profile, seed=k, field=field))
    report = dict(protocol=a.protocol, episodes_per_controller=a.episodes,
                  seed_start=a.seed, seed_end=a.seed+a.episodes-1,
                  profiles=list(a.profiles), compared_fields=list(fields),
                  paired_fields_match=not mismatches and not record_errors,
                  mismatches=mismatches, missing_initial_observations=missing,
                  initial_observations_complete=not missing and not record_errors,
                  record_errors=record_errors,
                  scope='Recorded initial fields only; not full simulator state. disturbance excludes outcome push_applied.')
    (out/'pair_audit.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(json.dumps(report,indent=2),flush=True)
    if mismatches or record_errors:
        raise RuntimeError('Pair audit mismatch: retain results for diagnosis, do not treat as matched pairs.')
    return report
