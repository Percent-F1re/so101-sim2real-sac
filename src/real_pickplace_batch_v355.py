"""V3.5.5 batch evaluation helpers for 5x20 real SO-101 DLS vs QP benchmarking.

Pure computation / reporting module (no hardware imports).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


TRIAL_CSV_FIELDS = (
    'trial_index',
    'group_name',
    'controller',
    'vision_mode',
    'placement_mode',
    'status',
    'visual_task_success',
    'human_verified_success',
    'returned_home',
    'policy_cycles',
    'return_cycles',
    'ik_writes',
    'episode_duration_s',
    'cube_start_x_mm',
    'cube_start_y_mm',
    'cube_end_x_mm',
    'cube_end_y_mm',
    'place_xy_error_mm',
    'home_error_mm',
    'max_temp_c',
    'min_voltage_dv',
    'qp_max_ms',
    'grasp_started',
    'lift',
    'transfer',
    'release_proxy',
    'place',
    'note',
    'trial_dir',
)


def extract_trial_record(
    trial_index: int,
    group_name: str,
    summary: dict[str, Any],
    *,
    trial_dir: str = '',
    human_verified_success: bool | None = None,
    note: str = '',
) -> dict[str, Any]:
    """Flatten a single trial summary dict into a structured CSV/JSON record."""
    start = summary.get('cube_start_world_mm') or [None, None, None]
    end = summary.get('last_cube_mm') or [None, None, None]
    target = summary.get('target_world_mm') or [238.0, 50.0]
    place_err = None
    if end[0] is not None and end[1] is not None and target[0] is not None and target[1] is not None:
        place_err = float(np.hypot(float(end[0]) - float(target[0]), float(end[1]) - float(target[1])))
    tm = summary.get('task_milestones') or {}
    return dict(
        trial_index=int(trial_index),
        group_name=str(group_name),
        controller=str(summary.get('controller', '')),
        vision_mode=str(summary.get('vision_mode', '')),
        placement_mode=str(summary.get('placement_mode', '')),
        status=str(summary.get('status', '')),
        visual_task_success=bool(summary.get('visual_task_success', False)),
        human_verified_success=(
            bool(summary.get('visual_task_success', False))
            if human_verified_success is None
            else bool(human_verified_success)
        ),
        returned_home=bool(summary.get('returned_home', False)),
        policy_cycles=int(summary.get('policy_cycles', 0)),
        return_cycles=int(summary.get('return_cycles', 0)),
        ik_writes=int(summary.get('ik_writes', 0)),
        episode_duration_s=_round_or_none(summary.get('episode_duration_s'), 2),
        cube_start_x_mm=_round_or_none(start[0], 2),
        cube_start_y_mm=_round_or_none(start[1], 2),
        cube_end_x_mm=_round_or_none(end[0], 2),
        cube_end_y_mm=_round_or_none(end[1], 2),
        place_xy_error_mm=_round_or_none(place_err, 2),
        home_error_mm=_round_or_none(summary.get('home_error_mm'), 2),
        max_temp_c=summary.get('max_temp_c'),
        min_voltage_dv=summary.get('min_voltage_dv'),
        qp_max_ms=_round_or_none(summary.get('qp_max_ms'), 3),
        grasp_started=bool(tm.get('grasp_started', False)),
        lift=bool(tm.get('lift', False)),
        transfer=bool(tm.get('transfer', False)),
        release_proxy=bool(tm.get('release_proxy', False)),
        place=bool(tm.get('place', False)),
        note=str(note),
        trial_dir=str(trial_dir),
    )


def _round_or_none(val, digits: int):
    if val is None:
        return None
    f = float(val)
    return round(f, digits) if np.isfinite(f) else None


def _stats(values: list[float]) -> dict[str, float] | None:
    arr = np.asarray([float(v) for v in values if v is not None and np.isfinite(float(v))], dtype=float)
    if arr.size == 0:
        return None
    return dict(
        count=int(arr.size),
        mean=round(float(np.mean(arr)), 3),
        std=round(float(np.std(arr)), 3),
        median=round(float(np.median(arr)), 3),
        min=round(float(np.min(arr)), 3),
        max=round(float(np.max(arr)), 3),
    )


def summarize_records(records: list[dict[str, Any]], *, group_name: str = '') -> dict[str, Any]:
    """Compute success rates and quantitative error/timing statistics over trial records."""
    n = len(records)
    vis_ok = sum(1 for r in records if r.get('visual_task_success'))
    hum_ok = sum(1 for r in records if r.get('human_verified_success'))
    home_ok = sum(1 for r in records if r.get('returned_home'))
    succ_recs = [r for r in records if r.get('human_verified_success')]
    controllers = sorted({str(r.get('controller', '')) for r in records if r.get('controller')})
    return dict(
        schema='so101_v355_batch_summary',
        group_name=group_name,
        controllers=controllers,
        total_trials=n,
        visual_success_count=vis_ok,
        visual_success_rate=(round(vis_ok / n, 4) if n else 0.0),
        human_success_count=hum_ok,
        human_success_rate=(round(hum_ok / n, 4) if n else 0.0),
        returned_home_count=home_ok,
        returned_home_rate=(round(home_ok / n, 4) if n else 0.0),
        milestones={
            k: sum(1 for r in records if r.get(k))
            for k in ('grasp_started', 'lift', 'transfer', 'release_proxy', 'place')
        },
        place_xy_error_mm_all=_stats([r.get('place_xy_error_mm') for r in records]),
        place_xy_error_mm_success=_stats([r.get('place_xy_error_mm') for r in succ_recs]),
        home_error_mm=_stats([r.get('home_error_mm') for r in records]),
        policy_cycles_success=_stats([r.get('policy_cycles') for r in succ_recs]),
        episode_duration_s_success=_stats([r.get('episode_duration_s') for r in succ_recs]),
        qp_max_ms=_stats([r.get('qp_max_ms') for r in records if r.get('qp_max_ms') is not None]),
        max_temp_c=(
            max(int(r['max_temp_c']) for r in records if r.get('max_temp_c') is not None)
            if any(r.get('max_temp_c') is not None for r in records)
            else None
        ),
        min_voltage_dv=(
            min(int(r['min_voltage_dv']) for r in records if r.get('min_voltage_dv') is not None)
            if any(r.get('min_voltage_dv') is not None for r in records)
            else None
        ),
    )


def write_batch_outputs(root: Path, records: list[dict[str, Any]], *, group_name: str = '', meta: dict | None = None) -> dict[str, Any]:
    """Incrementally persist trials.csv and group_summary.json after each trial."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    csv_path = root / 'trials.csv'
    with csv_path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(TRIAL_CSV_FIELDS))
        w.writeheader()
        for r in records:
            w.writerow({k: r.get(k, '') for k in TRIAL_CSV_FIELDS})
    agg = summarize_records(records, group_name=group_name)
    if meta:
        agg['meta'] = meta
    agg['trials'] = records
    (root / 'group_summary.json').write_text(json.dumps(agg, indent=2, ensure_ascii=False), encoding='utf-8')
    return agg


def load_group_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Load trial records from one or more group directories or group_summary.json files."""
    out: list[dict[str, Any]] = []
    for p in paths:
        path = Path(p)
        summary_file = path / 'group_summary.json' if path.is_dir() else path
        if not summary_file.is_file():
            continue
        data = json.loads(summary_file.read_text(encoding='utf-8'))
        trials = data.get('trials')
        if isinstance(trials, list):
            out.extend(trials)
    return out


def parse_trial_feedback(raw: str, default_success: bool) -> tuple[str, bool, str]:
    """Parse operator prompt between trials.

    Returns (action, human_verified_success, note):
      - '' / 'ok' / 'y' -> ('next', True if explicitly ok/y else default_success, '')
      - 'f' / 'fail' / 'n' -> ('next', False, 'marked_fail_by_operator')
      - 'q' / 'quit' -> ('quit', default_success, '')
      - 'qf' -> ('quit', False, 'marked_fail_by_operator')
      - 'qo' -> ('quit', True, 'marked_ok_by_operator')
    """
    s = (raw or '').strip()
    lo = s.lower()
    if lo == '':
        return 'next', bool(default_success), ''
    if lo in ('q', 'quit', 'stop'):
        return 'quit', bool(default_success), ''
    if lo in ('qf', 'fq'):
        return 'quit', False, 'marked_fail_by_operator'
    if lo in ('qo', 'oq'):
        return 'quit', True, 'marked_ok_by_operator'
    if lo in ('f', 'fail', 'n', 'no'):
        return 'next', False, 'marked_fail_by_operator'
    if lo in ('o', 'ok', 'y', 'yes', 'pass'):
        return 'next', True, 'marked_ok_by_operator'
    if lo.startswith('f '):
        return 'next', False, s[2:].strip()
    if lo.startswith('o ') or lo.startswith('ok '):
        return 'next', True, s.split(' ', 1)[1].strip()
    return 'next', bool(default_success), s
