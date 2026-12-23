"""Aggregate 5x20 DLS vs QP real SO-101 batch evaluation groups into one report.

Usage:
  python -u -m tools.summarize_eval_v355 --root /home/fwb/real_v355_eval --out /home/fwb/real_v355_eval/summary_100
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.real_pickplace_batch_v355 import load_group_records, summarize_records, write_batch_outputs


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', required=True, help='Parent directory containing group folders (each with group_summary.json)')
    p.add_argument('--out', default='', help='Optional output directory for combined CSV/JSON report')
    return p


def format_stat(s: dict | None, unit: str = '') -> str:
    if not s:
        return 'N/A'
    return f"{s['mean']:.2f} +/- {s['std']:.2f}{unit} (med {s['median']:.2f}, max {s['max']:.2f})"


def main(args):
    root = Path(args.root)
    summary_files = sorted(root.glob('*/group_summary.json'))
    if not summary_files:
        raise SystemExit(f'No group_summary.json files found under {root}')
    all_records = load_group_records(summary_files)
    by_ctrl: dict[str, list[dict]] = {}
    for r in all_records:
        by_ctrl.setdefault(str(r.get('controller', 'unknown')), []).append(r)

    report = {'schema': 'so101_v355_eval_comparison', 'groups_found': [str(p.parent.name) for p in summary_files], 'controllers': {}}
    print(f'Found {len(summary_files)} groups, {len(all_records)} total trials under {root}\n')
    for ctrl in sorted(by_ctrl):
        recs = by_ctrl[ctrl]
        s = summarize_records(recs, group_name=f'all_{ctrl}')
        report['controllers'][ctrl] = s
        print(f'=== Controller: {ctrl.upper()} ({s["total_trials"]} trials) ===')
        print(f"  Human-verified success : {s['human_success_count']}/{s['total_trials']} ({s['human_success_rate']*100:.1f}%)")
        print(f"  Visual-gate success    : {s['visual_success_count']}/{s['total_trials']} ({s['visual_success_rate']*100:.1f}%)")
        print(f"  Returned HOME          : {s['returned_home_count']}/{s['total_trials']} ({s['returned_home_rate']*100:.1f}%)")
        print(f"  Milestones             : {s['milestones']}")
        print(f"  Place XY err (success) : {format_stat(s['place_xy_error_mm_success'], ' mm')}")
        print(f"  HOME return err        : {format_stat(s['home_error_mm'], ' mm')}")
        print(f"  Duration (success)     : {format_stat(s['episode_duration_s_success'], ' s')}")
        if s['qp_max_ms']:
            print(f"  QP max solve time      : {format_stat(s['qp_max_ms'], ' ms')}")
        print(f"  Max temp / Min voltage : {s['max_temp_c']} C / {s['min_voltage_dv']} dV\n")

    if args.out:
        out_dir = Path(args.out)
        write_batch_outputs(out_dir, all_records, group_name='combined_all', meta=report)
        (out_dir / 'comparison_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
        print(f'Saved combined report to {out_dir}')


if __name__ == '__main__':
    main(parser().parse_args())
