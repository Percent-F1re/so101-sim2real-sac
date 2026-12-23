"""Generate publication-grade GitHub README figures from the 80-trial real SO-101 benchmark.

Reads (from assets/data/ or results/real_v355_benchmark/):
  - real_all_80_trials.csv (or all_80_trials.csv)
  - real_benchmark_summary.json
  - real_plot_trajectories.json (or plot_trajectories.json)

Writes 300-DPI PNGs to assets/figures/:
  - fig1_real_benchmark_overview.png
  - fig2_precision_efficiency_realtime.png
  - fig3_spatial_generalization.png
  - fig4_dls_vs_qp_trajectory_mechanism.png
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
ASSETS_DATA_DIR = ROOT / 'assets' / 'data'
RESULTS_DATA_DIR = ROOT / 'results' / 'real_v355_benchmark'
FIG_DIR = ROOT / 'assets' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Cohesive publication palette (colorblind-friendly Coral vs. Deep Teal)
C_DLS = '#E06C4D'
C_QP = '#1B7F8E'
C_INK = '#1E293B'
C_MUTED = '#64748B'
C_GRID = '#E2E8F0'
C_BG = '#FAFBFD'
C_WARN = '#D97706'
C_FAIL = '#C0392B'
C_CUBE = '#2563EB'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
    'axes.edgecolor': '#CBD5E1',
    'axes.linewidth': 0.9,
    'axes.labelcolor': C_INK,
    'xtick.color': C_INK,
    'ytick.color': C_INK,
    'text.color': C_INK,
    'figure.facecolor': 'white',
    'axes.facecolor': C_BG,
    'savefig.facecolor': 'white',
    'savefig.dpi': 300,
})


def _pick_data(assets_name: str, results_name: str) -> Path:
    p1 = ASSETS_DATA_DIR / assets_name
    if p1.is_file():
        return p1
    return RESULTS_DATA_DIR / results_name


def load_data():
    with _pick_data('real_all_80_trials.csv', 'all_80_trials.csv').open(encoding='utf8') as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r['ok'] = r['human_verified_success'] == 'True'
        for k in (
            'trial_index', 'policy_cycles', 'return_cycles', 'ik_writes',
            'episode_duration_s', 'cube_start_x_mm', 'cube_start_y_mm',
            'target_x_mm', 'target_y_mm', 'cube_end_x_mm', 'cube_end_y_mm',
            'place_xy_error_mm', 'home_error_mm', 'max_temp_c', 'min_voltage_dv',
            'qp_max_ms',
        ):
            v = r.get(k, '')
            r[k] = float(v) if v not in ('', 'None', None) else np.nan
    summary = json.loads(_pick_data('real_benchmark_summary.json', 'real_benchmark_summary.json').read_text(encoding='utf8'))
    traces = json.loads(_pick_data('real_plot_trajectories.json', 'plot_trajectories.json').read_text(encoding='utf8'))
    return rows, summary, traces


def style_axes(ax, grid_axis='y'):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.grid(axis=grid_axis, linestyle='--', linewidth=0.7, color=C_GRID, alpha=0.9, zorder=0)
    ax.set_axisbelow(True)


def fmt_pct(rate: float) -> str:
    return f'{rate:.0f}%' if abs(rate - round(rate)) < 1e-6 else f'{rate:.1f}%'


# =============================================================================
# FIGURE 1: Success Rate Across Nominal + 4 Robustness Suites & Radar Profile
# =============================================================================
def make_fig1(summary):
    fig = plt.figure(figsize=(15.4, 5.8))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.88, 1.0], wspace=0.22,
                           left=0.055, right=0.96, top=0.75, bottom=0.16)

    # --- Left: Grouped Bar Chart ---
    ax = fig.add_subplot(gs[0, 0])
    style_axes(ax, 'y')

    keys = ['nominal', '01_target_xy', '02_mass_friction', '03_latency', '04_object_xy',
            'robustness_all', 'grand_total']
    labels = [
        'Nominal\nBaseline\n(n=20)',
        'Target XY\nShift\n(n=5)',
        'Mass &\nFriction\n(n=5)',
        '100 ms\nDelay\n(n=5)',
        'Object\nInitial XY\n(n=5)',
        'Robustness\nOverall\n(n=20)',
        'Grand Total\nAll Trials\n(n=40)',
    ]

    dls_rates = [summary[k]['controllers']['dls']['human_success_rate'] * 100 for k in keys]
    qp_rates = [summary[k]['controllers']['qp']['human_success_rate'] * 100 for k in keys]
    dls_fracs = [f"{summary[k]['controllers']['dls']['human_success_count']}/{summary[k]['controllers']['dls']['total_trials']}" for k in keys]
    qp_fracs = [f"{summary[k]['controllers']['qp']['human_success_count']}/{summary[k]['controllers']['qp']['total_trials']}" for k in keys]

    x = np.array([0.0, 1.05, 2.10, 3.15, 4.20, 5.55, 6.70], dtype=float)
    w = 0.38

    ax.axvspan(4.92, 7.35, color='#EFF6FF', alpha=0.80, zorder=0)
    ax.axvline(4.92, color='#94A3B8', linestyle=':', linewidth=1.2, zorder=1)

    bars_dls = ax.bar(x - w / 2 - 0.015, dls_rates, width=w, color=C_DLS, edgecolor='white',
                      linewidth=1.0, label='DLS (Fixed Damping λ=0.06)', zorder=3)
    bars_qp = ax.bar(x + w / 2 + 0.015, qp_rates, width=w, color=C_QP, edgecolor='white',
                     linewidth=1.0, label='PlaCo + QP (LeRobot v0.7.1)', zorder=3)

    for b, rate, frac in zip(bars_dls, dls_rates, dls_fracs):
        ax.text(b.get_x() + b.get_width() / 2, rate + 1.8, f'{fmt_pct(rate)}\n({frac})',
                ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#B4462A')
    for b, rate, frac in zip(bars_qp, qp_rates, qp_fracs):
        ax.text(b.get_x() + b.get_width() / 2, rate + 1.8, f'{fmt_pct(rate)}\n({frac})',
                ha='center', va='bottom', fontsize=7.6, fontweight='bold', color='#125C68')

    for idx, gain_txt in [(5, '+20.0 pp'), (6, '+12.5 pp')]:
        ax.text(x[idx], 117.5, gain_txt, ha='center', va='center', fontsize=8.4,
                fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.28', facecolor=C_QP, edgecolor='none'))

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6)
    ax.set_xlim(-0.55, 7.35)
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_yticklabels(['0%', '20%', '40%', '60%', '80%', '100%'], fontsize=9)
    ax.set_ylabel('Pick-and-Place Success Rate (%)', fontsize=10, fontweight='bold')
    ax.set_title('A. Real-Robot Success Rate by Evaluation Suite (80 Trials Total)',
                 fontsize=11.0, fontweight='bold', loc='left', pad=12)
    ax.legend(loc='lower left', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=8.6)

    # --- Right: 5-Axis Robustness Radar ---
    ax_r = fig.add_subplot(gs[0, 1], polar=True)
    ax_r.set_facecolor(C_BG)
    r_keys = ['nominal', '01_target_xy', '02_mass_friction', '03_latency', '04_object_xy']
    r_labels = ['Nominal', 'Target XY\nShift', 'Mass &\nFriction', '100 ms\nDelay', 'Object\nInitial XY']
    angles = np.linspace(0, 2 * np.pi, len(r_keys), endpoint=False).tolist()
    angles += angles[:1]

    dls_r = [summary[k]['controllers']['dls']['human_success_rate'] * 100 for k in r_keys]
    qp_r = [summary[k]['controllers']['qp']['human_success_rate'] * 100 for k in r_keys]
    dls_r += dls_r[:1]
    qp_r += qp_r[:1]

    ax_r.set_theta_offset(np.pi / 2)
    ax_r.set_theta_direction(-1)
    ax_r.set_ylim(0, 108)
    ax_r.set_yticks([20, 40, 60, 80, 100])
    ax_r.set_yticklabels(['20%', '40%', '60%', '80%', '100%'], fontsize=7.6, color=C_MUTED)
    ax_r.set_rlabel_position(36)
    ax_r.grid(color='#CBD5E1', linestyle='--', linewidth=0.7)
    ax_r.spines['polar'].set_color('#CBD5E1')

    ax_r.plot(angles, qp_r, color=C_QP, linewidth=2.4, marker='o', markersize=5.5, label='PlaCo+QP (100%)', zorder=4)
    ax_r.fill(angles, qp_r, color=C_QP, alpha=0.14, zorder=2)

    ax_r.plot(angles, dls_r, color=C_DLS, linewidth=2.4, linestyle='--', marker='s', markersize=5.5, label='DLS (87.5%)', zorder=5)
    ax_r.fill(angles, dls_r, color=C_DLS, alpha=0.18, zorder=3)

    ax_r.set_xticks(angles[:-1])
    ax_r.set_xticklabels(r_labels, fontsize=8.8, fontweight='bold')
    ax_r.tick_params(axis='x', pad=9)
    # Place panel B title cleanly at the exact same height as panel A title without touching radar label
    ax_r.set_title('B. Multi-Axis Robustness Profile', fontsize=11.0, fontweight='bold', y=1.12)
    ax_r.legend(loc='upper center', bbox_to_anchor=(0.5, -0.10), ncol=2, frameon=True,
                facecolor='white', edgecolor='#CBD5E1', fontsize=8.5)

    fig.suptitle(
        'SO-ARM101 Real-World Sim-to-Real Pick-and-Place Benchmark: Frozen SAC + DLS vs. PlaCo+QP',
        fontsize=13.4, fontweight='bold', y=0.96, color=C_INK,
    )
    fig.text(
        0.5, 0.905,
        'Zero-shot transfer of a single frozen SAC policy (no real-world fine-tuning) across 40 DLS + 40 PlaCo+QP physical trials  |  100% safe HOME return (80/80)',
        ha='center', fontsize=9.1, color=C_MUTED,
    )

    out = FIG_DIR / 'fig1_real_benchmark_overview.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('Wrote:', out)


# =============================================================================
# FIGURE 2: Placement Accuracy, Temporal Consistency & QP Real-Time Latency
# =============================================================================
def make_fig2(rows, summary):
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.1),
                             gridspec_kw={'width_ratios': [1.22, 1.15, 1.05], 'wspace': 0.25,
                                          'left': 0.055, 'right': 0.975, 'top': 0.81, 'bottom': 0.16})

    suite_keys = ['nominal', '01_target_xy', '02_mass_friction', '03_latency', '04_object_xy']
    short_labels = ['Nominal', 'Target\nXY', 'Mass &\nFriction', '100 ms\nDelay', 'Object\nXY']
    rng = np.random.default_rng(42)

    # --- Panel A: Placement XY Error (Successful Trials) ---
    ax = axes[0]
    style_axes(ax, 'y')
    x = np.arange(len(suite_keys))
    offset = 0.18

    ax.axhline(10.0, color=C_MUTED, linestyle=':', linewidth=1.1, zorder=1)
    ax.text(4.42, 10.3, '10 mm ref. (25% of 40 mm cube)', ha='right', va='bottom',
            fontsize=7.7, color=C_MUTED, style='italic')

    for i, sk in enumerate(suite_keys):
        for ctrl, col, off, mk in [('dls', C_DLS, -offset, 's'), ('qp', C_QP, +offset, 'o')]:
            vals = np.array([r['place_xy_error_mm'] for r in rows
                             if r['suite_key'] == sk and r['controller'] == ctrl and r['ok']])
            jitter = rng.uniform(-0.055, 0.055, size=len(vals))
            ax.scatter(np.full(len(vals), x[i] + off) + jitter, vals,
                       color=col, alpha=0.55, s=28, edgecolors='white', linewidth=0.4, zorder=3)
            mu, sd = float(np.mean(vals)), float(np.std(vals))
            ax.errorbar(x[i] + off, mu, yerr=sd, fmt=mk, color=col, ecolor=col,
                        markersize=6.5, markeredgecolor='white', markeredgewidth=0.9,
                        elinewidth=1.8, capsize=3.5, zorder=5,
                        label=('DLS (mean ± SD)' if (i == 0 and ctrl == 'dls')
                               else 'PlaCo+QP (mean ± SD)' if (i == 0 and ctrl == 'qp') else None))

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.8)
    ax.set_ylim(0, 17.5)
    ax.set_ylabel('Placement XY Error (mm)', fontsize=9.8, fontweight='bold')
    ax.set_title('A. Placement Accuracy (Successful Trials)', fontsize=10.8, fontweight='bold', loc='left', pad=8)
    ax.legend(loc='upper left', frameon=True, facecolor='white', edgecolor='#CBD5E1', fontsize=8.1)

    dls_pe = summary['grand_total']['controllers']['dls']['place_xy_error_mm_success']
    qp_pe = summary['grand_total']['controllers']['qp']['place_xy_error_mm_success']
    ax.text(0.98, 0.96,
            f"All Successful Trials:\nDLS: {dls_pe['mean']:.2f} ± {dls_pe['std']:.2f} mm\nQP:  {qp_pe['mean']:.2f} ± {qp_pe['std']:.2f} mm",
            transform=ax.transAxes, ha='right', va='top', fontsize=7.9,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#CBD5E1', alpha=0.94))

    # --- Panel B: Episode Duration & Consistency ---
    ax = axes[1]
    style_axes(ax, 'y')
    nom_dls_max = 0.0
    for i, sk in enumerate(suite_keys):
        for ctrl, col, off, mk in [('dls', C_DLS, -offset, 's'), ('qp', C_QP, +offset, 'o')]:
            vals = np.array([r['episode_duration_s'] for r in rows
                             if r['suite_key'] == sk and r['controller'] == ctrl and r['ok']])
            if sk == 'nominal' and ctrl == 'dls':
                nom_dls_max = float(np.max(vals))
            jitter = rng.uniform(-0.055, 0.055, size=len(vals))
            ax.scatter(np.full(len(vals), x[i] + off) + jitter, vals,
                       color=col, alpha=0.58, s=28, edgecolors='white', linewidth=0.4, zorder=3)
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ax.plot([x[i] + off, x[i] + off], [q25, q75], color=col, linewidth=3.2, alpha=0.85, zorder=4)
            ax.scatter([x[i] + off], [med], color='white', edgecolor=col, s=46, linewidth=1.8, marker=mk, zorder=6)

    ax.annotate('DLS T1 struggle\n(52.8 s, 427 cyc)', xy=(4 - offset - 0.04, 52.82), xytext=(2.42, 46.5),
                fontsize=7.8, fontweight='bold', color='#B4462A',
                arrowprops=dict(arrowstyle='->', color='#B4462A', lw=1.1, connectionstyle='arc3,rad=-0.15'))
    ax.annotate(f'Nominal DLS\nslow tail ({nom_dls_max:.1f} s)', xy=(0 - offset + 0.04, nom_dls_max), xytext=(0.45, 44.5),
                fontsize=7.6, color='#B4462A',
                arrowprops=dict(arrowstyle='->', color='#B4462A', lw=1.0, connectionstyle='arc3,rad=0.15'))

    ax.set_xticks(x)
    ax.set_xticklabels(short_labels, fontsize=8.8)
    ax.set_ylim(12, 58.5)
    ax.set_ylabel('Episode Duration (s)', fontsize=9.8, fontweight='bold')
    ax.set_title('B. Completion Time & Temporal Consistency', fontsize=10.8, fontweight='bold', loc='left', pad=8)

    dls_dur = summary['grand_total']['controllers']['dls']['episode_duration_s_success']
    qp_dur = summary['grand_total']['controllers']['qp']['episode_duration_s_success']
    ax.text(0.50, 0.965,
            f"QP:  {qp_dur['mean']:.2f} ± {qp_dur['std']:.2f} s  (CV 6.9%)\nDLS: {dls_dur['mean']:.2f} ± {dls_dur['std']:.2f} s  (7× variance)",
            transform=ax.transAxes, ha='center', va='top', fontsize=7.9,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#CBD5E1', alpha=0.94))

    # --- Panel C: PlaCo+QP Peak Solve Latency Across All 40 Trials ---
    ax = axes[2]
    style_axes(ax, 'y')
    qp_trials = [r for r in rows if r['controller'] == 'qp' and not np.isnan(r['qp_max_ms'])]
    lat = np.array([r['qp_max_ms'] for r in qp_trials])
    idx_q = np.arange(1, len(lat) + 1)

    suite_colors = {
        'nominal': '#1B7F8E',
        '01_target_xy': '#2563EB',
        '02_mass_friction': '#7C3AED',
        '03_latency': '#059669',
        '04_object_xy': '#0891B2',
    }
    cols_pts = [suite_colors[r['suite_key']] for r in qp_trials]
    ax.bar(idx_q, lat, width=0.72, color=cols_pts, alpha=0.88, edgecolor='none', zorder=3)
    ax.axhline(float(np.mean(lat)), color=C_INK, linestyle='--', linewidth=1.3, zorder=5)

    # Clean pill label for mean peak on left side where bars are ~1.0-1.4 ms
    ax.text(1.5, 1.88, f"Mean peak: {np.mean(lat):.2f} ms",
            ha='left', va='center', fontsize=8.0, fontweight='bold', color=C_INK,
            bbox=dict(boxstyle='round,pad=0.24', facecolor='white', edgecolor='#CBD5E1', alpha=0.94))

    ax.annotate(f"Global max: {np.max(lat):.2f} ms\n(>11× faster than 33.3 ms IK budget)",
                xy=(int(np.argmax(lat)) + 1, float(np.max(lat))),
                xytext=(10.0, 3.45), fontsize=7.9, fontweight='bold', color='#125C68',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='#E0F2FE', edgecolor=C_QP, lw=0.9),
                arrowprops=dict(arrowstyle='->', color=C_QP, lw=1.1, connectionstyle='arc3,rad=0.15'))

    dls_h = summary['grand_total']['controllers']['dls']['home_error_mm']
    qp_h = summary['grand_total']['controllers']['qp']['home_error_mm']
    ax.text(0.98, 0.64,
            f"HOME Return (80/80 = 100%)\nQP:  {qp_h['mean']:.2f} ± {qp_h['std']:.2f} mm\nDLS: {dls_h['mean']:.2f} ± {dls_h['std']:.2f} mm",
            transform=ax.transAxes, ha='right', va='top', fontsize=7.8,
            bbox=dict(boxstyle='round,pad=0.35', facecolor='white', edgecolor='#CBD5E1', alpha=0.95))

    ax.axvline(20.5, color='#94A3B8', linestyle=':', linewidth=1.1)
    # Clean section badges near top-left / top-right below annotation
    ax.text(10.5, 0.18, 'Nominal (1–20)', ha='center', va='bottom', fontsize=7.4, color=C_INK, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.82))
    ax.text(30.5, 0.18, 'Robustness (21–40)', ha='center', va='bottom', fontsize=7.4, color=C_INK, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.82))

    ax.set_xlim(0.2, 41.0)
    ax.set_ylim(0, 4.25)
    ax.set_xlabel('PlaCo+QP Real Trial Index (1–40)', fontsize=9.5, fontweight='bold')
    ax.set_ylabel('Peak QP Solve Time per Trial (ms)', fontsize=9.8, fontweight='bold')
    ax.set_title('C. Real-Time QP Solver Latency (30 Hz Loop)', fontsize=10.8, fontweight='bold', loc='left', pad=8)

    fig.suptitle(
        'Precision, Temporal Consistency, and Real-Time Computational Performance on Real SO-ARM101',
        fontsize=13.2, fontweight='bold', y=0.96, color=C_INK,
    )
    fig.text(
        0.5, 0.90,
        'Sub-5 mm placement accuracy across suites  |  PlaCo+QP reduces duration variance by 7× and solves in 1.21 ms mean peak (<3 ms worst-case)',
        ha='center', fontsize=9.1, color=C_MUTED,
    )

    out = FIG_DIR / 'fig2_precision_efficiency_realtime.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('Wrote:', out)


# =============================================================================
# FIGURE 3: Spatial Generalization Maps (Target XY & Object Initial XY)
# =============================================================================
def make_fig3(rows):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 6.2),
                                   gridspec_kw={'wspace': 0.24, 'left': 0.06, 'right': 0.97,
                                                'top': 0.83, 'bottom': 0.21})

    # --- Panel A: Target XY Shift ---
    style_axes(ax1, 'both')
    t_rows = [r for r in rows if r['suite_key'] == '01_target_xy']
    targets = []
    seen = set()
    for r in t_rows:
        pt = (round(r['target_x_mm'], 1), round(r['target_y_mm'], 1))
        if pt not in seen:
            seen.add(pt)
            targets.append(pt)

    # Smart non-overlapping target coordinate label offsets
    target_lbl_pos = {
        (228.0, 50.0): (-1.5, -5.2, 'top'),
        (248.0, 50.0): (+1.5, -5.2, 'top'),
        (238.0, 60.0): (0.0,  +7.2, 'bottom'),
        (228.0, 58.0): (-6.5, +4.2, 'bottom'),
        (248.0, 58.0): (+6.5, +4.2, 'bottom'),
    }

    for tx, ty in targets:
        circ = plt.Circle((tx, ty), 10.0, fill=True, facecolor='#EFF6FF', edgecolor='#93C5FD',
                          linestyle='--', linewidth=0.95, alpha=0.55, zorder=1)
        ax1.add_patch(circ)
        ax1.scatter([tx], [ty], marker='+', s=160, color='#1E40AF', linewidths=2.1, zorder=4)
        dx, dy, va = target_lbl_pos.get((tx, ty), (0.0, -5.5, 'top'))
        ax1.text(tx + dx, ty + dy, f'Target [{tx:.0f}, {ty:.0f}]', ha='center', va=va,
                 fontsize=7.9, color='#1E3A8A', fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='#DBEAFE', alpha=0.88))

    for ctrl, col, mk, lbl in [('dls', C_DLS, 's', 'DLS Placed (mean 3.91 mm, 5/5)'),
                               ('qp', C_QP, 'o', 'PlaCo+QP Placed (mean 2.58 mm, 5/5)')]:
        sub = [r for r in t_rows if r['controller'] == ctrl]
        for idx, r in enumerate(sub):
            tx, ty = r['target_x_mm'], r['target_y_mm']
            ex, ey = r['cube_end_x_mm'], r['cube_end_y_mm']
            ax1.plot([tx, ex], [ty, ey], color=col, linewidth=1.5, alpha=0.82, zorder=3)
            ax1.scatter([ex], [ey], color=col, marker=mk, s=78, edgecolor='white', linewidth=1.1,
                        zorder=5, label=(lbl if idx == 0 else None))

    ax1.scatter([], [], marker='+', s=120, color='#1E40AF', linewidths=2.0,
                label='Commanded Target (dashed ring = 10 mm radius)')
    ax1.set_aspect('equal', adjustable='box')
    ax1.set_xlim(211, 265)
    ax1.set_ylim(37, 75)
    ax1.set_xlabel('World X (mm)', fontsize=9.8, fontweight='bold')
    ax1.set_ylabel('World Y (mm)', fontsize=9.8, fontweight='bold')
    ax1.set_title('A. Target XY Shift (01_target_xy): Both 5/5 Pass',
                  fontsize=10.6, fontweight='bold', loc='left', pad=10)
    ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=True,
               facecolor='white', edgecolor='#CBD5E1', fontsize=8.3)

    # --- Panel B: Object Initial XY Offset ---
    style_axes(ax2, 'both')
    o_rows = [r for r in rows if r['suite_key'] == '04_object_xy']

    # Shaded DLS failure region (Y <= -9.5 mm)
    ax2.axhspan(-23, -9.5, color='#FEE2E2', alpha=0.55, zorder=0)
    ax2.axhline(-9.5, color='#EF4444', linestyle='--', linewidth=1.1, alpha=0.75, zorder=1)
    ax2.text(255.5, -10.5, 'DLS Failure Zone\n(Y ≤ −11 mm:\ndamping +X drift)',
             ha='right', va='top', fontsize=7.8, color='#B91C1C', fontweight='bold')

    # Canonical HOME marker
    hx, hy = 236.7, 19.6
    ax2.scatter([hx], [hy], marker='*', s=250, color='#0F172A', edgecolor='white', linewidth=0.8, zorder=6,
                label='Canonical HOME [236.7, +19.6] mm')
    ax2.text(hx, hy + 2.2, 'Canonical HOME [236.7, +19.6]', ha='center', va='bottom',
             fontsize=8.2, fontweight='bold', color=C_INK,
             bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='#E2E8F0', alpha=0.9))

    # Carefully placed non-overlapping annotations for all 5 trials
    label_specs = {
        1: (-0.5, +3.6, 'bottom', 'center'),   # T1 [225, -3] -> above
        2: (+2.0, +3.4, 'bottom', 'center'),   # T2 [243, -6] -> above-right
        3: (+1.8, -4.0, 'top',    'left'),     # T3 [235, -13] -> below-right
        4: (+0.5, +3.4, 'bottom', 'center'),   # T4 [235, +3] -> above
        5: (-1.0, -4.0, 'top',    'center'),   # T5 [227, -11] -> below-left
    }

    for ti in range(1, 6):
        rd = next(r for r in o_rows if r['controller'] == 'dls' and int(r['trial_index']) == ti)
        rq = next(r for r in o_rows if r['controller'] == 'qp' and int(r['trial_index']) == ti)
        cx = 0.5 * (rd['cube_start_x_mm'] + rq['cube_start_x_mm'])
        cy = 0.5 * (rd['cube_start_y_mm'] + rq['cube_start_y_mm'])

        ax2.plot([hx, cx], [hy, cy], color='#CBD5E1', linestyle=':', linewidth=1.0, zorder=1)

        ax2.scatter([rq['cube_start_x_mm'] + 1.0], [rq['cube_start_y_mm']], color=C_QP, marker='o',
                    s=90, edgecolor='white', linewidth=1.1, zorder=5,
                    label=('PlaCo+QP: Pass (5/5, 15.4–16.9 s)' if ti == 1 else None))

        if not rd['ok']:
            ax2.scatter([rd['cube_start_x_mm'] - 1.0], [rd['cube_start_y_mm']], color=C_FAIL, marker='X',
                        s=108, edgecolor='white', linewidth=0.9, zorder=5,
                        label=('DLS: Fail / OOD Drift (2/5)' if ti == 3 else None))
        elif rd['episode_duration_s'] > 30:
            ax2.scatter([rd['cube_start_x_mm'] - 1.0], [rd['cube_start_y_mm']], color=C_WARN, marker='D',
                        s=82, edgecolor='white', linewidth=1.0, zorder=5,
                        label='DLS: Pass w/ Stall (T1: 52.8 s)')
        else:
            ax2.scatter([rd['cube_start_x_mm'] - 1.0], [rd['cube_start_y_mm']], color=C_DLS, marker='s',
                        s=84, edgecolor='white', linewidth=1.0, zorder=5,
                        label=('DLS: Clean Pass (2/5)' if ti == 2 else None))

        dx_t, dy_t, va_t, ha_t = label_specs[ti]
        dls_tag = f"{rd['episode_duration_s']:.1f}s" if rd['ok'] else "FAIL"
        qp_tag = f"{rq['episode_duration_s']:.1f}s"
        ax2.text(cx + dx_t, cy + dy_t,
                 f"T{ti} [{cx:.0f}, {cy:+.0f}]\nDLS: {dls_tag} | QP: {qp_tag}",
                 ha=ha_t, va=va_t, fontsize=7.6, color=C_INK,
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#CBD5E1', alpha=0.92),
                 zorder=7)

    ax2.set_aspect('equal', adjustable='box')
    ax2.set_xlim(213, 257)
    ax2.set_ylim(-23, 27)
    ax2.set_xlabel('World X (mm)', fontsize=9.8, fontweight='bold')
    ax2.set_ylabel('World Y (mm)', fontsize=9.8, fontweight='bold')
    ax2.set_title('B. Object Initial XY Offset (04_object_xy): DLS 3/5 vs. QP 5/5',
                  fontsize=10.6, fontweight='bold', loc='left', pad=10)
    ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=True,
               facecolor='white', edgecolor='#CBD5E1', fontsize=8.0)

    fig.suptitle(
        'Spatial Generalization on Real SO-ARM101: Target Placement Accuracy & Initial Object Offset Robustness',
        fontsize=13.2, fontweight='bold', y=0.96, color=C_INK,
    )
    fig.text(
        0.5, 0.905,
        'PlaCo+QP achieves 2.58 mm mean error across 5 shifted targets and 5/5 (100%) zero-stall grasps across all perturbed object positions',
        ha='center', fontsize=9.1, color=C_MUTED,
    )

    out = FIG_DIR / 'fig3_spatial_generalization.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('Wrote:', out)


# =============================================================================
# FIGURE 4: Real-Robot 3D Full Trajectory & Closed-Loop Control Mechanism (T5)
# =============================================================================
def make_fig4(traces):
    fig = plt.figure(figsize=(15.8, 5.4))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.15, 1.15, 1.15], wspace=0.28,
                           left=0.045, right=0.965, top=0.81, bottom=0.14)

    # --- Panel A: 3D Nominal Real-Robot Full Pick-and-Place Trajectory ---
    ax3d = fig.add_subplot(gs[0, 0], projection='3d')
    ax3d.set_facecolor('white')
    tr_qp = traces['nominal_qp_ex']
    tr_dls = traces['nominal_dls_ex']
    p_qp = np.array(tr_qp['tcp_mm'])
    p_dls = np.array(tr_dls['tcp_mm'])
    c0 = np.array(tr_qp['cube_start_mm'])
    tgt = np.array([tr_qp['target_mm'][0], tr_qp['target_mm'][1], 120.1])

    ax3d.plot(p_dls[:, 0], p_dls[:, 1], p_dls[:, 2], color=C_DLS, lw=1.8, alpha=0.78, linestyle='--', label='DLS (Nominal)')
    ax3d.plot(p_qp[:, 0], p_qp[:, 1], p_qp[:, 2], color=C_QP, lw=2.3, alpha=0.95, label='PlaCo+QP (Nominal)')

    ax3d.scatter([p_qp[0, 0]], [p_qp[0, 1]], [p_qp[0, 2]], color='#0F172A', marker='*', s=130, label='Start (HOME)')
    ax3d.scatter([c0[0]], [c0[1]], [c0[2]], color=C_CUBE, marker='s', s=95, edgecolor='white', lw=0.8, label='Cube Start')
    ax3d.scatter([tgt[0]], [tgt[1]], [tgt[2]], color='#16A34A', marker='^', s=105, edgecolor='white', lw=0.8, label='Place Target')

    z_floor = 100.0
    ax3d.plot(p_qp[:, 0], p_qp[:, 1], np.full(len(p_qp), z_floor), color=C_QP, lw=1.0, alpha=0.25)

    ax3d.set_xlabel('X (mm)', fontsize=8.8, labelpad=4)
    ax3d.set_ylabel('Y (mm)', fontsize=8.8, labelpad=4)
    ax3d.set_zlabel('Z (mm)', fontsize=8.8, labelpad=4)
    ax3d.tick_params(labelsize=7.8)
    ax3d.set_zlim(100, 225)
    ax3d.view_init(elev=22, azim=-48)
    ax3d.set_title('A. Real-Robot 3D Pick-and-Place Trajectory', fontsize=10.6, fontweight='bold', pad=8)
    ax3d.legend(loc='upper left', fontsize=7.4, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # --- Panel B: 04_object_xy Trial 5 (X-Z Side View Divergence) ---
    ax2 = fig.add_subplot(gs[0, 1])
    style_axes(ax2, 'both')
    t5_d = traces['object_xy_t5_dls']
    t5_q = traces['object_xy_t5_qp']
    pd = np.array(t5_d['tcp_mm'])
    pq = np.array(t5_q['tcp_mm'])
    cube5 = np.array(t5_q['cube_start_mm'])

    ax2.plot(pd[:, 0], pd[:, 2], color=C_DLS, lw=2.1, linestyle='--', label='DLS T5 (FAIL: +X OOD drift)', zorder=4)
    ax2.plot(pq[:45, 0], pq[:45, 2], color=C_QP, lw=2.4, label='PlaCo+QP T5 (PASS: grasp c=29)', zorder=5)

    ax2.axvspan(cube5[0] - 8.0, cube5[0] + 8.0, ymin=0.0, ymax=0.45, color='#DCFCE7', alpha=0.65, zorder=1)
    ax2.axhline(155.1, color='#94A3B8', linestyle=':', lw=1.1, zorder=2)
    ax2.text(293.0, 152.5, 'Clearance Z = 155 mm', ha='right', va='top', fontsize=7.6, color=C_MUTED,
             bbox=dict(boxstyle='round,pad=0.15', facecolor='white', edgecolor='none', alpha=0.8))

    ax2.scatter([pq[0, 0]], [pq[0, 2]], color='#0F172A', marker='*', s=140, zorder=6)
    ax2.text(pq[0, 0] + 1.5, pq[0, 2] + 3.0, 'HOME', fontsize=7.8, fontweight='bold', color=C_INK)
    ax2.scatter([cube5[0]], [cube5[2]], color=C_CUBE, marker='s', s=110, edgecolor='white', lw=0.9, zorder=6)
    ax2.text(cube5[0], cube5[2] - 7.0, f'Cube [{cube5[0]:.1f}, {cube5[1]:.1f}]', ha='center', va='top',
             fontsize=7.8, fontweight='bold', color=C_CUBE)

    ax2.annotate('QP enters 8 mm funnel\n& grasps cleanly (c=29)',
                 xy=(pq[28, 0], pq[28, 2]), xytext=(246, 121),
                 fontsize=7.7, fontweight='bold', color='#125C68',
                 bbox=dict(boxstyle='round,pad=0.26', facecolor='#E0F2FE', edgecolor=C_QP, lw=0.8),
                 arrowprops=dict(arrowstyle='->', color=C_QP, lw=1.1))
    ax2.annotate('DLS pushed past xy>8 mm\n→ OOD drift to X=285 mm',
                 xy=(pd[215, 0], pd[215, 2]), xytext=(244, 208),
                 fontsize=7.7, fontweight='bold', color='#B4462A',
                 bbox=dict(boxstyle='round,pad=0.26', facecolor='#FEE2E2', edgecolor=C_DLS, lw=0.8),
                 arrowprops=dict(arrowstyle='->', color=C_DLS, lw=1.1, connectionstyle='arc3,rad=-0.12'))

    ax2.set_xlim(214, 295)
    ax2.set_ylim(108, 250)
    ax2.set_xlabel('World X (mm)', fontsize=9.6, fontweight='bold')
    ax2.set_ylabel('World Z (mm)', fontsize=9.6, fontweight='bold')
    ax2.set_title('B. Object XY Trial 5: X–Z Approach Divergence', fontsize=10.6, fontweight='bold', loc='left', pad=8)
    ax2.legend(loc='upper left', fontsize=7.7, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    # --- Panel C: Closed-Loop Joint Lead & XY Convergence (Cycles 1..30) ---
    ax3 = fig.add_subplot(gs[0, 2])
    style_axes(ax3, 'both')
    n_c = 30
    cy_d = np.array(t5_d['cycles'][:n_c])
    cy_q = np.array(t5_q['cycles'][:n_c])
    xy_d = np.linalg.norm(np.array(t5_d['tcp_mm'][:n_c])[:, :2] - np.array(t5_d['cube_start_mm'][:2]), axis=1)
    xy_q = np.linalg.norm(np.array(t5_q['tcp_mm'][:n_c])[:, :2] - np.array(t5_q['cube_start_mm'][:2]), axis=1)
    lead_d = np.array(t5_d['max_lead_deg'][:n_c])
    lead_q = np.array(t5_q['max_lead_deg'][:n_c])

    l1, = ax3.plot(cy_q, xy_q, color=C_QP, lw=2.3, marker='o', markersize=3.5, label='QP XY dist to cube (mm)', zorder=5)
    l2, = ax3.plot(cy_d, xy_d, color=C_DLS, lw=2.2, linestyle='--', marker='s', markersize=3.5, label='DLS XY dist to cube (mm)', zorder=5)
    ax3.axhline(8.0, color='#16A34A', linestyle=':', lw=1.2, zorder=2)
    ax3.text(29.3, 8.7, '8 mm descent gate', ha='right', va='bottom', fontsize=7.5, color='#15803D', fontweight='bold',
             bbox=dict(boxstyle='round,pad=0.16', facecolor='white', edgecolor='#BBF7D0', alpha=0.92), zorder=6)

    ax3_r = ax3.twinx()
    ax3_r.spines['top'].set_visible(False)
    ax3_r.spines['right'].set_color('#94A3B8')
    ax3_r.fill_between(cy_q, 0, lead_q, color=C_QP, alpha=0.16)
    ax3_r.fill_between(cy_d, 0, lead_d, color=C_DLS, alpha=0.18)
    ax3_r.set_ylim(0, 7.2)
    ax3_r.set_ylabel('Command Joint Lead (deg)', fontsize=9.2, color=C_MUTED, fontweight='bold')
    ax3_r.tick_params(axis='y', labelcolor=C_MUTED, labelsize=8.5)

    ax3.annotate('QP builds 3.9° lead\nto break servo stiction',
                 xy=(8, 17.4), xytext=(10.2, 29.0), fontsize=7.6, fontweight='bold', color='#125C68',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#CBD5E1', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color=C_QP, lw=1.0))
    ax3.annotate('DLS stalls (0.6–1.2° lead)\n& diverges at c=16',
                 xy=(17, 9.7), xytext=(14.5, 22.8), fontsize=7.6, fontweight='bold', color='#B4462A',
                 bbox=dict(boxstyle='round,pad=0.22', facecolor='white', edgecolor='#FECACA', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color=C_DLS, lw=1.0))

    ax3.set_xlim(1, 30)
    ax3.set_ylim(0, 36.5)
    ax3.set_xlabel('Policy Cycle (10 Hz)', fontsize=9.6, fontweight='bold')
    ax3.set_ylabel('TCP–Cube Horizontal Distance (mm)', fontsize=9.6, fontweight='bold')
    ax3.set_title('C. Tracking Dynamics: Joint Lead vs. XY Error', fontsize=10.6, fontweight='bold', loc='left', pad=8)

    handles = [l1, l2, mpatches.Patch(color=C_QP, alpha=0.25, label='QP joint lead (deg)'),
               mpatches.Patch(color=C_DLS, alpha=0.28, label='DLS joint lead (deg)')]
    ax3.legend(handles=handles, loc='lower left', fontsize=7.4, frameon=True, facecolor='white', edgecolor='#CBD5E1')

    fig.suptitle(
        'Closed-Loop Control Mechanism on Real Hardware: Why PlaCo+QP Outperforms Fixed-Damping DLS',
        fontsize=13.2, fontweight='bold', y=0.96, color=C_INK,
    )
    fig.text(
        0.5, 0.90,
        'DLS damping (λ=0.06 vs. σ₃≈0.075 m/rad) causes 20–29% gain loss & +5.4 mm/s parasitic +X drift; PlaCo+QP maintains decoupled 100% tracking',
        ha='center', fontsize=9.0, color=C_MUTED,
    )

    out = FIG_DIR / 'fig4_dls_vs_qp_trajectory_mechanism.png'
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print('Wrote:', out)


def main():
    rows, summary, traces = load_data()
    make_fig1(summary)
    make_fig2(rows, summary)
    make_fig3(rows)
    make_fig4(traces)
    print('All 4 polished figures generated successfully in', FIG_DIR)


if __name__ == '__main__':
    main()
