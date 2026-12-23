<div align="center">

# SO-ARM101 · Zero-Shot Sim-to-Real Pick-and-Place with Frozen SAC

### Damped Least-Squares IK vs. LeRobot + PlaCo QP-IK

[![English](https://img.shields.io/badge/Language-English-1B7F8E?style=for-the-badge)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-64748B?style=for-the-badge&labelColor=CBD5E1)](README_ZH.md)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.9.0-2563EB?style=flat-square)](https://mujoco.org/)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-0F766E?style=flat-square)](https://github.com/huggingface/lerobot)
[![PlaCo](https://img.shields.io/badge/PlaCo-0.9.15-7C3AED?style=flat-square)](https://github.com/Rhoban/placo)
[![Real Robot](https://img.shields.io/badge/Real%20SO--ARM101-80%20Trials%20%7C%20QP%20100%25-16A34A?style=flat-square)](#stage-3-real-so-arm101-deployment--robustness-80-physical-trials)

**A single frozen SAC policy trained only in privileged-state MuJoCo simulation — transferred zero-shot to dual-camera RGB simulation (1,600 episodes) and a physical SO-ARM101 robot (80 real trials) with interchangeable DLS and PlaCo+QP-IK low-level controllers.**

**Real SO-ARM101 (80 Trials): `100.0%` PlaCo+QP (40/40) vs. `87.5%` DLS (35/40) · RGB Sim (1,600 Episodes): `100%` QP nominal / `87.88%` overall**

</div>

---

## Demonstrations

### Real SO-ARM101 Physical Demonstrations (2.5× Speed, 2 Consecutive Trials)

| Real SO-ARM101 · DLS-IK (35/40 = 87.5%) | Real SO-ARM101 · PlaCo+QP-IK (40/40 = 100%) |
| :---: | :---: |
| ![Real SO-ARM101 DLS pick-and-place demo](assets/demos/real/DLS.gif) | ![Real SO-ARM101 PlaCo+QP pick-and-place demo](assets/demos/real/QP.gif) |
| [Watch MP4](assets/demos/real/DLS.mp4) | [Watch MP4](assets/demos/real/QP.mp4) |

Both clips show two consecutive autonomous pick-and-place episodes (including automatic return to canonical HOME) driven by the **exact same frozen SAC policy** with only the cube manually reset between trials (`2.5×` playback speed).

### Simulation Paired Comparisons (Matched Seeds, Same Frozen SAC Actor)

| Positive-Y Placement (Seed 62012) | Negative-Y Placement (Seed 62071) |
| :---: | :---: |
| ![Paired positive-Y demo](assets/demos/positive_y/comparison.gif) | ![Paired negative-Y demo](assets/demos/negative_y/comparison.gif) |
| [Watch MP4](assets/demos/positive_y/comparison.mp4) | [Watch MP4](assets/demos/negative_y/comparison.mp4) |

<details>
<summary>Observation Camera Views (Fixed Overhead & Wrist RGB Cameras)</summary>

| Fixed Overhead Camera | Wrist-Mounted Camera |
| :---: | :---: |
| ![Fixed camera demo](assets/demos/fixed_camera/comparison.gif) | ![Wrist camera demo](assets/demos/wrist_camera/comparison.gif) |
| [Watch MP4](assets/demos/fixed_camera/comparison.mp4) | [Watch MP4](assets/demos/wrist_camera/comparison.mp4) |

</details>

---

## Project Roadmap & System Architecture

This repository follows a clean **three-stage sim-to-real research pipeline**, keeping the high-level SAC actor **completely frozen** (no retraining or fine-tuning) across controller swaps, visual observation replacement, and physical deployment:

1. **Stage 1 — Privileged-State Simulation:** Train a 46D-to-4D SAC policy in native SO-ARM101 MuJoCo (`envs/soarm101_pickplace.py`) using DLS-IK, then swap in constrained **LeRobot v0.7.1 + PlaCo v0.9.15 QP-IK** zero-shot (`100/100` vs. `100/100`).
2. **Stage 2 — Dual-Camera RGB Simulation & Robustness:** Replace simulator object ground truth with calibrated fixed + wrist RGB geometric perception and Kalman tracking, plus a supervised retreat and adaptive return-to-home phase. Evaluated across **1,600 RGB episodes** (8 profiles).
3. **Stage 3 — Real SO-ARM101 Deployment & Robustness:** Deploy the frozen SAC actor onto a physical 5-DOF SO-ARM101 arm (Feetech STS3215 servos) via a two-rate command-integrated controller (`10 Hz` policy / `30 Hz` inner IK), hybrid occlusion-resilient vision, controlled low-altitude placement, and canonical HOME return. Evaluated across **80 consecutive real-robot trials** (nominal + 4 robustness stress suites).

```mermaid
flowchart LR
    subgraph S1["Stage 1: Privileged State Sim"]
        A1[MuJoCo State Obs 46D] --> B1[Train SAC Policy<br/>DLS-IK]
        B1 --> C1[Frozen SAC Actor<br/>4D Action: ΔXYZ + Jaw]
    end

    subgraph S2["Stage 2: Dual-Camera RGB Sim (1,600 eps)"]
        A2[Fixed + Wrist RGB<br/>Geometric Vision + KF] --> C1
        C1 --> D2{Controller Swap}
        D2 --> E2[DLS-IK λ=0.06]
        D2 --> F2[PlaCo QP-IK]
        E2 & F2 --> G2[MuJoCo + Return Supervisor<br/>& Physical Audit]
    end

    subgraph S3["Stage 3: Real SO-ARM101 (80 trials)"]
        A3[Real USB Cameras +<br/>Hybrid Vision + BiasedFK] --> C1
        C1 --> H3[10 Hz Policy / 30 Hz IK<br/>CommandIntegrator]
        H3 --> I3[Feetech STS3215 Servos<br/>Safety Guards + HOME Return]
    end
```

---

## Stage 1: Privileged-State Simulation (200 Episodes)

Baseline verification of zero-shot controller transfer from the DLS-trained SAC checkpoint (`results/pickplace_dls_state/best_model.zip`) to command-anchored PlaCo QP-IK (`command_anchored_v124`) on 100 paired nominal episodes (200 total):

| Metric (Privileged State, 100 Paired Seeds) | DLS (`λ=0.06`) | PlaCo+QP (`V1.2.4`) |
| :--- | :---: | :---: |
| Unified Task Success | **100 / 100 (100.0%)** | **100 / 100 (100.0%)** |
| Lift / Transfer / Contact Rate | 100% / 100% / 100% | 100% / 100% / 100% |
| Mean Episode Reward | 83.61 | **83.67** |
| Mean Final Cube XY Error | 8.41 mm | 8.67 mm |
| QP Solves / Mean Solve Time (Max) | — | 385,200 / `0.350 ms` (`6.095 ms`) |

---

## Stage 2: Dual-Camera RGB Vision Simulation & Robustness (1,600 Episodes)

At evaluation time, calibrated fixed and wrist RGB cameras reconstruct object position/velocity features into the 46D observation without retraining the frozen state actor. Online termination, 2 mm visual transfer margin, post-release retreat, fixed-cube return vision, and adaptive HOME descent are enabled under `--protocol legacy-rgb`.

### Nominal RGB Benchmark (200 Episodes, Seeds 62000–62099)

![Nominal RGB task success and motion efficiency](assets/figures/rgb_main100_overview.png)

| Metric (Nominal RGB, 100 Paired Seeds) | DLS | PlaCo+QP (`V1.2.4`) |
| :--- | :---: | :---: |
| Unified Task Success | 97 / 100 (97.0%) | **100 / 100 (100.0%)** |
| Safe Full Return to HOME | 97 / 100 (97.0%) | **100 / 100 (100.0%)** |
| Positive-Y / Negative-Y Success | 50/50 · 47/50 | **50/50 · 50/50** |
| Tracking-Loss Terminations | 3 | **0** |
| Table-Contact Control-Step Flags | 11 | **0** |
| Mean Final Cube XY Error (All Episodes) | 8.687 mm | 8.976 mm |
| Mean Full Motion Time (97 Common Successes) | 10.771 s | **10.375 s (−3.68%)** |

<details>
<summary>Nominal RGB Paired Analysis & QP Solver Safety Audit</summary>

![Matched task-duration and final-error comparisons](assets/figures/rgb_main100_paired.png)

- QP completed the full motion in fewer control steps across all 97 common safe-return successes (`-3.68%` mean simulation duration).
- Recorded **516,640 QP solves** with zero measured joint-limit violations (`mean 0.411 ms`, `max 11.167 ms`).

![Nominal contact audit and QP peak solver time](assets/figures/rgb_main100_safety.png)

</details>

### RGB Robustness Benchmark (1,600 Episodes Across 8 Profiles)

Seven perturbation profiles (five single-factor + two three-factor combinations, 100 episodes/controller/profile) plus nominal = **1,600 RGB episodes** (800 per controller):

![RGB robustness success rates and observed QP-DLS differences](assets/figures/rgb_robustness_overview.png)

| Profile | Perturbation Settings | Unified Success (DLS) | Unified Success (QP) | QP − DLS | Safe Full Return (DLS / QP) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Nominal** | Mass `1`, Friction `1`, Init `±5 mm`, Delay `0` | 97% | **100%** | +3 pp | 97% / **100%** |
| **Mass** | Mass/inertia `U(0.8, 1.2)` | 99% | **100%** | +1 pp | 99% / **100%** |
| **Friction** | Sliding friction `U(0.8, 1.2)` | 99% | **100%** | +1 pp | 99% / **100%** |
| **Object XY** | Initial XY range `±15 mm/axis` | 61% | 61% | 0 pp | 61% / 60% |
| **Target XY** | Goal XY offset `±10 mm/axis` | 90% | **91%** | +1 pp | 89% / 89% |
| **Latency** | SAC action delay `40–80 ms` (1–2 cycles) | 75% | **79%** | **+4 pp** | 75% / **78%** |
| **Combined Mild** | Mass/Fric `U(0.9, 1.1)` + Delay `40 ms` | 83% | **90%** | **+7 pp** | 83% / **90%** |
| **Combined Hard** | Mass/Fric `U(0.7, 1.3)` + Delay `120–160 ms` | 82% | 82% | 0 pp | 82% / 82% |
| **Disturbed Only (700/ctrl)** | Equal-weight average across 7 profiles | 84.14% | **86.14%** | **+2.00 pp** | 84.00% / **85.57%** |
| **All 8 Profiles (800/ctrl)** | Nominal + 7 disturbed profiles | 85.75% | **87.88%** | **+2.13 pp** | 85.63% / **87.38%** |

<details>
<summary>Detailed RGB Robustness Figures (Milestones, Placement Error, Tracking Loss & QP Timing)</summary>

![Contact, lift, transfer, unified success and safe full return](assets/figures/rgb_robustness_milestones.png)
![Final placement error and tracking-loss terminations](assets/figures/rgb_robustness_error_tracking.png)
![QP solver mean and peak timing across profiles](assets/figures/rgb_robustness_solver.png)

- Across the 7 disturbed profiles (4,190,900 QP solves), QP achieved `0.394 ms` call-weighted mean solve time (`max 13.295 ms`), `0` return-jaw-contact episodes, and lower tracking-loss terminations (`28` vs. `32`).

</details>

---

## Stage 3: Real SO-ARM101 Deployment & Robustness (80 Physical Trials)

### Key Sim-to-Real Engineering Highlights (`V3.5.0–V3.5.5`)

Deploying a frozen simulation policy onto low-cost Feetech STS3215 position servos required solving real hardware friction, gravity sag, camera occlusion, and clamping force limits **without retraining the SAC actor**:

- **Two-Rate Command-Integrated Control (`CommandIntegrator`):** Runs the SAC actor + vision loop at `10 Hz` (`dt = 0.10 s`) and the inner DLS/QP servo loop at `30 Hz` (`3` substeps), integrating `q_cmd += dq * dt` from the live loaded `Goal_Position` register with anti-windup lead bounding (`max_lead_deg = 7.5°`) to overcome STS3215 PD static friction (`--arm-p-coeff 24`, gripper locked at `16`).
- **Kinematic Observation Consistency (`ConsistentObsJointSolver`):** Corrects physical camera-to-TCP bias (`--tcp-bias-mm -20 -30 18`) while solving virtual nominal joint angles matching the biased TCP so SAC's 46D `(q, tcp)` observation remains strictly in-distribution.
- **Occlusion-Resilient Hybrid Vision (`--vision-mode hybrid`):** Combines ROI-filtered fixed-camera tabletop localization, pre-grasp arm-eclipse freezing (`tabletop_occlusion_hold`), and gripper-encoder-verified proprioceptive hand-tracking during grasp/lift/transfer, followed by post-release vertical retreat for unoccluded visual placement verification.
- **Controlled Placement & Canonical HOME (`--placement-mode controlled`, `--home-mode canonical`):** Intercepts premature mid-air release with a 4-phase gentle placement (`align -> descend -> settle -> open`), anti-overload squeeze clamping (`max_jaw_squeeze_pct = 1.0%`), and automatic 3-leg `ReturnPath` back to the exact trained HOME `[236.7, +19.6, 170.0] mm`.
- **Hardware Safety Envelopes:** Periodic `sync_read` health checks (`Status == 0`, voltage `4.0–5.4 V` with 15 ms 2-sample transient ripple verification, temperature guard, joint margin guard) and `disable_torque_on_disconnect=False`.

### Master Real-Robot Benchmark Table (40 DLS vs. 40 PlaCo+QP = 80 Trials)

| Benchmark Suite | Trials / Ctrl | Controller | Success Rate | Place XY Err (Success) | HOME Return Err | Duration (Success) | QP Peak Solve Time | Max Temp / Min Volt |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal Baseline** | 20 | DLS | 19/20 (95.0%) | 4.19 ± 1.26 mm | 2.09 ± 1.85 mm | 19.19 ± 7.67 s | — | 49 °C / 4.0 V |
| **Nominal Baseline** | 20 | **PlaCo+QP** | **20/20 (100.0%)** | 5.06 ± 2.42 mm | **1.47 ± 0.59 mm** | **16.19 ± 1.31 s** | 1.32 ms (max 2.88 ms) | 46 °C / 4.0 V |
| **01. Target XY Shift** | 5 | DLS | 5/5 (100.0%) | 3.91 ± 1.69 mm | 1.33 ± 0.33 mm | 16.79 ± 1.29 s | — | 42 °C / 5.0 V |
| **01. Target XY Shift** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | **2.58 ± 1.59 mm** | 1.73 ± 0.40 mm | 17.39 ± 0.99 s | 1.08 ms (max 1.21 ms) | 29 °C / 4.0 V |
| **02. Mass & Friction** | 5 | DLS | 4/5 (80.0%) | 1.43 ± 0.92 mm | 1.67 ± 0.30 mm | 16.51 ± 0.39 s | — | 44 °C / 4.3 V |
| **02. Mass & Friction** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | 4.23 ± 1.64 mm | 1.91 ± 0.13 mm | **16.41 ± 0.68 s** | 1.15 ms (max 1.59 ms) | 38 °C / 4.1 V |
| **03. Control Delay (100 ms)** | 5 | DLS | 4/5 (80.0%) | 7.16 ± 6.23 mm | 1.21 ± 0.37 mm | 18.02 ± 0.88 s | — | 44 °C / 4.6 V |
| **03. Control Delay (100 ms)** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | **4.81 ± 2.55 mm** | 1.72 ± 0.40 mm | **16.86 ± 0.62 s** | 1.06 ms (max 1.25 ms) | 34 °C / 4.6 V |
| **04. Object Initial XY** | 5 | DLS | 3/5 (60.0%) | 3.88 ± 1.84 mm | 1.24 ± 0.40 mm | 30.73 ± 15.62 s | — | 31 °C / 5.0 V |
| **04. Object Initial XY** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | 6.19 ± 2.73 mm | 1.51 ± 0.29 mm | **16.12 ± 0.54 s** | 1.10 ms (max 1.47 ms) | 31 °C / 4.7 V |
| **Robustness Overall (4 Suites)** | **20** | DLS | 16/20 (80.0%) | 4.10 ± 3.95 mm | 1.36 ± 0.40 mm | 19.64 ± 8.67 s | — | 44 °C / 4.3 V |
| **Robustness Overall (4 Suites)** | **20** | **PlaCo+QP** | **20/20 (100.0%)** | 4.45 ± 2.54 mm | 1.72 ± 0.35 mm | **16.69 ± 0.87 s** | 1.10 ms (max 1.59 ms) | 38 °C / 4.0 V |
| **Grand Total (All Real Trials)** | **40** | DLS | 35/40 (87.5%) | 4.15 ± 2.83 mm | 1.72 ± 1.39 mm | 19.39 ± 8.15 s | — | 49 °C / 4.0 V |
| **Grand Total (All Real Trials)** | **40** | **PlaCo+QP** | **40/40 (100.0%)** | 4.75 ± 2.50 mm | **1.59 ± 0.50 mm** | **16.44 ± 1.14 s** | **1.21 ms (max 2.88 ms)** | 46 °C / 4.0 V |

### Real-Robot Benchmark Figures

![Real Benchmark Overview](assets/figures/fig1_real_benchmark_overview.png)
![Precision, Efficiency & Real-Time QP Latency](assets/figures/fig2_precision_efficiency_realtime.png)
![Spatial Generalization Maps](assets/figures/fig3_spatial_generalization.png)
![Closed-Loop Tracking Mechanism](assets/figures/fig4_dls_vs_qp_trajectory_mechanism.png)

### Why PlaCo+QP Outperforms Fixed-Damping DLS on Physical Hardware

In the SO-ARM101 manipulation workspace, the smallest singular value of the 5-DOF positional Jacobian is $\sigma_3 \approx 0.069\text{–}0.079\ \text{m/rad}$, comparable to DLS's fixed Tikhonov damping $\lambda = 0.06$:
- **Gain Attenuation & Stiction Lag:** Fixed damping attenuates Cartesian velocity by **20%–29%**, leaving DLS joint lead at `0.6°–1.2°` (barely inside the STS3215 static-friction deadband), whereas PlaCo+QP enforces explicit joint velocity/position bounds with zero artificial damping, crisply building `2.6°–3.9°` joint lead to break stiction.
- **X–Z Parasitic Cross-Coupling:** During pure vertical `-Z` descent (`-30 mm/s`), DLS exhibits **`+5.44 mm/s` parasitic `+X` drift**, pushing the gripper outside the `8 mm` alignment funnel under `-X / -Y` cube offsets (causing 2 failures and a `52.8 s` stall on Trial 1). PlaCo+QP achieves decoupled tracking (`+0.02 mm/s` X drift) and completes **40/40 (100%)** physical trials in **`16.44 ± 1.14 s`** (`7×` lower variance) with **`1.21 ms`** mean peak solve time (`>11×` real-time headroom in the `30 Hz` loop).

---

## Quick Start & Reproducibility

### 1. Run Unit & Integration Tests (113 Tests)

```bash
conda activate lerobot-real   # or lerobot-sim (MuJoCo 3.9.0, LeRobot 0.7.1, PlaCo 0.9.15)
MUJOCO_GL=egl python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. Simulation Benchmarks (Stage 1 & Stage 2)

```bash
# Stage 1: Privileged-State Paired Comparison (200 episodes)
MUJOCO_GL=egl python -m src.compare_controllers \
    --task pickplace --observation state \
    --model results/pickplace_dls_state/best_model.zip \
    --episodes 100 --seed 62000 --device cpu \
    --out evaluation/qp_v124_sac_state_main100

# Stage 2: Nominal RGB Benchmark (200 episodes)
MUJOCO_GL=egl python -m src.compare_controllers \
    --protocol legacy-rgb \
    --model results/pickplace_dls_state/best_model.zip \
    --profiles nominal --episodes 100 --seed 62000 --device cpu --trace \
    --out evaluation/qp_v124_legacy_rgb_main100

# Stage 2: RGB Robustness Benchmark (1,400 disturbed episodes)
MUJOCO_GL=egl python -m src.compare_controllers \
    --protocol legacy-rgb \
    --model results/pickplace_dls_state/best_model.zip \
    --profiles mass friction object_xy target_xy latency combined_mild combined_hard \
    --episodes 100 --seed 62000 --device cpu --trace \
    --out evaluation/qp_v124_rgb_robustness_main100

# Record paired simulation demo GIF/MP4
MUJOCO_GL=egl python -m tools.record_demo \
    --model results/pickplace_dls_state/best_model.zip \
    --seed 62012 --gif --out assets/demos/positive_y
```

### 3. Real SO-ARM101 Execution & Robustness Suite (Stage 3)

```bash
conda activate lerobot-real
MODEL="$PWD/results/real_alignment_pickplace_state/best_model.zip"

# 1. Identify USB camera ports (Fixed vs. Wrist)
python -u -m tools.detect_cameras_v355

# 2. Single-episode physical run (--controller dls | qp)
python -u -m tools.real_pickplace_v350 --model "$MODEL" \
    --fixed-camera /dev/video0 --wrist-camera /dev/video2 --fps 30 \
    --cube-side-mm 40 --controller qp --vision-mode hybrid \
    --placement-mode controlled --table-plane horizontal \
    --tcp-bias-mm -20 -30 18 --arm-p-coeff 24 \
    --out ~/real_runs/qp_single --execute

# 3. Consecutive batch & robustness evaluation (e.g., 100 ms action delay)
python -u -m tools.real_pickplace_batch_v355 --model "$MODEL" \
    --fixed-camera /dev/video0 --wrist-camera /dev/video2 --fps 30 \
    --cube-side-mm 40 --controller qp --vision-mode hybrid \
    --placement-mode controlled --table-plane horizontal \
    --tcp-bias-mm -20 -30 18 --arm-p-coeff 24 \
    --action-delay-cycles 1 --trials 5 --group qp_latency \
    --out ~/real_v355_robustness/03_latency/qp_latency --execute

# 4. Safe supported torque-off after experiments
python -u -m tools.disable_torque_v328
```

### 4. Regenerate All Figures (No Simulator or Hardware Required)

```bash
python -m tools.plot_rgb_robustness          # Simulation RGB figures -> assets/figures/
python -m tools.plot_real_benchmark_v355     # Real 80-trial figures  -> assets/figures/
```

---

## Repository Structure & Documentation

```text
├── envs/                  # SO-ARM101 native MuJoCo XMLs, meshes & pick-and-place env
├── src/                   # SAC, geometric RGB vision, DLS-IK, PlaCo QP-IK & real control core
├── tools/                 # Real-robot runners (v350/v355), batch aggregator, demo & plot scripts
├── configs/               # Verified real-robot joint, gripper, hand-eye & tabletop calibrations
├── tests/                 # 113 unit & integration tests spanning Stage 1, 2, and 3
├── assets/
│   ├── demos/             # Paired simulation GIFs/MP4s (+ real demo folder)
│   ├── figures/           # All simulation & real-robot 300-DPI benchmark figures
│   └── data/              # Compact CSV/JSON summaries for full figure reproducibility
└── docs/                  # Supplementary technical notes
    ├── DESIGN_CN.md             # System & control architecture notes
    ├── LEROBOT_QP_CN.md         # LeRobot v0.7.1 + PlaCo v0.9.15 QP-IK bridge setup
    ├── QP_COMMAND_ANCHOR_CN.md  # Command-anchored QP linearization design
    └── REFERENCES.md            # Upstream assets, libraries & academic references
```
