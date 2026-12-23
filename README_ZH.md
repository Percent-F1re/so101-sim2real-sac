<div align="center">

# SO-ARM101 · 冻结 SAC 策略零样本 Sim-to-Real 抓取与放置

### 阻尼最小二乘（DLS-IK）与 LeRobot + PlaCo 二次规划（QP-IK）对比研究

[![English](https://img.shields.io/badge/Language-English-64748B?style=for-the-badge&labelColor=CBD5E1)](README.md)
[![简体中文](https://img.shields.io/badge/语言-简体中文-1B7F8E?style=for-the-badge)](README_ZH.md)

[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.9.0-2563EB?style=flat-square)](https://mujoco.org/)
[![LeRobot](https://img.shields.io/badge/LeRobot-0.7.1-0F766E?style=flat-square)](https://github.com/huggingface/lerobot)
[![PlaCo](https://img.shields.io/badge/PlaCo-0.9.15-7C3AED?style=flat-square)](https://github.com/Rhoban/placo)
[![Real Robot](https://img.shields.io/badge/SO--ARM101%20真机-80%20次实测%20%7C%20QP%20100%25-16A34A?style=flat-square)](#阶段三so-arm101-真机部署与鲁棒性实测80-次物理实验)

**仅在特权状态 MuJoCo 仿真中训练的单一冻结 SAC 策略——零微调（Zero-Shot）迁移至双目 RGB 视觉仿真（1,600 集）与真实 SO-ARM101 机械臂（80 次真机实验），在统一接口下系统对比 DLS-IK 与 PlaCo+QP-IK 底层控制器。**

**SO-ARM101 真机（80 次实测）：PlaCo+QP `100.0%`（40/40） vs. DLS `87.5%`（35/40） · RGB 仿真（1,600 集）：QP 标称 `100%` / 全工况 `87.88%`**

</div>

---

## 演示视频与动图（Demos）

### SO-ARM101 真机连续抓放演示（2.5× 倍速，连续 2 回合）

| SO-ARM101 真机 · DLS-IK（35/40 = 87.5%） | SO-ARM101 真机 · PlaCo+QP-IK（40/40 = 100%） |
| :---: | :---: |
| ![Real SO-ARM101 DLS pick-and-place demo](assets/demos/real/DLS.gif) | ![Real SO-ARM101 PlaCo+QP pick-and-place demo](assets/demos/real/QP.gif) |
| [观看高清 MP4](assets/demos/real/DLS.mp4) | [观看高清 MP4](assets/demos/real/QP.mp4) |

两段动图均展示**同一冻结 SAC 策略**在真机上连续自主完成 2 次完整抓放与自动回 HOME 的实拍过程（回合间仅手动复位方块，`2.5×` 播放倍速）。

### 仿真环境并排对比（同随机种子、同冻结 SAC 策略）

| 正 Y 方向放置（Seed 62012） | 负 Y 方向放置（Seed 62071） |
| :---: | :---: |
| ![Paired positive-Y demo](assets/demos/positive_y/comparison.gif) | ![Paired negative-Y demo](assets/demos/negative_y/comparison.gif) |
| [观看高清 MP4](assets/demos/positive_y/comparison.mp4) | [观看高清 MP4](assets/demos/negative_y/comparison.mp4) |

<details>
<summary>展开查看双目 RGB 观测相机视角（固定俯视相机 & 腕部相机）</summary>

| 固定俯视相机视角 | 腕部相机视角 |
| :---: | :---: |
| ![Fixed camera demo](assets/demos/fixed_camera/comparison.gif) | ![Wrist camera demo](assets/demos/wrist_camera/comparison.gif) |
| [观看 MP4](assets/demos/fixed_camera/comparison.mp4) | [观看 MP4](assets/demos/wrist_camera/comparison.mp4) |

</details>

---

## 项目三阶段主路线与系统架构

本项目严格沿着 **“特权状态仿真 → 替换真实视觉观测仿真 → 真机部署与鲁棒性实测”** 三阶段主路线推进，全过程保持高层 SAC 策略权重**完全冻结**（不重新训练、不真机微调）：

1. **阶段一 · 特权状态观测仿真**：在 SO-ARM101 原生 MuJoCo 环境（`envs/soarm101_pickplace.py`）中使用 DLS-IK 训练 46D→4D SAC 策略，并验证零样本替换底层控制器为 **LeRobot v0.7.1 + PlaCo v0.9.15 QP-IK**（双方均达成 `100/100`）。
2. **阶段二 · 替换真实双目 RGB 观测仿真与鲁棒性**：移除仿真器真值物体状态，替换为标定固定相机 + 腕部相机的几何 RGB 感知与卡尔曼滤波跟踪，并接入受控抬升与自适应安全回 HOME 监督器，完成 **1,600 集**（8 种工况）配对鲁棒性评测。
3. **阶段三 · SO-ARM101 真机部署与鲁棒性实测**：基于双速率指令积分架构（`10 Hz` 策略外环 / `30 Hz` 内环 IK）、抗遮挡混合视觉、受控低空轻放与标准 HOME 归位，在真实 Feetech STS3215 舵机机械臂上完成 **80 次**（标称 40 次 + 4 组鲁棒性 40 次）完整物理评测。

```mermaid
flowchart LR
    subgraph S1["阶段一：特权状态仿真"]
        A1[MuJoCo 46维状态观测] --> B1[训练 SAC 策略<br/>DLS-IK]
        B1 --> C1[冻结 SAC Actor<br/>4维动作: ΔXYZ + 夹爪]
    end

    subgraph S2["阶段二：双目 RGB 仿真（1,600 集）"]
        A2[固定 + 腕部 RGB<br/>几何视觉重构 + KF] --> C1
        C1 --> D2{底层控制器切换}
        D2 --> E2[DLS-IK λ=0.06]
        D2 --> F2[PlaCo QP-IK]
        E2 & F2 --> G2[MuJoCo + 回程监督器<br/>& 物理审计]
    end

    subgraph S3["阶段三：SO-ARM101 真机（80 次实测）"]
        A3[双 USB 相机 + 混合视觉<br/>+ 一致性虚拟关节求解] --> C1
        C1 --> H3[10 Hz 策略 / 30 Hz IK<br/>指令积分闭环]
        H3 --> I3[STS3215 真机舵机<br/>安全护栏 + 自动回 HOME]
    end
```

---

## 阶段一：特权状态观测仿真（200 集）

使用同一份 DLS 状态训练的冻结 SAC 模型（`results/pickplace_dls_state/best_model.zip`），在 100 组配对随机种子（共 200 集）上零样本切换至指令锚定 PlaCo QP-IK（`command_anchored_v124`）：

| 评测指标（特权状态，100 组配对种子） | DLS (`λ=0.06`) | PlaCo+QP (`V1.2.4`) |
| :--- | :---: | :---: |
| 统一任务成功率 | **100 / 100 (100.0%)** | **100 / 100 (100.0%)** |
| 抬升 / 搬运 / 接触完成率 | 100% / 100% / 100% | 100% / 100% / 100% |
| 平均回合奖励 | 83.61 | **83.67** |
| 最终方块 XY 放置误差均值 | 8.41 mm | 8.67 mm |
| QP 总求解次数 / 平均耗时（峰值） | — | 385,200 次 / `0.350 ms`（`6.095 ms`） |

---

## 阶段二：双目 RGB 视觉仿真与鲁棒性（1,600 集）

评测时使用标定后的固定 + 腕部双目 RGB 图像几何重构物体三维位置与速度特征，输入同一冻结 SAC 策略；启用在线终止、2 mm 视觉搬运裕量、放后抬升、固定相机回程视觉与自适应 HOME 下降（`--protocol legacy-rgb`）。

### 标称 RGB 基准（200 集，Seeds 62000–62099）

![标称 RGB 成功率与运动效率对比](assets/figures/rgb_main100_overview.png)

| 评测指标（标称 RGB，100 组配对种子） | DLS | PlaCo+QP (`V1.2.4`) |
| :--- | :---: | :---: |
| 统一任务成功率 | 97 / 100 (97.0%) | **100 / 100 (100.0%)** |
| 安全完整返回 HOME | 97 / 100 (97.0%) | **100 / 100 (100.0%)** |
| 正 Y / 负 Y 方向成功率 | 50/50 · 47/50 | **50/50 · 50/50** |
| 视觉跟踪丢失终止次数 | 3 | **0** |
| 桌面碰撞控制步标记 | 11 | **0** |
| 最终方块 XY 误差均值（全回合） | 8.687 mm | 8.976 mm |
| 全流程平均耗时（97 组共同成功） | 10.771 s | **10.375 s（−3.68%）** |

<details>
<summary>展开查看标称 RGB 配对效率图与 QP 求解安全审计</summary>

![配对任务时长与最终误差对比](assets/figures/rgb_main100_paired.png)

- 在全部 97 组双方均安全完成的配对中，QP 全部以更少步数完成（平均仿真时长降低 **3.68%**）。
- 共执行 **516,640 次 QP 求解**，零关节限位违规（均值 `0.411 ms`，峰值 `11.167 ms`）。

![桌面接触审计与 QP 峰值耗时](assets/figures/rgb_main100_safety.png)

</details>

### RGB 仿真鲁棒性基准（8 种工况共 1,600 集）

涵盖 5 项单因素扰动 + 2 项三因素联合扰动 + 标称基准，每种工况每控制器 100 集（共 **1,600 集**，每控制器 800 集）：

![RGB 鲁棒性成功率与 QP-DLS 差值](assets/figures/rgb_robustness_overview.png)

| 工况 Profile | 扰动配置 | DLS 统一成功率 | QP 统一成功率 | QP − DLS | 安全完整归位（DLS / QP） |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Nominal 标称** | 质量 `1`、摩擦 `1`、初始 `±5 mm`、延迟 `0` | 97% | **100%** | +3 pp | 97% / **100%** |
| **Mass 质量** | 质量/惯量 `U(0.8, 1.2)` | 99% | **100%** | +1 pp | 99% / **100%** |
| **Friction 摩擦** | 滑动摩擦 `U(0.8, 1.2)` | 99% | **100%** | +1 pp | 99% / **100%** |
| **Object XY** | 方块初始位置 `±15 mm/轴` | 61% | 61% | 0 pp | 61% / 60% |
| **Target XY** | 放置目标偏移 `±10 mm/轴` | 90% | **91%** | +1 pp | 89% / 89% |
| **Latency 延迟** | SAC 动作延迟 `40–80 ms`（1–2 步） | 75% | **79%** | **+4 pp** | 75% / **78%** |
| **Combined Mild** | 质量/摩擦 `U(0.9, 1.1)` + 延迟 `40 ms` | 83% | **90%** | **+7 pp** | 83% / **90%** |
| **Combined Hard** | 质量/摩擦 `U(0.7, 1.3)` + 延迟 `120–160 ms` | 82% | 82% | 0 pp | 82% / 82% |
| **仅扰动工况均值（700/控制器）** | 7 组扰动等权平均 | 84.14% | **86.14%** | **+2.00 pp** | 84.00% / **85.57%** |
| **全部 8 工况均值（800/控制器）** | 标称 + 7 组扰动 | 85.75% | **87.88%** | **+2.13 pp** | 85.63% / **87.38%** |

<details>
<summary>展开查看 RGB 鲁棒性详细图（阶段完成率、误差/丢跟率、QP 求解耗时）</summary>

![阶段完成率与安全回程](assets/figures/rgb_robustness_milestones.png)
![最终放置误差与跟踪丢失率](assets/figures/rgb_robustness_error_tracking.png)
![各扰动工况下 QP 求解耗时](assets/figures/rgb_robustness_solver.png)

- 7 组扰动工况累计 4,190,900 次 QP 求解，加权平均耗时 `0.394 ms`（峰值 `13.295 ms`），回程夹爪碰撞为 `0`，跟踪丢失次数低于 DLS（`28` vs. `32`）。

</details>

---

## 阶段三：SO-ARM101 真机部署与鲁棒性实测（80 次物理实验）

### 真机 Sim-to-Real 核心工程创新（`V3.5.0–V3.5.5`）

在不微调 SAC 模型权重的前提下，为解决低成本 Feetech STS3215 舵机的静摩擦锁死、重力下垂、相机遮挡与夹持力不足，真机闭环引入了五项关键设计：

- **双速率指令积分控制器（`CommandIntegrator`）**：外环 SAC 策略 + 视觉运行在 `10 Hz`（`dt = 0.10 s`），内环 DLS/QP 伺服运行在 `30 Hz`（每周期 3 子步），从上电负载稳定后的真实 `Goal_Position` 寄存器起持续积分 `q_cmd += dq * dt`（配合 `max_lead_deg = 7.5°` 防积分饱和与 `--arm-p-coeff 24` 刚度配置），平滑克服 STS3215 静摩擦并消除抬升顿挫。
- **运动学一致虚拟观测求解（`ConsistentObsJointSolver`）**：通过 `--tcp-bias-mm -20 -30 18` 补偿物理标定偏置的同时，在线求解与偏置 TCP 严格一致的虚拟名义关节角，确保输入冻结 SAC 的 46 维 `(q, tcp)` 观测完全处于训练分布内。
- **抗遮挡混合视觉管线（`--vision-mode hybrid`）**：融合固定相机 ROI 蓝块桌面定位、下探臂遮挡期位置锁定（`tabletop_occlusion_hold`）与抓取搬运期夹爪编码器接触验证 + 运动学跟踪，松爪后自动小幅竖直抬升以无遮挡确认最终放置精度。
- **受控低空轻放与标准 HOME 自动归位（`--placement-mode controlled` / `--home-mode canonical`）**：拦截高空提前松爪，执行“对准 → 缓降 → 稳定 → 松爪”四阶段轻放与抗过载夹紧限幅（`max_jaw_squeeze_pct = 1.0%`），每回合结束后通过三段式 `ReturnPath` 自动回到精确训练 HOME `[236.7, +19.6, 170.0] mm`。
- **硬件安全护栏**：周期性 `sync_read` 体检（`Status == 0`、电压 `4.0–5.4 V` 含 15 ms 双采样瞬态纹波复核、温度与关节裕量保护）以及断开不自动卸力保护（`disable_torque_on_disconnect=False`）。

### 80 次真机完整统计总表（40 次 DLS vs. 40 次 PlaCo+QP）

| 实验工况 | 每组次数 | 控制器 | 成功率 | 放置 XY 误差（成功） | 回 HOME 误差 | 单次耗时（成功） | QP 峰值求解耗时 | 最高温 / 最低电压 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Nominal 标称基准** | 20 | DLS | 19/20 (95.0%) | 4.19 ± 1.26 mm | 2.09 ± 1.85 mm | 19.19 ± 7.67 s | — | 49 °C / 4.0 V |
| **Nominal 标称基准** | 20 | **PlaCo+QP** | **20/20 (100.0%)** | 5.06 ± 2.42 mm | **1.47 ± 0.59 mm** | **16.19 ± 1.31 s** | 1.32 ms (max 2.88 ms) | 46 °C / 4.0 V |
| **01. Target XY 偏移** | 5 | DLS | 5/5 (100.0%) | 3.91 ± 1.69 mm | 1.33 ± 0.33 mm | 16.79 ± 1.29 s | — | 42 °C / 5.0 V |
| **01. Target XY 偏移** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | **2.58 ± 1.59 mm** | 1.73 ± 0.40 mm | 17.39 ± 0.99 s | 1.08 ms (max 1.21 ms) | 29 °C / 4.0 V |
| **02. 质量与摩擦扰动** | 5 | DLS | 4/5 (80.0%) | 1.43 ± 0.92 mm | 1.67 ± 0.30 mm | 16.51 ± 0.39 s | — | 44 °C / 4.3 V |
| **02. 质量与摩擦扰动** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | 4.23 ± 1.64 mm | 1.91 ± 0.13 mm | **16.41 ± 0.68 s** | 1.15 ms (max 1.59 ms) | 38 °C / 4.1 V |
| **03. 100 ms 控制延迟** | 5 | DLS | 4/5 (80.0%) | 7.16 ± 6.23 mm | 1.21 ± 0.37 mm | 18.02 ± 0.88 s | — | 44 °C / 4.6 V |
| **03. 100 ms 控制延迟** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | **4.81 ± 2.55 mm** | 1.72 ± 0.40 mm | **16.86 ± 0.62 s** | 1.06 ms (max 1.25 ms) | 34 °C / 4.6 V |
| **04. 方块初始 XY 偏移** | 5 | DLS | 3/5 (60.0%) | 3.88 ± 1.84 mm | 1.24 ± 0.40 mm | 30.73 ± 15.62 s | — | 31 °C / 5.0 V |
| **04. 方块初始 XY 偏移** | 5 | **PlaCo+QP** | **5/5 (100.0%)** | 6.19 ± 2.73 mm | 1.51 ± 0.29 mm | **16.12 ± 0.54 s** | 1.10 ms (max 1.47 ms) | 31 °C / 4.7 V |
| **鲁棒性汇总（4 组）** | **20** | DLS | 16/20 (80.0%) | 4.10 ± 3.95 mm | 1.36 ± 0.40 mm | 19.64 ± 8.67 s | — | 44 °C / 4.3 V |
| **鲁棒性汇总（4 组）** | **20** | **PlaCo+QP** | **20/20 (100.0%)** | 4.45 ± 2.54 mm | 1.72 ± 0.35 mm | **16.69 ± 0.87 s** | 1.10 ms (max 1.59 ms) | 38 °C / 4.0 V |
| **全量总计（80 次）** | **40** | DLS | 35/40 (87.5%) | 4.15 ± 2.83 mm | 1.72 ± 1.39 mm | 19.39 ± 8.15 s | — | 49 °C / 4.0 V |
| **全量总计（80 次）** | **40** | **PlaCo+QP** | **40/40 (100.0%)** | 4.75 ± 2.50 mm | **1.59 ± 0.50 mm** | **16.44 ± 1.14 s** | **1.21 ms (max 2.88 ms)** | 46 °C / 4.0 V |

### 真机实验结果可视化

![真机全工况成功率总览与五维鲁棒性雷达图](assets/figures/fig1_real_benchmark_overview.png)
![真机放置精度、耗时一致性与 QP 实时求解延迟](assets/figures/fig2_precision_efficiency_realtime.png)
![真机空间泛化地图：目标偏移落点与初始位置鲁棒性](assets/figures/fig3_spatial_generalization.png)
![真机 3D 全流程轨迹与闭环控制机理解析](assets/figures/fig4_dls_vs_qp_trajectory_mechanism.png)

### 真机控制机理解析：为什么 PlaCo+QP 显著优于固定阻尼 DLS？

在 SO-ARM101 抓取工作空间内，5 自由度位置雅可比的最小奇异值仅为 $\sigma_3 \approx 0.069\text{–}0.079\ \text{m/rad}$，与 DLS 的固定阻尼 $\lambda = 0.06$ 处于同一量级：
- **增益衰减与静摩擦滞后**：固定阻尼造成笛卡尔跟踪速度衰减 **20%–29%**，导致 DLS 关节超前角停留在 `0.6°–1.2°`（卡在 STS3215 静摩擦死区边缘）；而 PlaCo+QP 通过显式关节位置/速度约束替代全局大阻尼，迅速建立 `2.6°–3.9°` 超前角干脆突破静摩擦。
- **X–Z 轴寄生交叉耦合**：在纯 `-Z` 垂直下降（`-30 mm/s`）时，DLS 会产生 **`+5.44 mm/s` 的寄生 `+X` 漂移**，在 `-X / -Y` 初始偏置下将夹爪推出 `8 mm` 对准漏斗（造成 2 次失败及 T1 长达 `52.8 s` 的卡顿）；PlaCo+QP 则实现近乎 100% 解耦跟踪（`+0.02 mm/s` 寄生 X 漂移），达成 **40/40 (100%) 零失败**、耗时 **`16.44 ± 1.14 s`**（方差缩小 **7 倍**），且平均峰值求解仅 **`1.21 ms`**（在 `30 Hz / 33.3 ms` 内环中拥有 **>11 倍实时裕量**）。

---

## 快速上手与复现指南

### 1. 运行全量单元与集成测试（113 项）

```bash
conda activate lerobot-real   # 或 lerobot-sim（MuJoCo 3.9.0 / LeRobot 0.7.1 / PlaCo 0.9.15）
MUJOCO_GL=egl python -m unittest discover -s tests -p "test_*.py" -v
```

### 2. 仿真评测复现（阶段一 & 阶段二）

```bash
# 阶段一：特权状态配对对比（200 集）
MUJOCO_GL=egl python -m src.compare_controllers \
    --task pickplace --observation state \
    --model results/pickplace_dls_state/best_model.zip \
    --episodes 100 --seed 62000 --device cpu \
    --out evaluation/qp_v124_sac_state_main100

# 阶段二：标称 RGB 评测（200 集）
MUJOCO_GL=egl python -m src.compare_controllers \
    --protocol legacy-rgb \
    --model results/pickplace_dls_state/best_model.zip \
    --profiles nominal --episodes 100 --seed 62000 --device cpu --trace \
    --out evaluation/qp_v124_legacy_rgb_main100

# 阶段二：RGB 鲁棒性评测（1,400 集扰动）
MUJOCO_GL=egl python -m src.compare_controllers \
    --protocol legacy-rgb \
    --model results/pickplace_dls_state/best_model.zip \
    --profiles mass friction object_xy target_xy latency combined_mild combined_hard \
    --episodes 100 --seed 62000 --device cpu --trace \
    --out evaluation/qp_v124_rgb_robustness_main100

# 录制仿真并排对比 GIF/MP4
MUJOCO_GL=egl python -m tools.record_demo \
    --model results/pickplace_dls_state/best_model.zip \
    --seed 62012 --gif --out assets/demos/positive_y
```

### 3. SO-ARM101 真机部署与鲁棒性执行（阶段三）

```bash
conda activate lerobot-real
MODEL="$PWD/results/real_alignment_pickplace_state/best_model.zip"

# 1. 自动识别固定相机与腕部相机端口
python -u -m tools.detect_cameras_v355

# 2. 单次真机完整抓放（--controller dls | qp）
python -u -m tools.real_pickplace_v350 --model "$MODEL" \
    --fixed-camera /dev/video0 --wrist-camera /dev/video2 --fps 30 \
    --cube-side-mm 40 --controller qp --vision-mode hybrid \
    --placement-mode controlled --table-plane horizontal \
    --tcp-bias-mm -20 -30 18 --arm-p-coeff 24 \
    --out ~/real_runs/qp_single --execute

# 3. 连续批量与鲁棒性评测（以 100 ms 控制延迟为例）
python -u -m tools.real_pickplace_batch_v355 --model "$MODEL" \
    --fixed-camera /dev/video0 --wrist-camera /dev/video2 --fps 30 \
    --cube-side-mm 40 --controller qp --vision-mode hybrid \
    --placement-mode controlled --table-plane horizontal \
    --tcp-bias-mm -20 -30 18 --arm-p-coeff 24 \
    --action-delay-cycles 1 --trials 5 --group qp_latency \
    --out ~/real_v355_robustness/03_latency/qp_latency --execute

# 4. 实验结束后安全支撑卸力
python -u -m tools.disable_torque_v328
```

### 4. 一键重绘全部图表（无需仿真器或真机）

```bash
python -m tools.plot_rgb_robustness          # 生成仿真 RGB 图表 -> assets/figures/
python -m tools.plot_real_benchmark_v355     # 生成真机 80 次图表 -> assets/figures/
```

---

## 项目目录结构与技术文档

```text
├── envs/                  # SO-ARM101 原生 MuJoCo 场景、网格资产与抓取环境
├── src/                   # SAC、几何 RGB 视觉、DLS-IK、PlaCo QP-IK 与真机控制核心
├── tools/                 # 真机运行入口（v350/v355）、批量汇总、Demo 录制与绘图脚本
├── configs/               # 真机关节、夹爪、手眼与桌面高度有效标定文件
├── tests/                 # 覆盖阶段一至阶段三的 113 项单元与集成测试
├── assets/
│   ├── demos/             # 仿真并排对比 GIF/MP4（及真机 Demo 目录）
│   ├── figures/           # 仿真与真机全部 300-DPI 实验结果图
│   └── data/              # 精简统计 CSV/JSON，支持一键复现全部图表
└── docs/                  # 补充技术文档
    ├── DESIGN_CN.md             # 系统与控制器架构设计说明
    ├── LEROBOT_QP_CN.md         # LeRobot v0.7.1 + PlaCo v0.9.15 QP-IK 接入文档
    ├── QP_COMMAND_ANCHOR_CN.md  # 指令锚定 QP 线性化原理
    └── REFERENCES.md            # 上游开源项目与参考文献
```
