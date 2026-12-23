# SO101 v1.2 — DLS 与 LeRobot/PlaCo QP-IK

## 安装方式（V1.1 原目录应用 V1.2 补丁）

本补丁只适用于已经删除旧控制器的 V1.1 DLS/QP 工程。覆盖补丁中的相对路径文件即可，保留 results、evaluation、checkpoint 和原场景。场景 SHA256（含网格）`71ca921809c0b6fba80999b9b1a13a0b8c67dbd225fa8df1ade2eb97fe1a04bd` 不变。

用户当前环境：WSL2 `lerobot-sim`，Python 3.12.16，editable LeRobot 0.7.1（用户报告 Git commit `56d1c5b1829bb3f06e719f1bd80441bb117de77d`），PlaCo 0.9.15 (within LeRobot v0.7.1 placo-dep range >=0.9.6,<0.9.16)，MuJoCo 3.9.0，SB3 2.9.2，PyTorch 2.15.0。保留原真机环境 `lerobot`。不要重新安装/降级 LeRobot，也不要修改共享的 editable 源码目录。

用户的 pip check 报告 NumPy 2.3.5 超过 LeRobot 的 `<2.3` 限制，旧 torchaudio 2.5.1+cu121 与 torch 2.15.0 冲突。仅在仿真克隆环境中先检查 NumPy 降级计划；如果无其他冲突则执行。若不使用音频且无其他包依赖 torchaudio，可删除它，不需要为此降级 torch。

```bash
conda activate lerobot-sim
python -m pip install --dry-run "numpy==2.2.6"
python -m pip install "numpy==2.2.6"
python -m pip show torchaudio
# 仅在仿真环境无需音频且 Required-by 为空时：
python -m pip uninstall torchaudio -y
python -m pip check
python -c "import numpy, scipy, cv2, torch, torchvision, placo, mujoco, stable_baselines3; print('All imports OK')"
```

如 pip check 仍有冲突或二进制导入失败，先停止，不盲目升级/降级其他库。`requirements-qp.txt` 更新为已安装 LeRobot 0.7.1 的仿真补充依赖清单；当前依赖齐全时无需重新执行。真实库测试在项目根目录运行：

```bash
python -m unittest tests.test_lerobot_qp -v
python -m unittest discover -s tests -v
```

首次低层测试不需要相机或显示器；RGB 仿真需要有效 OpenGL 渲染后端。WSLg 可尝试默认后端；Linux/WSL 无头可按本机支持情况尝试 `MUJOCO_GL=egl` 或安装 `libosmesa6` 后用 `MUJOCO_GL=osmesa`。`--device cpu` 允许 CPU 加载现有 PyTorch checkpoint。DLS/QP 应在同一环境复测。

## 代码来源和适配边界

官方 LeRobot v0.7.1 `lerobot.model.kinematics.RobotKinematics` 直接调用 PlaCo KinematicsSolver；本项目不重新实现 QP 求解器，不静默切换为 DLS。源码见 https://github.com/huggingface/lerobot/blob/56d1c5b1829bb3f06e719f1bd80441bb117de77d/src/lerobot/model/kinematics.py 。PlaCo 0.9.15 (within LeRobot v0.7.1 placo-dep range >=0.9.6,<0.9.16) 官方仓库：https://github.com/Rhoban/placo 。LeRobot 的公开接口用 degree，MuJoCo 用 rad，桥接层显式双向转换。

`src/lerobot_qp_bridge.py` 从实际加载的 MuJoCo model 生成仅用于 FK/IK 的五个 revolute joints + 固定基座与原 TCP 的 URDF，不更换 MuJoCo XML，不修改物理参数。初始化时用独立 MuJoCo MjData 和实际 PlaCo FK 在 4 个配置校验位置/姿态；不一致即报错。离线 URDF 变换检查覆盖 20 个随机关节配置，但不是实际 PlaCo 集成测试。夹爪不参与 QP；保持同一原生夹爪执行器。物体真值、接触信息不传给 QP。基座固定、关节位置/速度不等式约束均显式启用。

V1.2.3：每个物理子步以实测关节角计算 FK 和笛卡尔反馈增量，另以原位置伺服的上一合法 `q_cmd` 计算 FK。将实测反馈的世界系平移/旋转增量施加在命令 FK 上，使用 `q_cmd` 作为官方 `inverse_kinematics(..., max_iters=1)` 的初值和约束参考点。位置与速度硬约束均保持开启；增量除以 dt 得到命令速度，再由原 `q_cmd + dq*dt` 更新原位置伺服。这样 QP 的关节约束与实际发送的位置命令使用同一参考点。实测反馈不裁剪、不覆盖，仍用于误差计算。命令参考点的 Jacobian 与实测参考点不同，这是二次开发的控制器适配设计，不是单纯替换数值求解器。速度约束约束的是命令增量，而非真实关节速度；真实关节仍可能在 MuJoCo 软限制下短暂越界。日志单独记录实测越界量、命令与实测差值及命令速度。若 QP 失败、命令初值不合法或求解结果违反容差，则显式报错，无 DLS fallback。详见 `docs/QP_COMMAND_ANCHOR_CN.md`。

初始参数 `--qp-position-weight 1 --qp-orientation-weight .01 --qp-kp 5 --qp-kyaw 5 --qp-kr 3` 未经过闭环标定。五自由度软位姿任务不是任意六维位姿精确跟踪。相比 DLS，QP 的姿态任务、正则化和约束实现不同；不宣称它们是完全相同目标下的纯求解器比较。未开启额外 QP 碰撞规划，保持原共用对齐保护及回程几何检查；不代表全臂碰撞安全保证。

## 1. 低层标定（不加载模型）

```bash
python -m tools.check_controller_tracking \
    --task pickplace --controllers dls qp \
    --qp-position-weight 1 --qp-orientation-weight .01 \
    --qp-kp 5 --qp-kyaw 5 --qp-kr 3 \
    --seed 60000 --out evaluation/qp_tracking_v12
```

6 段相同参考轨迹，保持开爪，记录位置、姿态、接触、执行器力、QP 运行诊断。比之前跟踪脚本更严格：每段需参考到位、真实 TCP 误差≤4 mm、关节速度范数≤0.10 rad/s 连续25周期；超时/接触终止，不把参考到位误判为实际到位。记录 `dls_tracking.csv`、`qp_tracking.csv`、`summary.json`。预期目标为两组6/6、无非预期接触；若 QP 不能稳定完成，不直接做大批量实验。姿态误差建议结合 DLS 实测及抓取阶段 yaw≤5°保护门槛分析。先标定独立轨迹而非正式任务种子。

## 2. 使用同一个 SAC 权重进行20次成对测试（每组20次）

```bash
python -m src.compare_controllers \
    --task pickplace --observation rgb --cross-observation \
    --model results/pickplace_dls_state/best_model.zip \
    --qp-position-weight 1 --qp-orientation-weight .01 \
    --qp-kp 5 --qp-kyaw 5 --qp-kr 3 \
    --rgb-transfer-margin-mm 2 --rgb-return-vision fixed-cube \
    --home-geometry table-bound --home-descent-mode adaptive \
    --episodes 20 --seed 53000 --profiles nominal \
    --online --return-home --trace --device cpu \
    --out evaluation/dls_qp_pilot20
```

只加载一次 checkpoint，`model.predict(deterministic=True)`，不训练。脚本自动运行两种控制器；相同 seed、目标方向、扰动配置、SAC 权重哈希、观测、回程和物理成功标准；`--cross-observation` 允许原 State Actor 使用 RGB。没有另一 Actor 的命令参数。单独 QP 评估使用 `src.eval_sac --controller qp --cross-controller --cross-observation ...`。`src.train_sac` 仅允许 DLS。冻结标定参数后，将 `--episodes 100 --seed 55000 --out evaluation/dls_qp_paired100` 替换相应参数用于正式配对验证。不同运行环境引入的差别必须用同环境 DLS 基准重新测量。当前没有 QP 闭环成功率，不设定人为成功率目标。

## 3. 结果及论文溯源

`summary.csv` 为按控制器和扰动分组的指标，`config.json` 包含同一 checkpoint SHA256 和来源配置，`*_episodes.csv`、`*_frames.csv`、`*_return_checks.csv`、`*_return_vision.jsonl` 保留原任务诊断。`*_controller_episodes.jsonl` 和 QP 的 `*_qp_frames.jsonl` 新增实际类名、版本、官方类源码哈希、URDF哈希、FK 校验误差、`qp_max_iters=1`、QP 求解耗时、速度边界接近频率、实测关节角和求解结果；每帧日志为控制周期最后一个物理子步，累计耗时覆盖全部子步。注意实时计算时间是当前硬件测量，不是模拟时间。缺依赖、FK 不一致或求解失败是显式运行错误，不可将未完成的批次报告为完整实验。

准确表述：基于 LeRobot 官方运动学接口与 PlaCo 开源约束 QP 求解库，二次开发适配 SO-ARM101 的统一笛卡尔动作控制层，并比较同一个 DLS 条件下训练的 SAC 策略跨控制器的表现。DLS 与 QP 都继续使用位置舵机。真实硬件仍需零位、轴向、外参、碰撞安全和实时性标定。离线测试与源码审计不能代替真实库闭环验证。
