# V1.2.3：命令空间约束 QP 修复候选

覆盖 V1.2.2。环境不变（LeRobot 0.7.1 / PlaCo 0.9.15），原 DLS、SAC、MuJoCo 场景及位置伺服不变。无需安装包或重新训练。

## 已证实的失败原因
用户 seed60000 轨迹诊断：DLS 6/6，QP 第一段第39控制周期（tick=38），761次求解时失败。wrist_flex 实测 -1.659964205546161 rad，原下限 -1.65806 rad，超限 0.0019042055461608864 rad；速度限制 0.8 rad/s，dt=0.002，最大单步 0.0016 rad，交集为空。上一命令 -1.6563134542868878 rad 合法。离线重放 both 和 both_zero_task 失败，单独关闭限制可解但违反原限制。真实速度和命令速度不同。760次成功求解中743次速度接近上限；仍需后续闭环分析。

## 改动
- 实测 q 不裁剪，FK 计算原笛卡尔反馈增量。命令 q_cmd 必须有限且位于原关节范围内。
- 以 q_cmd 的 FK 作为局部目标参考，将实测反馈的世界系平移增量和左乘旋转增量应用于命令 FK。调用官方 IK，初值为 q_cmd，max_iters=1。由解减 q_cmd 后除 dt，得到命令速度。原环境位置伺服积分不变。
- 两种硬约束均保持启用。合法命令初值意味着关节位置/速度不等式至少允许零增量；这不保证任意目标可达、数值求解必然成功或实际关节不越界。
- 不改变增益、权重、步长、关节范围、速度上限、DLS、场景、回程、SAC。没有后备控制器。没有新增实测越界安全阈值；仅适用于仿真验证，不能当作真机安全控制。
- 新增 QP 每次调用前实测越界/命令差值的累计最大值、命令速度最大值；跟踪脚本对两控制器记录相同的控制周期末采样指标（不是所有物理子步的极值）。
- 失败现场保留 qp_seed_rad 和 measured_bounds；离线重放兼容 V1.2.2，增加 command_anchored_both 探针。旧探针仅诊断，不能用于控制。原始失败 JSON 保存于 tests/fixtures/qp_failure_v122.json。

## 先离线再闭环
```bash
python -m unittest tests.test_lerobot_qp -v
python -m tools.diagnose_qp_failure evaluation/qp_tracking_v122_diag/qp_failure.json --out evaluation/qp_tracking_v122_diag/qp_replay_v123.json
```
实际集成测试 test_actual_replay_recorded_failure 必须执行而不是 skipped。新探针应 solved=true、within_native_joint_limits=true、within_native_speed=true。若失败，停止并提交报告。

```bash
python -m tools.check_controller_tracking --task pickplace --controllers dls qp --qp-position-weight 1 --qp-orientation-weight 0.01 --qp-kp 5 --qp-kyaw 5 --qp-kr 3 --seed 60000 --out evaluation/qp_tracking_v123
python -m zipfile -c evaluation/qp_tracking_v123.zip evaluation/qp_tracking_v123
```
若仍失败，保留全部文件。若6/6，继续评估实际误差、实测超限、速度饱和及碰撞。不能仅凭离线可行就进入正式SAC对比。

本地仅离线测试，实际库未安装，未验证新探针或闭环结果。见 VALIDATION_QP_V123.txt。
