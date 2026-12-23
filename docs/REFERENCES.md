# References and provenance

## User-supplied sources
- Original Franka Panda archive `franka-panda-manipulation-vision-publish2-代码.zip`: `legacy_reference/train_sac_pickplace.py`, `legacy_reference/panda_pickplace_env.py`, `src/rgbd_policy.py`, `src/return_supervisor_v65.py`. The latter two are copied verbatim. Training and reward structure adapted, not copied hyperparameters wholesale.
- SO-ARM101 `envs.zip`, `src.zip`, V2.5 assets and user-supplied `scene_pickplace_native_v25.xml`: native collision model and tested camera/DLS geometry retained; camera tracker and DLS reused with documented changes. Upstream TheRobotStudio model license and source retained under envs/soarm101.

## Public references (reviewed 2026-12-09)
- https://huggingface.co/saibala29/so101-lift-sac — author-reported 98% nominal and 90% randomized simulation lift; 4D Cartesian action, 23D state, 10Hz, 2cm/step. Different action scale, sensor interface and task; not evidence of this project's success or real RGB deployment.
- https://isaka1022.github.io/so101-sim2real/api/ — Cartesian XYZ+gripper, top-down IK, jaw pads, state and image environments.
- https://github.com/google-deepmind/mujoco_playground/blob/main/mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/README.md — SO101 visual pick-cube train/sim/real deployment procedure, hardware and wrist-camera calibration. Not the same SAC/KF approach.
- https://github.com/MarcelloMorettoni/sim2real — reported ~83% hybrid scripted pickup plus SAC carry/place in simulation, native collision fixes and curriculum, cold-start RL limitations. Not a verified pure-SAC real pick-place result.
- https://huggingface.co/docs/lerobot/main/so101 — follower hardware calibration and camera integration.

## Directly integrated upstream kinematics
- https://github.com/huggingface/lerobot/blob/56d1c5b1829bb3f06e719f1bd80441bb117de77d/src/lerobot/model/kinematics.py — user-reported editable LeRobot 0.7.1 checkout and supplied class source; degree-valued FK and IK, soft frame tasks. The adapter explicitly requests `max_iters=1` (upstream default 8). Runtime records the imported source SHA256.
- https://github.com/Rhoban/placo — PlaCo 0.9.15 constrained task-space IK engine; joint and velocity limits explicitly enabled.
- https://placo.readthedocs.io/en/v0.9.15/placo/placo__kinematics.html — solver API.
- https://arxiv.org/abs/2511.06141 — Duclusaud et al., PlaCo: a QP-based robot planning and control framework.

No external policy checkpoints are embedded. Official libraries are installed separately. This project adds a five-joint native-MJCF-to-URDF adapter, differential goals, common position servo, and fixed-Actor evaluation. No upstream success-rate claims apply to this project.
