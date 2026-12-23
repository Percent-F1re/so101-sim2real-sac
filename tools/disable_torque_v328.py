"""Explicit supported normal shutdown using native LeRobot torque disable.
Not an emergency stop. No goal, enable, calibration or motion commands.
"""
import importlib.metadata
import json
from pathlib import Path
import sys

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
CONFIG = Path('configs/real_hardware_v304.json')


def disable_and_verify(bus, emit=print):
    if set(bus.motors) != set(JOINTS):
        raise RuntimeError('unexpected motor names; no torque command sent')
    error = None
    try:
        bus.disable_torque()
    except Exception as exc:
        error = exc
        emit(f'Native disable reported an error: {exc}')
    states = {}
    for n in JOINTS:
        try:
            states[n] = bus.read('Torque_Enable', n, normalize=False, num_retry=2)
        except Exception as exc:
            states[n] = None
            emit(f'{n}: readback failed: {exc}')
        emit(f'{n}: Torque_Enable={states[n]}')
    if error is not None or any(states[n] != 0 for n in JOINTS):
        raise RuntimeError('all-off shutdown not confirmed; keep mechanical support and use the physical power disconnect if needed')
    emit('ALL TORQUE OFF (readback confirmed). Keep support; motor power may still be present.')
    return states


def run():
    if not sys.stdin.isatty():
        raise RuntimeError('interactive terminal required')
    if importlib.metadata.version('lerobot') != '0.7.1':
        raise RuntimeError('requires recorded LeRobot 0.7.1 API; no torque command sent')
    try:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    except ImportError:
        from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
    robot = SO101Follower(SO101FollowerConfig(port=cfg['port'], id=cfg['robot_id'],
        use_degrees=True, disable_torque_on_disconnect=False, cameras={}))
    print(f'Normal shutdown: {cfg["port"]}, {cfg["robot_id"]}. Stop all other controllers first.')
    print('Secure the entire arm and any held object on fixed supports before unloading; hands clear. Do not use for an emergency.')
    if input('Type SUPPORTED-TORQUE-OFF: ').strip() != 'SUPPORTED-TORQUE-OFF':
        print('Cancelled; torque not changed.')
        return
    try:
        robot.bus.connect()  # no robot.connect(): do not run native configure/enable
        if set(robot.bus.motors) != set(JOINTS) or any(
                robot.bus.motors[n].id != cfg['calibration'][n]['id'] or
                robot.bus.motors[n].model != 'sts3215' for n in JOINTS):
            raise RuntimeError('unexpected bus identity; no torque command sent')
        disable_and_verify(robot.bus)
    finally:
        if robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=False)


if __name__ == '__main__':
    try:
        run()
    except (Exception, KeyboardInterrupt) as exc:
        print(f'STOP: {exc}. Torque may remain active; maintain support.',file=sys.stderr)
        sys.exit(1)
