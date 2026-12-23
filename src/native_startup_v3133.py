"""One-time native startup goal alignment. No background health polling.

Only for an explicitly authorized, mechanically supported, all-off arm, after
independent resolution of prior hardware faults. A Goal_Position write may
immediately energize a servo. Stop on any discrepancy, do not roll back,
reissue writes, or disable torque automatically. Not a safety-rated controller.
"""
import time
from src.native_beta_v3130 import ARM, JOINTS, need, raw, checkpoint, feedback

ORDER = ('wrist_roll', 'gripper', 'wrist_flex', 'elbow_flex', 'shoulder_pan', 'shoulder_lift')


def align_startup_goals(robot, mapping, bounds, temp_max, initial, log, *,
                        clock=time.monotonic, sleep=time.sleep):
    """Establish current-position goals before native connect/configure.

    No configuration, EEPROM, gain, torque-limit, or explicit torque writes.
    The sole startup write exception to send_action is the native bus write of
    an exact raw measured position (not a normalized round-trip).
    The caller retains all existing startup/hold/execute confirmations.
    Return the observed uniform torque state for the final existing checkpoint.
    """
    start = checkpoint(robot, mapping, bounds, temp_max, 0, log, aligned=False)
    anchor = {n: start[n]['Present_Position'] for n in JOINTS}
    goals = {n: start[n]['Goal_Position'] for n in JOINTS}
    mask = {n: 0 for n in JOINTS}
    fb = feedback(robot)
    mapping.check_pose(fb)
    need(all(abs(fb[n]-initial[n]) <= .18 for n in ARM)
         and abs(fb['gripper']-initial['gripper']) <= .35,
         'startup pose changed before alignment')

    def sample(pending=None):
        rows = {}
        for n in JOINTS:
            r = {k: raw(robot.bus, k, n) for k in (
                'Status', 'Present_Voltage', 'Present_Temperature',
                'Torque_Enable', 'Operating_Mode', 'Present_Position',
                'Goal_Position')}
            rows[n] = r
            log({'event': 'startup_alignment_checkpoint', 'joint': n, 'registers': r})
            need(r['Status'] == 0, 'startup servo status nonzero: '+n)
            need(bounds[0] <= r['Present_Voltage'] <= bounds[1], 'startup voltage outside range: '+n)
            need(0 < r['Present_Temperature'] <= temp_max, 'startup temperature outside range: '+n)
            need(r['Operating_Mode'] == 0, 'startup operating mode changed: '+n)
            allowed = (0, 1) if n == pending and mask[n] == 0 else (mask[n],)
            need(r['Torque_Enable'] in allowed, 'startup unexpected torque transition: '+n)
            c = mapping.cfg['calibration'][n]
            need(c['range_min']+60 <= r['Present_Position'] <= c['range_max']-60,
                 'startup raw position margin: '+n)
            need(abs(r['Present_Position']-anchor[n]) <= 3, 'startup pose drift: '+n)
            need(r['Goal_Position'] == goals[n], 'startup goal readback mismatch: '+n)
            if r['Torque_Enable']:
                need(abs(r['Present_Position']-r['Goal_Position']) <= 3,
                     'startup enabled axis with unaligned goal: '+n)
        return rows

    sample()
    if all(abs(anchor[n]-goals[n]) <= 3 for n in JOINTS):
        log({'event': 'startup_alignment_not_needed'})
        return 0

    for n in ORDER:
        # Preserve one freshly read pose. Do not chase a falling/moving arm.
        s = sample()
        target = s[n]['Present_Position']
        # This write may itself enable torque. No additional write while pending.
        log({'event': 'startup_goal_write_intent', 'joint': n, 'raw_ticks': target})
        robot.bus.write('Goal_Position', n, target, normalize=False, num_retry=0)
        log({'event': 'startup_goal_write_return', 'joint': n, 'raw_ticks': target})
        goals[n] = target
        deadline = clock() + 1.0
        for _ in range(8):
            s = sample(pending=n)
            need(clock() <= deadline, 'startup readback deadline exceeded: '+n)
            if s[n]['Torque_Enable'] == 1:
                mask[n] = 1
                break
            sleep(.05)
        need(mask[n] == 1, 'startup goal-triggered torque not confirmed: '+n)
        sample()
    # All six axes known aligned and enabled by the observed hardware behaviour.
    sample()
    log({'event': 'startup_alignment_complete', 'raw_goals': goals})
    return 1
