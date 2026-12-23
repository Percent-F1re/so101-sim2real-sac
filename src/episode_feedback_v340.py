"""Pure episode diagnostics; no hardware access or new tracking limits."""
from src.native_tracking_v329 import ARM, JOINTS, HARD_RAW, raw_errors


def axis_report(before, after):
    report = {}
    for n in JOINTS:
        start, old_goal = before[n]['Present_Position'], before[n]['Goal_Position']
        actual, goal = after[n]['Present_Position'], after[n]['Goal_Position']
        requested, moved = goal-start, actual-start
        report[n] = dict(start_ticks=start, old_goal_ticks=old_goal,
                         goal_ticks=goal, actual_ticks=actual,
                         requested_ticks=requested, moved_ticks=moved,
                         goal_change_ticks=goal-old_goal, residual_ticks=actual-goal,
                         response=('no_request' if requested == 0 else
                                   'no_encoder_motion' if moved == 0 else
                                   'opposite_direction' if moved*requested < 0 else
                                   'at_goal' if actual == goal else 'partial_or_overshoot'))
    return report


def tracking_ready(rows):
    errors = raw_errors(rows)
    return all(abs(errors[n]) <= HARD_RAW[n] for n in ARM)


def update_milestones(summary, row):
    """Record only geometric evidence; never authorize motion or physical success."""
    if row.get('event') != 'task_observation':
        return
    summary['last_observation_source'] = row['source']
    summary['last_tcp_mm'] = list(row['tcp_mm'])
    summary['last_cube_mm'] = list(row['cube_mm'])
    if row['source'] != 'stereo':
        return
    m = summary['visual_milestones']
    m['grasp_proxy'] |= bool(row['contacts'][1] and row['contacts'][2])
    m['lift'] |= bool(row['history'][0])
    m['transfer'] |= bool(row['history'][1])
    m['release_proxy'] |= bool(row['released'])
    m['place'] |= bool(row['online_success'])
