"""Environment-level contract for the reproduced RGB PickPlace protocol.

The raw environment and training defaults remain unchanged. Evaluation entry
points opt into this contract; it does not change physics or success criteria.
"""
from types import MappingProxyType

LEGACY_RGB = 'legacy-rgb'
CUSTOM = 'custom'
LEGACY_RGB_ENV = MappingProxyType(dict(
    task='pickplace', observation_mode='rgb', termination_mode='online',
    guard='align', max_episode_steps=600, max_xyz_step_m=.003,
    random_xy_range_m=.005, target_direction='both',
    rgb_transfer_margin_m=.002, transfer_distance_m=.05,
    joint_speed_rad_s=.8, width=320, height=240,
    retreat=True, return_home=True, home_geometry='table-bound',
    home_descent_mode='adaptive', rgb_return_vision='fixed-cube',
    qp_position_weight=1., qp_orientation_weight=.0003,
    qp_regularization_weight=.0003, qp_kp=5., qp_kyaw=5., qp_kr=3.,
))


def validate_environment_protocol(protocol, settings):
    """Fail closed if a caller labels a different environment as legacy RGB."""
    if protocol == CUSTOM:
        return
    if protocol != LEGACY_RGB:
        raise ValueError(f'unknown environment evaluation protocol: {protocol}')
    differences = [f'{k}: {settings.get(k)!r} != {v!r}'
                   for k, v in LEGACY_RGB_ENV.items() if settings.get(k) != v]
    if differences:
        raise ValueError('legacy-rgb environment contract mismatch: ' + '; '.join(differences))


def legacy_rgb_cli_defaults():
    """Translate the environment contract to the existing CLI units/names."""
    e = LEGACY_RGB_ENV
    return dict(task=e['task'], observation=e['observation_mode'], guard=e['guard'],
                max_steps=e['max_episode_steps'], xyz_step_mm=e['max_xyz_step_m']*1000,
                random_xy=e['random_xy_range_m'], target_direction=e['target_direction'],
                rgb_transfer_margin_mm=e['rgb_transfer_margin_m']*1000,
                transfer_mm=e['transfer_distance_m']*1000, joint_speed=e['joint_speed_rad_s'],
                width=e['width'], height=e['height'], no_retreat=not e['retreat'],
                online=e['termination_mode']=='online', return_home=e['return_home'],
                home_geometry=e['home_geometry'], home_descent_mode=e['home_descent_mode'],
                rgb_return_vision=e['rgb_return_vision'],
                **{k:v for k,v in e.items() if k.startswith('qp_')})
