"""Load hardware limits once, before any hardware connection."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

DEFAULT_LIMITS_PATH = 'configs/native_beta32_hardware_limits.json'
SCHEMA = 'so101_native_hardware_limits_v2'


@dataclass(frozen=True)
class HardwareLimits:
    voltage_min_raw: int
    voltage_max_raw: int
    temperature_max_c: int
    path: str
    sha256: str

    @property
    def bounds(self):
        return self.voltage_min_raw, self.voltage_max_raw


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('duplicate hardware limits field: ' + key)
        result[key] = value
    return result


def load_limits(path):
    p = Path(path)
    try:
        payload = p.read_bytes()
        d = json.loads(payload, object_pairs_hook=_unique_object)
    except (OSError, ValueError, UnicodeError) as exc:
        raise ValueError(f'cannot read hardware limits {p}: {exc}') from exc
    expected = {'schema', 'voltage_min_raw', 'voltage_max_raw', 'temperature_max_c'}
    if not isinstance(d, dict) or set(d) != expected or d['schema'] != SCHEMA:
        raise ValueError('invalid hardware limits schema: ' + str(p))
    lo, hi, temp = (d[k] for k in ('voltage_min_raw', 'voltage_max_raw', 'temperature_max_c'))
    if any(type(v) is not int for v in (lo, hi, temp)) or not (0 < lo < hi and temp > 0):
        raise ValueError('hardware limits must be configured as positive integers with min < max: ' + str(p))
    return HardwareLimits(lo, hi, temp, str(p.resolve()), sha256(payload).hexdigest())


def limits_for_run(execute, path):
    # Read-only must not require or silently authorize a hardware profile.
    return load_limits(path) if execute else None
