"""Compatibility helpers for loading SB3 checkpoints across NumPy 1/2."""
from __future__ import annotations

import importlib
import sys

import numpy as np


def install_numpy_pickle_compatibility() -> None:
    """Allow NumPy 1.26 to resolve paths and RNG reducers written by NumPy 2."""
    if int(np.__version__.split(".", 1)[0]) >= 2:
        return

    legacy_core = importlib.import_module("numpy.core")
    sys.modules.setdefault("numpy._core", legacy_core)
    for name in (
        "numeric", "multiarray", "umath", "_multiarray_umath",
        "_multiarray_tests", "numerictypes",
    ):
        try:
            module = importlib.import_module(f"numpy.core.{name}")
        except ImportError:
            continue
        sys.modules.setdefault(f"numpy._core.{name}", module)

    # NumPy 2.x checkpoints may reduce a Generator using its BitGenerator
    # class; NumPy 1.26's unpickler only accepts the legacy string name.
    random_pickle = importlib.import_module("numpy.random._pickle")
    original_ctor = random_pickle.__bit_generator_ctor

    def compatible_bit_generator_ctor(bit_generator_name="MT19937"):
        if isinstance(bit_generator_name, type) and issubclass(
            bit_generator_name, np.random.BitGenerator
        ):
            return bit_generator_name()
        return original_ctor(bit_generator_name)

    random_pickle.__bit_generator_ctor = compatible_bit_generator_ctor
