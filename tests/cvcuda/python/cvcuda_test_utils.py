# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import math
import os
import sysconfig

import pytest


class _CudaStreamProtocol:
    def __init__(self, handle):
        self.handle = int(handle)

    def __cuda_stream__(self):
        return 0, self.handle


def as_cupy_stream(handle):
    """Borrow a CUDA stream handle without taking ownership of the stream."""
    import cupy

    if hasattr(cupy.cuda.Stream, "from_external"):
        return cupy.cuda.Stream.from_external(_CudaStreamProtocol(handle))
    return cupy.cuda.ExternalStream(int(handle))


def spin_kernel_source(source):
    """Adapt a kernel that busy-waits on clock64() to the current GPU.

    On ROCm, clock64() is a 20-bit shader cycle counter on some GPUs (RDNA3)
    that wraps in well under a millisecond, so the spin ends almost at once.
    Spin there on wall_clock64(), a 64-bit counter at a constant rate that
    differs between GPUs (25 MHz on MI200, 100 MHz on MI300 and RDNA3),
    scaled to a 2 GHz clock so the cycle counts keep their duration.
    """
    import cupy

    if not cupy.cuda.runtime.is_hip:
        return source
    hip_device_attribute_wall_clock_rate = 10017
    rate_khz = cupy.cuda.runtime.deviceGetAttribute(
        hip_device_attribute_wall_clock_rate, cupy.cuda.Device().id
    )
    scale = max(1, 2_000_000 // rate_khz)
    return source.replace("clock64()", f"(wall_clock64() * {scale}ULL)")


def subprocess_timeout_scale() -> float:
    configured = os.environ.get("CVCUDA_TEST_TIMEOUT_SCALE")
    if configured is not None:
        try:
            scale = float(configured)
        except ValueError:
            pytest.fail(
                f"CVCUDA_TEST_TIMEOUT_SCALE must be a positive number, got {configured!r}"
            )
        if not math.isfinite(scale) or scale <= 0:
            pytest.fail(
                f"CVCUDA_TEST_TIMEOUT_SCALE must be positive, got {configured!r}"
            )
        return scale

    config_args = sysconfig.get_config_var("CONFIG_ARGS") or ""
    if "--with-thread-sanitizer" in config_args or "TSAN_OPTIONS" in os.environ:
        return 10.0
    return 1.0
