#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CV-CUDA Reformat operator benchmark - Python equivalent of BenchReformat.cpp"""

import gc
import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    parse_shape,
    get_dtype,
    get_dtype_size,
    get_input_kind,
    get_num_channels,
    create_tensor,
    create_stream_cache,
    load_operator_config,
    register_axes_from_config,
    run_warmup,
    _verify_expected_sm_clock,
    _SM_CLOCK_VERIFICATION_ERROR_PREFIX,
)


def _align_expected_sm_clock(state, expected):
    if expected is None:
        return
    try:
        import cupy as cp

        nominal_khz = float(
            cp.cuda.runtime.getDeviceProperties(cp.cuda.runtime.getDevice())[
                "clockRate"
            ]
        )
        fraction = float(state.get_throttle_threshold())
        if not math.isfinite(nominal_khz) or nominal_khz <= 0:
            raise ValueError("invalid nominal SM clock")
        if not math.isfinite(fraction) or fraction < 0:
            raise ValueError("invalid native throttle fraction")
        if fraction == 0:
            return
        state.set_throttle_threshold(fraction * expected * 1000 / nominal_khz)
    except Exception as error:
        print(
            f"{_SM_CLOCK_VERIFICATION_ERROR_PREFIX} native clock reference failed: {error}",
            file=sys.stderr,
            flush=True,
        )
        os._exit(1)
    print(
        f"Native SM clock reference: {expected} MHz; nominal {nominal_khz / 1000:g} MHz; "
        f"relative throttle fraction {fraction:g}",
        flush=True,
    )


def run_reformat_benchmark(benchmark_func):
    """Run Reformat with its qualified direction-specific timing protocol."""
    import cuda.bench as bench

    gc.disable()

    config, bench_args = load_operator_config("reformat")
    warmup_iterations = config.warmup_iterations

    def wrapped_benchmark(state):
        """Wrapper that handles warmup and execution."""
        # Keep setup and teardown state-local, matching the C++ harness. Automatic
        # GC stays disabled while timing, so collect cycles explicitly afterward.
        cvcuda.clear_cache()
        run_fn = None
        try:
            run_fn = benchmark_func(state)
            if run_fn is not None:
                run_warmup(run_fn, warmup_iterations)
                _verify_expected_sm_clock()
                raw_expected = os.environ.get("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ")
                expected_clock = int(raw_expected) if raw_expected else None
                synchronous = _direction(state) == "NCHW_TO_NHWC"
                if not synchronous:
                    _align_expected_sm_clock(state, expected_clock)
                state.exec(run_fn, sync=synchronous)
        finally:
            run_fn = None
            cvcuda.clear_cache()
            gc.collect()

    # Copy function name BEFORE registration (nvbench captures name at register time)
    wrapped_benchmark.__name__ = benchmark_func.__name__
    b = bench.register(wrapped_benchmark)
    b.add_string_axis("InOutDataType", config.dtypes)
    register_axes_from_config(b, config)
    bench.run_all_benchmarks(bench_args)


def _direction(state):
    """Read the configured direction, defaulting legacy states to planar input."""
    try:
        return state.get_string("direction")
    except (KeyError, RuntimeError):
        return "NCHW_TO_NHWC"


def reformat(state):
    """Reformat operator benchmark matching C++ BenchReformat.cpp"""

    shape = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    nc = get_num_channels(dtype_str)
    input_kind = get_input_kind(state.get_string("inputKind"))
    row_alignment = int(state.get_int64("rowAlignment"))
    device_id = state.get_device()
    direction = _direction(state)

    if row_alignment < 0:
        raise ValueError("rowAlignment must be non-negative")

    if direction not in ("NHWC_TO_NCHW", "NCHW_TO_NHWC", "HWC_TO_CHW", "CHW_TO_HWC"):
        raise ValueError(f"Unsupported Reformat benchmark direction = {direction}")

    N, H, W = shape
    unbatched = direction in ("HWC_TO_CHW", "CHW_TO_HWC")
    if unbatched and N != 1:
        raise ValueError("Unbatched Reformat benchmarks require a batch size of one")
    interleaved_shape = (H, W, nc) if unbatched else (N, H, W, nc)
    planar_shape = (nc, H, W) if unbatched else (N, nc, H, W)
    interleaved_layout = "HWC" if unbatched else "NHWC"
    planar_layout = "CHW" if unbatched else "NCHW"
    if direction in ("NHWC_TO_NCHW", "HWC_TO_CHW"):
        src_shape, src_layout = interleaved_shape, interleaved_layout
        dst_shape, dst_layout = planar_shape, planar_layout
    else:
        src_shape, src_layout = planar_shape, planar_layout
        dst_shape, dst_layout = interleaved_shape, interleaved_layout

    dtype_size = get_dtype_size(dtype_str)
    state.add_global_memory_reads(N * H * W * dtype_size)
    state.add_global_memory_writes(N * H * W * dtype_size)

    if input_kind != "Tensor":
        state.skip("ImageBatchVarShape not implemented for this operator")
        return None

    if row_alignment > 0:
        src = cvcuda.Tensor(src_shape, dtype, layout=src_layout, rowalign=row_alignment)
        dst = cvcuda.Tensor(dst_shape, dtype, layout=dst_layout, rowalign=row_alignment)
    else:
        src = create_tensor(
            src_shape,
            dtype,
            device_id,
            layout=src_layout,
            fill_mode="checkerboard",
        )
        dst = create_tensor(dst_shape, dtype, device_id, layout=dst_layout, fill_mode=0)

    get_stream = create_stream_cache()

    def run(launch):
        stream = get_stream(launch)
        cvcuda.reformat_into(dst, src, stream=stream)

    return run


if __name__ == "__main__":
    run_reformat_benchmark(reformat)
