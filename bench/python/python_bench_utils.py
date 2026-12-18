#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Utility functions for CV-CUDA Python benchmarks using nvbench.
Python equivalent of C++ CppBenchUtils.hpp
"""

import math
import os
import re
import sys
from pathlib import Path
from typing import NoReturn, Tuple, Union

# Workaround for cuda-pathfinder >= 1.4 rejecting 'nvperf_target' and
# 'nvperf_host' as unknown library names.  cuda.bench.__init__ tries to
# load these unconditionally via load_nvidia_dynamic_lib(); we patch the
# loader so unrecognised names are silently skipped instead of raising.
try:
    import cuda.pathfinder as _pf

    _orig_load = _pf.load_nvidia_dynamic_lib

    def _tolerant_load(libname, *args, **kwargs):
        try:
            return _orig_load(libname, *args, **kwargs)
        except Exception:
            pass

    _pf.load_nvidia_dynamic_lib = _tolerant_load
except ImportError:
    pass

import cvcuda

# A100/H100 bins are 15 MHz apart. Keep this paired with kToleranceMHz in
# BenchClockProbe.cu.
_SM_CLOCK_MEASUREMENT_TOLERANCE_MHZ = 7
_SM_CLOCK_THREADS = 256
_SM_CLOCK_BLOCKS_PER_SM = 4
# Match the C++ probe's ``int`` range so both reject the same inputs.
_EXPECTED_SM_CLOCK_INT_MAX = 2_147_483_647

# Add config directory to path for imports (handles both source and build layouts)
_this_dir = Path(__file__).resolve().parent
_config_paths = [
    str(_this_dir / "config"),  # Installed/build: bin/config/
    str(_this_dir.parent / "config"),  # Source: bench/config/
]
for _p in _config_paths:
    sys.path.insert(0, _p)

_support_paths = [str(_this_dir), str(_this_dir.parent)]
for _p in _support_paths:
    sys.path.insert(0, _p)

from _internal.warmup import resolve_warmup_iterations  # noqa: E402

# Re-export config loading functions so benchmarks can import from python_bench_utils
# (maintains backwards compatibility)
try:
    from load_config import (  # noqa: E402, F401
        BenchmarkConfig,
        ConfigLoader,
        load_bench_config,
        load_operator_config,
        register_axes_from_config,
        generate_axis_args,
        get_operator_from_benchmark_name,
        get_configs_for_benchmark,
    )
except ImportError as e:
    import warnings

    warnings.warn(
        f"Failed to import load_config. Searched paths: {_config_paths}. "
        f"python_bench_utils.py location: {Path(__file__).resolve()}. Error: {e}"
    )
    raise


def _disable_cupy_memory_pool() -> None:
    """Route all cuPy allocations through ``cudaMalloc`` instead of the cached pool.

    cuPy's default allocator caches freed blocks and reuses them at the same
    physical pages.  C++ benchmarks allocate via NVCV, which goes straight to
    ``cudaMalloc``.  Two different allocator policies on the two sides produce
    systematically different physical-DRAM layouts for the kernel's working
    set.  On memory-bandwidth-bound operators (e.g. remap with >100 MB/kernel
    streamed reads), DRAM bank-row conflicts depend on physical placement and
    drive multi-percent wall-time differences that ncu cannot see — it counts
    bytes and SM cycles, not bank-conflict latency.

    Switching cuPy to direct ``cudaMalloc`` removes the systematic placement
    bias between the two paths.  This is a partial fix: separate processes
    still get different physical pages from the kernel-mode driver, so the
    parity gate still has a process-level noise floor.  The complete fix is a
    single-process harness that runs both paths in one CUDA context.
    """
    import cupy as cp

    cp.cuda.set_allocator(None)


_disable_cupy_memory_pool()


# nvcv is now part of cvcuda in 0.16.0


def parse_shape(shape_str: str, delimiter: str = "x") -> Tuple[int, ...]:
    """
    Parse shape string into tuple.
    Equivalent to C++ GetShape<N> function.

    Args:
        shape_str: Shape string like "1x1080x1920"
        delimiter: Delimiter character (default: 'x')

    Returns:
        Tuple of integers representing the shape

    Examples:
        >>> parse_shape("1x1080x1920")
        (1, 1080, 1920)
    """
    try:
        return tuple(int(x) for x in shape_str.split(delimiter))
    except ValueError as e:
        raise ValueError(f"Invalid shape string '{shape_str}': {e}")


def get_positive_square_or_shape(value: str) -> Tuple[int, int] | None:
    """Parse one positive ASCII dimension or an exact ``HxW`` pair."""
    dimensions = value.split("x")
    if len(dimensions) not in (1, 2) or any(
        not dimension.isascii() or not dimension.isdecimal() for dimension in dimensions
    ):
        return None
    try:
        output = parse_shape(value)
    except ValueError:
        return None
    if any(dimension <= 0 or dimension > (1 << 31) - 1 for dimension in output):
        return None
    return output if len(output) == 2 else (output[0], output[0])


def get_resize_output_shape(shape: Tuple[int, int, int], resize_type: str):
    """Resolve legacy relative resize modes or an exact ``TARGET_HxW`` size."""
    N, H, W = shape
    if resize_type == "EXPAND":
        return N, H * 2, W * 2
    if resize_type == "CONTRACT":
        return N, H // 2, W // 2
    if resize_type.startswith("TARGET_"):
        target = parse_shape(resize_type.removeprefix("TARGET_"))
        if len(target) != 2 or any(dim <= 0 for dim in target):
            raise ValueError(
                f"Resize target must contain two positive dimensions: {resize_type}"
            )
        return N, *target
    raise ValueError(f"Invalid resizeType: {resize_type}")


def get_dtype(dtype_str: str):
    """
    Map dtype string to cvcuda.Type.
    Equivalent to C++ GetDataType<T> function.

    Supports both Python-style names (uint8, float32) and C++-style vector types
    (uchar, uchar3, short4, etc.) which are mapped to their base types.

    Args:
        dtype_str: String like "uint8", "float32", "float", "int32", "uchar3", "short4"

    Returns:
        cvcuda.Type value (e.g., cvcuda.Type.U8, cvcuda.Type.F32)
    """
    # C++ vector type to base type mapping
    # uchar, uchar3, uchar4 -> uint8
    # char, char3, char4 -> int8
    # ushort, ushort3, ushort4 -> uint16
    # short, short3, short4 -> int16
    # uint, uint3, uint4 -> uint32
    # int, int3, int4 -> int32
    # float, float3, float4 -> float32
    # double, double3, double4 -> float64

    # Strip vector suffix (1-4) if present
    import re

    base_type = re.sub(r"[1-4]$", "", dtype_str)

    dtype_map = {
        # Standard names
        "uint8": cvcuda.Type.U8,
        "uint16": cvcuda.Type.U16,
        "uint32": cvcuda.Type.U32,
        "uint64": cvcuda.Type.U64,
        "ulonglong": cvcuda.Type.U64,
        "int64": cvcuda.Type.S64,
        "longlong": cvcuda.Type.S64,
        "int8": cvcuda.Type.S8,
        "int16": cvcuda.Type.S16,
        "int32": cvcuda.Type.S32,
        "int": cvcuda.Type.S32,
        "float16": cvcuda.Type.F16,
        "float32": cvcuda.Type.F32,
        "float": cvcuda.Type.F32,
        "float64": cvcuda.Type.F64,
        "double": cvcuda.Type.F64,
        # C++ type names (base)
        "uchar": cvcuda.Type.U8,
        "char": cvcuda.Type.S8,
        "ushort": cvcuda.Type.U16,
        "short": cvcuda.Type.S16,
        "uint": cvcuda.Type.U32,
        "half": cvcuda.Type.F16,
    }

    # Try exact match first, then base type
    if dtype_str in dtype_map:
        return dtype_map[dtype_str]
    elif base_type in dtype_map:
        return dtype_map[base_type]
    else:
        raise ValueError(
            f"Unsupported dtype: {dtype_str}. Supported: {list(dtype_map.keys())}"
        )


def get_input_kind(value: str) -> str:
    """Validate and return the ``inputKind`` config axis value.

    Selects which nvcv container a benchmark builds for its batch: ``Tensor``
    (one dense tensor) or ``VarShape`` (ImageBatchVarShape). Mirrors
    ``get_interpolation_type``: maps the axis string to the accepted set and
    raises on anything unexpected (no silent fallback).
    """
    if value not in ("Tensor", "VarShape"):
        raise ValueError(f"Unexpected inputKind = {value}")
    return value


def get_layout(state, default="NHWC"):
    try:
        return state.get_string("layout")
    except (KeyError, RuntimeError):
        return default


def get_num_channels(dtype_str: str) -> int:
    """
    Get number of channels for a dtype string.

    Args:
        dtype_str: String like "uint8", "uchar", "uchar3", "uchar4", "float3"

    Returns:
        Number of channels (1, 3, or 4)

    Examples:
        >>> get_num_channels("uint8")  # 1
        >>> get_num_channels("uchar3")  # 3
        >>> get_num_channels("uchar4")  # 4
    """
    import re

    # Extract channel count from vector types (uchar3, float4, etc.)
    # Look for patterns like "uchar3", "float4", etc. (not "uint8", "uint16")
    # Match only if preceded by a letter (to avoid matching digits in uint8, uint16, etc.)
    match = re.search(r"[a-z](\d)$", dtype_str, re.IGNORECASE)
    if match:
        channel_count = int(match.group(1))
        # Only return if it's a valid channel count (2, 3 or 4)
        if channel_count in [2, 3, 4]:
            return channel_count
    return 1


def get_dtype_size(dtype) -> int:
    """
    Get element size in bytes for a dtype (including vector types).

    Args:
        dtype: cvcuda.Type or dtype string (e.g., cvcuda.Type.U8, "uint8", "uchar4")

    Returns:
        Total size in bytes (base_size * num_channels for string types)
    """
    size_map = {
        cvcuda.Type.U8: 1,
        cvcuda.Type.S8: 1,
        cvcuda.Type.U16: 2,
        cvcuda.Type.S16: 2,
        cvcuda.Type.F16: 2,
        cvcuda.Type.U32: 4,
        cvcuda.Type.S32: 4,
        cvcuda.Type.F32: 4,
        cvcuda.Type.F64: 8,
        cvcuda.Type.S64: 8,
        cvcuda.Type.U64: 8,
    }
    num_channels = get_num_channels(dtype) if isinstance(dtype, str) else 1
    return (
        size_map.get(get_dtype(dtype) if isinstance(dtype, str) else dtype, 4)
        * num_channels
    )


def get_format_from_dtype(
    dtype_str: str, num_channels: int = None, planar: bool = False
):
    """
    Get cvcuda.Format from dtype string and channel count.

    Args:
        dtype_str: Base dtype like "uint8", "float32"
        num_channels: Number of channels (if None, inferred from dtype_str)
        planar: Return a planar multi-plane format when available.

    Returns:
        cvcuda.Format

    Examples:
        >>> get_format_from_dtype("uint8", 1)  # Format.U8
        >>> get_format_from_dtype("uchar4")    # Format.RGBA8
        >>> get_format_from_dtype("float32", 3) # Format.RGBf32
        >>> get_format_from_dtype("uchar3", planar=True) # Format.RGB8p
    """
    if num_channels is None:
        num_channels = get_num_channels(dtype_str)

    base_dtype = get_dtype(dtype_str)

    # Map (base_type, channels) to Format
    format_map = {
        (cvcuda.Type.U8, 1): cvcuda.Format.U8,
        (cvcuda.Type.U8, 2): cvcuda.Format._2U8,
        (cvcuda.Type.U8, 3): cvcuda.Format.RGB8,
        (cvcuda.Type.U8, 4): cvcuda.Format.RGBA8,
        (cvcuda.Type.F16, 1): cvcuda.Format.F16,
        (cvcuda.Type.F16, 2): cvcuda.Format._2F16,
        (cvcuda.Type.F16, 3): cvcuda.Format.RGBf16,
        (cvcuda.Type.F16, 4): cvcuda.Format.RGBAf16,
        (cvcuda.Type.F32, 1): cvcuda.Format.F32,
        (cvcuda.Type.F32, 2): cvcuda.Format._2F32,
        (cvcuda.Type.F32, 3): cvcuda.Format.RGBf32,
        (cvcuda.Type.F32, 4): cvcuda.Format.RGBAf32,
        (cvcuda.Type.U16, 1): cvcuda.Format.U16,
        (cvcuda.Type.S16, 1): cvcuda.Format.S16,
        (cvcuda.Type.S16, 2): cvcuda.Format._2S16,
        (cvcuda.Type.S32, 1): cvcuda.Format.S32,
        (cvcuda.Type.F64, 1): cvcuda.Format.F64,
    }

    key = (base_dtype, num_channels)
    if planar:
        planar_format_map = {
            (cvcuda.Type.U8, 2): cvcuda.Format._2U8p,
            (cvcuda.Type.U8, 3): cvcuda.Format.RGB8p,
            (cvcuda.Type.U8, 4): cvcuda.Format.RGBA8p,
            (cvcuda.Type.F16, 3): cvcuda.Format.RGBf16p,
            (cvcuda.Type.F16, 4): cvcuda.Format.RGBAf16p,
            (cvcuda.Type.F32, 3): cvcuda.Format.RGBf32p,
            (cvcuda.Type.F32, 4): cvcuda.Format.RGBAf32p,
        }
        if key in planar_format_map:
            return planar_format_map[key]

    if key in format_map:
        return format_map[key]
    if key == (cvcuda.Type.U8, 2) or (
        base_dtype
        in (
            cvcuda.Type.S8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.S32,
            cvcuda.Type.F64,
            cvcuda.Type.S64,
        )
        and num_channels in (3, 4)
    ):
        import cupy as cp

        buffer_dtype = {
            cvcuda.Type.U8: cp.uint8,
            cvcuda.Type.U16: cp.uint16,
            cvcuda.Type.S16: cp.int16,
            cvcuda.Type.S32: cp.int32,
            cvcuda.Type.S8: cp.int8,
            cvcuda.Type.S64: cp.int64,
            cvcuda.Type.F64: cp.float64,
        }[base_dtype]
        if planar:
            return cvcuda.as_image(
                [cp.empty((1, 1, 1), dtype=buffer_dtype) for _ in range(num_channels)]
            ).format
        return cvcuda.as_image(
            cp.empty((1, 1, num_channels), dtype=buffer_dtype)
        ).format
    raise ValueError(
        f"Unsupported {'planar ' if planar else ''}format for "
        f"{dtype_str} with {num_channels} channels"
    )


def get_stream(launch):
    """
    Get/create cached CUDA stream from launch object.

    Caches stream per unique stream address to avoid recreating on each call,
    but recreates if the stream address changes (e.g., between benchmark configs).

    Args:
        launch: cuda.bench launch object, or None for warmup iterations

    Returns:
        cvcuda stream object

    Usage in benchmarks:
        from python_bench_utils import get_stream
        # In run function:
        operator(..., stream=get_stream(launch))
    """
    # During warmup, launch is None - use current CUDA stream
    if launch is None:
        if not hasattr(get_stream, "warmup_stream"):
            get_stream.warmup_stream = cvcuda.Stream.current
        return get_stream.warmup_stream

    stream_addr = launch.get_stream().addressof()
    if not hasattr(get_stream, "stream") or get_stream.stream_addr != stream_addr:
        get_stream.stream = cvcuda.as_stream(stream_addr)
        get_stream.stream_addr = stream_addr
    return get_stream.stream


def create_stream_cache():
    """
    Create a local stream cache for use in benchmark run functions.

    This is faster than get_stream() because it uses a closure-based cache
    that avoids the overhead of hasattr() and global attribute lookups on
    every iteration. Caches the warmup stream and the measurement stream
    separately, since they ARE different streams: warmup runs on
    cvcuda.Stream.current (typically the null stream), while nvbench's
    state.exec hands launch objects whose get_stream() is the dedicated
    measurement stream nvbench records its CUDA events on.

    Returning the warmup-time Stream.current for measurement runs is a
    correctness bug: kernels submit to the null stream, but nvbench
    measures launch.get_stream(), producing a bogus very-short measured
    interval (event start/stop fire back-to-back on an idle stream).
    Data-dependent ops (histogram, remap, sift, …) surface this as
    Python-faster-than-C++ parity failures.

    Usage in benchmarks:
        get_cached_stream = create_stream_cache()

        def run(launch):
            operator(..., stream=get_cached_stream(launch))

        # Return run from the benchmark function; run_benchmark handles warmup
        # and timed execution.
        return run
    """
    warmup_stream = [None]
    measure_stream = [None, None]  # [stream, addr]

    def get_cached_stream(launch):
        if launch is None:
            # Warmup phase: nvbench hasn't created its measurement stream yet.
            # Use the current CUDA stream so warmup ordering is well-defined.
            if warmup_stream[0] is None:
                warmup_stream[0] = cvcuda.Stream.current
            return warmup_stream[0]
        # Measurement phase: ALWAYS submit to launch.get_stream() so the
        # kernel ends up on the same stream nvbench is timing.
        addr = launch.get_stream().addressof()
        if measure_stream[1] != addr:
            measure_stream[0] = cvcuda.as_stream(addr)
            measure_stream[1] = addr
        return measure_stream[0]

    return get_cached_stream


def run_warmup(run_fn, iterations: int):
    """
    Run warmup iterations before benchmark measurement.

    This mirrors the C++ warmup functionality in CppBenchUtils.hpp.
    Warmup helps stabilize GPU clocks and ensures caches are warm
    before actual measurements begin.

    Args:
        run_fn: The benchmark function to run (takes launch as argument).
                When called with None as launch, the run function should
                use get_stream(None) or create_stream_cache()(None) which
                will return the current CUDA stream.
        iterations: Number of warmup iterations to execute

    Benchmark authors return their run function to ``run_benchmark``, which
    calls this helper before timed execution. Direct callers may pass that run
    function here with the desired warmup iteration count.
    """
    iterations = resolve_warmup_iterations(iterations)
    if iterations <= 0:
        return

    for _ in range(iterations):
        run_fn(None)  # Pass None as launch during warmup (no timing needed)

    # Synchronize to ensure all warmup work is complete
    cvcuda.Stream.current.sync()


# Installed Python benchmarks contain this script but not the C++ benchmark
# sources, so the runtime-compiled RawKernel must remain embedded here. Keep its
# workload and timing constants aligned with BenchClockProbe.cu.
_SM_CLOCK_SRC = r"""
extern "C" __global__ void measure_sm_clock(double *clock_mhz)
{
    unsigned long long settle_start_ns, start_ns, end_ns;
    unsigned int work = blockIdx.x * blockDim.x + threadIdx.x + 1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(settle_start_ns));
    do {
        work = work * 1664525U + 1013904223U;
        asm volatile("" : "+r"(work));
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(start_ns));
    } while (start_ns - settle_start_ns < 5000000ULL);
    const unsigned long long start_cycles = clock64();
    do {
        work = work * 1664525U + 1013904223U;
        asm volatile("" : "+r"(work));
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end_ns));
    } while (end_ns - start_ns < 1000000ULL);
    const unsigned long long end_cycles = clock64();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *clock_mhz = (double)(end_cycles - start_cycles) * 1000.0
                   / (double)(end_ns - start_ns);
    }
}
"""
_sm_clock_kernel_obj = None

_SM_CLOCK_VERIFIED_PREFIX = "SM clock verified:"
_SM_CLOCK_MISMATCH_PREFIX = "SM clock mismatch:"
_SM_CLOCK_VERIFICATION_ERROR_PREFIX = "SM clock verification error:"
_SM_CLOCK_DEVICE_ERROR_PREFIX = "SM clock device error:"


def _sm_clock_kernel():
    global _sm_clock_kernel_obj

    import cupy as cp

    if _sm_clock_kernel_obj is None:
        _sm_clock_kernel_obj = cp.RawKernel(_SM_CLOCK_SRC, "measure_sm_clock")
    return _sm_clock_kernel_obj


def _verify_expected_sm_clock():
    raw_expected = os.environ.get("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ")
    if raw_expected is None:
        return

    def fail(message, *, prefix=_SM_CLOCK_VERIFICATION_ERROR_PREFIX) -> NoReturn:
        # pynvbench converts exceptions into skipped rows and still exits successfully.
        print(f"{prefix} {message}" if prefix else message, file=sys.stderr, flush=True)
        os._exit(1)

    normalized_expected = raw_expected.strip()
    if re.fullmatch("[+-]?(?a:\\d)+", normalized_expected) is None:
        fail(f"invalid expected clock '{raw_expected}'")
    expected = int(normalized_expected)
    if expected <= 0 or expected > _EXPECTED_SM_CLOCK_INT_MAX:
        fail(f"invalid expected clock '{raw_expected}'")
    try:
        import cupy as cp
    except Exception as exc:
        fail(f"probe setup failed: {exc}")

    synchronize = getattr(getattr(cp.cuda, "runtime", None), "deviceSynchronize", None)
    if synchronize is None:
        fail("probe setup failed: CUDA runtime synchronization unavailable")
    try:
        synchronize()
    except Exception as exc:
        fail(f"Pre-existing CUDA error: {exc}", prefix=None)

    try:
        kernel = _sm_clock_kernel()
    except Exception as exc:
        fail(f"probe setup failed: {exc}")

    try:
        result = cp.zeros(1, dtype=cp.float64)
        sm_count = cp.cuda.Device().attributes["MultiProcessorCount"]
        if sm_count <= 0:
            fail(
                f"invalid multiprocessor count: {sm_count}",
                prefix=_SM_CLOCK_DEVICE_ERROR_PREFIX,
            )
        kernel(
            (sm_count * _SM_CLOCK_BLOCKS_PER_SM,),
            (_SM_CLOCK_THREADS,),
            (result,),
        )
        measured = int(float(result.get()[0]) + 0.5)
    except Exception as exc:
        fail(f"device probe could not run: {exc}")
    if measured <= 0:
        fail(f"device probe returned {measured} MHz")
    if abs(measured - expected) > _SM_CLOCK_MEASUREMENT_TOLERANCE_MHZ:
        fail(
            f"expected {expected} MHz, measured {measured} MHz "
            f"(tolerance {_SM_CLOCK_MEASUREMENT_TOLERANCE_MHZ} MHz)",
            prefix=_SM_CLOCK_MISMATCH_PREFIX,
        )
    print(f"{_SM_CLOCK_VERIFIED_PREFIX} {measured} MHz", flush=True)
    return expected


def _configure_blocked_cold_clock(state, verified_expected_mhz):
    if verified_expected_mhz is None:
        return
    try:
        import cupy as cp

        # ClockRate is cudaDevAttrClockRate in kHz, the same advertised clock NVBench uses.
        advertised_khz = cp.cuda.Device().attributes["ClockRate"]
        fraction = state.get_throttle_threshold()
        if (
            isinstance(verified_expected_mhz, bool)
            or not isinstance(verified_expected_mhz, int)
            or not 0 < verified_expected_mhz <= _EXPECTED_SM_CLOCK_INT_MAX
        ):
            raise ValueError("invalid verified clock target")
        for value in (advertised_khz, fraction):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError("invalid advertised clock or throttle fraction")
        if (
            not math.isfinite(advertised_khz)
            or advertised_khz <= 0
            or not math.isfinite(fraction)
            or not 0 <= fraction <= 1
        ):
            raise ValueError("invalid advertised clock or throttle fraction")
        adjusted = fraction * (verified_expected_mhz * 1000.0 / advertised_khz)
        if not math.isfinite(adjusted) or adjusted > 3.4028234663852886e38:
            raise ValueError("invalid adjusted throttle fraction")
        state.set_throttle_threshold(adjusted)
    except Exception as exc:
        print(
            f"{_SM_CLOCK_VERIFICATION_ERROR_PREFIX} blocked measurement clock setup failed: {exc}",
            file=sys.stderr,
            flush=True,
        )
        os._exit(1)


def run_benchmark(operator_name: str, benchmark_func, *, execution_selector=None):
    """
    Standard entry point for benchmark scripts.

    Handles config loading, axis registration, warmup, and benchmark execution.
    The benchmark function should return its run function instead of calling exec.

    Args:
        operator_name: The operator name for config lookup (e.g., "resize", "gaussian")
        benchmark_func: The benchmark function that returns a run(launch) callable
        execution_selector: Optional state selector returning Sync, BlockedCold,
            or None after skipping an unsupported state. BlockedCold requires an
            audited asynchronous launcher and retains isolated cold measurements.

    Usage:
        from python_bench_utils import run_benchmark

        def my_benchmark(state):
            # Setup tensors, etc.
            ...
            def run(launch):
                cvcuda.operator_into(dst, src, stream=get_stream(launch))
            return run  # Return run function for framework to handle

        if __name__ == "__main__":
            run_benchmark("my_operator", my_benchmark)
    """
    import gc
    import cuda.bench as bench

    if execution_selector is not None and not callable(execution_selector):
        raise TypeError("execution_selector must be callable")

    gc.disable()

    config, bench_args = load_operator_config(operator_name)
    warmup_iterations = config.warmup_iterations

    def wrapped_benchmark(state):
        """Wrapper that handles warmup and execution."""
        # Keep setup and teardown state-local, matching the C++ harness. Automatic
        # GC stays disabled while timing, so collect cycles explicitly afterward.
        cvcuda.clear_cache()
        run_fn = None
        try:
            execution = (
                "Sync" if execution_selector is None else execution_selector(state)
            )
            if execution is None:
                return
            if not isinstance(execution, str) or execution not in (
                "Sync",
                "BlockedCold",
            ):
                raise ValueError(
                    "execution_selector must return Sync, BlockedCold, or None"
                )
            run_fn = benchmark_func(state)
            if run_fn is not None:
                run_warmup(run_fn, warmup_iterations)
                verified_expected_mhz = _verify_expected_sm_clock()
                if execution == "Sync":
                    state.exec(run_fn, sync=True)
                else:
                    _configure_blocked_cold_clock(state, verified_expected_mhz)
                    state.exec(run_fn, sync=False, batched=False)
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


def get_interpolation_type(interp_str: str):
    """
    Map interpolation string to CV-CUDA interpolation type.
    Equivalent to C++ GetInterpolationType function.

    Args:
        interp_str: String like "NEAREST", "LINEAR", "CUBIC", "AREA"

    Returns:
        CV-CUDA interpolation type (NVCV_INTERP_*)
    """
    interp_map = {
        "NEAREST": cvcuda.Interp.NEAREST,
        "LINEAR": cvcuda.Interp.LINEAR,
        "CUBIC": cvcuda.Interp.CUBIC,
        "AREA": cvcuda.Interp.AREA,
        "LANCZOS": cvcuda.Interp.LANCZOS,
        "GAUSSIAN": cvcuda.Interp.GAUSSIAN,
        "HAMMING": cvcuda.Interp.HAMMING,
        "BOX": cvcuda.Interp.BOX,
    }
    if interp_str not in interp_map:
        raise ValueError(
            f"Unsupported interpolation: {interp_str}. "
            f"Supported: {list(interp_map.keys())}"
        )
    return interp_map[interp_str]


def get_border_type(border_str: str):
    """
    Map border string to CV-CUDA border type.
    Equivalent to C++ GetBorderType function.

    Args:
        border_str: String like "CONSTANT", "REPLICATE", "REFLECT", "WRAP", "REFLECT101", "CONSTANT_COVERAGE"

    Returns:
        CV-CUDA border type (NVCV_BORDER_*)
    """
    border_map = {
        "CONSTANT": cvcuda.Border.CONSTANT,
        "REPLICATE": cvcuda.Border.REPLICATE,
        "REFLECT": cvcuda.Border.REFLECT,
        "WRAP": cvcuda.Border.WRAP,
        "REFLECT101": cvcuda.Border.REFLECT101,
        "CONSTANT_COVERAGE": cvcuda.Border.CONSTANT_COVERAGE,
    }
    if border_str not in border_map:
        raise ValueError(
            f"Unsupported border: {border_str}. "
            f"Supported: {list(border_map.keys())}"
        )
    return border_map[border_str]


# --- Shared deterministic LCG fill ----------------------------------------
#
# Mirrors bench/cpp/BenchFillKernels.cu's randomFillTypedKernel<T>: same hash32
# (low-32(seed XOR idx) XOR high-32(seed), 3 rounds of Numerical Recipes LCG)
# and same sample_typed mapping (truncate-to-T for ints, -1 + s * 2/4294967295
# for floats). Both sides use the same seed → byte-identical buffers.
#
# Verified bit-for-bit equivalent to the C++ output across all supported types
# in /tmp/claude/dump_lcg_{cpp,py}.* (one-shot dev tool).

_LCG_SEED = 0x9E3779B97F4A7C15  # matches CppBenchUtils.hpp FillTensor seed

# (tag, cupy dtype, C type, is_float, kInv literal at C precision)
_LCG_TYPE_SPECS = (
    ("u8", "uint8", "unsigned char", False, None),
    ("u16", "uint16", "unsigned short", False, None),
    ("u32", "uint32", "unsigned int", False, None),
    ("i8", "int8", "signed char", False, None),
    ("i16", "int16", "short", False, None),
    ("i32", "int32", "int", False, None),
    ("i64", "int64", "long long", False, None),
    ("u64", "uint64", "unsigned long long", False, None),
    ("f32", "float32", "float", True, "2.0f / 4294967295.0f"),
    ("f64", "float64", "double", True, "2.0 / 4294967295.0"),
    ("f16", "float16", "__half", True, None),  # dedicated source below
)

_LCG_SRC_INT = r"""
extern "C" __global__
void lcg_fill_{tag}({T} *data, unsigned long long n_elements, unsigned long long seed)
{{
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                             + (unsigned long long)threadIdx.x;
    if (idx >= n_elements) return;
    unsigned int s = (unsigned int)(seed ^ idx) ^ (unsigned int)(seed >> 32);
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    data[idx] = ({T})s;
}}
"""

_LCG_SRC_FLT = r"""
extern "C" __global__
void lcg_fill_{tag}({T} *data, unsigned long long n_elements, unsigned long long seed)
{{
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                             + (unsigned long long)threadIdx.x;
    if (idx >= n_elements) return;
    unsigned int s = (unsigned int)(seed ^ idx) ^ (unsigned int)(seed >> 32);
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    const {T} kInv = ({T})({kInv_lit});
    data[idx] = ({T})(-1) + ({T})s * kInv;
}}
"""

# f16 mirrors BenchFillKernels' sample_typed<__half>: uniform in [-1, +1] computed in
# float, narrowed once with __float2half — half arithmetic in the generic float template
# would round differently and break the byte-identical contract with the C++ fill.
_LCG_SRC_F16 = r"""
#include <cuda_fp16.h>
extern "C" __global__
void lcg_fill_f16(__half *data, unsigned long long n_elements, unsigned long long seed)
{
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                             + (unsigned long long)threadIdx.x;
    if (idx >= n_elements) return;
    unsigned int s = (unsigned int)(seed ^ idx) ^ (unsigned int)(seed >> 32);
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    s = s * 1664525u + 1013904223u;
    const float kInv = 2.0f / 4294967295.0f;
    data[idx] = __float2half(-1.0f + (float)s * kInv);
}
"""

_lcg_kernel_cache = {}


def _lcg_kernel_for(dtype):
    import cupy as cp

    np_dtype = cp.dtype(dtype)
    spec = next(s for s in _LCG_TYPE_SPECS if cp.dtype(s[1]) == np_dtype)
    tag, _, T, is_float, k_inv_literal = spec
    if tag not in _lcg_kernel_cache:
        if tag == "f16":
            src = _LCG_SRC_F16
        else:
            tmpl = _LCG_SRC_FLT if is_float else _LCG_SRC_INT
            src = tmpl.format(tag=tag, T=T, kInv_lit=k_inv_literal or "")
            if tag in ("i64", "u64"):
                src = src.replace(
                    f"data[idx] = ({T})s;",
                    "unsigned long long seed2 = seed ^ 0xd1b54a32d192ed03ULL;\n"
                    "    unsigned int lo = (unsigned int)(seed2 ^ idx) ^ (unsigned int)(seed2 >> 32);\n"
                    "    lo = lo * 1664525u + 1013904223u;\n"
                    "    lo = lo * 1664525u + 1013904223u;\n"
                    "    lo = lo * 1664525u + 1013904223u;\n"
                    f"    data[idx] = ({T})(((unsigned long long)s << 32) | lo);",
                )
        _lcg_kernel_cache[tag] = cp.RawKernel(src, f"lcg_fill_{tag}")
    return _lcg_kernel_cache[tag]


def _lcg_fill(arr, seed: int = _LCG_SEED) -> None:
    """Fill `arr` (a cupy ndarray of any shape) in place with the bit-deterministic
    LCG bytes. Output is byte-identical to BenchFillKernels' launchRandomFillTyped<T>
    with the same seed."""
    import numpy as np

    flat = arr.ravel()
    kernel = _lcg_kernel_for(arr.dtype)
    n = flat.size
    threads = 256
    blocks = (n + threads - 1) // threads
    kernel((blocks,), (threads,), (flat, np.uint64(n), np.uint64(seed)))


# --- Shared deterministic checkerboard fill --------------------------------

_CHECKERBOARD_TYPE_SPECS = (
    ("u8", "uint8", "unsigned char", "255"),
    ("u16", "uint16", "unsigned short", "65535"),
    ("u32", "uint32", "unsigned int", "4294967295u"),
    ("i8", "int8", "signed char", "127"),
    ("i16", "int16", "short", "32767"),
    ("i32", "int32", "int", "2147483647"),
    ("i64", "int64", "long long", "9223372036854775807LL"),
    ("u64", "uint64", "unsigned long long", "18446744073709551615ULL"),
    ("f32", "float32", "float", "1.0f"),
    ("f64", "float64", "double", "1.0"),
    # __half needs cuda_fp16.h and an explicit float->half conversion; handled by a
    # dedicated source in _checkerboard_kernel_for.
    ("f16", "float16", "__half", "1.0f"),
)

_CHECKERBOARD_SRC = r"""
extern "C" __global__
void checkerboard_fill_{tag}({T} *data,
                             unsigned long long n_elements,
                             unsigned long long d0,
                             unsigned long long d1,
                             unsigned long long d2,
                             unsigned long long d3,
                             unsigned long long s0,
                             unsigned long long s1,
                             unsigned long long s2,
                             unsigned long long s3,
                             int rank)
{{
    unsigned long long idx = (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x
                             + (unsigned long long)threadIdx.x;
    if (idx >= n_elements) return;

    unsigned long long tmp = idx;
    unsigned long long i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    unsigned int parity = 0u;
    if (rank == 4)
    {{
        i3 = tmp % d3; tmp /= d3;
        i2 = tmp % d2; tmp /= d2;
        i1 = tmp % d1; tmp /= d1;
        i0 = tmp % d0;
    }}
    else if (rank == 3)
    {{
        i2 = tmp % d2; tmp /= d2;
        i1 = tmp % d1; tmp /= d1;
        i0 = tmp % d0;
    }}
    else
    {{
        i1 = tmp % d1; tmp /= d1;
        i0 = tmp % d0;
    }}

    parity = (unsigned int)((i0 + i1 + i2 + i3) & 1ull);
    data[i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3]
        = parity ? ({T})({hi}) : ({T})0;
}}
"""

_checkerboard_kernel_cache = {}


def _checkerboard_kernel_for(dtype):
    import cupy as cp

    np_dtype = cp.dtype(dtype)
    spec = next(s for s in _CHECKERBOARD_TYPE_SPECS if cp.dtype(s[1]) == np_dtype)
    tag, _, T, hi = spec
    if tag not in _checkerboard_kernel_cache:
        src = _CHECKERBOARD_SRC.format(tag=tag, T=T, hi=hi)
        if tag == "f16":
            # __half has no plain C casts under NVRTC; include cuda_fp16.h and convert
            # through float exactly like benchutils::CheckerboardValues<__half>.
            src = "#include <cuda_fp16.h>\n" + src.replace(
                "parity ? (__half)(1.0f) : (__half)0",
                "parity ? __float2half(1.0f) : __float2half(0.0f)",
            )
        _checkerboard_kernel_cache[tag] = cp.RawKernel(src, f"checkerboard_fill_{tag}")
    return _checkerboard_kernel_cache[tag]


def _checkerboard_fill(arr) -> None:
    """Fill `arr` in place with the per-coordinate checkerboard pattern used by
    benchutils::CheckerboardValues<T>, without materializing temporary grids."""
    import numpy as np

    shape = arr.shape
    if len(shape) not in (2, 3, 4):
        raise ValueError(f"checkerboard not supported for shape {shape}")

    dims = list(shape) + [1] * (4 - len(shape))
    strides = [stride // arr.itemsize for stride in arr.strides]
    strides += [0] * (4 - len(strides))
    kernel = _checkerboard_kernel_for(arr.dtype)
    n = arr.size
    threads = 256
    blocks = (n + threads - 1) // threads
    kernel(
        (blocks,),
        (threads,),
        (
            arr,
            np.uint64(n),
            np.uint64(dims[0]),
            np.uint64(dims[1]),
            np.uint64(dims[2]),
            np.uint64(dims[3]),
            np.uint64(strides[0]),
            np.uint64(strides[1]),
            np.uint64(strides[2]),
            np.uint64(strides[3]),
            np.int32(len(shape)),
        ),
    )


def _checkerboard_fill_image(arr) -> None:
    """Fill an image with checkerboard parity based on pixel coordinates."""
    if len(arr.shape) == 3 and arr.shape[-1] > 1:
        for channel in range(arr.shape[-1]):
            _checkerboard_fill(arr[..., channel])
    else:
        _checkerboard_fill(arr)


def _random_fill(shape, cupy_dtype, is_integer):
    import cupy as cp

    if is_integer:
        # Integer types: random in valid range
        max_val = min(65536, cp.iinfo(cupy_dtype).max + 1)
        return cp.random.randint(0, max_val, shape, dtype=cupy_dtype)
    # Float types: random in [0, 1]
    return cp.random.random(shape).astype(cupy_dtype)


def _image_shape(shape):
    # Parse shape
    if len(shape) == 3:
        batch_size, base_height, base_width = shape
        num_channels = 1
    elif len(shape) == 4:
        batch_size, base_height, base_width, num_channels = shape
    else:
        raise ValueError(f"shape must be (N, H, W) or (N, H, W, C), got {shape}")

    return batch_size, base_height, base_width, num_channels


def _horizontal_gradient(shape, layout, cupy_dtype, is_integer):
    import cupy as cp

    # Match C++ benchmark image patterns for layout-parity runs.
    if len(shape) != len(layout):
        raise ValueError(
            f"gradient_h shape/layout mismatch: shape={shape}, layout={layout}"
        )
    try:
        width_axis = layout.index("W")
    except ValueError as exc:
        raise ValueError(f"gradient_h not supported for layout {layout}") from exc

    width = shape[width_axis]
    gradient = (255 - (cp.arange(width, dtype=cp.int32) % 256)).astype(cupy_dtype)
    if not is_integer:
        gradient = gradient / 255.0
    gradient_shape = [1] * len(shape)
    gradient_shape[width_axis] = width
    array = cp.broadcast_to(gradient.reshape(tuple(gradient_shape)), shape).copy()
    return array


def _make_tensor_data(shape, cupy_dtype, is_integer, layout, fill_mode):
    import cupy as cp

    # Fill tensor according to fill_mode
    if fill_mode == "lcg":
        # Deterministic varied fill that's byte-identical to the C++ side's
        # launchRandomFillTyped (BenchFillKernels.cu). Use this in place of
        # "random" whenever the C++ bench uses RandomValues<T>(): it gives
        # the same statistical properties (uniform over full type range for
        # ints, [-1, +1] for floats) but produces matching bytes.
        array = cp.empty(shape, dtype=cupy_dtype)
        _lcg_fill(array, _LCG_SEED)
    elif fill_mode == "random":
        array = _random_fill(shape, cupy_dtype, is_integer)
    elif fill_mode == "checkerboard":
        # Per-element checkerboard: (sum-of-coords & 1) ? hi : lo. Matches the
        # C++ helper benchutils::CheckerboardValues<T> in CppBenchUtils.hpp,
        # which uses (x + y + z + w) & 1 across all dims (incl. channel).
        #
        # Channel must participate in the alternation: data-dependent ops
        # like RGB2HSV branch on min(R,G,B)==max(R,G,B). A per-pixel pattern
        # (broadcasting across C) makes every pixel either pure-black or
        # pure-white, hitting the kernel's uniform-RGB fast path and giving
        # Python a ~10% spurious speedup vs the per-element C++ fill.
        array = cp.empty(shape, dtype=cupy_dtype)
        _checkerboard_fill(array)
    elif fill_mode == "gradient_h":
        array = _horizontal_gradient(shape, layout, cupy_dtype, is_integer)
    elif isinstance(fill_mode, dict) and "random_int" in fill_mode:
        # Random integers in specified range (matching C++ RandomValues<T>(low, high))
        low, high = fill_mode["random_int"]
        array = cp.random.randint(low, high + 1, shape, dtype=cupy_dtype)
    elif isinstance(fill_mode, (list, tuple)):
        # Broadcast tuple/list to shape (e.g., [3, 5] repeated for each row)
        # Convert to array and broadcast/tile to match shape
        fill_array = cp.array(fill_mode, dtype=cupy_dtype)
        # If shape is (N, len(fill_mode)), tile the fill_array N times
        if len(shape) == 2 and shape[1] == len(fill_mode):
            array = cp.tile(fill_array, (shape[0], 1))
        else:
            # General broadcast
            array = cp.broadcast_to(fill_array, shape).copy()
    else:
        # Fill with constant value
        array = cp.full(shape, fill_mode, dtype=cupy_dtype)

    return array


def _image_dtype(dtype, img_format):
    # Convert string to cvcuda.Type if needed (matches create_tensor pattern)
    if dtype is None:
        format_name = str(img_format).upper()
        if "F16" in format_name:
            cvcuda_dtype = cvcuda.Type.F16
        elif "F32" in format_name:
            cvcuda_dtype = cvcuda.Type.F32
        elif "F64" in format_name:
            cvcuda_dtype = cvcuda.Type.F64
        else:
            cvcuda_dtype = cvcuda.Type.U8
    elif isinstance(dtype, str):
        cvcuda_dtype = get_dtype(dtype)
    else:
        cvcuda_dtype = dtype

    return cvcuda_dtype


def _image_size(index, batch_size, base_height, base_width, size_variation):
    if size_variation == 0:
        return base_height, base_width
    img_h = base_height + (
        index * size_variation
        if index < batch_size // 2
        else -(index - batch_size // 2) * size_variation
    )
    img_w = base_width + (
        index * size_variation
        if index < batch_size // 2
        else -(index - batch_size // 2) * size_variation
    )
    return max(1, img_h), max(1, img_w)


def _make_image_data(img_shape, fill_mode, cupy_dtype, is_integer, image_index):
    import cupy as cp

    img_w = img_shape[1]
    # Generate fill data according to fill_mode
    if fill_mode == "lcg":
        # Per-image deterministic LCG fill, byte-identical to the C++
        # FillImageBatch GPU fast path (BenchFillKernels.cu): seed is
        # _LCG_SEED + i to match the per-image offset on the C++ side.
        cupy_data = cp.empty(img_shape, dtype=cupy_dtype)
        _lcg_fill(cupy_data, _LCG_SEED + image_index)
    elif fill_mode == "random":
        cupy_data = _random_fill(img_shape, cupy_dtype, is_integer)
    elif fill_mode == "gradient_h":
        # Match C++ benchmark image patterns for per-image parity runs.
        gradient = (255 - (cp.arange(img_w, dtype=cp.int32) % 256)).astype(cupy_dtype)
        if not is_integer:
            gradient = gradient / 255.0  # normalize to [0, 1] for float
        if len(img_shape) == 2:
            cupy_data = cp.broadcast_to(gradient.reshape(1, img_w), img_shape).copy()
        else:
            cupy_data = cp.broadcast_to(gradient.reshape(1, img_w, 1), img_shape).copy()
    elif isinstance(fill_mode, dict) and "random_int" in fill_mode:
        # Random integers in specified range (matching C++ RandomValues<T>(low, high))
        low, high = fill_mode["random_int"]
        cupy_data = cp.random.randint(low, high + 1, img_shape, dtype=cupy_dtype)
    else:
        # Fill with constant value
        cupy_data = cp.full(img_shape, fill_mode, dtype=cupy_dtype)

    return cupy_data


def _fill_image_data(target, fill_mode, cupy_dtype, is_integer, image_index):
    if fill_mode == "checkerboard":
        _checkerboard_fill_image(target)
    elif isinstance(fill_mode, (int, float)):
        target.fill(fill_mode)
    else:
        target[...] = _make_image_data(
            target.shape, fill_mode, cupy_dtype, is_integer, image_index
        )


def create_tensor(
    shape: Tuple[int, ...],
    dtype,
    device: int = 0,
    layout: str = "NHWC",
    fill_mode: Union[str, float, int, Tuple, list] = "random",
    *,
    native_allocation: bool = False,
) -> cvcuda.Tensor:
    """
    Create a tensor for benchmarking with specified fill pattern.
    Equivalent to C++ FillTensor function.

    Uses CuPy for array creation.

    Args:
        shape: Tensor shape tuple (e.g., (1, 1080, 1920, 1))
        dtype: cvcuda.Type or dtype string (e.g., cvcuda.Type.U8, "uint8", "float32")
        device: Device ID
        layout: Tensor layout ("NHWC", "NCHW", "NC", "N", etc.)
        fill_mode: How to fill the tensor:
            - "random": Random values (0-255 for uint8, 0-1 for float)
            - numeric value: Fill with specific constant
            - tuple/list: Broadcast to shape (e.g., [3, 5] for shape (N, 2) creates N rows of [3, 5])

        native_allocation: Allocate through NVCV to match C++ tensor row padding.

    Returns:
        CV-CUDA tensor with data filled according to fill_mode
    """
    import cupy as cp

    # Convert string to cvcuda.Type if needed
    cvcuda_dtype = get_dtype(dtype) if isinstance(dtype, str) else dtype

    # Map cvcuda.Type to cupy dtype
    dtype_map = {
        cvcuda.Type.U8: cp.uint8,
        cvcuda.Type.U16: cp.uint16,
        cvcuda.Type.U32: cp.uint32,
        cvcuda.Type.S8: cp.int8,
        cvcuda.Type.S16: cp.int16,
        cvcuda.Type.S32: cp.int32,
        cvcuda.Type.S64: cp.int64,
        cvcuda.Type.U64: cp.uint64,
        cvcuda.Type.F16: cp.float16,
        cvcuda.Type.F32: cp.float32,
        cvcuda.Type.F64: cp.float64,
    }
    cupy_dtype = dtype_map.get(cvcuda_dtype, cp.float32)

    # Determine if this is an integer type
    is_integer = cvcuda_dtype in [
        cvcuda.Type.U8,
        cvcuda.Type.U16,
        cvcuda.Type.U32,
        cvcuda.Type.S8,
        cvcuda.Type.S16,
        cvcuda.Type.S32,
        cvcuda.Type.S64,
        cvcuda.Type.U64,
    ]

    # Set CuPy device
    with cp.cuda.Device(device):
        array = _make_tensor_data(shape, cupy_dtype, is_integer, layout, fill_mode)

        if native_allocation:
            tensor = cvcuda.Tensor(shape, cvcuda_dtype, layout)
            cp.copyto(cp.asarray(tensor.cuda()), array)
            # Native tensors do not track writes submitted through CuPy.
            cp.cuda.get_current_stream().synchronize()
            return tensor

    return cvcuda.as_tensor(array, layout)


def create_image_batch_varshape(
    shape: Tuple[int, ...],
    size_variation: int,
    img_format,
    dtype=None,
    device: int = 0,
    fill_mode: Union[str, float, int] = "random",
    batch=None,
):
    """
    Create an ImageBatchVarShape with specified fill pattern.
    Equivalent to C++ FillImageBatch function.

    Args:
        shape: Image batch shape (N, H, W) or (N, H, W, C)
            - N: batch size
            - H: base height for all images (or fixed height if size_variation=0)
            - W: base width for all images (or fixed width if size_variation=0)
            - C: number of channels (optional, defaults to 1)
        size_variation: Size variation parameter:
            - 0: All images same size (base_height x base_width)
            - >0: Variable sizes around base, ±size_variation per image
        img_format: cvcuda.Format for images (e.g., Format.U8, Format.RGB8)
        dtype: cvcuda.Type or dtype string (e.g., cvcuda.Type.U8, "uint8"). If None, inferred from img_format.
        device: Device ID
        fill_mode: How to fill the images:
            - "random": Random values (0-255 for uint8, 0-1 for float)
            - numeric value: Fill with specific constant
        batch: Optional preallocated cvcuda.ImageBatchVarShape. Use this when
            multiple batches must allocate metadata before any image storage.

    Returns:
        cvcuda.ImageBatchVarShape with images filled according to fill_mode

    Example:
        >>> # Create batch with 32 images, 1080x1920 base, random RGB data
        >>> batch = create_image_batch_varshape(
        ...     (32, 1080, 1920, 3), 0, cvcuda.Format.RGB8,
        ...     dtype=cvcuda.Type.U8, device=0, fill_mode="random"
        ... )
    """
    import cupy as cp

    batch_size, base_height, base_width, num_channels = _image_shape(shape)

    cvcuda_dtype = _image_dtype(dtype, img_format)

    # Map cvcuda.Type to cupy dtype
    dtype_map = {
        cvcuda.Type.U8: cp.uint8,
        cvcuda.Type.U16: cp.uint16,
        cvcuda.Type.U32: cp.uint32,
        cvcuda.Type.S8: cp.int8,
        cvcuda.Type.S16: cp.int16,
        cvcuda.Type.S32: cp.int32,
        cvcuda.Type.S64: cp.int64,
        cvcuda.Type.U64: cp.uint64,
        cvcuda.Type.F16: cp.float16,
        cvcuda.Type.F32: cp.float32,
        cvcuda.Type.F64: cp.float64,
    }
    cupy_dtype = dtype_map.get(cvcuda_dtype, cp.uint8)

    # Determine if this is an integer type
    is_integer = cvcuda_dtype in [
        cvcuda.Type.U8,
        cvcuda.Type.U16,
        cvcuda.Type.U32,
        cvcuda.Type.S8,
        cvcuda.Type.S16,
        cvcuda.Type.S32,
        cvcuda.Type.S64,
        cvcuda.Type.U64,
    ]

    if batch is None:
        batch = cvcuda.ImageBatchVarShape(batch_size)
    elif batch.capacity != batch_size:
        raise ValueError(
            f"batch capacity ({batch.capacity}) does not match shape ({batch_size})"
        )
    elif len(batch) != 0:
        raise ValueError(f"preallocated batch must be empty, got {len(batch)} images")

    # Set CuPy device (matches create_tensor pattern)
    with cp.cuda.Device(device):
        for i in range(batch_size):
            img_h, img_w = _image_size(
                i, batch_size, base_height, base_width, size_variation
            )

            num_planes = img_format.planes
            if len(shape) == 4 and num_planes > 1 and num_channels != num_planes:
                raise ValueError(
                    f"shape channel count ({num_channels}) does not match "
                    f"{img_format} plane count ({num_planes})"
                )
            if num_planes == 1:
                # Allocate via NVCV so the row pitch is padded to NVCV's aligned
                # stride (matching the C++ FillImageBatch images). Wrapping a dense
                # cupy array instead leaves unaligned rows when W*channels is not
                # pitch-aligned, which slows memory-bound kernels on the Python side
                # only and produces a spurious parity gap.
                img = cvcuda.Image((img_w, img_h), img_format)
                view = cp.asarray(img.cuda())
                _fill_image_data(view, fill_mode, cupy_dtype, is_integer, i)
            else:
                # Keep the same per-plane deterministic data as the previous
                # as_image([plane...]) path, but use NVCV allocation so planar
                # images get the same row pitch and allocator behavior as C++.
                img = cvcuda.Image((img_w, img_h), img_format)
                view = cp.asarray(img.cuda())
                for plane in range(num_planes):
                    _fill_image_data(
                        view[plane, ...],
                        fill_mode,
                        cupy_dtype,
                        is_integer,
                        i,
                    )

            batch.pushback(img)

    return batch
