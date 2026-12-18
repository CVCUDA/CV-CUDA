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

"""CV-CUDA Normalize operator benchmark - Python equivalent of BenchNormalize.cpp"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    get_input_kind,
    parse_shape,
    get_dtype,
    get_dtype_size,
    get_num_channels,
    get_format_from_dtype,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
)


def _strided_planar_image_batch(array, shape, channels, dtype_str, fill):
    from python_bench_utils import _checkerboard_fill

    samples, height, width = shape
    wrapped = cvcuda.ImageBatchVarShape(samples)
    fmt = get_format_from_dtype(dtype_str, channels, planar=True)
    for sample in range(samples):
        # Explicit per-plane HWC lets as_image preserve row padding.
        planes = [
            array[sample, channel].reshape(height, width, 1)
            for channel in range(channels)
        ]
        if fill:
            for plane in planes:
                _checkerboard_fill(plane)
        wrapped.pushback(cvcuda.as_image(planes, fmt))
    return wrapped


def _create_strided_planar(shape, channels, input_kind, dtype_str, device):
    import cupy as cp
    from python_bench_utils import _checkerboard_fill

    n, h, w = shape
    row_stride = w * 2 + 2
    plane_stride = row_stride * h
    sample_stride = plane_stride * channels
    tensors_or_batches, owners = [], []
    with cp.cuda.Device(device):
        for side in range(2):
            owner = cp.zeros(2 + sample_stride * n, dtype=cp.uint8)
            array = cp.ndarray(
                (n, channels, h, w),
                dtype=cp.float16,
                memptr=owner.data + 2,
                strides=(sample_stride, plane_stride, row_stride, 2),
            )
            owners.extend((owner, array))
            if input_kind == "Tensor":
                if side == 0:
                    _checkerboard_fill(array)
                wrapped = cvcuda.as_tensor(array, "NCHW")
            else:
                wrapped = _strided_planar_image_batch(
                    array, shape, channels, dtype_str, side == 0
                )
            tensors_or_batches.append(wrapped)
        cp.cuda.get_current_stream().synchronize()
    return *tensors_or_batches, owners


def _normalize_storage_compatible(
    state, storage, input_flags, num_channels, dtype, is_spatial
):
    is_planar, scalar_params, input_kind = input_flags
    is_strided = storage == "Offset2Pitch2"
    if storage not in ("Native", "NativePitch", "Contiguous", "Offset2Pitch2"):
        state.skip(
            "Normalize benchmark supports only Native, NativePitch, Contiguous, and Offset2Pitch2 storage"
        )
        return False
    if storage == "Contiguous" and (
        not is_planar
        or not scalar_params
        or input_kind != "Tensor"
        or num_channels != 3
        or dtype != cvcuda.Type.F32
    ):
        state.skip("Contiguous storage requires planar F32 C3 TensorScalar")
        return False
    if storage == "NativePitch" and (
        not is_planar or scalar_params or input_kind != "Tensor"
    ):
        state.skip("NativePitch storage requires native planar Tensor")
        return False
    if (
        is_strided
        and (
            not is_planar
            or scalar_params
            or num_channels != 3
            or dtype != cvcuda.Type.F16
        )
    ) or (is_spatial and (not is_planar or scalar_params or input_kind != "Tensor")):
        state.skip(
            "Offset2Pitch2 requires planar F16 C3; spatial parameters require native planar Tensor"
        )
        return False
    return True


def _normalize_parameter_options(
    state, scalar_params, is_planar, input_kind, num_channels, dtype
):
    try:
        param_kind = state.get_string("paramKind")
    except Exception:
        param_kind = "PerSample"
    is_broadcast = param_kind == "Broadcast"
    is_spatial = param_kind == "RowBaseColumnScale"
    if param_kind not in ("PerSample", "Broadcast", "RowBaseColumnScale"):
        state.skip(
            "Normalize benchmark supports only PerSample, Broadcast, and RowBaseColumnScale paramKind"
        )
        return None
    if is_broadcast and scalar_params:
        state.skip(
            "Broadcast paramKind does not apply to by-value (TensorScalar) parameters"
        )
        return None

    try:
        scale_mode = state.get_string("scaleMode")
    except Exception:
        scale_mode = "stddev"
    if scale_mode not in ("stddev", "scale"):
        state.skip("Normalize benchmark supports only stddev and scale scaleMode")
        return None

    try:
        storage = state.get_string("storage")
    except Exception:
        storage = "Native"
    is_strided = storage == "Offset2Pitch2"
    if not _normalize_storage_compatible(
        state,
        storage,
        (is_planar, scalar_params, input_kind),
        num_channels,
        dtype,
        is_spatial,
    ):
        return None

    return scale_mode, storage, is_broadcast, is_spatial, is_strided


def _normalize_memory_traffic(
    state, shape, dtype_size, num_channels, input_flags, param_flags
):
    samples, height, width = shape
    scalar_params, is_planar, is_fake_planar, input_kind = input_flags
    is_broadcast, is_spatial = param_flags
    param_samples = (
        1 if is_broadcast or (is_planar and input_kind == "VarShape") else samples
    )
    param_bytes = 0 if scalar_params else param_samples * num_channels * 4 * 2
    if is_spatial:
        param_bytes = (samples * num_channels * height + width) * 4
    bytes_ = samples * height * width * dtype_size
    if is_fake_planar:
        # reformat(NCHW->NHWC) + normalize + reformat(NHWC->NCHW); normalize preserves size.
        state.add_global_memory_reads(3 * bytes_ + param_bytes)
        state.add_global_memory_writes(3 * bytes_)
    else:
        state.add_global_memory_reads(bytes_ + param_bytes)
        state.add_global_memory_writes(bytes_)
    return param_samples


def _normalize_parameter_tensors(
    shape, num_channels, param_samples, is_planar, is_spatial, device_id
):
    samples, height, width = shape
    base_shape = (
        (param_samples, num_channels, 1, 1)
        if is_planar
        else (param_samples, 1, 1, num_channels)
    )
    param_layout = "NCHW" if is_planar else "NHWC"
    scale_shape = base_shape
    if is_spatial:
        base_shape = (samples, num_channels, height, 1)
        scale_shape = (1, 1, 1, width)

    # Dense parameter LCG matches C++'s tight strided/spatial parameters;
    # other C++ modes retain their padded allocation.
    base = create_tensor(
        base_shape,
        cvcuda.Type.F32,
        device_id,
        layout=param_layout,
        fill_mode="lcg",
    )
    scale = create_tensor(
        scale_shape,
        cvcuda.Type.F32,
        device_id,
        layout=param_layout,
        fill_mode="lcg",
    )
    return base, scale


def _scalar_normalize(state, shape, num_channels, dtype, device_id, layout, parameters):
    samples, height, width = shape
    get_stream, flags, global_scale, global_shift, epsilon = parameters
    if layout == "NCHW_FAKE":
        state.skip(
            "Scalar-parameter normalize benchmark supports only native NHWC and NCHW tensors"
        )
        return None

    input_shape = (
        (samples, num_channels, height, width)
        if layout == "NCHW"
        else (samples, height, width, num_channels)
    )
    src = create_tensor(
        input_shape, dtype, device_id, layout=layout, fill_mode="checkerboard"
    )
    dst = create_tensor(input_shape, dtype, device_id, layout=layout, fill_mode=0)
    base = [0.25, 0.5, 0.75, 1.0][:num_channels]
    scale = [1.25, 1.5, 1.75, 2.0][:num_channels]

    def run_scalar(launch):
        cvcuda.normalize_into(
            dst,
            src,
            base,
            scale,
            flags,
            globalscale=global_scale,
            globalshift=global_shift,
            epsilon=epsilon,
            stream=get_stream(launch),
        )

    return run_scalar


def _normalize_layout_flags(state, layout, input_kind):
    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip(
            "Normalize benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts"
        )
        return None

    is_planar = layout == "NCHW"
    is_fake_planar = layout == "NCHW_FAKE"
    if is_fake_planar and input_kind == "VarShape":
        state.skip("Fake-planar (NCHW_FAKE) normalize benchmark is tensor-only")
        return None
    return is_planar, is_fake_planar


def normalize_execution(state):
    """Enable blocking for contiguous scalar preprocessing with valid sizes."""
    try:
        execution = state.get_string("execution")
    except (KeyError, RuntimeError):
        execution = "Sync"
    if execution == "Sync":
        return execution
    if execution != "BlockedCold":
        state.skip("Normalize benchmark supports only Sync and BlockedCold execution")
        return None

    expected = {
        "InOutDataType": "float3",
        "layout": "NCHW",
        "inputKind": "TensorScalar",
        "scaleMode": "scale",
        "globalMode": "identity",
        "storage": "Contiguous",
    }
    try:
        supported = all(
            state.get_string(axis) == value for axis, value in expected.items()
        )
        if supported:
            samples, height, width = parse_shape(state.get_string("shape"))
            supported = (
                samples > 0
                and height > 0
                and width > 0
                and samples * height * width * 3 * 4 <= (1 << 31) - 1
            )
        try:
            param_kind = state.get_string("paramKind")
        except (KeyError, RuntimeError):
            param_kind = "PerSample"
        supported = supported and param_kind == "PerSample"
    except (KeyError, RuntimeError):
        supported = False
    if not supported:
        state.skip(
            "BlockedCold execution requires the contiguous planar RGB F32 preprocessing cases"
        )
        return None
    return execution


def normalize(state):
    """Normalize operator benchmark matching C++ BenchNormalize.cpp"""

    shape = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    try:
        layout = state.get_string("layout")
    except Exception:
        layout = "NHWC"
    input_kind_name = state.get_string("inputKind")
    scalar_params = input_kind_name == "TensorScalar"
    input_kind = "Tensor" if scalar_params else get_input_kind(input_kind_name)
    device_id = state.get_device()

    N, H, W = shape
    dtype_size = get_dtype_size(dtype_str)

    layout_flags = _normalize_layout_flags(state, layout, input_kind)
    if layout_flags is None:
        return None
    is_planar, is_fake_planar = layout_flags

    # Mirrors BenchNormalize.cpp: a per-channel (base, scale) set shared by the whole
    # batch is a different dispatch from one set per sample, and both halves of the
    # stddev flag are separately dispatched. Both default to the value this benchmark
    # used to hardcode, so existing configurations are unchanged.
    options = _normalize_parameter_options(
        state, scalar_params, is_planar, input_kind, num_channels, dtype
    )
    if options is None:
        return None
    scale_mode, storage, is_broadcast, is_spatial, is_strided = options

    param_samples = _normalize_memory_traffic(
        state,
        shape,
        dtype_size,
        num_channels,
        (scalar_params, is_planar, is_fake_planar, input_kind),
        (is_broadcast, is_spatial),
    )

    get_stream = create_stream_cache()

    global_scale = 1.234
    global_shift = 2.345
    epsilon = 12.34
    flags = cvcuda.NormalizeFlags.SCALE_IS_STDDEV if scale_mode == "stddev" else 0

    try:
        global_mode = state.get_string("globalMode")
    except Exception:
        global_mode = "affine"
    if global_mode not in ("affine", "identity"):
        state.skip("Normalize benchmark supports only affine and identity globalMode")
        return None
    if global_mode == "identity":
        global_scale, global_shift = 1.0, 0.0

    if scalar_params:
        return _scalar_normalize(
            state,
            shape,
            num_channels,
            dtype,
            device_id,
            layout,
            (get_stream, flags, global_scale, global_shift, epsilon),
        )

    # Fake-planar runs the interleaved kernel, so its base/scale are interleaved (NHWC).
    base, scale = _normalize_parameter_tensors(
        shape, num_channels, param_samples, is_planar, is_spatial, device_id
    )

    if is_strided:
        src, dst, owners = _create_strided_planar(
            shape, num_channels, input_kind, dtype_str, device_id
        )

        def run_strided(launch):
            cvcuda.normalize_into(
                dst,
                src,
                base,
                scale,
                flags,
                globalscale=global_scale,
                globalshift=global_shift,
                epsilon=epsilon,
                stream=get_stream(launch),
            )

        # Explicitly retain the external allocations until timing and stream sync finish.
        run_strided._storage_owners = owners
        return run_strided

    if is_fake_planar:
        # Tensor-only "fake planar": planar->interleaved->normalize->interleaved->planar,
        # all timed, as the comparison baseline for the native planar (NCHW) path.
        src = create_tensor(
            (N, num_channels, H, W),
            dtype,
            device_id,
            layout="NCHW",
            fill_mode="checkerboard",
        )
        inter_src = create_tensor(
            (N, H, W, num_channels), dtype, device_id, layout="NHWC", fill_mode=0
        )
        inter_dst = create_tensor(
            (N, H, W, num_channels), dtype, device_id, layout="NHWC", fill_mode=0
        )
        dst = create_tensor(
            (N, num_channels, H, W), dtype, device_id, layout="NCHW", fill_mode=0
        )

        def run_fake(launch):
            stream = get_stream(launch)
            cvcuda.reformat_into(inter_src, src, stream=stream)
            cvcuda.normalize_into(
                inter_dst,
                inter_src,
                base,
                scale,
                flags,
                globalscale=global_scale,
                globalshift=global_shift,
                epsilon=epsilon,
                stream=stream,
            )
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        return run_fake

    if input_kind == "Tensor":  # Tensor mode
        input_shape = (
            (N, num_channels, H, W) if layout == "NCHW" else (N, H, W, num_channels)
        )
        src = create_tensor(
            input_shape,
            dtype,
            device_id,
            layout=layout,
            fill_mode="checkerboard",
            native_allocation=storage == "NativePitch",
        )
        dst = create_tensor(
            input_shape,
            dtype,
            device_id,
            layout=layout,
            fill_mode=0,
            native_allocation=storage == "NativePitch",
        )

        def run(launch):
            cvcuda.normalize_into(
                dst,
                src,
                base,
                scale,
                flags,
                globalscale=global_scale,
                globalshift=global_shift,
                epsilon=epsilon,
                stream=get_stream(launch),
            )

        return run

    else:  # ImageBatchVarShape mode
        img_format = get_format_from_dtype(dtype_str, num_channels, planar=is_planar)
        src = create_image_batch_varshape(
            (N, H, W, num_channels),
            0,
            img_format,
            dtype,
            device_id,
            fill_mode="checkerboard",
        )
        dst = create_image_batch_varshape(
            (N, H, W, num_channels),
            0,
            img_format,
            dtype,
            device_id,
            fill_mode=0,
        )

        def run(launch):
            cvcuda.normalize_into(
                dst,
                src,
                base,
                scale,
                flags,
                globalscale=global_scale,
                globalshift=global_shift,
                epsilon=epsilon,
                stream=get_stream(launch),
            )

        return run


if __name__ == "__main__":
    run_benchmark("normalize", normalize, execution_selector=normalize_execution)
