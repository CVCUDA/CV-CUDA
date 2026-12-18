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

"""CV-CUDA BrightnessContrast operator benchmark - Python equivalent of BenchBrightnessContrast.cpp"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cvcuda  # noqa: E402
from python_bench_utils import (  # noqa: E402
    get_input_kind,
    parse_shape,
    get_dtype,
    get_num_channels,
    get_dtype_size,
    get_format_from_dtype,
    create_tensor,
    create_image_batch_varshape,
    create_stream_cache,
    run_benchmark,
)


def brightnesscontrast(state):
    """BrightnessContrast operator benchmark matching C++ BenchBrightnessContrast.cpp"""

    N, H, W = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    input_kind_name = state.get_string("inputKind")
    scalar_params = input_kind_name == "TensorScalar"
    input_kind = "Tensor" if scalar_params else get_input_kind(input_kind_name)
    try:
        layout = state.get_string("layout")
    except (KeyError, RuntimeError):
        layout = "NHWC"
    device_id = state.get_device()

    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip(
            "BrightnessContrast benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts"
        )
        return None

    is_planar = layout == "NCHW"
    is_fake_planar = layout == "NCHW_FAKE"
    if is_fake_planar and input_kind == "VarShape":
        state.skip(
            "Fake-planar (NCHW_FAKE) BrightnessContrast benchmark is tensor-only"
        )
        return None
    if is_planar and input_kind == "VarShape" and dtype_str == "uchar4":
        state.skip("uchar4 planar ImageBatchVarShape is not supported")
        return None

    dtype_size = get_dtype_size(dtype_str)
    bytes_ = N * H * W * dtype_size
    arg_dtype = (
        cvcuda.Type.F64
        if dtype in (cvcuda.Type.S32, cvcuda.Type.S64, cvcuda.Type.F64)
        else cvcuda.Type.F32
    )
    arg_bytes = 0 if scalar_params else N * 4 * get_dtype_size(arg_dtype)
    if is_fake_planar:
        state.add_global_memory_reads(3 * bytes_ + arg_bytes)
        state.add_global_memory_writes(3 * bytes_)
    else:
        state.add_global_memory_reads(bytes_ + arg_bytes)
        state.add_global_memory_writes(bytes_)

    if scalar_params:
        if layout != "NHWC" or dtype != cvcuda.Type.S64 or num_channels != 4:
            state.skip(
                "Scalar-clamped BrightnessContrast coverage requires NHWC S64 C4 tensors"
            )
            return None
        import cupy as cp

        src = create_tensor(
            (N, H, W, num_channels),
            dtype,
            device_id,
            layout="NHWC",
            fill_mode="checkerboard",
        )
        # Match the C++ finite signed checkerboard; setup stays outside timing.
        with cp.cuda.Device(device_id):
            values = cp.asarray(src.cuda())
            values[...] = cp.where(values == 0, -4096, 4096)
            cp.cuda.get_current_stream().synchronize()
        dst = create_tensor(
            (N, H, W, num_channels), dtype, device_id, layout="NHWC", fill_mode=0
        )
        get_stream = create_stream_cache()

        def run_scalar(launch):
            cvcuda.brightness_contrast_into(
                dst,
                src,
                1.75,
                1.25,
                brightness_shift=-0.5,
                contrast_center=1024.5,
                clamp=True,
                stream=get_stream(launch),
            )

        return run_scalar

    brightness = create_tensor((N,), arg_dtype, device_id, layout="N", fill_mode="lcg")
    contrast = create_tensor((N,), arg_dtype, device_id, layout="N", fill_mode="lcg")
    brightness_shift = create_tensor(
        (N,), arg_dtype, device_id, layout="N", fill_mode="lcg"
    )
    contrast_center = create_tensor(
        (N,), arg_dtype, device_id, layout="N", fill_mode="lcg"
    )

    get_stream = create_stream_cache()

    if is_fake_planar:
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
            cvcuda.brightness_contrast_into(
                inter_dst,
                inter_src,
                brightness,
                contrast,
                brightness_shift=brightness_shift,
                contrast_center=contrast_center,
                stream=stream,
            )
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        return run_fake

    if input_kind == "Tensor":  # Tensor mode
        tshape = (N, num_channels, H, W) if is_planar else (N, H, W, num_channels)
        src = create_tensor(
            tshape,
            dtype,
            device_id,
            layout=layout,
            fill_mode="checkerboard",
        )
        dst = create_tensor(tshape, dtype, device_id, layout=layout, fill_mode=0)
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
        cvcuda.brightness_contrast_into(
            dst,
            src,
            brightness,
            contrast,
            brightness_shift=brightness_shift,
            contrast_center=contrast_center,
            stream=get_stream(launch),
        )

    return run


if __name__ == "__main__":
    run_benchmark("brightnesscontrast", brightnesscontrast)
