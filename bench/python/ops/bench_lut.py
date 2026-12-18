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

"""CV-CUDA LUT operator benchmark - Python equivalent of BenchLUT.cpp."""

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


def _get_string_or_default(state, name, default):
    try:
        return state.get_string(name)
    except Exception:
        return default


def lut(state):
    """LUT operator benchmark matching C++ BenchLUT.cpp"""

    batch_size, height, width = parse_shape(state.get_string("shape"))
    dtype_str = state.get_string("InOutDataType")
    dtype = get_dtype(dtype_str)
    num_channels = get_num_channels(dtype_str)
    layout = _get_string_or_default(state, "layout", "NHWC")
    table_kind = _get_string_or_default(state, "tableKind", "SHARED")
    input_kind = get_input_kind(state.get_string("inputKind"))
    device_id = state.get_device()

    if dtype != cvcuda.Type.U8:
        state.skip("LUT benchmark supports only U8 data")
        return None
    if layout not in ("NHWC", "NCHW", "NCHW_FAKE"):
        state.skip("LUT benchmark supports only NHWC, NCHW, and NCHW_FAKE layouts")
        return None
    is_planar = layout == "NCHW"
    is_fake_planar = layout == "NCHW_FAKE"
    if is_fake_planar and input_kind == "VarShape":
        state.skip("Fake-planar (NCHW_FAKE) LUT benchmark is tensor-only")
        return None
    if table_kind not in ("SHARED", "PER_CHANNEL"):
        state.skip("LUT benchmark supports only SHARED and PER_CHANNEL tables")
        return None

    dtype_size = get_dtype_size(dtype_str)
    bytes_ = batch_size * height * width * dtype_size
    state.add_global_memory_reads((3 if is_fake_planar else 1) * bytes_)
    state.add_global_memory_writes((3 if is_fake_planar else 1) * bytes_)

    get_stream = create_stream_cache()
    table_size = (1 if table_kind == "SHARED" else num_channels) * 256
    table_values = [
        (37 * index + 17 * (index // 256) + 13) & 255 for index in range(table_size)
    ]
    table = create_tensor(
        (table_size,),
        cvcuda.Type.U8,
        device_id,
        layout="N",
        fill_mode=table_values,
        native_allocation=True,
    )

    # Match C++ tensor row padding so both languages exercise the same storage path.
    inter_shape = (batch_size, height, width, num_channels)
    planar_shape = (batch_size, num_channels, height, width)
    if is_fake_planar:
        src = create_tensor(
            planar_shape,
            dtype,
            device_id,
            layout="NCHW",
            fill_mode="lcg",
            native_allocation=True,
        )
        inter_src = create_tensor(
            inter_shape,
            dtype,
            device_id,
            layout="NHWC",
            fill_mode=0,
            native_allocation=True,
        )
        inter_dst = create_tensor(
            inter_shape,
            dtype,
            device_id,
            layout="NHWC",
            fill_mode=0,
            native_allocation=True,
        )
        dst = create_tensor(
            planar_shape,
            dtype,
            device_id,
            layout="NCHW",
            fill_mode=0,
            native_allocation=True,
        )

        def run_fake(launch):
            stream = get_stream(launch)
            cvcuda.reformat_into(inter_src, src, stream=stream)
            cvcuda.lut_into(inter_dst, inter_src, table, stream=stream)
            cvcuda.reformat_into(dst, inter_dst, stream=stream)

        return run_fake

    if input_kind == "Tensor":
        shape = planar_shape if is_planar else inter_shape
        src = create_tensor(
            shape,
            dtype,
            device_id,
            layout=layout,
            fill_mode="lcg",
            native_allocation=True,
        )
        dst = create_tensor(
            shape, dtype, device_id, layout=layout, fill_mode=0, native_allocation=True
        )
    else:
        img_format = get_format_from_dtype(
            dtype_str, num_channels, planar=is_planar and num_channels > 1
        )
        src = create_image_batch_varshape(
            inter_shape, 0, img_format, dtype, device_id, fill_mode="lcg"
        )
        dst = create_image_batch_varshape(
            inter_shape, 0, img_format, dtype, device_id, fill_mode=0
        )

    def run(launch):
        cvcuda.lut_into(dst, src, table, stream=get_stream(launch))

    return run


if __name__ == "__main__":
    run_benchmark("lut", lut)
