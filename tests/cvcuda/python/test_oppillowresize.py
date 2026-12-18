# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import cvcuda

import pytest
import numpy as np
import cvcuda_util as util
import cvcuda_types as cv_types
import cvcuda_tools as cv_tools
import threading


import cupy

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "input_args,out_shape,interp,fmt",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            (5, 132, 15, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGB8,
        ),
        (
            ((5, 31, 31, 4), np.uint8, "NHWC"),
            (5, 55, 55, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGB8,
        ),
        (
            ((5, 55, 55, 4), np.uint8, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGB8,
        ),
        (
            ((5, 16, 23, 4), np.float32, "NHWC"),
            (5, 132, 15, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 31, 31, 4), np.float32, "NHWC"),
            (5, 55, 55, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 55, 55, 4), np.float32, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 55, 55, 4), np.float32, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.CUBIC,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 55, 55, 4), np.float32, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.LANCZOS,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 55, 55, 4), np.float32, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.HAMMING,
            cvcuda.Format.RGBf32,
        ),
        (
            ((5, 55, 55, 4), np.float32, "NHWC"),
            (5, 31, 31, 4),
            cvcuda.Interp.BOX,
            cvcuda.Format.RGBf32,
        ),
        # Planar (NCHW / CHW) layouts: output keeps the input layout.
        (
            ((5, 3, 16, 23), np.uint8, "NCHW"),
            (5, 3, 132, 15),
            cvcuda.Interp.LINEAR,
            cvcuda.Format.RGB8,
        ),
        (
            ((5, 3, 55, 55), np.uint8, "NCHW"),
            (5, 3, 31, 31),
            cvcuda.Interp.CUBIC,
            cvcuda.Format.RGB8,
        ),
        (
            ((3, 31, 31), np.float32, "CHW"),
            (3, 55, 55),
            cvcuda.Interp.LANCZOS,
            cvcuda.Format.RGBf32,
        ),
        (
            ((4, 40, 30), np.uint8, "CHW"),
            (4, 20, 15),
            cvcuda.Interp.HAMMING,
            cvcuda.Format.RGBA8,
        ),
    ],
)
def test_op_pillowresize(input_args, out_shape, interp, fmt):
    input_data = cvcuda.Tensor(*input_args)

    out = cvcuda.pillowresize(input_data, out_shape, fmt, interp)
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype

    out = cvcuda.Tensor(out_shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.pillowresize_into(out, input_data, fmt, interp)
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    tmp = cvcuda.pillowresize_into(
        src=input_data,
        dst=out,
        format=fmt,
        interp=interp,
        stream=stream,
    )
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype


@pytest.mark.parametrize(
    "nimages, format, max_size, max_pixel, interp",
    [
        (
            5,
            cvcuda.Format.RGB8,
            (16, 23),
            256.0,
            cvcuda.Interp.LINEAR,
        ),
        (
            4,
            cvcuda.Format.RGB8,
            (14, 14),
            256.0,
            cvcuda.Interp.LINEAR,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (10, 15),
            256.0,
            cvcuda.Interp.LINEAR,
        ),
    ],
)
def test_op_pillowresizevarshape(
    nimages,
    format,
    max_size,
    max_pixel,
    interp,
):

    input_data = util.create_image_batch(
        nimages, format, max_size=max_size, max_random=max_pixel, rng=RNG
    )

    base_output = util.create_image_batch(
        nimages, format, max_size=max_size, max_random=max_pixel, rng=RNG
    )

    sizes = []
    for image in base_output:
        sizes.append([image.width, image.height])

    out = cvcuda.pillowresize(input_data, sizes)
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == base_output.maxsize

    out = cvcuda.pillowresize(
        input_data,
        sizes,
        interp,
    )
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == base_output.maxsize

    stream = cvcuda.Stream()

    tmp = cvcuda.pillowresize_into(
        src=input_data,
        dst=base_output,
        interp=interp,
        stream=stream,
    )
    assert tmp is base_output
    assert len(base_output) == len(input_data)
    assert base_output.capacity == input_data.capacity
    assert base_output.uniqueformat == input_data.uniqueformat
    assert base_output.maxsize == out.maxsize


def test_op_pillowresize_reused_from_cache():
    fmt = cvcuda.Format.RGBA8
    src = [
        cvcuda.Tensor((3, 51, 15, 4), np.uint8, "NHWC"),
        util.create_image_batch(2, fmt, max_size=(12, 35), rng=RNG),
    ]
    dst = [
        cvcuda.Tensor((3, 13, 31, 4), np.uint8, "NHWC"),
        cvcuda.Tensor((3, 46, 33, 4), np.uint8, "NHWC"),
        util.create_image_batch(2, fmt, max_size=(47, 32), rng=RNG),
    ]

    cvcuda.pillowresize_into(dst[0], src[0], fmt)

    items_in_cache = cvcuda.cache_size()

    cvcuda.pillowresize_into(dst[1], src[0], fmt)
    cvcuda.pillowresize_into(dst[2], src[1])

    assert cvcuda.cache_size() == items_in_cache


def test_op_pillowresize_gpuload():
    src_shape = (5, 1080, 1920, 4)
    dst_shape = (5, 108, 192, 4)
    fmt, dtype, layout = cvcuda.Format.RGBA8, np.uint8, "NHWC"
    src = cvcuda.Tensor(src_shape, dtype, layout)
    dst = cvcuda.Tensor(dst_shape, dtype, layout)

    cuda0 = cupy.asarray(np.zeros(src_shape, dtype=np.int32))
    cuda1 = cupy.asarray(np.zeros(src_shape, dtype=np.int32))

    thread = threading.Thread(
        target=lambda: (
            np.abs(cuda0.get(), out=cuda1.get()),
            np.square(cuda1.get(), out=cuda0.get()),
        )
    )
    thread.start()

    tmp = cvcuda.pillowresize_into(dst, src, fmt, cvcuda.Interp.LANCZOS)
    assert tmp is dst
    assert tmp.layout == layout
    assert tmp.shape == dst_shape
    assert tmp.dtype == dtype

    thread.join()
    assert cuda0.shape == src_shape
    assert cuda1.shape == src_shape


def test_op_pillowresize_user_stream_with_tensor():
    stream = cvcuda.Stream()
    src_shape = (5, 1080, 1920, 4)
    dst_shape = (5, 108, 192, 4)
    fmt, dtype, layout = cvcuda.Format.RGBA8, np.uint8, "NHWC"
    src = cvcuda.Tensor(src_shape, dtype, layout)

    with stream:
        dst = cvcuda.pillowresize(src, dst_shape, fmt, cvcuda.Interp.BOX)
        assert dst.layout == layout
        assert dst.shape == dst_shape
        assert dst.dtype == dtype


@pytest.mark.parametrize(
    "batch_size",
    [
        3,
        4,
    ],
)
def test_op_pillowresize_user_stream_with_image_batch(batch_size):
    stream = cvcuda.Stream()
    src_shape = (batch_size, 1080, 1920, 4)
    dst_shape = (batch_size, 108, 192, 4)
    dst_sizes = [(dst_shape[2], dst_shape[1]) for _ in range(dst_shape[0])]
    src = util.create_image_batch(
        src_shape[0],
        cvcuda.Format.RGBA8,
        max_size=(dst_shape[2], dst_shape[1]),
        rng=RNG,
    )

    with stream:
        dst = cvcuda.pillowresize(src, dst_sizes, cvcuda.Interp.BOX)
        assert len(dst) == len(src)
        assert dst.uniqueformat == src.uniqueformat
        assert dst.maxsize == dst_sizes[0]


def _pillowresize_params(dtype, layout, channels):
    return {
        "shape": cv_types.resolve_shape(layout, channels, (10, 20)),
        "format": cv_types.as_cvcuda_format(dtype),
        "interp": cvcuda.Interp.LINEAR,
    }


def _pillowresize_varshape_params(dtype, layout, channels):
    return {
        "sizes": [[10, 20], [10, 20]],
        "interp": cvcuda.Interp.LINEAR,
    }


globals().update(
    cv_tools.make_op_tests(
        name="pillowresize",
        runner_info=[
            ("tensor", cvcuda.pillowresize, _pillowresize_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.S8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.S32,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 2, 3, 4},
        # 2-channel interleaved is supported, but there is no 2-plane planar format.
        exclude_dlc=[(None, "NCHW", 2), (None, "CHW", 2)],
    )
)


globals().update(
    cv_tools.make_op_tests(
        name="pillowresize_varshape",
        runner_info=[
            ("image_batch", cvcuda.pillowresize, _pillowresize_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC"},
        supported_channels={1, 2, 3, 4},
    )
)
