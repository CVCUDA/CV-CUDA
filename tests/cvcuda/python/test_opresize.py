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
import cvcuda_types as cv_types
import cvcuda_util as util
import cvcuda_tools as cv_tools
import threading
import queue


import cupy

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "input_args,out_shape,interp",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            (5, 132, 15, 4),
            cvcuda.Interp.LINEAR,
        ),
        (
            ((16, 23, 4), np.uint8, "HWC"),
            (132, 15, 4),
            cvcuda.Interp.CUBIC,
        ),
        (((37, 19, 1), np.uint8, "HWC"), (113, 47, 1), None),
        (((37, 19, 3), np.uint8, "HWC"), (113, 47, 3), cvcuda.Interp.NEAREST),
        (((37, 19, 1), np.single, "HWC"), (113, 47, 1), None),
        (((37, 19, 3), np.single, "HWC"), (113, 47, 3), None),
        (((37, 19, 3), np.float16, "HWC"), (113, 47, 3), cvcuda.Interp.LINEAR),
        # Planar (NCHW/CHW) layouts.
        (
            ((5, 3, 16, 23), np.uint8, "NCHW"),
            (5, 3, 132, 15),
            cvcuda.Interp.LINEAR,
        ),
        (((4, 16, 23), np.uint8, "CHW"), (4, 132, 15), cvcuda.Interp.CUBIC),
        (((3, 37, 19), np.single, "CHW"), (3, 113, 47), cvcuda.Interp.NEAREST),
        # NEAREST_FLOOR, interleaved and planar, upscale and downscale.
        (
            ((37, 19, 3), np.uint8, "HWC"),
            (113, 47, 3),
            cvcuda.Interp.NEAREST_FLOOR,
        ),
        (
            ((113, 47, 3), np.uint8, "HWC"),
            (37, 19, 3),
            cvcuda.Interp.NEAREST_FLOOR,
        ),
        (
            ((3, 37, 19), np.single, "CHW"),
            (3, 113, 47),
            cvcuda.Interp.NEAREST_FLOOR,
        ),
    ],
)
def test_op_resize(input_args, out_shape, interp):
    input_data = cvcuda.Tensor(*input_args)

    if interp is None:
        out = cvcuda.resize(input_data, out_shape)
    else:
        out = cvcuda.resize(input_data, out_shape, interp)
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype

    out = cvcuda.Tensor(out_shape, input_data.dtype, input_data.layout)
    if interp is None:
        tmp = cvcuda.resize_into(out, input_data)
    else:
        tmp = cvcuda.resize_into(out, input_data, interp)
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    if interp is None:
        out = cvcuda.resize(src=input_data, shape=out_shape, stream=stream)
    else:
        out = cvcuda.resize(
            src=input_data, shape=out_shape, interp=interp, stream=stream
        )
    stream.sync()
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype

    if interp is None:
        tmp = cvcuda.resize_into(src=input_data, dst=out, stream=stream)
    else:
        tmp = cvcuda.resize_into(src=input_data, dst=out, interp=interp, stream=stream)
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == out_shape
    assert out.dtype == input_data.dtype


@pytest.mark.parametrize(
    "in_shape,out_shape,data_type,interp",
    [
        ((5, 720, 406, 3), (5, 360, 203, 3), np.uint8, cvcuda.Interp.NEAREST),  # noqa
        ((5, 720, 406, 3), (5, 360, 203, 3), np.uint8, cvcuda.Interp.LINEAR),  # noqa
        ((5, 720, 406, 3), (5, 360, 203, 3), np.uint8, cvcuda.Interp.CUBIC),  # noqa
        ((3, 23, 23, 4), (3, 42, 42, 4), np.uint8, cvcuda.Interp.LINEAR),  # noqa
        ((3, 23, 53, 1), (3, 132, 23, 1), np.uint8, cvcuda.Interp.LINEAR),  # noqa
        ((3, 23, 53, 1), (3, 132, 23, 1), np.float32, cvcuda.Interp.LINEAR),  # noqa
        ((1, 37, 19, 1), (1, 113, 47, 1), np.uint8, cvcuda.Interp.LINEAR),  # noqa
        ((1, 37, 19, 3), (1, 113, 47, 3), np.uint8, cvcuda.Interp.NEAREST),  # noqa
        ((1, 37, 19, 1), (1, 113, 47, 1), np.float32, cvcuda.Interp.LINEAR),  # noqa
        ((1, 37, 19, 3), (1, 113, 47, 3), np.float32, cvcuda.Interp.LINEAR),  # noqa
        ((1, 37, 19, 3), (1, 113, 47, 3), np.float16, cvcuda.Interp.LINEAR),  # noqa
    ],
)
def test_op_resize_packed_cuda_tensor(in_shape, out_shape, data_type, interp):
    stream = cvcuda.Stream()

    input_tensor = cupy.asarray(np.empty(in_shape, dtype=data_type))
    output_tensor = cupy.asarray(np.empty(out_shape, dtype=data_type))

    src = cvcuda.as_tensor(input_tensor, "NHWC")
    dst = cvcuda.as_tensor(output_tensor, "NHWC")
    tmp = cvcuda.resize_into(dst, src, interp, stream=stream)
    stream.sync()

    assert tmp is dst
    assert dst.layout == src.layout
    assert dst.shape == out_shape
    assert dst.dtype == src.dtype


@pytest.mark.parametrize(
    "in_size, out_size, interp",
    [((123, 321), (321, 123), cvcuda.Interp.LINEAR), ((123, 321), (321, 123), None)],
)
def test_op_resizevarshape(in_size, out_size, interp):

    RNG = np.random.default_rng(0)

    input_data = util.create_image_batch(
        10, cvcuda.Format.RGBA8, size=in_size, max_random=256, rng=RNG
    )

    base_output = util.create_image_batch(
        10, cvcuda.Format.RGBA8, size=out_size, max_random=256, rng=RNG
    )

    sizes = []
    for image in base_output:
        sizes.append([image.width, image.height])

    if interp is None:
        out = cvcuda.resize(input_data, sizes)
    else:
        out = cvcuda.resize(src=input_data, sizes=sizes, interp=interp)

    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == out_size

    stream = cvcuda.Stream()
    if interp is None:
        tmp = cvcuda.resize_into(src=input_data, dst=base_output, stream=stream)
    else:
        tmp = cvcuda.resize_into(
            src=input_data, dst=base_output, interp=interp, stream=stream
        )
    assert tmp is base_output
    assert len(base_output) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == out_size


def test_op_resize_multithread():
    src_dtype, src_layout = np.uint8, "NHWC"
    src_shape = (2, 720, 1280, 3)
    dst_shape = (2, 72, 128, 3)
    dst_queue = queue.Queue()
    num_threads = 16
    threads = []

    def thread_run(dst_queue, src, dst_shape):

        dst = cvcuda.resize(src, dst_shape)
        dst_queue.put(dst)

    for i in range(num_threads):
        src = cvcuda.Tensor(
            (src_shape[0], src_shape[1] + i, src_shape[2] + i, src_shape[3]),
            src_dtype,
            src_layout,
        )
        thread = threading.Thread(target=thread_run, args=(dst_queue, src, dst_shape))
        thread.start()
        threads.append(thread)

    for thread in threads:
        thread.join()

    while not dst_queue.empty():
        dst = dst_queue.get()
        assert dst.layout == src_layout
        assert dst.dtype == src_dtype
        assert dst.shape == dst_shape


def test_op_resize_user_stream_with_tensor():
    stream = cvcuda.Stream()
    src_shape = (5, 1080, 1920, 4)
    dst_shape = (5, 108, 192, 4)
    dtype, layout = np.uint8, "NHWC"
    src = cvcuda.Tensor(src_shape, dtype, layout)

    with stream:
        dst = cvcuda.resize(src, dst_shape, cvcuda.Interp.NEAREST)
        assert dst.layout == layout
        assert dst.shape == dst_shape
        assert dst.dtype == dtype


@pytest.mark.parametrize("batch_size", [5])
def test_op_resize_user_stream_with_image_batch(batch_size):
    stream = cvcuda.Stream()
    src_shape = (batch_size, 1080, 1920, 4)
    dst_shape = (batch_size, 108, 192, 4)
    dst_sizes = [(dst_shape[2], dst_shape[1]) for _ in range(src_shape[0])]
    src = util.create_image_batch(
        src_shape[0],
        cvcuda.Format.RGBA8,
        max_size=(dst_shape[2], dst_shape[1]),
        rng=RNG,
    )

    with stream:
        dst = cvcuda.resize(src, dst_sizes, cvcuda.Interp.NEAREST)
        assert len(dst) == len(src)
        assert dst.uniqueformat == src.uniqueformat
        assert dst.maxsize == dst_sizes[0]


def _resize_params(dtype, layout, channels):
    return {
        "shape": cv_types.resolve_shape(layout, channels, (10, 20)),
        "interp": cvcuda.Interp.LINEAR,
    }


def _resize_varshape_params(dtype, layout, channels):
    return {
        "sizes": [[10, 20], [10, 20]],
        "interp": cvcuda.Interp.LINEAR,
    }


def test_op_resize_nearest_floor_sampling_rule():
    """NEAREST samples the destination pixel's center; NEAREST_FLOOR drops the offset."""
    src_w, src_h, dst_w = 320, 1, 299
    # A horizontal ramp makes the selected source column readable straight off the output.
    ramp = np.arange(src_w, dtype=np.uint8).reshape(src_h, src_w, 1)
    src = cvcuda.as_tensor(cupy.asarray(ramp), layout="HWC")

    got_nearest = cupy.asnumpy(
        cupy.asarray(
            cvcuda.resize(src, (src_h, dst_w, 1), cvcuda.Interp.NEAREST).cuda()
        )
    ).ravel()
    got_floor = cupy.asnumpy(
        cupy.asarray(
            cvcuda.resize(src, (src_h, dst_w, 1), cvcuda.Interp.NEAREST_FLOOR).cuda()
        )
    ).ravel()

    scale = np.float32(src_w) / dst_w
    x = np.arange(dst_w, dtype=np.float32)
    expect_nearest = np.minimum(np.floor((x + 0.5) * scale), src_w - 1).astype(np.uint8)
    expect_floor = np.minimum(np.floor(x * scale), src_w - 1).astype(np.uint8)

    np.testing.assert_array_equal(got_nearest, expect_nearest)
    np.testing.assert_array_equal(got_floor, expect_floor)
    assert not np.array_equal(got_nearest, got_floor)


def test_op_resize_nearest_floor_rejected_by_other_operators():
    """NEAREST_FLOOR is Resize-only; operators validating against an allowlist reject it."""
    src = cvcuda.Tensor((32, 24, 4), cvcuda.Type.U8, "HWC")
    with pytest.raises(Exception):
        cvcuda.rotate(src, 90.0, [0.0, 0.0], cvcuda.Interp.NEAREST_FLOOR)


globals().update(
    cv_tools.make_op_tests(
        name="resize",
        runner_info=[
            ("tensor", cvcuda.resize, _resize_params),
            ("image_batch", cvcuda.resize, _resize_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.F16,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 3, 4},
    )
)
