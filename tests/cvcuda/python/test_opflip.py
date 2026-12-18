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
import cvcuda_tools as cv_tools

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "tensor_params, flip_code",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            0,
        ),
        (
            ((4, 4, 3), np.float32, "HWC"),
            1,
        ),
        (
            ((3, 88, 13, 3), np.uint16, "NHWC"),
            -1,
        ),
        (
            ((3, 4, 4), np.int32, "HWC"),
            1,
        ),
        (
            ((1, 2, 3, 4), np.uint16, "NHWC"),
            0,
        ),
        (
            ((2, 15, 21, 3), np.float16, "NHWC"),
            -1,
        ),
    ],
)
def test_op_flip(tensor_params, flip_code):
    input_data = cvcuda.Tensor(*tensor_params)

    out = cvcuda.flip(input_data, flip_code)
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    out = cvcuda.Tensor(input_data.shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.flip_into(
        src=input_data,
        dst=out,
        flipCode=flip_code,
        stream=stream,
    )
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype


@pytest.mark.parametrize(
    "num_images, img_format, img_size, max_pixel, flip_code",
    [
        (
            10,
            cvcuda.Format.RGB8,
            (123, 321),
            256,
            1,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (62, 35),
            1.0,
            1,
        ),
        (
            1,
            cvcuda.Format.U16,
            (33, 48),
            1234,
            1,
        ),
        (
            13,
            cvcuda.Format.U16,
            (26, 52),
            1234,
            1,
        ),
        (
            6,
            cvcuda.Format.S32,
            (77, 42),
            123456,
            1,
        ),
        (
            5,
            cvcuda.Format.RGBf16,
            (41, 27),
            1.0,
            1,
        ),
    ],
)
def test_op_flipvarshape(num_images, img_format, img_size, max_pixel, flip_code):

    input_data = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )

    flip_codes = util.create_tensor(
        (num_images, 1), np.int32, "NC", max_random=flip_code, rng=RNG
    )

    out = cvcuda.flip(input_data, flip_codes)
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == input_data.maxsize

    stream = cvcuda.Stream()
    out = util.clone_image_batch(input_data)
    tmp = cvcuda.flip_into(
        src=input_data,
        dst=out,
        flipCode=flip_codes,
        stream=stream,
    )
    assert tmp is out
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == input_data.maxsize


def _flip_params(dtype, layout, channels):
    return {"flipCode": 0}


def _flip_varshape_params(dtype, layout, channels):
    return {"flipCode": util.to_cvcuda_tensor(np.array([0, 0], dtype=np.int32), "N")}


# Tensor and varshape flip do not share the same dtype contract: the tensor path
# rejects S16, while the varshape path still supports it via flip_or_copy_var_shape.
globals().update(
    cv_tools.make_op_tests(
        name="flip_tensor",
        runner_info=[
            ("tensor", cvcuda.flip, _flip_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.F16,
            cvcuda.Type.S32,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 3, 4},
    )
)

globals().update(
    cv_tools.make_op_tests(
        name="flip_varshape",
        runner_info=[
            ("image_batch", cvcuda.flip, _flip_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.F16,
            cvcuda.Type.S32,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 3, 4},
    )
)
