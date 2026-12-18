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
import cvcuda_tools as cv_tools
import cvcuda_util as util

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "input_args, kernel_size, sigma, border",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            [3, 3],
            [0.5, 0.5],
            cvcuda.Border.CONSTANT,
        ),
        (
            ((4, 4, 3), np.float32, "HWC"),
            [5, 5],
            [0.8, 0.8],
            cvcuda.Border.REPLICATE,
        ),
        (
            ((3, 88, 13, 3), np.uint16, "NHWC"),
            [7, 7],
            [0.7, 0.7],
            cvcuda.Border.REFLECT,
        ),
        (
            ((2, 16, 23, 3), np.float16, "NHWC"),
            [5, 5],
            [0.8, 0.8],
            cvcuda.Border.CONSTANT,
        ),
        (
            ((3, 4, 4), np.int32, "HWC"),
            [9, 9],
            [0.8, 0.8],
            cvcuda.Border.WRAP,
        ),
        (
            ((1, 2, 3, 4), np.int16, "NHWC"),
            [7, 7],
            [0.6, 0.6],
            cvcuda.Border.REFLECT101,
        ),
    ],
)
def test_op_gaussian(input_args, kernel_size, sigma, border):
    input_data = cvcuda.Tensor(*input_args)
    out = cvcuda.gaussian(input_data, kernel_size, sigma, border)
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    out = cvcuda.Tensor(input_data.shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.gaussian_into(
        src=input_data,
        dst=out,
        kernel_size=kernel_size,
        sigma=sigma,
        border=border,
        stream=stream,
    )
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype


@pytest.mark.parametrize(
    "num_images,img_format,img_size,max_pixel,max_kernel_size,max_sigma,border",
    [
        (
            10,
            cvcuda.Format.RGB8,
            (123, 321),
            256,
            (3, 3),
            (10, 10),
            cvcuda.Border.CONSTANT,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (62, 35),
            1.0,
            (5, 5),
            (4, 4),
            cvcuda.Border.REPLICATE,
        ),
        (
            5,
            cvcuda.Format.RGBf16,
            (48, 27),
            1.0,
            (5, 5),
            (4, 4),
            cvcuda.Border.CONSTANT,
        ),
        (
            1,
            cvcuda.Format.U8,
            (33, 48),
            123,
            (7, 7),
            (3, 5),
            cvcuda.Border.REFLECT,
        ),
        (
            13,
            cvcuda.Format.S16,
            (26, 52),
            1234,
            (9, 9),
            (5, 5),
            cvcuda.Border.WRAP,
        ),
        (
            6,
            cvcuda.Format.S32,
            (77, 42),
            123456,
            (11, 11),
            (3, 3),
            cvcuda.Border.REFLECT101,
        ),
    ],
)
def test_op_gaussianvarshape(
    num_images, img_format, img_size, max_pixel, max_kernel_size, max_sigma, border
):

    input_data = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )

    kernel_size = util.create_tensor(
        (num_images, 2),
        np.int32,
        "NC",
        max_random=max_kernel_size,
        rng=RNG,
        transform_dist=util.dist_odd,
    )

    sigma = util.create_tensor(
        (num_images, 2), np.float64, "NC", max_random=max_kernel_size, rng=RNG
    )

    out = cvcuda.gaussian(
        input_data,
        max_kernel_size,
        kernel_size,
        sigma,
        border,
    )
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == input_data.maxsize

    stream = cvcuda.Stream()
    out = util.clone_image_batch(input_data)
    tmp = cvcuda.gaussian_into(
        src=input_data,
        dst=out,
        max_kernel_size=max_kernel_size,
        kernel_size=kernel_size,
        sigma=sigma,
        border=border,
        stream=stream,
    )
    assert tmp is out
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == input_data.maxsize


def _gaussian_params(dtype, layout, channels):
    return {
        "kernel_size": [3, 3],
        "sigma": [0.5, 0.5],
        "border": cvcuda.Border.CONSTANT,
    }


def _gaussian_varshape_params(dtype, layout, channels):
    return {
        "max_kernel_size": (3, 3),
        "kernel_size": util.to_cvcuda_tensor(
            np.array([[3, 3], [3, 3]], dtype=np.int32), "NC"
        ),
        "sigma": util.to_cvcuda_tensor(
            np.array([[1.0, 1.0], [1.0, 1.0]], dtype=np.float64), "NC"
        ),
        "border": cvcuda.Border.CONSTANT,
    }


globals().update(
    cv_tools.make_op_tests(
        name="gaussian",
        runner_info=[
            ("tensor", cvcuda.gaussian, _gaussian_params),
            ("image_batch", cvcuda.gaussian, _gaussian_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.S32,
            cvcuda.Type.F16,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 3, 4},
    )
)
