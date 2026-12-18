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
    "input_args, ksize, scale, border",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            3,
            1.0,
            cvcuda.Border.CONSTANT,
        ),
        (
            ((4, 4, 3), np.float32, "HWC"),
            1,
            0.8,
            cvcuda.Border.REPLICATE,
        ),
        (
            ((3, 88, 13, 3), np.uint16, "NHWC"),
            3,
            1.7,
            cvcuda.Border.REFLECT,
        ),
        (
            ((3, 4, 4), np.uint16, "HWC"),
            1,
            0.5,
            cvcuda.Border.WRAP,
        ),
        (
            ((1, 2, 3, 4), np.uint8, "NHWC"),
            3,
            1.6,
            cvcuda.Border.REFLECT101,
        ),
    ],
)
def test_op_laplacian(input_args, ksize, scale, border):
    input_tensor = cvcuda.Tensor(*input_args)
    out = cvcuda.laplacian(input_tensor, ksize, scale, border)
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype

    stream = cvcuda.Stream()
    out = cvcuda.Tensor(input_tensor.shape, input_tensor.dtype, input_tensor.layout)
    tmp = cvcuda.laplacian_into(
        src=input_tensor,
        dst=out,
        ksize=ksize,
        scale=scale,
        border=border,
        stream=stream,
    )
    assert tmp is out
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype


@pytest.mark.parametrize(
    "num_images, img_format, img_size, max_pixel, max_ksize, max_scale, border",
    [
        (
            10,
            cvcuda.Format.RGB8,
            (123, 321),
            256,
            3,
            3.0,
            cvcuda.Border.CONSTANT,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (62, 35),
            1.0,
            1,
            2.0,
            cvcuda.Border.REPLICATE,
        ),
        (
            1,
            cvcuda.Format.F32,
            (33, 48),
            1234,
            3,
            1.5,
            cvcuda.Border.REFLECT,
        ),
        (
            1,
            cvcuda.Format.U8,
            (23, 18),
            123,
            1,
            1.23,
            cvcuda.Border.WRAP,
        ),
        (
            6,
            cvcuda.Format.F32,
            (77, 42),
            123456,
            3,
            3.21,
            cvcuda.Border.REFLECT101,
        ),
    ],
)
def test_op_laplacianvarshape(
    num_images, img_format, img_size, max_pixel, max_ksize, max_scale, border
):

    input_batch = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )

    ksize = util.create_tensor(
        (num_images,),
        np.int32,
        "N",
        max_random=max_ksize,
        rng=RNG,
        transform_dist=util.dist_odd,
    )

    scale = cvcuda.Tensor(
        (num_images,),
        np.float32,
        "N",
    )

    out = cvcuda.laplacian(
        input_batch,
        ksize,
        scale,
        border,
    )
    assert len(out) == len(input_batch)
    assert out.capacity == input_batch.capacity
    assert out.uniqueformat == input_batch.uniqueformat
    assert out.maxsize == input_batch.maxsize

    stream = cvcuda.Stream()
    out = util.clone_image_batch(input_batch)
    tmp = cvcuda.laplacian_into(
        src=input_batch,
        dst=out,
        ksize=ksize,
        scale=scale,
        border=border,
        stream=stream,
    )
    assert tmp is out
    assert len(out) == len(input_batch)
    assert out.capacity == input_batch.capacity
    assert out.uniqueformat == input_batch.uniqueformat
    assert out.maxsize == input_batch.maxsize


def _laplacian_params(dtype, layout, channels):
    return {
        "ksize": 3,
        "scale": 1.0,
        "border": cvcuda.Border.CONSTANT,
    }


def _laplacian_varshape_params(dtype, layout, channels):
    return {
        "ksize": util.to_cvcuda_tensor(np.array([1, 1], dtype=np.int32), "N"),
        "scale": util.to_cvcuda_tensor(np.array([1.0, 1.0], dtype=np.float32), "N"),
        "border": cvcuda.Border.CONSTANT,
    }


globals().update(
    cv_tools.make_op_tests(
        name="laplacian",
        runner_info=[
            ("tensor", cvcuda.laplacian, _laplacian_params),
            ("image_batch", cvcuda.laplacian, _laplacian_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.U16,
            cvcuda.Type.F16,
            cvcuda.Type.F32,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 3, 4},
        exclude_dlc=[(None, "NCHW", 2), (None, "CHW", 2)],
    )
)
