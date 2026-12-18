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

import cvcuda

import pytest
import numpy as np

import cvcuda_util as util

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "tensor_params, threshold",
    [
        (((5, 16, 23, 4), np.uint8, "NHWC"), 128.0),
        (((4, 9, 3), np.uint8, "HWC"), 100.0),
        (((3, 88, 13, 1), np.uint16, "NHWC"), 32768.0),
        (((2, 4, 16, 23), np.float32, "NCHW"), 0.5),
        (((3, 8, 8), np.float32, "CHW"), 0.5),
        (((5, 16, 23, 3), np.float16, "NHWC"), 0.5),
        (((5, 16, 23, 3), np.float64, "NHWC"), 0.5),
        (((2, 4, 16, 23), np.float64, "NCHW"), 0.5),
        (((3, 88, 13, 1), np.float16, "NHWC"), 0.5),  # f16 single channel
        (((2, 4, 16, 23), np.float16, "NCHW"), 0.5),  # planar f16
    ],
)
def test_op_solarize(tensor_params, threshold):
    input_data = cvcuda.Tensor(*tensor_params)

    out = cvcuda.solarize(input_data, threshold)
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    out = cvcuda.Tensor(input_data.shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.solarize_into(
        src=input_data, dst=out, threshold=threshold, stream=stream
    )
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype


@pytest.mark.parametrize(
    "num_images, img_format, img_size, max_pixel, threshold",
    [
        (10, cvcuda.Format.RGB8, (123, 321), 256, 128.0),
        (7, cvcuda.Format.RGBf32, (62, 35), 1.0, 0.5),
        (1, cvcuda.Format.U16, (33, 48), 1234, 600.0),
        (4, cvcuda.Format.RGBA8, (26, 52), 256, 100.0),
        (5, cvcuda.Format.RGBf16, (62, 35), 1.0, 0.5),
        (2, cvcuda.Format.F16, (33, 48), 1.0, 0.5),  # f16 single channel
    ],
)
def test_op_solarize_varshape(num_images, img_format, img_size, max_pixel, threshold):
    input_data = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )

    out = cvcuda.solarize(input_data, threshold)
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity
    assert out.uniqueformat == input_data.uniqueformat
    assert out.maxsize == input_data.maxsize

    stream = cvcuda.Stream()
    out = util.clone_image_batch(input_data)
    tmp = cvcuda.solarize_into(
        src=input_data, dst=out, threshold=threshold, stream=stream
    )
    assert tmp is out
    assert len(out) == len(input_data)
    assert out.capacity == input_data.capacity


def test_op_solarize_negative_dtype():
    # int8 is outside the supported dtype set (u8/u16/f16/f32/f64) and must be rejected.
    src = cvcuda.Tensor((1, 16, 16, 3), np.int8, "NHWC")
    with pytest.raises(RuntimeError):
        cvcuda.solarize(src, 0.5)
