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
import cupy

RNG = np.random.default_rng(0)


@pytest.mark.parametrize(
    "input_args, morphology_type, mask_size, anchor, iteration, border ",
    [
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            cvcuda.MorphologyType.ERODE,
            [-1, -1],
            [-1, -1],
            1,
            cvcuda.Border.CONSTANT,
        ),
        (
            ((4, 4, 3), np.float32, "HWC"),
            cvcuda.MorphologyType.DILATE,
            [2, 1],
            [-1, -1],
            1,
            cvcuda.Border.REPLICATE,
        ),
        (
            ((3, 88, 13, 3), np.uint16, "NHWC"),
            cvcuda.MorphologyType.ERODE,
            [2, 2],
            [-1, -1],
            2,
            cvcuda.Border.REFLECT,
        ),
        (
            ((3, 4, 4), np.uint16, "HWC"),
            cvcuda.MorphologyType.DILATE,
            [3, 3],
            [-1, -1],
            1,
            cvcuda.Border.WRAP,
        ),
        (
            ((1, 2, 3, 4), np.uint8, "NHWC"),
            cvcuda.MorphologyType.ERODE,
            [-1, -1],
            [1, 1],
            1,
            cvcuda.Border.REFLECT101,
        ),
        (
            ((1, 2, 3, 4), np.uint8, "NHWC"),
            cvcuda.MorphologyType.ERODE,
            [-1, -1],
            [1, 1],
            5,
            cvcuda.Border.REFLECT101,
        ),
        (
            ((5, 16, 23, 4), np.uint8, "NHWC"),
            cvcuda.MorphologyType.OPEN,
            [-1, -1],
            [-1, -1],
            1,
            cvcuda.Border.CONSTANT,
        ),
        (
            ((4, 4, 3), np.float32, "HWC"),
            cvcuda.MorphologyType.CLOSE,
            [2, 1],
            [-1, -1],
            1,
            cvcuda.Border.REPLICATE,
        ),
        (
            ((3, 88, 13, 3), np.uint16, "NHWC"),
            cvcuda.MorphologyType.OPEN,
            [2, 2],
            [-1, -1],
            2,
            cvcuda.Border.REFLECT,
        ),
        (
            ((3, 4, 4), np.uint16, "HWC"),
            cvcuda.MorphologyType.CLOSE,
            [3, 3],
            [-1, -1],
            1,
            cvcuda.Border.WRAP,
        ),
        (
            ((1, 2, 3, 4), np.uint8, "NHWC"),
            cvcuda.MorphologyType.OPEN,
            [-1, -1],
            [1, 1],
            1,
            cvcuda.Border.REFLECT101,
        ),
    ],
)
def test_op_morphology(
    input_args, morphology_type, mask_size, anchor, iteration, border
):
    input_tensor = cvcuda.Tensor(*input_args)
    workspace = cvcuda.Tensor(*input_args)

    workspace_param = None if iteration in [0, 1] else workspace
    workspace_param = (
        workspace
        if morphology_type in [cvcuda.MorphologyType.OPEN, cvcuda.MorphologyType.CLOSE]
        else workspace_param
    )

    out = cvcuda.morphology(
        input_tensor,
        morphology_type,
        mask_size,
        anchor,
        iteration=iteration,
        border=border,
        workspace=workspace_param,
    )
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype

    stream = cvcuda.Stream()
    out = cvcuda.Tensor(input_tensor.shape, input_tensor.dtype, input_tensor.layout)
    tmp = cvcuda.morphology_into(
        src=input_tensor,
        dst=out,
        morphologyType=morphology_type,
        maskSize=mask_size,
        anchor=anchor,
        iteration=iteration,
        border=border,
        stream=stream,
        workspace=workspace_param,
    )
    assert tmp is out
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype


@pytest.mark.parametrize(
    "num_images, img_format, img_size, max_pixel, \
     morphology_type, max_mask, max_anchor, iteration, border ",
    [
        (
            10,
            cvcuda.Format.RGB8,
            (123, 321),
            256,
            cvcuda.MorphologyType.ERODE,
            3,
            1,
            1,
            cvcuda.Border.CONSTANT,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (62, 35),
            1.0,
            cvcuda.MorphologyType.DILATE,
            4,
            2,
            2,
            cvcuda.Border.REPLICATE,
        ),
        (
            1,
            cvcuda.Format.F32,
            (33, 48),
            1234,
            cvcuda.MorphologyType.DILATE,
            5,
            1,
            3,
            cvcuda.Border.REFLECT,
        ),
        (
            3,
            cvcuda.Format.U8,
            (23, 18),
            123,
            cvcuda.MorphologyType.DILATE,
            5,
            4,
            4,
            cvcuda.Border.WRAP,
        ),
        (
            6,
            cvcuda.Format.F32,
            (77, 42),
            123456,
            cvcuda.MorphologyType.ERODE,
            6,
            3,
            1,
            cvcuda.Border.REFLECT101,
        ),
        (
            2,
            cvcuda.Format.RGB8,
            (100, 200),
            256,
            cvcuda.MorphologyType.OPEN,
            3,
            1,
            1,
            cvcuda.Border.CONSTANT,
        ),
        (
            5,
            cvcuda.Format.RGBf32,
            (60, 30),
            1.0,
            cvcuda.MorphologyType.OPEN,
            4,
            2,
            2,
            cvcuda.Border.REPLICATE,
        ),
        (
            1,
            cvcuda.Format.F32,
            (33, 48),
            1234,
            cvcuda.MorphologyType.OPEN,
            5,
            1,
            3,
            cvcuda.Border.REFLECT,
        ),
        # New test cases for CLOSE
        (
            3,
            cvcuda.Format.U8,
            (20, 10),
            123,
            cvcuda.MorphologyType.CLOSE,
            5,
            4,
            4,
            cvcuda.Border.WRAP,
        ),
        (
            6,
            cvcuda.Format.F32,
            (70, 40),
            123456,
            cvcuda.MorphologyType.CLOSE,
            6,
            3,
            1,
            cvcuda.Border.REFLECT101,
        ),
        (
            4,
            cvcuda.Format.RGB8,
            (80, 40),
            256,
            cvcuda.MorphologyType.CLOSE,
            3,
            1,
            1,
            cvcuda.Border.CONSTANT,
        ),
        (
            7,
            cvcuda.Format.RGBf32,
            (70, 35),
            1.0,
            cvcuda.MorphologyType.CLOSE,
            4,
            2,
            2,
            cvcuda.Border.REPLICATE,
        ),
    ],
)
def test_op_morphology_varshape(
    num_images,
    img_format,
    img_size,
    max_pixel,
    morphology_type,
    max_mask,
    max_anchor,
    iteration,
    border,
):

    unused_input = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )

    workspace = input_tensor = util.create_image_batch(
        num_images, img_format, size=img_size, max_random=max_pixel, rng=RNG
    )
    del unused_input

    masks = util.create_tensor(
        (num_images, 2), np.int32, "NC", max_random=max_mask, rng=RNG
    )

    anchors = util.create_tensor(
        (num_images, 2), np.int32, "NC", max_random=max_anchor, rng=RNG
    )

    workspace_param = None if iteration in [0, 1] else workspace
    workspace_param = (
        workspace
        if morphology_type in [cvcuda.MorphologyType.OPEN, cvcuda.MorphologyType.CLOSE]
        else workspace_param
    )

    out = cvcuda.morphology(
        input_tensor,
        morphology_type,
        masks,
        anchors,
        iteration=iteration,
        border=border,
        workspace=workspace_param,
    )

    assert len(out) == len(input_tensor)
    assert out.capacity == input_tensor.capacity
    assert out.uniqueformat == input_tensor.uniqueformat
    assert out.maxsize == input_tensor.maxsize

    stream = cvcuda.Stream()

    out = util.clone_image_batch(input_tensor)
    tmp = cvcuda.morphology_into(
        src=input_tensor,
        dst=out,
        morphologyType=morphology_type,
        masks=masks,
        anchors=anchors,
        iteration=iteration,
        border=border,
        stream=stream,
        workspace=workspace_param,
    )
    assert tmp is out
    assert len(out) == len(input_tensor)
    assert out.capacity == input_tensor.capacity
    assert out.uniqueformat == input_tensor.uniqueformat
    assert out.maxsize == input_tensor.maxsize


def test_op_morphology_input_output():
    width = 3
    height = 3
    number = 3

    # Create a tensor filled with zeros
    source_host = np.zeros((number, height, width, 1), dtype=np.uint8)

    # Set the middle pixel of each image to 1
    source_host[:, 1, 1, :] = 1

    # Now copy to device
    source = cupy.asarray(source_host)

    image = source.copy()

    image = cvcuda.as_tensor(image, "NHWC")

    workspace = cvcuda.Tensor(image.shape, image.dtype, image.layout)

    out_dilate = cvcuda.morphology(
        image, cvcuda.MorphologyType.DILATE, [4, 4], [-1, -1]
    )
    out_erode = cvcuda.morphology(image, cvcuda.MorphologyType.ERODE, [4, 4], [-1, -1])

    out_open = cvcuda.morphology(
        image, cvcuda.MorphologyType.OPEN, [4, 4], [-1, -1], workspace=workspace
    )
    out_close = cvcuda.morphology(
        image, cvcuda.MorphologyType.CLOSE, [4, 4], [-1, -1], workspace=workspace
    )

    out_dilate = cupy.asarray(out_dilate.cuda())
    out_erode = cupy.asarray(out_erode.cuda())
    out_open = cupy.asarray(out_open.cuda())
    out_close = cupy.asarray(out_close.cuda())

    expected_dilate = cupy.asarray(np.ones((number, height, width, 1), dtype=np.uint8))
    expected_erode = cupy.asarray(np.zeros((number, height, width, 1), dtype=np.uint8))
    expected_open = cupy.asarray(np.zeros((number, height, width, 1), dtype=np.uint8))
    expected_close = cupy.asarray(np.ones((number, height, width, 1), dtype=np.uint8))

    assert np.all(out_dilate.get() == expected_dilate.get())
    assert np.all(out_erode.get() == expected_erode.get())
    assert np.all(out_open.get() == expected_open.get())
    assert np.all(out_close.get() == expected_close.get())


def _morphology_params(dtype, layout, channels):
    return {
        "morphologyType": cvcuda.MorphologyType.ERODE,
        "maskSize": [-1, -1],
        "anchor": [-1, -1],
    }


def _morphology_varshape_params(dtype, layout, channels):
    return {
        "morphologyType": cvcuda.MorphologyType.ERODE,
        "masks": util.to_cvcuda_tensor(
            np.array([[3, 3], [3, 3]], dtype=np.int32), "NC"
        ),
        "anchors": util.to_cvcuda_tensor(
            np.array([[-1, -1], [-1, -1]], dtype=np.int32), "NC"
        ),
    }


globals().update(
    cv_tools.make_op_tests(
        name="morphology",
        runner_info=[
            ("tensor", cvcuda.morphology, _morphology_params),
            ("image_batch", cvcuda.morphology, _morphology_varshape_params),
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
    )
)
