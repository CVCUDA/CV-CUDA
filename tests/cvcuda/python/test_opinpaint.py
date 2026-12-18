# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

from random import randint

import cvcuda
import pytest
import cvcuda_tools as cv_tools
import cvcuda_types as cv_types


@pytest.mark.parametrize(
    "input_args, mask_args, inpaint_radius",
    [
        (
            ((1, 460, 640, 3), cvcuda.Type.U8, "NHWC"),
            ((1, 460, 640, 1), cvcuda.Type.U8, "NHWC"),
            5.0,
        ),
        (
            ((5, 640, 460, 3), cvcuda.Type.S32, "NHWC"),
            ((5, 640, 460, 1), cvcuda.Type.U8, "NHWC"),
            5.0,
        ),
        (
            ((4, 1920, 1080, 3), cvcuda.Type.F32, "NHWC"),
            ((4, 1920, 1080, 1), cvcuda.Type.U8, "NHWC"),
            5.0,
        ),
    ],
)
def test_op_inpaint(input_args, mask_args, inpaint_radius):
    input_tensor = cvcuda.Tensor(*input_args)
    mask = cvcuda.Tensor(*mask_args)

    out = cvcuda.inpaint(input_tensor, mask, inpaint_radius)
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype

    out = cvcuda.Tensor(input_tensor.shape, input_tensor.dtype, input_tensor.layout)
    tmp = cvcuda.inpaint_into(out, input_tensor, mask, inpaint_radius)
    assert tmp is out

    stream = cvcuda.Stream()
    out = cvcuda.inpaint(
        src=input_tensor,
        masks=mask,
        inpaintRadius=inpaint_radius,
        stream=stream,
    )
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == input_tensor.dtype

    tmp = cvcuda.inpaint_into(
        src=input_tensor,
        dst=out,
        masks=mask,
        inpaintRadius=inpaint_radius,
        stream=stream,
    )
    assert tmp is out


@pytest.mark.parametrize(
    "num_images, format, min_size, max_size, inpaint_radius",
    [
        (
            1,
            cvcuda.Format.RGB8,
            (460, 640),
            (480, 720),
            5.0,
        ),
        (
            5,
            cvcuda.Format.S32,
            (640, 460),
            (720, 480),
            5.0,
        ),
        (
            4,
            cvcuda.Format.RGBf32,
            (1920, 1080),
            (1920, 1080),
            5.0,
        ),
    ],
)
def test_op_inpaint_varshape(num_images, format, min_size, max_size, inpaint_radius):

    input_batch = cvcuda.ImageBatchVarShape(num_images)
    masks = cvcuda.ImageBatchVarShape(num_images)
    output = cvcuda.ImageBatchVarShape(num_images)
    for _ in range(num_images):
        w = randint(min_size[0], max_size[0])  # NOSONAR(S2245) test data only.
        h = randint(min_size[1], max_size[1])  # NOSONAR(S2245) test data only.
        img_in = cvcuda.Image([w, h], format)
        input_batch.pushback(img_in)
        mask = cvcuda.Image([w, h], cvcuda.Format.U8)
        masks.pushback(mask)
        img_out = cvcuda.Image([w, h], format)
        output.pushback(img_out)

    tmp = cvcuda.inpaint(input_batch, masks, inpaint_radius)
    assert tmp.uniqueformat is not None
    assert tmp.uniqueformat == output.uniqueformat
    for res, ref in zip(tmp, output):
        assert res.size == ref.size
        assert res.format == ref.format

    tmp = cvcuda.inpaint_into(output, input_batch, masks, inpaint_radius)
    assert tmp is output

    stream = cvcuda.Stream()
    tmp = cvcuda.inpaint(
        src=input_batch,
        masks=masks,
        inpaintRadius=inpaint_radius,
        stream=stream,
    )
    assert tmp.uniqueformat is not None
    assert tmp.uniqueformat == output.uniqueformat
    for res, ref in zip(tmp, output):
        assert res.size == ref.size
        assert res.format == ref.format

    tmp = cvcuda.inpaint_into(
        src=input_batch,
        dst=output,
        masks=masks,
        inpaintRadius=inpaint_radius,
        stream=stream,
    )
    assert tmp is output


def _inpaint_params(dtype, layout, channels):
    mask_shape = cv_types.resolve_shape(layout, 1)
    return {
        "masks": cvcuda.Tensor(mask_shape, cvcuda.Type.U8, layout),
        "inpaintRadius": 5.0,
    }


def _inpaint_varshape(src: cvcuda.ImageBatchVarShape):
    num_images = len(src)
    masks = cvcuda.ImageBatchVarShape(num_images)
    for img in src:
        mask = cvcuda.Image(img.size, cvcuda.Format.U8)
        masks.pushback(mask)
    return cvcuda.inpaint(src, masks, inpaintRadius=5.0)


globals().update(
    cv_tools.make_op_tests(
        name="inpaint",
        runner_info=[
            ("tensor", cvcuda.inpaint, _inpaint_params),
            ("image_batch", _inpaint_varshape, None),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={cvcuda.Type.U8, cvcuda.Type.S32, cvcuda.Type.F32},
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 2, 3, 4},
        exclude_dlc=[(None, "NCHW", 2), (None, "CHW", 2)],
    )
)
