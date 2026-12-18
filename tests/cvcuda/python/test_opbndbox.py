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

import cvcuda

import pytest
import numpy as np
import cvcuda_tools as cv_tools


@pytest.mark.parametrize(
    "inputp, bndboxes",
    [
        (
            ((3, 224, 224, 4), np.uint8, "NHWC"),
            cvcuda.BndBoxesI(
                boxes=[
                    [
                        cvcuda.BndBoxI(
                            box=(10, 10, 5, 5),
                            thickness=2,
                            borderColor=(255, 255, 0),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(20, 10, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(30, 10, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                    ],
                    [
                        cvcuda.BndBoxI(
                            box=(10, 20, 5, 5),
                            thickness=2,
                            borderColor=(255, 255, 0),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(20, 20, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(30, 20, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                    ],
                    [
                        cvcuda.BndBoxI(
                            box=(10, 20, 5, 5),
                            thickness=2,
                            borderColor=(255, 255, 0),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(20, 20, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                        cvcuda.BndBoxI(
                            box=(30, 20, 5, 5),
                            thickness=3,
                            borderColor=(0, 255, 255),
                            fillColor=(0, 128, 255, 128),
                        ),
                    ],
                ],
            ),
        ),
    ],
)
def test_op_bndbox(inputp, bndboxes):
    input_data = cvcuda.Tensor(*inputp)

    out = cvcuda.bndbox(input_data, bndboxes)
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    out = cvcuda.Tensor(input_data.shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.bndbox_into(out, input_data, bndboxes)
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    stream = cvcuda.Stream()
    out = cvcuda.bndbox(src=input_data, bboxes=bndboxes, stream=stream)
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype

    out = cvcuda.Tensor(input_data.shape, input_data.dtype, input_data.layout)
    tmp = cvcuda.bndbox_into(dst=out, src=input_data, bboxes=bndboxes, stream=stream)
    assert tmp is out
    assert out.layout == input_data.layout
    assert out.shape == input_data.shape
    assert out.dtype == input_data.dtype


def _bndbox_params(dtype, layout, channels):
    boxes = cvcuda.BndBoxesI(
        boxes=[
            [
                cvcuda.BndBoxI(
                    box=(5, 5, 3, 3),
                    thickness=1,
                    borderColor=(255, 255, 0),
                    fillColor=(0, 128, 255, 128),
                ),
            ],
        ]
    )
    return {"bboxes": boxes}


globals().update(
    cv_tools.make_op_tests(
        name="bndbox",
        runner_info=[("tensor", cvcuda.bndbox, _bndbox_params)],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={cvcuda.Type.U8},
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={3, 4},
    )
)
