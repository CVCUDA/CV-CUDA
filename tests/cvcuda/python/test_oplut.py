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
import cupy
import cvcuda_util as util


def _lut_gold(source, table, layout):
    if table.size == 256:
        return table[source]
    axis = layout.index("C")
    tables = table.reshape(-1, 256)
    return np.stack(
        [
            tables[channel, np.take(source, channel, axis=axis)]
            for channel in range(source.shape[axis])
        ],
        axis=axis,
    )


@pytest.mark.parametrize(
    "shape,layout,table_size",
    [
        ((5, 7, 1), "HWC", 256),
        ((2, 5, 7, 2), "NHWC", 512),
        ((3, 5, 7), "CHW", 256),
        ((2, 4, 5, 7), "NCHW", 1024),
    ],
)
def test_op_lut(shape, layout, table_size):
    values = (
        (np.arange(np.prod(shape), dtype=np.uint16) * 37 % 256)
        .astype(np.uint8)
        .reshape(shape)
    )
    values.flat[:2] = [0, 255]
    table_values = np.arange(table_size, dtype=np.uint16)
    table_values = ((table_values * 29 + (table_values // 256) * 53 + 71) % 256).astype(
        np.uint8
    )
    expected = _lut_gold(values, table_values, layout)
    source = cvcuda.Tensor(shape, np.uint8, layout)
    table = cvcuda.Tensor((table_size,), np.uint8, "X")
    cupy.asarray(source.cuda())[:] = cupy.asarray(values)
    cupy.asarray(table.cuda())[:] = cupy.asarray(table_values)
    cupy.cuda.get_current_stream().synchronize()

    output = cvcuda.lut(source, table)
    assert isinstance(output, cvcuda.Tensor)
    assert output is not source
    assert output.layout == source.layout
    assert output.shape == source.shape
    assert output.dtype == source.dtype
    cvcuda.Stream.current.sync()

    destination = cvcuda.Tensor(source.shape, source.dtype, source.layout)
    stream = cvcuda.Stream()
    assert (
        cvcuda.lut_into(dst=destination, src=source, table=table, stream=stream)
        is destination
    )
    assert cvcuda.lut_into(source, source, table, stream=stream) is source
    stream.sync()
    for result in (output, destination, source):
        np.testing.assert_array_equal(util.to_cpu_numpy_buffer(result.cuda()), expected)


@pytest.mark.parametrize(
    "image_format,table_size",
    [(cvcuda.Format.RGB8, 256), (cvcuda.Format.RGBA8p, 1024)],
)
def test_op_lut_varshape(image_format, table_size):
    layout = "CHW" if image_format.planes > 1 else "HWC"
    table_values = np.arange(table_size, dtype=np.uint16)
    table_values = ((table_values * 29 + (table_values // 256) * 53 + 71) % 256).astype(
        np.uint8
    )
    expected = []
    source = cvcuda.ImageBatchVarShape(3)
    destination = cvcuda.ImageBatchVarShape(3)
    for width, height in [(7, 5), (11, 3)]:
        shape = (
            (image_format.channels, height, width)
            if layout == "CHW"
            else (height, width, image_format.channels)
        )
        values = (
            (
                (np.arange(np.prod(shape), dtype=np.uint16) * 37 + len(expected) * 17)
                % 256
            )
            .astype(np.uint8)
            .reshape(shape)
        )
        values.flat[:2] = [0, 255]
        expected.append(_lut_gold(values, table_values, layout))
        image = cvcuda.Image((width, height), image_format)
        cupy.asarray(image.cuda(layout))[:] = cupy.asarray(values)
        source.pushback(image)
        image = cvcuda.Image((width, height), image_format)
        cupy.asarray(image.cuda(layout)).fill(0)
        destination.pushback(image)
    table = cvcuda.Tensor((table_size,), np.uint8, "N")
    cupy.asarray(table.cuda())[:] = cupy.asarray(table_values)
    cupy.cuda.get_current_stream().synchronize()

    output = cvcuda.lut(source, table)
    assert isinstance(output, cvcuda.ImageBatchVarShape)
    assert output is not source
    assert output.capacity == source.capacity
    assert len(output) == len(source)
    assert [image.size for image in output] == [image.size for image in source]
    assert [image.format for image in output] == [image.format for image in source]
    cvcuda.Stream.current.sync()
    stream = cvcuda.Stream()
    assert (
        cvcuda.lut_into(dst=destination, src=source, table=table, stream=stream)
        is destination
    )
    assert cvcuda.lut_into(source, source, table, stream=stream) is source
    stream.sync()
    for batch in (output, destination, source):
        for image, gold in zip(batch, expected):
            np.testing.assert_array_equal(
                util.to_cpu_numpy_buffer(image.cuda(layout)), gold
            )


def test_op_lut_arguments():
    source = cvcuda.Tensor((3, 5, 1), np.uint8, "HWC")
    table = cvcuda.Tensor((256,), np.uint8, "X")
    stream = cvcuda.Stream()

    with pytest.raises(TypeError):
        cvcuda.lut(source)
    with pytest.raises(TypeError):
        cvcuda.lut_into(source, source)
    with pytest.raises(TypeError):
        cvcuda.lut(source, table, stream)
    with pytest.raises(TypeError):
        cvcuda.lut_into(source, source, table, stream)
    with pytest.raises(TypeError):
        cvcuda.lut(source, list(range(256)))
