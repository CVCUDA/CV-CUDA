# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy
import cvcuda
import numpy as np
import pytest


def tensor(shape, layout):
    return cvcuda.Tensor(tuple(shape[axis] for axis in layout), np.uint8, layout)


@pytest.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
@pytest.mark.parametrize("channels", [1, 2, 3, 4])
def test_paste_tensor_api(layout, channels):
    background = tensor({"N": 2, "H": 5, "W": 7, "C": channels}, layout)
    source = tensor({"N": 2, "H": 2, "W": 3, "C": channels}, layout)
    mask = tensor({"N": 2, "H": 2, "W": 3, "C": 1}, layout)
    stream = cvcuda.Stream()
    result = cvcuda.paste(background, source, box=(-1, 4), mask=mask, stream=stream)
    assert result.shape == background.shape
    assert result.layout == background.layout
    assert result.dtype == background.dtype
    destination = tensor({"N": 2, "H": 5, "W": 7, "C": channels}, layout)
    with stream:
        assert (
            cvcuda.paste_into(destination, background, source, box=(1, 1, 4, 3))
            is destination
        )
    color = 23 if channels == 1 else tuple(range(23, 23 + channels))
    assert cvcuda.paste_into(background, background, color, stream=stream) is background
    stream.sync()
    np.testing.assert_array_equal(
        cupy.asarray(background.cuda()).get(),
        (
            np.full(background.shape, color, np.uint8)
            if channels == 1
            else np.broadcast_to(
                np.array(color, np.uint8).reshape(
                    tuple(channels if axis == "C" else 1 for axis in layout)
                ),
                background.shape,
            )
        ),
    )


@pytest.mark.parametrize(
    "format_name", ["U8", "RGB8", "RGB8p", "RGBA8_UNASSOCIATED_ALPHA"]
)
def test_paste_varshape_api(format_name):
    image_format = getattr(cvcuda.Format, format_name)
    background = cvcuda.ImageBatchVarShape(2)
    source = cvcuda.ImageBatchVarShape(2)
    mask = cvcuda.ImageBatchVarShape(2)
    for width, height in [(7, 5), (8, 6)]:
        background.pushback(cvcuda.Image((width, height), image_format))
        source.pushback(cvcuda.Image((width - 4, height - 3), image_format))
        mask.pushback(cvcuda.Image((width - 4, height - 3), cvcuda.Format.U8))
    stream = cvcuda.Stream()
    result = cvcuda.paste(
        background, source, box=[(-1, 4), (7, -1)], mask=mask, stream=stream
    )
    assert len(result) == len(background)
    assert result.capacity == background.capacity
    assert result.uniqueformat == background.uniqueformat
    assert (
        cvcuda.paste_into(
            background, background, source, box=(0, 0), mask=mask, stream=stream
        )
        is background
    )
    color = (
        23
        if image_format.channels == 1
        else tuple(range(23, 23 + image_format.channels))
    )
    assert (
        cvcuda.paste_into(
            background, background, color, box=(0, 0, 3, 2), stream=stream
        )
        is background
    )
    stream.sync()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"box": (0,)},
        {"box": (0, 0, -1, 2)},
        {"box": (0, 0, 4, 2)},
        {"box": (2**31, 0)},
        {"box": [(0, 0)]},
    ],
)
def test_paste_rejects_boxes(kwargs):
    background = cvcuda.Tensor((2, 5, 7, 4), np.uint8, "NHWC")
    source = cvcuda.Tensor((2, 2, 3, 4), np.uint8, "NHWC")
    with pytest.raises((ValueError, RuntimeError, OverflowError)):
        cvcuda.paste(background, source, **kwargs)


@pytest.mark.parametrize("source", [17, (1, 2), (1, 2, 3, 256), (1, 2, 3, -1), None])
def test_paste_rejects_fill(source):
    background = cvcuda.Tensor((5, 7, 4), np.uint8, "HWC")
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        cvcuda.paste(background, source)


def test_paste_rejects_mask_and_source_overlap():
    background = cvcuda.Tensor((5, 7, 4), np.uint8, "HWC")
    source = cvcuda.Tensor((2, 3, 4), np.uint8, "HWC")
    mask = cvcuda.Tensor((2, 3, 3), np.uint8, "HWC")
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.paste(background, source, mask=mask)
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.paste_into(background, background, background)


def test_paste_empty_varshape():
    background = cvcuda.ImageBatchVarShape(2)
    source = cvcuda.ImageBatchVarShape(2)
    result = cvcuda.paste(background, source)
    assert len(result) == 0
    assert cvcuda.paste_into(background, background, source) is background
