# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools

import cvcuda
import cvcuda_tools as cv_tools
import cupy as cp
import numpy as np
import pytest


def shape_for(layout, samples=3, height=6, width=10, channels=1):
    sizes = dict(N=samples, H=height, W=width, C=channels)
    return tuple(sizes[axis] for axis in layout)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
@pytest.mark.parametrize("layout", ["HWC", "CHW", "NHWC", "NCHW"])
@pytest.mark.parametrize("position", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_op_debayer_tensor(dtype, layout, position):
    src = cvcuda.Tensor(shape_for(layout), dtype, layout)
    for output_layout in [
        layout,
        {"HWC": "CHW", "CHW": "HWC", "NHWC": "NCHW", "NCHW": "NHWC"}[layout],
    ]:
        out = cvcuda.debayer(src, position, layout=output_layout)
        assert out.shape == shape_for(output_layout, channels=3)
        assert str(out.layout) == output_layout
        assert out.dtype == src.dtype
        stream = cvcuda.Stream()
        dst = cvcuda.Tensor(out.shape, out.dtype, out.layout)
        assert cvcuda.debayer_into(dst, src, position, stream=stream) is dst
        stream.sync()
    default = cvcuda.debayer(src, position)
    assert default.layout == src.layout
    if "N" in layout:
        mixed = cvcuda.debayer(src, [(0, 0), (0, 1), (1, 1)])
        assert mixed.shape == shape_for(layout, channels=3)


@pytest.mark.parametrize(
    "dtype,format", [(np.uint8, cvcuda.Format.U8), (np.uint16, cvcuda.Format.U16)]
)
@pytest.mark.parametrize("layout", ["HWC", "CHW"])
def test_op_debayer_varshape(dtype, format, layout):
    src = cvcuda.ImageBatchVarShape(5)
    src.pushback(
        [cvcuda.Image(size, format) for size in [(2, 2), (8, 6), (10, 4), (4, 10)]]
    )
    positions = list(itertools.product((0, 1), repeat=2))
    out = cvcuda.debayer(src, positions, layout=layout)
    assert len(out) == len(src)
    assert out.capacity == src.capacity
    assert out.maxsize == src.maxsize
    assert out.uniqueformat.channels == 3
    assert out.uniqueformat.planes == (3 if layout == "CHW" else 1)
    if dtype == np.uint8:
        assert out.uniqueformat == (
            cvcuda.Format.RGB8p if layout == "CHW" else cvcuda.Format.RGB8
        )
    stream = cvcuda.Stream()
    assert cvcuda.debayer_into(out, src, (0, 0), stream=stream) is out
    stream.sync()
    assert [image.size for image in out] == [image.size for image in src]


def test_op_debayer_known_pattern_origin():
    source = cvcuda.as_tensor(
        cp.asarray([[[10], [20]], [[30], [40]]], dtype=cp.uint8), "HWC"
    )
    actual = cvcuda.debayer(source, (0, 0))
    expected = np.array(
        [[[10, 25, 40], [10, 20, 40]], [[10, 30, 40], [10, 25, 40]]], dtype=np.uint8
    )
    np.testing.assert_array_equal(cp.asarray(actual.cuda()).get(), expected)


@pytest.mark.parametrize(
    "positions",
    [(), (0,), (0, 0, 0), (-1, 0), (0, 2), [(0, 0), (1, 0)], [(0, 0), (1, 2), (1, 1)]],
)
def test_op_debayer_invalid_patterns(positions):
    src = cvcuda.Tensor((3, 6, 8, 1), np.uint8, "NHWC")
    with pytest.raises((ValueError, TypeError, RuntimeError)):
        cvcuda.debayer(src, positions)


@pytest.mark.parametrize(
    "shape,dtype,layout",
    [
        ((1, 5, 8, 1), np.uint8, "NHWC"),
        ((1, 6, 7, 1), np.uint16, "NHWC"),
        ((1, 6, 8, 3), np.uint8, "NHWC"),
        ((1, 6, 8, 1), np.float32, "NHWC"),
        ((1, 8), np.uint8, "NC"),
    ],
)
def test_op_debayer_invalid_inputs(shape, dtype, layout):
    src = cvcuda.Tensor(shape, dtype, layout)
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.debayer(src, (0, 0))


def test_op_debayer_invalid_outputs():
    src = cvcuda.Tensor((2, 6, 8, 1), np.uint8, "NHWC")
    for shape, dtype, layout in [
        ((2, 6, 8, 1), np.uint8, "NHWC"),
        ((2, 6, 8, 3), np.uint16, "NHWC"),
        ((1, 6, 8, 3), np.uint8, "NHWC"),
        ((6, 8, 3), np.uint8, "HWC"),
    ]:
        out = cvcuda.Tensor(shape, dtype, layout)
        with pytest.raises(RuntimeError):
            cvcuda.debayer_into(out, src, (0, 0))
    with pytest.raises(ValueError):
        cvcuda.debayer(src, (0, 0), layout="HWC")
    with pytest.raises(TypeError):
        cvcuda.debayer(src)


def test_op_debayer_varshape_negative_and_empty():
    src = cvcuda.ImageBatchVarShape(2)
    src.pushback(cvcuda.Image((8, 6), cvcuda.Format.U8))
    for format in (cvcuda.Format.U8, cvcuda.Format.BGR8, cvcuda.Format.RGBA8):
        out = cvcuda.ImageBatchVarShape(2)
        out.pushback(cvcuda.Image((8, 6), format))
        with pytest.raises(RuntimeError):
            cvcuda.debayer_into(out, src, (0, 0))
    with pytest.raises(ValueError):
        cvcuda.debayer(src, (0, 0), layout="NCHW")
    src.pushback(cvcuda.Image((8, 6), cvcuda.Format.U16))
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.debayer(src, (0, 0))
    src = cvcuda.ImageBatchVarShape(1)
    out = cvcuda.ImageBatchVarShape(1)
    assert cvcuda.debayer_into(out, src, (0, 0)) is out


def _params(dtype, layout, channels):
    return {"blue_position": (0, 0)}


globals().update(
    cv_tools.make_op_tests(
        name="debayer",
        runner_info=[
            ("tensor", cvcuda.debayer, _params),
            ("image_batch", cvcuda.debayer, _params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 1),
        supported_dtypes={cvcuda.Type.U8, cvcuda.Type.U16},
        supported_layouts={"HWC", "CHW", "NHWC", "NCHW"},
        supported_channels={1},
        negative_exceptions=[ValueError, RuntimeError, TypeError],
    )
)
