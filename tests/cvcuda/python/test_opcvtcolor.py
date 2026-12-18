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
import cupy
import cvcuda_types as cv_types
import cvcuda_tools as cv_tools
import cvcuda_util as util

RNG = np.random.default_rng(0)

_BT601_CODES = tuple(
    getattr(cvcuda.ColorConversion, name + "_BT601_LIMITED")
    for name in (
        "RGB2YCbCr",
        "BGR2YCbCr",
        "YCbCr2RGB",
        "YCbCr2BGR",
        "GRAY2YCbCr",
        "YCbCr2GRAY",
    )
)


def _bt601_reference(values, direction):
    source = values.astype(np.float32)

    def fused(weight, component, accumulator):
        return (
            np.float64(np.float32(weight)) * component.astype(np.float64)
            + accumulator.astype(np.float64)
        ).astype(np.float32)

    def quantize(value):
        return np.clip(np.rint(value), 0, 255).astype(np.uint8)

    if direction < 2:
        if direction == 1:
            source = source[..., ::-1]
        coefficients = (
            (0.25678823529, 0.50412941176, 0.09790588235, 16),
            (-0.14822289945, -0.29099278682, 0.43921568627, 128),
            (0.43921568627, -0.36778831435, -0.07142737192, 128),
        )
        components = []
        for red, green, blue, bias in coefficients:
            dot = source[..., 1] * np.float32(green)
            dot = fused(red, source[..., 0], dot)
            dot = fused(blue, source[..., 2], dot)
            components.append(quantize(dot + np.float32(bias)))
        return np.stack(components, axis=-1)
    if direction == 4:
        luma = quantize(
            fused(219 / 255, source[..., 0], np.full(source.shape[:-1], 16, np.float32))
        )
        return np.stack(
            (luma, np.full_like(luma, 128), np.full_like(luma, 128)), axis=-1
        )
    luma = (source[..., 0] - np.float32(16)) * np.float32(255 / 219)
    if direction == 5:
        return quantize(luma)[..., None]
    cb = source[..., 1] - np.float32(128)
    cr = source[..., 2] - np.float32(128)
    rgb = np.stack(
        (
            quantize(fused(1.5960267848, cr, luma)),
            quantize(fused(-0.81296764538, cr, fused(-0.39176228842, cb, luma))),
            quantize(fused(2.0172321417, cb, luma)),
        ),
        axis=-1,
    )
    return rgb if direction == 2 else rgb[..., ::-1]


def test_op_cvtcolor_bt601_enum_compatibility():
    assert [int(code) for code in _BT601_CODES] == list(range(154, 160))


@pytest.mark.parametrize("direction", range(6))
@pytest.mark.parametrize("layout", ("HWC", "NHWC", "CHW", "NCHW"))
def test_op_cvtcolor_bt601_tensor(direction, layout):
    channels = 1 if direction == 4 else 3
    values = np.random.default_rng(19).integers(0, 256, (17, 19, channels), np.uint8)
    if channels == 1:
        values.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)
    else:
        values[0, :5] = (
            (0, 0, 0),
            (255, 255, 255),
            (0, 32, 36),
            (22, 35, 91),
            (16, 128, 128),
        )
        if direction == 5:
            values[..., 0] = np.arange(17 * 19, dtype=np.uint8).reshape(17, 19)
    expected = _bt601_reference(values, direction)
    if layout in ("CHW", "NCHW"):
        values = values.transpose(2, 0, 1)
        expected = expected.transpose(2, 0, 1)
    if layout.startswith("N"):
        values = np.stack((values, values))
        expected = np.stack((expected, expected))
    source = util.to_cvcuda_tensor(values, layout)
    allocated = cvcuda.cvtcolor(source, _BT601_CODES[direction])
    assert allocated.layout == source.layout
    assert allocated.dtype == cvcuda.Type.U8
    np.testing.assert_array_equal(util.to_cpu_numpy_buffer(allocated.cuda()), expected)
    destination = cvcuda.Tensor(expected.shape, cvcuda.Type.U8, layout)
    assert (
        cvcuda.cvtcolor_into(destination, source, _BT601_CODES[direction])
        is destination
    )
    np.testing.assert_array_equal(
        util.to_cpu_numpy_buffer(destination.cuda()), expected
    )


def _bt601_image_format(direction, output, planar):
    rgb = (cvcuda.Format.RGB8, cvcuda.Format.RGB8p)
    bgr = (cvcuda.Format.BGR8, cvcuda.Format.BGR8p)
    yuv = (cvcuda.Format.YUV8, cvcuda.Format.YUV8p)
    gray = (cvcuda.Format.Y8_ER, cvcuda.Format.Y8_ER)
    formats = (
        (rgb, yuv),
        (bgr, yuv),
        (yuv, rgb),
        (yuv, bgr),
        (gray, yuv),
        (yuv, gray),
    )
    return formats[direction][output][planar]


def _bt601_download_image(image):
    width, height = image.size
    if image.format.planes > 1:
        return (
            util.to_cpu_numpy_buffer(image.cuda())
            .reshape(image.format.channels, height, width)
            .transpose(1, 2, 0)
        )
    return util.to_cpu_numpy_buffer(image.cuda()).reshape(
        height, width, image.format.channels
    )


@pytest.mark.parametrize("direction", range(6))
@pytest.mark.parametrize("planar", (False, True))
def test_op_cvtcolor_bt601_varshape(direction, planar):
    source = cvcuda.ImageBatchVarShape(3)
    destination = cvcuda.ImageBatchVarShape(3)
    expected = []
    for width, height in ((1, 1), (17, 19), (1, 256)):
        channels = 1 if direction == 4 else 3
        values = np.random.default_rng(31).integers(
            0, 256, (height, width, channels), np.uint8
        )
        if channels == 1 and width * height >= 256:
            values.reshape(-1)[:256] = np.arange(256, dtype=np.uint8)
        input_format = _bt601_image_format(direction, False, planar)
        buffers = (
            [util.to_cuda_buffer(values[..., channel]) for channel in range(3)]
            if input_format.planes > 1
            else util.to_cuda_buffer(values)
        )
        source.pushback(cvcuda.as_image(buffers, input_format))
        destination.pushback(
            cvcuda.Image((width, height), _bt601_image_format(direction, True, planar))
        )
        expected.append(_bt601_reference(values, direction))
    allocated = cvcuda.cvtcolor(source, _BT601_CODES[direction])
    allocated_planar = planar and direction != 4
    assert allocated.uniqueformat == _bt601_image_format(
        direction, True, allocated_planar
    )
    assert (
        cvcuda.cvtcolor_into(destination, source, _BT601_CODES[direction])
        is destination
    )
    for allocated_image, destination_image, gold in zip(
        allocated, destination, expected
    ):
        np.testing.assert_array_equal(_bt601_download_image(allocated_image), gold)
        np.testing.assert_array_equal(_bt601_download_image(destination_image), gold)


@pytest.mark.parametrize("direction", range(6))
def test_op_cvtcolor_bt601_reject_dtype(direction):
    channels = 1 if direction == 4 else 3
    source = cvcuda.Tensor((1, 17, 19, channels), cvcuda.Type.F32, "NHWC")
    with pytest.raises(RuntimeError):
        cvcuda.cvtcolor(source, _BT601_CODES[direction])


def test_op_cvtcolor_bt601_padded_tensor_and_overlap():
    import cupy as cp

    values = cp.arange(3 * 17 * 23, dtype=cp.uint8).reshape(3, 17, 23)
    source_buffer = values[:, :, :19]
    source = cvcuda.as_tensor(source_buffer, "CHW")
    expected = _bt601_reference(
        cp.asnumpy(source_buffer).transpose(1, 2, 0), 0
    ).transpose(2, 0, 1)
    output_buffer = cp.full((3, 34, 23), 177, cp.uint8)
    destination = cvcuda.as_tensor(output_buffer[:, ::2, :19], "CHW")
    cvcuda.cvtcolor_into(destination, source, _BT601_CODES[0])
    np.testing.assert_array_equal(cp.asnumpy(output_buffer[:, ::2, :19]), expected)
    assert bool(cp.all(output_buffer[:, 1::2] == 177))
    assert bool(cp.all(output_buffer[:, ::2, 19:] == 177))
    overlap = cvcuda.as_tensor(values[:, :, 1:20], "CHW")
    with pytest.raises(RuntimeError, match="overlap"):
        cvcuda.cvtcolor_into(overlap, source, _BT601_CODES[0])


@pytest.mark.parametrize("direction", range(6))
def test_op_cvtcolor_bt601_varshape_overlap(direction):
    import cupy as cp

    width, height = 19, 17
    channels = 1 if direction == 4 else 3
    output_channels = 1 if direction == 5 else 3
    buffer = cp.zeros((height, width * 3), cp.uint8)
    source_view = buffer[:, : width * channels].reshape(height, width, channels)
    output_view = buffer[:, : width * output_channels].reshape(
        height, width, output_channels
    )
    source = cvcuda.ImageBatchVarShape(1)
    destination = cvcuda.ImageBatchVarShape(1)
    source.pushback(
        cvcuda.as_image(source_view, _bt601_image_format(direction, False, False))
    )
    destination.pushback(
        cvcuda.as_image(output_view, _bt601_image_format(direction, True, False))
    )
    with pytest.raises(RuntimeError, match="overlap"):
        cvcuda.cvtcolor_into(destination, source, _BT601_CODES[direction])


def test_cvtcolor_alpha_enum_compatibility():
    for name, expected in {
        "RGBA2mRGBA": 125,
        "mRGBA2RGBA": 126,
        "BGRA2mBGRA": 125,
        "mBGRA2BGRA": 126,
        "BGRA2GRAY_TV": 151,
        "LA2mLA": 152,
        "mLA2LA": 153,
    }.items():
        assert int(getattr(cvcuda.ColorConversion, name)) == expected
    assert cvcuda.ColorConversion.BGRA2mBGRA == cvcuda.ColorConversion.RGBA2mRGBA
    assert cvcuda.ColorConversion.mBGRA2BGRA == cvcuda.ColorConversion.mRGBA2RGBA


@pytest.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
@pytest.mark.parametrize("premultiply", [False, True])
@pytest.mark.parametrize("channels", [2, 4])
def test_cvtcolor_alpha_pillow(layout, premultiply, channels):
    import cupy

    Image = pytest.importorskip("PIL.Image")

    values = (
        np.arange(256, dtype=np.uint16)
        if layout == "HWC"
        else np.array([0, 1, 2, 63, 64, 127, 128, 129, 254, 255], dtype=np.uint16)
    )
    color, alpha = np.meshgrid(values, values)
    host = np.stack((color, 255 - color, (color + 71) % 256, alpha), -1).astype(
        np.uint8
    )
    if channels == 2:
        host = host[..., [0, 3]]
    mode = "LA" if channels == 2 else "RGBA"
    associated_mode = "La" if channels == 2 else "RGBa"
    input_mode, output_mode = (
        (mode, associated_mode) if premultiply else (associated_mode, mode)
    )
    expected = np.asarray(Image.fromarray(host, input_mode).convert(output_mode))
    if "N" in layout:
        host = np.stack((host, host[:, ::-1]), 0)
        expected = np.stack((expected, expected[:, ::-1]), 0)
    if layout in ("CHW", "NCHW"):
        axes = (2, 0, 1) if layout == "CHW" else (0, 3, 1, 2)
        host, expected = host.transpose(axes), expected.transpose(axes)
    source = cvcuda.as_tensor(cupy.asarray(np.ascontiguousarray(host)), layout)
    code = getattr(
        cvcuda.ColorConversion, f"{mode}2m{mode}" if premultiply else f"m{mode}2{mode}"
    )
    stream = cvcuda.Stream()
    result = cvcuda.cvtcolor(source, code, stream=stream)
    destination = cvcuda.Tensor(host.shape, np.uint8, layout)
    assert cvcuda.cvtcolor_into(destination, source, code, stream=stream) is destination
    stream.sync()
    for output in (result, destination):
        np.testing.assert_array_equal(
            cupy.asnumpy(cupy.asarray(output.cuda())), expected
        )


def _alpha_pillow_modes(channels, premultiply):
    mode = "LA" if channels == 2 else "RGBA"
    associated_mode = "La" if channels == 2 else "RGBa"
    if premultiply:
        return mode, mode, associated_mode
    return mode, associated_mode, mode


def _alpha_varshape_host(rng, size, channels, input_mode, output_mode, bgra):
    Image = pytest.importorskip("PIL.Image")

    height, width = size
    host = rng.integers(0, 256, (height, width, channels), dtype=np.uint8)
    host[0, 0, -1] = 0
    reference = np.asarray(Image.fromarray(host, input_mode).convert(output_mode))
    if bgra:
        host = host[..., [2, 1, 0, 3]]
        reference = reference[..., [2, 1, 0, 3]]
    return host, reference


@pytest.mark.parametrize("channels,bgra", [(2, False), (4, False), (4, True)])
@pytest.mark.parametrize("premultiply", [False, True])
@pytest.mark.parametrize("planar", [False, True])
def test_cvtcolor_alpha_varshape_pillow(channels, premultiply, planar, bgra):
    from channel_copy_test_utils import ImageBuffer, read_image

    rng = np.random.default_rng(17)
    mode, input_mode, output_mode = _alpha_pillow_modes(channels, premultiply)
    name = mode
    if bgra and channels != 2:
        name = "BGRA"
    code = getattr(
        cvcuda.ColorConversion, f"{name}2m{name}" if premultiply else f"m{name}2{name}"
    )
    source = cvcuda.ImageBatchVarShape(3)
    destination = cvcuda.ImageBatchVarShape(3)
    owners, expected = [], []
    image_format = None
    if bgra:
        image_format = cvcuda.Format.BGRA8p if planar else cvcuda.Format.BGRA8
    for height, width in [(1, 1), (5, 17), (9, 33)]:
        host, reference = _alpha_varshape_host(
            rng, (height, width), channels, input_mode, output_mode, bgra
        )
        src = ImageBuffer(host, planar=planar, salt=height, image_format=image_format)
        dst = ImageBuffer(
            reference,
            planar=planar,
            salt=width,
            initialize=False,
            image_format=src.image.format,
        )
        owners.append((src, dst))
        source.pushback(src.image)
        destination.pushback(dst.image)
        expected.append(reference)
    stream = cvcuda.Stream()
    result = cvcuda.cvtcolor(source, code, stream=stream)
    assert cvcuda.cvtcolor_into(destination, source, code, stream=stream) is destination
    stream.sync()
    for src_image, allocated_image, into_image in zip(source, result, destination):
        assert allocated_image.format.planes == src_image.format.planes
        assert allocated_image.format.channels == channels
        assert (allocated_image.format == src_image.format) == premultiply
        assert into_image.format == src_image.format
    for batch in (result, destination):
        for image, reference in zip(batch, expected):
            np.testing.assert_array_equal(read_image(image), reference)
    for (src, dst), reference in zip(owners, expected):
        src.check()
        dst.put(reference)
        dst.check()


@pytest.mark.parametrize(
    "code_name,channels",
    [("RGBA2mRGBA", 4), ("mRGBA2RGBA", 4), ("LA2mLA", 2), ("mLA2LA", 2)],
)
def test_cvtcolor_alpha_rejects_invalid_tensors(code_name, channels):
    code = getattr(cvcuda.ColorConversion, code_name)
    source = cvcuda.Tensor((2, 3, channels), np.uint8, "HWC")
    for destination in [
        source,
        cvcuda.Tensor((3, 3, channels), np.uint8, "HWC"),
        cvcuda.Tensor((2, 3, channels), np.float32, "HWC"),
        cvcuda.Tensor((2, 3, 3), np.uint8, "HWC"),
        cvcuda.Tensor((channels, 2, 3), np.uint8, "CHW"),
    ]:
        with pytest.raises((RuntimeError, ValueError)):
            cvcuda.cvtcolor_into(destination, source, code)


@pytest.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
@pytest.mark.parametrize("premultiply", [False, True])
@pytest.mark.parametrize("channels", [2, 4])
def test_cvtcolor_alpha_padded_tensor(layout, premultiply, channels):
    import cupy

    Image = pytest.importorskip("PIL.Image")

    shape = tuple({"N": 2, "H": 3, "W": 17, "C": channels}[axis] for axis in layout)
    host = np.random.default_rng(29).integers(0, 256, shape, dtype=np.uint8)

    def padded_view(padding, offset, sentinel):
        strides = []
        span = 1
        for axis, extent in zip(reversed(layout), reversed(shape)):
            strides.insert(0, span)
            span *= extent
            if axis != "C" or layout in ("CHW", "NCHW"):
                span += padding
        storage = cupy.full(span + offset + 19, sentinel, dtype=np.uint8)
        return storage, cupy.ndarray(
            shape, np.uint8, memptr=storage.data + offset, strides=tuple(strides)
        )

    source_storage, source_view = padded_view(7, 13, 0xA5)
    destination_storage, destination_view = padded_view(11, 17, 0x5A)
    source_view[...] = cupy.asarray(host)
    before = cupy.asnumpy(source_storage)
    expected_storage = cupy.asnumpy(destination_storage)
    mode, input_mode, output_mode = _alpha_pillow_modes(channels, premultiply)
    axes = tuple(layout.index(axis) for axis in ("NHWC" if "N" in layout else "HWC"))
    canonical = host.transpose(axes)
    canonical_batch = canonical if "N" in layout else canonical[np.newaxis]
    reference = np.stack(
        [
            np.asarray(Image.fromarray(image, input_mode).convert(output_mode))
            for image in canonical_batch
        ]
    )
    if "N" not in layout:
        reference = reference[0]
    reference = reference.transpose(tuple(np.argsort(axes)))
    expected_view = np.ndarray(
        shape,
        np.uint8,
        buffer=expected_storage,
        offset=17,
        strides=destination_view.strides,
    )
    expected_view[:] = reference
    source = cvcuda.as_tensor(source_view, layout)
    destination = cvcuda.as_tensor(destination_view, layout)
    code = getattr(
        cvcuda.ColorConversion, f"{mode}2m{mode}" if premultiply else f"m{mode}2{mode}"
    )
    assert cvcuda.cvtcolor_into(destination, source, code) is destination
    np.testing.assert_array_equal(cupy.asnumpy(destination_storage), expected_storage)
    np.testing.assert_array_equal(cupy.asnumpy(source_storage), before)


@pytest.mark.parametrize(
    "dtype",
    [np.int8, np.uint16, np.int16, np.int32, np.float16, np.float32, np.float64],
)
@pytest.mark.parametrize(
    "code_name,channels",
    [("RGBA2mRGBA", 4), ("mRGBA2RGBA", 4), ("LA2mLA", 2), ("mLA2LA", 2)],
)
def test_cvtcolor_alpha_rejects_input_dtype(dtype, code_name, channels):
    source = cvcuda.Tensor((2, 3, channels), dtype, "HWC")
    destination = cvcuda.Tensor((2, 3, channels), np.uint8, "HWC")
    code = getattr(cvcuda.ColorConversion, code_name)
    with pytest.raises((RuntimeError, ValueError)):
        cvcuda.cvtcolor(source, code)
    with pytest.raises((RuntimeError, ValueError)):
        cvcuda.cvtcolor_into(destination, source, code)


_LAB_CODES = (
    cvcuda.ColorConversion.BGR2Lab,
    cvcuda.ColorConversion.RGB2Lab,
    cvcuda.ColorConversion.Lab2BGR,
    cvcuda.ColorConversion.Lab2RGB,
    cvcuda.ColorConversion.LBGR2Lab,
    cvcuda.ColorConversion.LRGB2Lab,
    cvcuda.ColorConversion.Lab2LBGR,
    cvcuda.ColorConversion.Lab2LRGB,
)


def _torchvision_gray_numpy(r, g, b, dtype):
    a = (r.astype(np.float32) * np.float32(0.2989)).astype(
        dtype if dtype == np.float16 else np.float32
    )
    for channel, weight in ((g, 0.587), (b, 0.114)):
        a = (
            channel.astype(np.float64) * float(np.float32(weight))
            + a.astype(np.float64)
        ).astype(dtype if dtype == np.float16 else np.float32)
    return a.astype(dtype)


@pytest.mark.parametrize(
    "code, channels, bgr",
    [
        (cvcuda.ColorConversion.RGB2GRAY_TV, 3, False),
        (cvcuda.ColorConversion.BGR2GRAY_TV, 3, True),
        (cvcuda.ColorConversion.RGBA2GRAY_TV, 4, False),
        (cvcuda.ColorConversion.BGRA2GRAY_TV, 4, True),
    ],
)
def test_op_cvtcolor_torchvision_gray_exact(code, channels, bgr):
    # One smoke case per code: the full dtype x layout matrix is covered by the C++ gold test
    # and by test_op_cvtcolor_torchvision_cuda_bitexact.
    dtype, layout = np.float16, "NHWC"
    shape = (3, 9, 13, channels)
    data = ((np.arange(np.prod(shape)).reshape(shape) * 37) % 251).astype(dtype)
    if dtype in (np.float16, np.float32):
        data /= 251
    if layout in ("CHW", "NCHW"):
        data = np.transpose(data, (0, 3, 1, 2)).copy()
    if layout in ("CHW", "HWC"):
        data = data[0]
    src = util.to_cvcuda_tensor(data, layout)
    out_shape = list(data.shape)
    out_shape[layout.index("C")] = 1
    dst = cvcuda.Tensor(tuple(out_shape), dtype, layout)
    cvcuda.cvtcolor_into(src=src, dst=dst, code=code)
    actual = util.to_cpu_numpy_buffer(dst.cuda())
    axis = layout.index("C")
    r = np.take(data, 2 if bgr else 0, axis=axis).astype(np.float32)
    g = np.take(data, 1, axis=axis).astype(np.float32)
    b = np.take(data, 0 if bgr else 2, axis=axis).astype(np.float32)
    expected = _torchvision_gray_numpy(r, g, b, dtype)
    np.testing.assert_array_equal(actual, np.expand_dims(expected, axis))


@pytest.mark.parametrize(
    "code, channels, bgr",
    [
        (cvcuda.ColorConversion.RGB2GRAY_TV, 3, False),
        (cvcuda.ColorConversion.BGR2GRAY_TV, 3, True),
        (cvcuda.ColorConversion.RGBA2GRAY_TV, 4, False),
        (cvcuda.ColorConversion.BGRA2GRAY_TV, 4, True),
    ],
)
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float16, np.float32])
@pytest.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
def test_op_cvtcolor_torchvision_cuda_bitexact(code, channels, bgr, dtype, layout):
    torch = pytest.importorskip("torch")
    functional = pytest.importorskip("torchvision.transforms.v2.functional")
    if dtype == np.uint16 and not hasattr(torch, "uint16"):
        pytest.skip("this torch has no uint16 tensors to build the reference from")
    rng = np.random.default_rng(42)
    shape = (2, 39, 53, channels)
    if dtype in (np.uint8, np.uint16):
        data = rng.integers(0, np.iinfo(dtype).max + 1, size=shape, dtype=dtype)
    else:
        data = rng.random(shape).astype(dtype)
    if layout in ("CHW", "NCHW"):
        data = np.transpose(data, (0, 3, 1, 2)).copy()
    if layout in ("CHW", "HWC"):
        data = data[0]
    axis = layout.index("C")
    src = util.to_cvcuda_tensor(data, layout)
    out_shape = list(data.shape)
    out_shape[axis] = 1
    dst = cvcuda.Tensor(tuple(out_shape), dtype, layout)
    cvcuda.cvtcolor_into(src=src, dst=dst, code=code)
    actual = util.to_cpu_numpy_buffer(dst.cuda())

    rgb = np.take(data, [2, 1, 0] if bgr else [0, 1, 2], axis=axis)
    rgb = np.ascontiguousarray(np.moveaxis(rgb, axis, -3))
    reference = functional.rgb_to_grayscale(torch.from_numpy(rgb).cuda())
    expected = np.moveaxis(reference.cpu().numpy(), -3, axis)
    if dtype == np.float16:
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
    elif dtype == np.float32:
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    else:
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "fmt, code",
    [
        (cvcuda.Format.RGB8, cvcuda.ColorConversion.RGB2GRAY_TV),
        (cvcuda.Format.BGR8, cvcuda.ColorConversion.BGR2GRAY_TV),
        (cvcuda.Format.RGBA8, cvcuda.ColorConversion.RGBA2GRAY_TV),
        (cvcuda.Format.BGRA8, cvcuda.ColorConversion.BGRA2GRAY_TV),
    ],
)
def test_op_cvtcolor_torchvision_gray_varshape(fmt, code):
    data = RNG.integers(0, 256, size=(9, 13, fmt.channels), dtype=np.uint8)
    batch = cvcuda.ImageBatchVarShape(2)
    batch.pushback(util.to_cvcuda_image(data))
    batch.pushback(util.to_cvcuda_image(data[:5, :7].copy()))
    result = cvcuda.cvtcolor(batch, code)
    assert result.uniqueformat == cvcuda.Format.Y8_ER
    assert len(result) == 2
    for src, dst in zip(batch, result):
        rgb = util.to_cpu_numpy_buffer(cupy.from_dlpack(src.cuda())).astype(np.float32)
        if code in (
            cvcuda.ColorConversion.BGR2GRAY_TV,
            cvcuda.ColorConversion.BGRA2GRAY_TV,
        ):
            rgb = rgb[..., [2, 1, 0]]
        expected = _torchvision_gray_numpy(
            rgb[..., 0], rgb[..., 1], rgb[..., 2], np.uint8
        )
        np.testing.assert_array_equal(
            util.to_cpu_numpy_buffer(cupy.from_dlpack(dst.cuda())).reshape(
                expected.shape
            ),
            expected,
        )


def _create_test_image_batch(num_images, img_format, size, max_pixel):
    if img_format.planes > 1:
        image_batch = cvcuda.ImageBatchVarShape(num_images)
        for _ in range(num_images):
            image_batch.pushback(cvcuda.Image(size, img_format))
        return image_batch

    return util.create_image_batch(
        num_images, img_format, size=size, max_random=max_pixel, rng=RNG
    )


@pytest.mark.parametrize(
    "input_args, code, output_args",
    [
        (
            (5, [16, 23], cvcuda.Format.BGR8),
            cvcuda.ColorConversion.BGR2RGB,
            (5, [16, 23], cvcuda.Format.RGB8),
        ),
        (
            (3, [86, 22], cvcuda.Format.RGBA8),
            cvcuda.ColorConversion.RGBA2BGRA,
            (3, [86, 22], cvcuda.Format.BGRA8),
        ),
        (
            (7, [13, 21], cvcuda.Format.Y8),
            cvcuda.ColorConversion.GRAY2BGR,
            (7, [13, 21], cvcuda.Format.BGR8),
        ),
        (
            (9, [66, 99], cvcuda.Format.HSV8),
            cvcuda.ColorConversion.HSV2RGB,
            (9, [66, 99], cvcuda.Format.RGB8),
        ),
        (
            ((2, 17, 19, 3), np.uint8, "NHWC"),
            cvcuda.ColorConversion.RGB2Lab,
            ((2, 17, 19, 3), np.uint8, "NHWC"),
        ),
        (
            ((13, 21, 3), np.float32, "HWC"),
            cvcuda.ColorConversion.Lab2RGB,
            ((13, 21, 3), np.float32, "HWC"),
        ),
        (
            ((1, 61, 62, 3), np.uint8, "NHWC"),
            cvcuda.ColorConversion.YUV2RGB,
            ((1, 61, 62, 3), np.uint8, "NHWC"),
        ),
        (
            ((60, 62, 1), np.uint8, "HWC"),
            cvcuda.ColorConversion.YUV2RGB_NV12,
            ((40, 62, 3), np.uint8, "HWC"),
        ),
        (
            ((2, 40, 62, 3), np.uint8, "NHWC"),
            cvcuda.ColorConversion.BGR2YUV_NV21,
            ((2, 60, 62, 1), np.uint8, "NHWC"),
        ),
        (
            ((2, 3, 16, 23), np.uint8, "NCHW"),
            cvcuda.ColorConversion.RGB2RGBA,
            ((2, 4, 16, 23), np.uint8, "NCHW"),
        ),
        (
            ((3, 17, 19), np.uint8, "CHW"),
            cvcuda.ColorConversion.RGB2GRAY,
            ((1, 17, 19), np.uint8, "CHW"),
        ),
    ],
)
def test_op_cvtcolor(input_args, code, output_args):
    input_tensor = cvcuda.Tensor(*input_args)
    output = cvcuda.Tensor(*output_args)

    out = cvcuda.cvtcolor(input_tensor, code)
    assert out.shape == output.shape
    assert out.dtype == output.dtype

    stream = cvcuda.Stream()
    tmp = cvcuda.cvtcolor_into(
        src=input_tensor,
        dst=output,
        code=code,
        stream=stream,
    )
    assert tmp is output


@pytest.mark.parametrize("code", _LAB_CODES)
@pytest.mark.parametrize("dtype", [np.uint8, np.float16, np.float32])
def test_op_cvtcolor_lab_tensor_api(code, dtype):
    src = cvcuda.Tensor((2, 17, 19, 3), dtype, "NHWC")
    dst = cvcuda.Tensor((2, 17, 19, 3), dtype, "NHWC")

    out = cvcuda.cvtcolor(src, code)
    assert out.shape == src.shape
    assert out.dtype == dtype
    assert cvcuda.cvtcolor_into(src=src, dst=dst, code=code) is dst


@pytest.mark.parametrize(
    "num_images, in_format, img_size, max_pixel, code, out_format",
    [
        (
            10,
            cvcuda.Format.RGB8,
            (123, 321),
            256,
            cvcuda.ColorConversion.RGB2RGBA,
            cvcuda.Format.RGBA8,
        ),
        (
            8,
            cvcuda.Format.BGRA8,
            (23, 21),
            256,
            cvcuda.ColorConversion.BGRA2RGB,
            cvcuda.Format.RGB8,
        ),
        (
            6,
            cvcuda.Format.RGB8,
            (23, 21),
            256,
            cvcuda.ColorConversion.RGB2GRAY,
            cvcuda.Format.Y8_ER,
        ),
        (
            4,
            cvcuda.Format.HSV8,
            (23, 21),
            256,
            cvcuda.ColorConversion.HSV2RGB,
            cvcuda.Format.RGB8,
        ),
        (
            4,
            cvcuda.Format.BGR8,
            (29, 23),
            256,
            cvcuda.ColorConversion.BGR2Lab,
            cvcuda.Format.LAB8,
        ),
        (
            4,
            cvcuda.Format.RGB8,
            (25, 19),
            256,
            cvcuda.ColorConversion.RGB2Lab,
            cvcuda.Format.LAB8,
        ),
        (
            3,
            cvcuda.Format.LAB8,
            (31, 19),
            256,
            cvcuda.ColorConversion.Lab2BGR,
            cvcuda.Format.BGR8,
        ),
        (
            3,
            cvcuda.Format.LAB8,
            (27, 17),
            256,
            cvcuda.ColorConversion.Lab2RGB,
            cvcuda.Format.RGB8,
        ),
        (
            3,
            cvcuda.Format.BGR8,
            (33, 21),
            256,
            cvcuda.ColorConversion.LBGR2Lab,
            cvcuda.Format.LAB8,
        ),
        (
            3,
            cvcuda.Format.RGB8,
            (35, 23),
            256,
            cvcuda.ColorConversion.LRGB2Lab,
            cvcuda.Format.LAB8,
        ),
        (
            3,
            cvcuda.Format.LAB8,
            (37, 25),
            256,
            cvcuda.ColorConversion.Lab2LBGR,
            cvcuda.Format.BGR8,
        ),
        (
            3,
            cvcuda.Format.LAB8,
            (39, 27),
            256,
            cvcuda.ColorConversion.Lab2LRGB,
            cvcuda.Format.RGB8,
        ),
        (
            2,
            cvcuda.Format.Y8_ER,
            (23, 21),
            256,
            cvcuda.ColorConversion.GRAY2BGR,
            cvcuda.Format.BGR8,
        ),
        (
            3,
            cvcuda.Format.BGR8p,
            (23, 21),
            256,
            cvcuda.ColorConversion.BGR2BGRA,
            cvcuda.Format.BGRA8p,
        ),
        (
            3,
            cvcuda.Format.BGR8p,
            (23, 21),
            256,
            cvcuda.ColorConversion.BGR2RGB,
            cvcuda.Format.RGB8p,
        ),
    ],
)
def test_op_cvtcolorvarshape(
    num_images, in_format, img_size, max_pixel, code, out_format
):
    input_batch = _create_test_image_batch(num_images, in_format, img_size, max_pixel)
    output = _create_test_image_batch(num_images, out_format, img_size, max_pixel)
    out = cvcuda.cvtcolor(input_batch, code)
    if in_format.planes > 1 or code in _LAB_CODES:
        assert out.uniqueformat == output.uniqueformat
    assert len(out) == len(output)
    assert out.capacity == output.capacity
    assert out.maxsize == output.maxsize

    stream = cvcuda.Stream()
    tmp = cvcuda.cvtcolor_into(
        src=input_batch,
        dst=output,
        code=code,
        stream=stream,
    )
    assert tmp is output
    assert len(output) == len(input_batch)
    assert output.capacity == input_batch.capacity
    assert output.maxsize == input_batch.maxsize


@pytest.mark.parametrize("suffix", ["f16p", "f32p"])
@pytest.mark.parametrize(
    "code,in_model,out_model",
    [
        (cvcuda.ColorConversion.BGR2Lab, "BGR", "LAB"),
        (cvcuda.ColorConversion.RGB2Lab, "RGB", "LAB"),
        (cvcuda.ColorConversion.Lab2BGR, "LAB", "BGR"),
        (cvcuda.ColorConversion.Lab2RGB, "LAB", "RGB"),
        (cvcuda.ColorConversion.LBGR2Lab, "BGR", "LAB"),
        (cvcuda.ColorConversion.LRGB2Lab, "RGB", "LAB"),
        (cvcuda.ColorConversion.Lab2LBGR, "LAB", "BGR"),
        (cvcuda.ColorConversion.Lab2LRGB, "LAB", "RGB"),
    ],
)
def test_op_cvtcolorvarshape_planar_float_auto_output_dtype(
    suffix, code, in_model, out_model
):
    in_format = getattr(cvcuda.Format, f"{in_model}{suffix}")
    out_format = getattr(cvcuda.Format, f"{out_model}{suffix}")
    input_batch = _create_test_image_batch(2, in_format, (23, 21), 1.0)

    output = cvcuda.cvtcolor(input_batch, code)
    assert output.uniqueformat == out_format


# The auto-output path (cvcuda.cvtcolor) infers unsigned output formats from the input bit
# depth, so floating-point tensors go through cvtcolor_into with an explicit destination.
# float16 mirrors float32 across every conversion family it supports.
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize(
    "code, in_channels, out_channels",
    [
        (cvcuda.ColorConversion.BGR2RGB, 3, 3),
        (
            cvcuda.ColorConversion.BGR2BGRA,
            3,
            4,
        ),  # alpha add: newly supported for float16
        (cvcuda.ColorConversion.BGRA2BGR, 4, 3),
        (cvcuda.ColorConversion.BGR2GRAY, 3, 1),
        (cvcuda.ColorConversion.GRAY2BGR, 1, 3),
        (cvcuda.ColorConversion.BGR2YUV, 3, 3),
        (cvcuda.ColorConversion.YUV2BGR, 3, 3),
        (cvcuda.ColorConversion.BGR2HSV, 3, 3),
        (cvcuda.ColorConversion.HSV2BGR, 3, 3),
        (cvcuda.ColorConversion.BGR2Lab, 3, 3),
        (cvcuda.ColorConversion.RGB2Lab, 3, 3),
        (cvcuda.ColorConversion.Lab2BGR, 3, 3),
        (cvcuda.ColorConversion.Lab2RGB, 3, 3),
        (cvcuda.ColorConversion.LBGR2Lab, 3, 3),
        (cvcuda.ColorConversion.LRGB2Lab, 3, 3),
        (cvcuda.ColorConversion.Lab2LBGR, 3, 3),
        (cvcuda.ColorConversion.Lab2LRGB, 3, 3),
    ],
)
def test_op_cvtcolor_float_into(dtype, code, in_channels, out_channels):
    height, width = 24, 32
    src = cvcuda.Tensor((height, width, in_channels), dtype, "HWC")
    dst = cvcuda.Tensor((height, width, out_channels), dtype, "HWC")

    out = cvcuda.cvtcolor_into(src=src, dst=dst, code=code)
    assert out is dst


@pytest.mark.parametrize("code", _LAB_CODES)
@pytest.mark.parametrize("dtype", [np.uint16, np.int16, np.int32, np.float64])
def test_op_cvtcolor_lab_unsupported_dtype(dtype, code):
    src = cvcuda.Tensor((11, 13, 3), dtype, "HWC")

    with pytest.raises(RuntimeError, match="NVCV_ERROR_INVALID_ARGUMENT"):
        cvcuda.cvtcolor(src, code)


_valid_conversions: list[tuple[cvcuda.ColorConversion, int]] = [
    # BGR <-> RGB (3 channels only for BGR2RGB/RGB2BGR)
    (cvcuda.ColorConversion.BGR2RGB, 3),
    (cvcuda.ColorConversion.RGB2BGR, 3),
    # BGRA <-> BGR (4 channels in, 3 out)
    (cvcuda.ColorConversion.BGRA2BGR, 4),
    (cvcuda.ColorConversion.RGBA2BGR, 4),
    # BGR <-> BGRA (3 channels in, 4 out)
    (cvcuda.ColorConversion.BGR2BGRA, 3),
    (cvcuda.ColorConversion.BGR2RGBA, 3),
    # RGBA <-> BGRA (4 channels)
    (cvcuda.ColorConversion.RGBA2BGRA, 4),
    (cvcuda.ColorConversion.BGRA2RGBA, 4),
    # GRAY conversions (1-ch in for GRAY2*, 3-ch in for *2GRAY)
    (cvcuda.ColorConversion.GRAY2BGR, 1),
    (cvcuda.ColorConversion.GRAY2RGB, 1),
    (cvcuda.ColorConversion.BGR2GRAY, 3),
    (cvcuda.ColorConversion.RGB2GRAY, 3),
    # HSV conversions (3 channels)
    (cvcuda.ColorConversion.HSV2RGB, 3),
    (cvcuda.ColorConversion.HSV2BGR, 3),
    (cvcuda.ColorConversion.RGB2HSV, 3),
    (cvcuda.ColorConversion.BGR2HSV, 3),
    # CIE Lab conversions (3 channels)
    (cvcuda.ColorConversion.BGR2Lab, 3),
    (cvcuda.ColorConversion.RGB2Lab, 3),
    (cvcuda.ColorConversion.Lab2BGR, 3),
    (cvcuda.ColorConversion.Lab2RGB, 3),
    (cvcuda.ColorConversion.LBGR2Lab, 3),
    (cvcuda.ColorConversion.LRGB2Lab, 3),
    (cvcuda.ColorConversion.Lab2LBGR, 3),
    (cvcuda.ColorConversion.Lab2LRGB, 3),
]

_invalid_conversions: list[tuple[cvcuda.ColorConversion, int]] = [
    # BGR2RGB requires exactly 3 channels (invalid: 1, 2, 4)
    (cvcuda.ColorConversion.BGR2RGB, 1),
    (cvcuda.ColorConversion.BGR2RGB, 2),
    (cvcuda.ColorConversion.BGR2RGB, 4),
    # RGBA2BGRA requires 4 channels (invalid: 1, 2, 3)
    (cvcuda.ColorConversion.RGBA2BGRA, 1),
    (cvcuda.ColorConversion.RGBA2BGRA, 2),
    (cvcuda.ColorConversion.RGBA2BGRA, 3),
    # GRAY2BGR requires 1 channel (invalid: 2, 3, 4)
    (cvcuda.ColorConversion.GRAY2BGR, 2),
    (cvcuda.ColorConversion.GRAY2BGR, 3),
    (cvcuda.ColorConversion.GRAY2BGR, 4),
    # BGR2GRAY requires 3 channels (invalid: 1, 2, 4)
    (cvcuda.ColorConversion.BGR2GRAY, 1),
    (cvcuda.ColorConversion.BGR2GRAY, 2),
    (cvcuda.ColorConversion.BGR2GRAY, 4),
    # HSV2RGB requires 3 channels (invalid: 1, 2, 4)
    (cvcuda.ColorConversion.HSV2RGB, 1),
    (cvcuda.ColorConversion.HSV2RGB, 2),
    (cvcuda.ColorConversion.HSV2RGB, 4),
    # Every Lab-family conversion requires exactly 3 channels.
    (cvcuda.ColorConversion.BGR2Lab, 1),
    (cvcuda.ColorConversion.BGR2Lab, 2),
    (cvcuda.ColorConversion.BGR2Lab, 4),
    (cvcuda.ColorConversion.RGB2Lab, 1),
    (cvcuda.ColorConversion.RGB2Lab, 2),
    (cvcuda.ColorConversion.RGB2Lab, 4),
    (cvcuda.ColorConversion.Lab2BGR, 1),
    (cvcuda.ColorConversion.Lab2BGR, 2),
    (cvcuda.ColorConversion.Lab2BGR, 4),
    (cvcuda.ColorConversion.Lab2RGB, 1),
    (cvcuda.ColorConversion.Lab2RGB, 2),
    (cvcuda.ColorConversion.Lab2RGB, 4),
    (cvcuda.ColorConversion.LBGR2Lab, 1),
    (cvcuda.ColorConversion.LBGR2Lab, 2),
    (cvcuda.ColorConversion.LBGR2Lab, 4),
    (cvcuda.ColorConversion.LRGB2Lab, 1),
    (cvcuda.ColorConversion.LRGB2Lab, 2),
    (cvcuda.ColorConversion.LRGB2Lab, 4),
    (cvcuda.ColorConversion.Lab2LBGR, 1),
    (cvcuda.ColorConversion.Lab2LBGR, 2),
    (cvcuda.ColorConversion.Lab2LBGR, 4),
    (cvcuda.ColorConversion.Lab2LRGB, 1),
    (cvcuda.ColorConversion.Lab2LRGB, 2),
    (cvcuda.ColorConversion.Lab2LRGB, 4),
]


def _create_input(channels: int, layout: str):
    height, width = 24, 32
    if layout == "HWC":
        shape = (height, width, channels)
    elif layout == "NHWC":
        shape = (1, height, width, channels)
    elif layout == "CHW":
        shape = (channels, height, width)
    else:  # NCHW
        shape = (1, channels, height, width)
    return cvcuda.Tensor(shape, np.uint8, layout)


def _op(code: cvcuda.ColorConversion, channels: int, layout: str):
    cvcuda.cvtcolor(_create_input(channels, layout), code)


_supported_layouts = {"NHWC", "HWC", "NCHW", "CHW"}


@pytest.mark.parametrize(
    "code,channels",
    [pytest.param(c, ch, id=f"{c.name}-{ch}ch") for c, ch in _valid_conversions],
)
@pytest.mark.parametrize("layout", _supported_layouts)
def test_op_cvtcolor_valid_conversions(code, channels, layout):
    _op(code, channels, layout)


@pytest.mark.parametrize(
    "code,channels",
    [pytest.param(c, ch, id=f"{c.name}-{ch}ch") for c, ch in _invalid_conversions],
)
def test_op_cvtcolor_invalid_conversions(code, channels):
    with pytest.raises(RuntimeError):
        _op(code, channels, "NHWC")


def _cvtcolor_op(src):
    return cvcuda.cvtcolor(src, code=cvcuda.ColorConversion.BGR2RGB)


# BGR2RGB channel swaps accept every same-width dtype; the auto-output format inference
# previously failed for the non-U8/U16 ones (it kept the unsigned template kind), which
# made the complement look unsupported.
_supported_dtypes = {
    cvcuda.Type.U8,
    cvcuda.Type.S8,
    cvcuda.Type.U16,
    cvcuda.Type.S16,
    cvcuda.Type.F16,
    cvcuda.Type.S32,
    cvcuda.Type.F32,
    cvcuda.Type.F64,
}
_supported_channels = {3}


@pytest.mark.parametrize("dtype", _supported_dtypes)
@pytest.mark.parametrize("layout", _supported_layouts)
@pytest.mark.parametrize("channels", _supported_channels)
def test_op_cvtcolor_input(dtype, layout, channels):
    cv_tools.assert_layouts(
        _cvtcolor_op, layout, dtype=dtype, wrapper="tensor", channels=channels
    )


@pytest.mark.parametrize("dtype", cv_types.SCALAR_TYPES_SET - _supported_dtypes)
def test_op_cvtcolor_dtype_negative(dtype):
    cv_tools.assert_dtypes(_cvtcolor_op, dtype, wrapper="tensor", negative=True)


@pytest.mark.parametrize("layout", cv_types.IMAGE_LAYOUTS - _supported_layouts)
def test_op_cvtcolor_layout_negative(layout):
    cv_tools.assert_layouts(
        _cvtcolor_op,
        layout,
        dtype=cvcuda.Type.U8,
        wrapper="tensor",
        channels=3,
        negative=True,
    )


@pytest.mark.parametrize("channels", {1, 2, 4})
def test_op_cvtcolor_channels_negative(channels):
    cv_tools.assert_layouts(
        _cvtcolor_op,
        "NHWC",
        dtype=cvcuda.Type.U8,
        wrapper="tensor",
        channels=channels,
        negative=True,
    )


def _cvtcolor_params(dtype, layout, channels):
    return {"code": cvcuda.ColorConversion.BGR2RGB}


def _cvtcolor_varshape_params(dtype, layout, channels):
    return {"code": cvcuda.ColorConversion.BGR2RGB}


globals().update(
    cv_tools.make_op_tests(
        name="cvtcolor",
        runner_info=[
            ("tensor", cvcuda.cvtcolor, _cvtcolor_params),
            ("image_batch", cvcuda.cvtcolor, _cvtcolor_varshape_params),
        ],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes=_supported_dtypes,
        supported_layouts=_supported_layouts,
        supported_channels={3},
    )
)


# Regression: COLORCVT_MAX and CVT_MAX were sentinel end-of-enum markers
# leaked into Python; they are not real conversion codes and were removed.
@pytest.mark.parametrize("name", ["COLORCVT_MAX", "CVT_MAX"])
def test_color_conversion_sentinels_are_not_exposed(name):
    assert not hasattr(cvcuda.ColorConversion, name)
