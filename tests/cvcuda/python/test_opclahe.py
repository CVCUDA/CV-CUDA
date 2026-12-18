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
import cupy

import numpy as np
import pytest as t
import cvcuda_util as util


RNG = np.random.default_rng(0)


@t.mark.parametrize(
    "input_shape, layout",
    [
        ((1, 64, 80, 1), "NHWC"),
        ((3, 127, 119, 1), "NHWC"),
        ((1, 1, 64, 80), "NCHW"),
        ((3, 1, 127, 119), "NCHW"),
    ],
)
def test_op_clahe(input_shape, layout):
    src = cvcuda.Tensor(input_shape, cvcuda.Type.U8, layout)

    out = cvcuda.clahe(src)
    assert out.layout == src.layout
    assert out.shape == src.shape
    assert out.dtype == src.dtype

    out2 = cvcuda.Tensor(src.shape, src.dtype, src.layout)
    tmp = cvcuda.clahe_into(out2, src, clip_limit=2.0, tile_grid_size=(7, 9))
    assert tmp is out2
    assert out2.layout == src.layout
    assert out2.shape == src.shape
    assert out2.dtype == src.dtype

    stream = cvcuda.Stream()
    out3 = cvcuda.clahe(src, stream=stream)
    assert out3.layout == src.layout
    assert out3.shape == src.shape
    assert out3.dtype == src.dtype

    out4 = cvcuda.Tensor(src.shape, src.dtype, src.layout)
    tmp2 = cvcuda.clahe_into(
        dst=out4,
        src=src,
        clip_limit=2.0,
        tile_grid_size=(7, 9),
        stream=stream,
    )
    assert tmp2 is out4
    assert out4.layout == src.layout
    assert out4.shape == src.shape
    assert out4.dtype == src.dtype


@t.mark.parametrize(
    "input_shape, layout",
    [
        ((64, 80, 1), "HWC"),
        ((127, 119, 1), "HWC"),
        ((1, 64, 80), "CHW"),
        ((1, 127, 119), "CHW"),
    ],
)
def test_op_clahe_hwc(input_shape, layout):
    src = cvcuda.Tensor(input_shape, cvcuda.Type.U8, layout)

    out = cvcuda.clahe(src, clip_limit=2.0, tile_grid_size=(8, 8))
    assert out.layout == src.layout
    assert out.shape == src.shape
    assert out.dtype == src.dtype

    out2 = cvcuda.Tensor(src.shape, src.dtype, src.layout)
    tmp = cvcuda.clahe_into(out2, src, clip_limit=2.0, tile_grid_size=(8, 8))
    assert tmp is out2
    assert out2.layout == src.layout
    assert out2.shape == src.shape
    assert out2.dtype == src.dtype


def test_op_clahe_varshape():
    src = util.create_image_batch(4, cvcuda.Format.Y8, max_size=(127, 121), rng=RNG)

    out = cvcuda.clahe(src)
    assert out.uniqueformat == src.uniqueformat
    assert len(out) == len(src)
    assert out.capacity == src.capacity
    assert out.maxsize == src.maxsize

    tmp = cvcuda.clahe_into(out, src, clip_limit=2.0, tile_grid_size=(8, 8))
    assert tmp is out
    assert out.uniqueformat == src.uniqueformat
    assert len(out) == len(src)
    assert out.capacity == src.capacity
    assert out.maxsize == src.maxsize

    stream = cvcuda.Stream()
    out2 = cvcuda.clahe(src=src, clip_limit=2.0, tile_grid_size=(8, 8), stream=stream)
    assert out2.uniqueformat == src.uniqueformat
    assert len(out2) == len(src)
    assert out2.capacity == src.capacity
    assert out2.maxsize == src.maxsize

    tmp2 = cvcuda.clahe_into(
        dst=out2,
        src=src,
        clip_limit=2.0,
        tile_grid_size=(8, 8),
        stream=stream,
    )
    assert tmp2 is out2
    assert out2.uniqueformat == src.uniqueformat
    assert len(out2) == len(src)
    assert out2.capacity == src.capacity
    assert out2.maxsize == src.maxsize


def test_op_clahe_negative():
    src_rgb = cvcuda.Tensor((1, 32, 48, 4), cvcuda.Type.U8, "NHWC")
    with t.raises(Exception):
        cvcuda.clahe(src_rgb)

    src_rgb_nchw = cvcuda.Tensor((1, 2, 32, 48), cvcuda.Type.U8, "NCHW")
    with t.raises(RuntimeError, match="CLAHE supports only 1 or 3 channels"):
        cvcuda.clahe(src_rgb_nchw)

    src_f16 = cvcuda.Tensor((1, 32, 48, 1), cvcuda.Type.F16, "NHWC")
    with t.raises(Exception):
        cvcuda.clahe(src_f16)

    src = cvcuda.Tensor((1, 32, 48, 1), cvcuda.Type.U8, "NHWC")
    with t.raises(Exception):
        cvcuda.clahe(src, clip_limit=0.0)
    with t.raises(Exception):
        cvcuda.clahe(src, tile_grid_size=(0, 8))
    with t.raises(Exception):
        cvcuda.clahe(src, tile_grid_size=(8, 0))
    with t.raises(Exception):
        cvcuda.clahe(src, tile_grid_size=(-1, 8))


def test_op_clahe_varshape_negative():
    src_rgb = util.create_image_batch(
        3, cvcuda.Format.RGBA8, max_size=(64, 64), rng=RNG
    )
    with t.raises(Exception):
        cvcuda.clahe(src_rgb)

    src_y8 = util.create_image_batch(3, cvcuda.Format.Y8, max_size=(64, 64), rng=RNG)
    with t.raises(Exception):
        cvcuda.clahe(src_y8, tile_grid_size=(0, 8))


@t.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
@t.mark.parametrize("luma_only", [False, True])
def test_clahe_rgb_layout_and_into_parity(layout, luma_only):
    host = np.random.default_rng(123).integers(0, 256, (2, 19, 17, 3), np.uint8)
    if "N" not in layout:
        host = host[0]
    reference_layout = "NHWC" if "N" in layout else "HWC"
    if layout in ("CHW", "NCHW"):
        axes = (2, 0, 1) if layout == "CHW" else (0, 3, 1, 2)
        source_host = host.transpose(axes)
    else:
        source_host = host
    device = cupy.asarray(np.ascontiguousarray(source_host))
    reference_device = cupy.asarray(host)
    cupy.cuda.get_current_stream().synchronize()
    source = cvcuda.as_tensor(device, layout)
    reference = cvcuda.as_tensor(reference_device, reference_layout)
    stream = cvcuda.Stream()
    kwargs = {
        "clip_limit": 2.0,
        "tile_grid_size": (7, 9),
        "luma_only": luma_only,
        "stream": stream,
    }
    expected = cvcuda.clahe(reference, **kwargs)
    allocated = cvcuda.clahe(source, **kwargs)
    destination = cvcuda.Tensor(source.shape, source.dtype, source.layout)
    assert cvcuda.clahe_into(destination, source, **kwargs) is destination
    stream.sync()
    expected_host = cupy.asnumpy(cupy.asarray(expected.cuda()))
    for result in (allocated, destination):
        output = cupy.asnumpy(cupy.asarray(result.cuda()))
        if layout in ("CHW", "NCHW"):
            axes = (1, 2, 0) if layout == "CHW" else (0, 2, 3, 1)
            output = output.transpose(axes)
        np.testing.assert_array_equal(output, expected_host)
        assert result.shape == source.shape
        assert result.dtype == source.dtype
        assert result.layout == source.layout


@t.mark.parametrize("luma_only", [False, True])
def test_clahe_rgb_matches_color_conversion_composition(luma_only):
    host = np.random.default_rng(124).integers(0, 256, (2, 32, 40, 3), np.uint8)
    device = cupy.asarray(host)
    cupy.cuda.get_current_stream().synchronize()
    source = cvcuda.as_tensor(device, "NHWC")
    stream = cvcuda.Stream()
    kwargs = {"clip_limit": 2.0, "tile_grid_size": (8, 8), "stream": stream}
    actual = cvcuda.clahe(source, luma_only=luma_only, **kwargs)
    if luma_only:
        working = cvcuda.cvtcolor(source, cvcuda.ColorConversion.RGB2Lab, stream=stream)
        stream.sync()
        working_host = cupy.asnumpy(cupy.asarray(working.cuda()))
    else:
        working_host = host.copy()
    for channel in range(1 if luma_only else 3):
        end_channel = channel + 1
        plane = cupy.asarray(
            np.ascontiguousarray(working_host[..., channel:end_channel])
        )
        cupy.cuda.get_current_stream().synchronize()
        equalized = cvcuda.clahe(cvcuda.as_tensor(plane, "NHWC"), **kwargs)
        stream.sync()
        working_host[..., channel:end_channel] = cupy.asnumpy(
            cupy.asarray(equalized.cuda())
        )
    if luma_only:
        combined = cupy.asarray(working_host)
        cupy.cuda.get_current_stream().synchronize()
        expected = cvcuda.cvtcolor(
            cvcuda.as_tensor(combined, "NHWC"),
            cvcuda.ColorConversion.Lab2RGB,
            stream=stream,
        )
        stream.sync()
        working_host = cupy.asnumpy(cupy.asarray(expected.cuda()))
    np.testing.assert_array_equal(
        cupy.asnumpy(cupy.asarray(actual.cuda())), working_host
    )


@t.mark.parametrize("luma_only", [False, True])
@t.mark.parametrize("image_format", [cvcuda.Format.RGB8, cvcuda.Format.RGB8p])
def test_clahe_rgb_varshape_into_and_tensor_parity(luma_only, image_format):
    host_images = [
        np.random.default_rng(index).integers(0, 256, (height, width, 3), np.uint8)
        for index, (height, width) in enumerate([(1, 1), (3, 2), (19, 17), (24, 40)])
    ]
    device_images = []
    source = cvcuda.ImageBatchVarShape(len(host_images))
    destination = cvcuda.ImageBatchVarShape(len(host_images))
    for host in host_images:
        if image_format == cvcuda.Format.RGB8p:
            device = [
                cupy.asarray(np.ascontiguousarray(host[..., channel]))
                for channel in range(3)
            ]
        else:
            device = cupy.asarray(host)
        device_images.append(device)
        source.pushback(cvcuda.as_image(device, image_format))
        destination.pushback(cvcuda.Image((host.shape[1], host.shape[0]), image_format))
    cupy.cuda.get_current_stream().synchronize()
    stream = cvcuda.Stream()
    kwargs = {
        "clip_limit": 2.0,
        "tile_grid_size": (8, 8),
        "luma_only": luma_only,
        "stream": stream,
    }
    allocated = cvcuda.clahe(source, **kwargs)
    assert cvcuda.clahe_into(destination, source, **kwargs) is destination
    stream.sync()
    result_images = (list(allocated), list(destination))
    for index, host in enumerate(host_images):
        device = cupy.asarray(host)
        cupy.cuda.get_current_stream().synchronize()
        expected = cvcuda.clahe(cvcuda.as_tensor(device, "HWC"), **kwargs)
        stream.sync()
        expected_host = cupy.asnumpy(cupy.asarray(expected.cuda()))
        for images in result_images:
            if image_format == cvcuda.Format.RGB8p:
                output = cupy.asnumpy(cupy.asarray(images[index].cuda())).transpose(
                    1, 2, 0
                )
            else:
                output = cupy.asnumpy(cupy.asarray(images[index].cuda()))
            np.testing.assert_array_equal(output, expected_host)


@t.mark.parametrize("layout", ["NHWC", "NCHW"])
def test_clahe_grayscale_mode_is_bit_exact(layout):
    host = np.random.default_rng(123).integers(0, 256, (2, 19, 17, 1), np.uint8)
    if layout == "NCHW":
        host = np.ascontiguousarray(host.transpose(0, 3, 1, 2))
    device = cupy.asarray(host)
    cupy.cuda.get_current_stream().synchronize()
    source = cvcuda.as_tensor(device, layout)
    stream = cvcuda.Stream()
    kwargs = {"clip_limit": 2.0, "tile_grid_size": (7, 9), "stream": stream}
    default = cvcuda.clahe(source, **kwargs)
    luma = cvcuda.clahe(source, luma_only=True, **kwargs)
    independent = cvcuda.clahe(source, luma_only=False, **kwargs)
    stream.sync()
    expected = cupy.asnumpy(cupy.asarray(default.cuda()))
    for result in (luma, independent):
        np.testing.assert_array_equal(
            cupy.asnumpy(cupy.asarray(result.cuda())), expected
        )


@t.mark.parametrize("clip_limit", [float("nan"), float("inf"), -float("inf")])
def test_clahe_nonfinite_clip_rejected(clip_limit):
    source = cvcuda.Tensor((1, 19, 17, 3), cvcuda.Type.U8, "NHWC")
    with t.raises(RuntimeError, match="finite"):
        cvcuda.clahe(source, clip_limit=clip_limit)


@t.mark.parametrize(
    "image_format", [cvcuda.Format.BGR8, cvcuda.Format.RGBA8, cvcuda.Format.RGBf16]
)
def test_clahe_unsupported_color_format_rejected(image_format):
    source = util.create_image_batch(1, image_format, max_size=(19, 17), rng=RNG)
    with t.raises(RuntimeError, match="CLAHE varshape supports"):
        cvcuda.clahe(source)


@t.mark.parametrize("layout", ["HWC", "NHWC", "CHW", "NCHW"])
@t.mark.parametrize("luma_only", [False, True])
def test_clahe_color_pitched_view_and_in_place(layout, luma_only):
    host = np.random.default_rng(126).integers(0, 256, (2, 19, 17, 3), np.uint8)
    if "N" not in layout:
        host = host[0]
    if layout in ("CHW", "NCHW"):
        host = host.transpose((2, 0, 1) if layout == "CHW" else (0, 3, 1, 2))
    dense = cupy.asarray(np.ascontiguousarray(host))
    padded_shape = list(host.shape)
    width_axis = layout.index("W")
    padded_shape[width_axis] *= 2
    padded = cupy.zeros(padded_shape, dtype=cupy.uint8)
    selection = [slice(None)] * len(host.shape)
    selection[width_axis] = slice(0, host.shape[width_axis])
    pitched = padded[tuple(selection)]
    pitched[...] = dense
    cupy.cuda.get_current_stream().synchronize()
    source = cvcuda.as_tensor(pitched, layout)
    dense_source = cvcuda.as_tensor(dense, layout)
    stream = cvcuda.Stream()
    kwargs = {
        "clip_limit": 2.0,
        "tile_grid_size": (7, 9),
        "luma_only": luma_only,
        "stream": stream,
    }
    expected = cvcuda.clahe(dense_source, **kwargs)
    assert cvcuda.clahe_into(source, source, **kwargs) is source
    stream.sync()
    np.testing.assert_array_equal(
        cupy.asnumpy(pitched), cupy.asnumpy(cupy.asarray(expected.cuda()))
    )
    selection[width_axis] = slice(host.shape[width_axis], None)
    np.testing.assert_array_equal(cupy.asnumpy(padded[tuple(selection)]), 0)
