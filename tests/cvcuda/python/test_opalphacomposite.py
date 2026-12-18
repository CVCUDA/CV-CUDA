# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import cvcuda
import numpy as np
import pytest

from channel_copy_test_utils import ImageBuffer, read_image

# Pillow is not installed on Python 3.10; see versions.env.
Image = pytest.importorskip("PIL.Image")


def reference(background, foreground):
    mode = "LA" if background.shape[-1] == 2 else "RGBA"
    return np.asarray(
        Image.alpha_composite(
            Image.fromarray(background, mode), Image.fromarray(foreground, mode)
        )
    )


def pattern(height, width, channels, seed):
    values = np.random.default_rng(seed).integers(
        0, 256, (height, width, channels), dtype=np.uint8
    )
    values[0, ::2, -1] = 0
    values[0, 1::2, -1] = 255
    return values


@pytest.mark.parametrize("layout", ["HWC", "CHW", "NHWC", "NCHW"])
@pytest.mark.parametrize("channels", [2, 4])
def test_alpha_composite_tensor_padded(layout, channels):
    height, width = 9, 33
    samples = 2 if "N" in layout else 1
    background = np.stack(
        [pattern(height, width, channels, 17 + sample) for sample in range(samples)]
    )
    foreground = np.stack(
        [pattern(height, width, channels, 29 + sample) for sample in range(samples)]
    )
    expected = np.stack([reference(bg, fg) for bg, fg in zip(background, foreground)])

    def reorder(values):
        if "N" not in layout:
            values = values[0]
        source_layout = "NHWC" if "N" in layout else "HWC"
        return values.transpose(tuple(source_layout.index(axis) for axis in layout))

    expected = reorder(expected)

    def padded(values, salt):
        shape = list(values.shape)
        shape[layout.index("W")] += salt
        shape[layout.index("H")] += 1
        owner = cp.full(shape, 0xA5, dtype=cp.uint8)
        slices = tuple(slice(0, size) for size in values.shape)
        view = owner[slices]
        view[...] = cp.asarray(values)
        return owner, cvcuda.as_tensor(view, layout), slices

    bg_owner, bg, _ = padded(reorder(background), 3)
    fg_owner, fg, _ = padded(reorder(foreground), 5)
    out_owner, out, slices = padded(np.full_like(expected, 0xA5), 7)
    original_bg, original_fg = bg_owner.copy(), fg_owner.copy()
    stream = cvcuda.Stream()
    allocated = cvcuda.alpha_composite(bg, fg, stream=stream)
    assert cvcuda.alpha_composite_into(out, bg, fg, stream=stream) is out
    stream.sync()
    for tensor in (allocated, out):
        np.testing.assert_array_equal(cp.asnumpy(cp.asarray(tensor.cuda())), expected)
    np.testing.assert_array_equal(cp.asnumpy(bg_owner), cp.asnumpy(original_bg))
    np.testing.assert_array_equal(cp.asnumpy(fg_owner), cp.asnumpy(original_fg))
    out_owner[slices] = 0xA5
    assert bool(cp.all(out_owner == 0xA5))


def test_alpha_composite_all_alpha_pairs():
    bg_alpha, fg_alpha = np.meshgrid(np.arange(256), np.arange(256), indexing="ij")
    background = pattern(256, 256, 4, 17)
    foreground = pattern(256, 256, 4, 29)
    background[..., 3] = bg_alpha
    foreground[..., 3] = fg_alpha
    bg = cvcuda.as_tensor(cp.asarray(background), "HWC")
    fg = cvcuda.as_tensor(cp.asarray(foreground), "HWC")
    output = cvcuda.alpha_composite(bg, fg)
    cvcuda.Stream.current.sync()
    np.testing.assert_array_equal(
        cp.asnumpy(cp.asarray(output.cuda())), reference(background, foreground)
    )


@pytest.mark.parametrize(
    "format_name", ["LA8", "LA8p", "RGBA8", "RGBA8p", "BGRA8", "BGRA8p"]
)
def test_alpha_composite_varshape_pillow(format_name):
    image_format = getattr(cvcuda.Format, format_name).with_alpha_type(
        cvcuda.AlphaType.UNASSOCIATED
    )
    channels = image_format.channels
    owners = []
    background, foreground, output = [cvcuda.ImageBatchVarShape(3) for _ in range(3)]
    expected = []
    for height, width in [(1, 1), (5, 17), (9, 33)]:
        bg_values = pattern(height, width, channels, 17)
        fg_values = pattern(height, width, channels, 29)
        gold = reference(bg_values, fg_values)
        if format_name.startswith("BGRA"):
            bg_values = bg_values[..., [2, 1, 0, 3]]
            fg_values = fg_values[..., [2, 1, 0, 3]]
            gold = gold[..., [2, 1, 0, 3]]
        bg = ImageBuffer(
            bg_values, image_format=image_format, planar=image_format.planes > 1, salt=1
        )
        fg = ImageBuffer(
            fg_values, image_format=image_format, planar=image_format.planes > 1, salt=2
        )
        dst = ImageBuffer(
            gold,
            image_format=image_format,
            planar=image_format.planes > 1,
            salt=3,
            initialize=False,
        )
        owners.append((bg, fg, dst))
        background.pushback(bg.image)
        foreground.pushback(fg.image)
        output.pushback(dst.image)
        expected.append(gold)
    stream = cvcuda.Stream()
    allocated = cvcuda.alpha_composite(background, foreground, stream=stream)
    assert (
        cvcuda.alpha_composite_into(output, background, foreground, stream=stream)
        is output
    )
    stream.sync()
    for batch in (allocated, output):
        for image, gold in zip(batch, expected):
            assert image.format == image_format
            np.testing.assert_array_equal(read_image(image), gold)
    for (bg, fg, dst), gold in zip(owners, expected):
        bg.check()
        fg.check()
        dst.put(gold)
        dst.check()


@pytest.mark.parametrize("role", ["background", "foreground", "output"])
@pytest.mark.parametrize("defect", ["dtype", "channels", "shape", "layout", "overlap"])
def test_alpha_composite_rejects_tensors(role, defect):
    channels = 3 if defect == "channels" and role == "background" else 4
    dtype = np.float32 if defect == "dtype" and role == "background" else np.uint8
    shape = (2, 9, 17, channels)
    inputs = {
        name: cvcuda.Tensor(shape, dtype, "NHWC")
        for name in ("background", "foreground", "output")
    }
    invalid = {
        "dtype": lambda: cvcuda.Tensor(shape, np.float32, "NHWC"),
        "channels": lambda: cvcuda.Tensor((2, 9, 17, 3), np.uint8, "NHWC"),
        "shape": lambda: cvcuda.Tensor((2, 9, 18, 4), np.uint8, "NHWC"),
        "layout": lambda: cvcuda.Tensor(shape, np.uint8, "NWCH"),
        "overlap": lambda: inputs["foreground" if role == "output" else "output"],
    }[defect]()
    inputs[role] = invalid
    if defect == "overlap" and role == "output":
        owner = cp.empty((2, 9, 18, 4), dtype=cp.uint8)
        inputs["background"] = cvcuda.as_tensor(owner[:, :, :17], "NHWC")
        inputs["output"] = cvcuda.as_tensor(owner[:, :, 1:], "NHWC")
    with pytest.raises(RuntimeError):
        cvcuda.alpha_composite_into(
            inputs["output"], inputs["background"], inputs["foreground"]
        )


def test_alpha_composite_readonly_alias_and_empty_batches():
    values = pattern(1, 17, 4, 17)
    bg = cvcuda.as_tensor(cp.asarray(values), "HWC")
    out = cvcuda.alpha_composite(bg, bg)
    cvcuda.Stream.current.sync()
    np.testing.assert_array_equal(
        cp.asnumpy(cp.asarray(out.cuda())), reference(values, values)
    )
    empty = cvcuda.ImageBatchVarShape(0)
    assert len(cvcuda.alpha_composite(empty, empty)) == 0


@pytest.mark.parametrize(
    "defect",
    [
        "associated",
        "mismatch",
        "count",
        "size",
        "overlap",
        "output_alias",
        "cmyk",
        "ycck",
        "height",
    ],
)
def test_alpha_composite_rejects_varshape(defect):
    image_format = cvcuda.Format.RGBA8.with_alpha_type(cvcuda.AlphaType.UNASSOCIATED)
    if defect == "associated":
        image_format = image_format.with_alpha_type(cvcuda.AlphaType.ASSOCIATED)
    elif defect in ("cmyk", "ycck"):
        image_format = getattr(cvcuda.Format, defect.upper() + "8").with_alpha_type(
            cvcuda.AlphaType.UNASSOCIATED
        )
    size = (1, 524281) if defect == "height" else (17, 9)
    background, foreground, output = [cvcuda.ImageBatchVarShape(2) for _ in range(3)]
    bg_image = cvcuda.Image(size, image_format, rowalign=1)
    fg_image = cvcuda.Image(size, image_format, rowalign=1)
    dst_image = cvcuda.Image(size, image_format, rowalign=1)
    background.pushback(bg_image)
    foreground.pushback(fg_image)
    output.pushback(dst_image)
    if defect == "mismatch":
        foreground.clear()
        foreground.pushback(
            cvcuda.Image(
                (17, 9),
                cvcuda.Format.BGRA8.with_alpha_type(cvcuda.AlphaType.UNASSOCIATED),
            )
        )
    elif defect == "count":
        foreground.clear()
    elif defect == "size":
        foreground.clear()
        foreground.pushback(cvcuda.Image((18, 9), image_format))
    elif defect == "overlap":
        output.clear()
        output.pushback(bg_image)
    elif defect == "output_alias":
        background.pushback(bg_image)
        foreground.pushback(fg_image)
        output.pushback(dst_image)
    with pytest.raises(RuntimeError, match="NVCV_ERROR_INVALID_ARGUMENT"):
        cvcuda.alpha_composite_into(output, background, foreground)
