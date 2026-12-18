# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path

import cupy as cp
import cvcuda
import numpy as np
import pytest

# Pillow is not installed on Python 3.10; see versions.env. The fixture
# generator imports it too, so skip before importing from it.
Image = pytest.importorskip("PIL.Image")

from generate_pillowresize_fixtures import canonical  # noqa: E402

FIXTURES = json.loads(
    gzip.decompress(
        Path(__file__).with_name("pillowresize_fixtures.json.gz").read_bytes()
    )
)


def frozen_since_contract(mode, shape, reducing_gap):
    """Whether Pillow releases after the 12.3.0 contract resize this differently.

    Pillow 13 applies reducing_gap to LA and RGBA, and resizes sources with no
    pixels instead of raising. The operator keeps the 12.3.0 behavior, so these
    cases compare against the outputs the fixtures froze from 12.3.0.
    """
    return (mode in ("LA", "RGBA") and reducing_gap is not None) or 0 in shape


def fixture_output(case):
    width, height = case["size"]
    return np.frombuffer(
        bytes.fromhex(case["output"]), dtype=np.dtype(case["dtype"])
    ).reshape(height, width, case["shape"][-1])


def pillow_image(source, mode):
    if mode == "1":
        return Image.fromarray(source[..., 0]).convert("1")
    serialized = source.astype(">u2" if mode == "I;16B" else source.dtype).tobytes()
    return Image.frombytes(mode, (source.shape[1], source.shape[0]), serialized)


def assert_pillow_output(actual, expected, source):
    actual = np.frombuffer(actual, dtype=source.dtype)
    expected = (
        expected if isinstance(expected, np.ndarray) else canonical(expected)
    ).reshape(-1)
    if source.dtype == np.float32:
        finite = source[np.isfinite(source)].astype(np.float64)
        scale = np.max(np.abs(finite), initial=np.finfo(np.float32).tiny)
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=8 * np.finfo(np.float32).eps * scale
        )
    elif source.dtype == np.uint16:
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2)
    else:
        np.testing.assert_array_equal(actual, expected)


def image_format(dtype, channels, planar=False):
    if dtype == np.uint8:
        packed = [
            cvcuda.Format.U8,
            cvcuda.Format._2U8,
            cvcuda.Format.RGB8,
            cvcuda.Format.RGBA8,
        ]
        planes = [
            cvcuda.Format.U8,
            cvcuda.Format._2U8p,
            cvcuda.Format.RGB8p,
            cvcuda.Format.RGBA8p,
        ]
        return (planes if planar else packed)[channels - 1]
    return {
        np.dtype("uint16"): cvcuda.Format.U16,
        np.dtype("int32"): cvcuda.Format.S32,
        np.dtype("float32"): cvcuda.Format.F32,
    }[dtype]


def pillow_input(source, container, size, interp):
    dtype = source.dtype
    channels = source.shape[-1]
    if container.startswith("VarShape"):
        if not source.size:
            pytest.skip("NVCV images cannot represent empty storage")
        planar = container == "VarShapePlanar" and channels > 1
        fmt = image_format(dtype, channels, planar)
        image = cvcuda.Image((source.shape[1], source.shape[0]), fmt)
        storage = cp.asarray(image.cuda())
        storage[...] = cp.asarray(
            source.transpose(2, 0, 1) if planar else source
        ).reshape(storage.shape)
        src = cvcuda.ImageBatchVarShape(1)
        src.pushback(image)
        args = ([tuple(size)], interp)
    else:
        planar = "CHW" in container
        values = source.transpose(2, 0, 1) if planar else source
        shape = (channels, size[1], size[0]) if planar else (size[1], size[0], channels)
        if container.startswith("N"):
            values = values[None]
            shape = (1,) + shape
        src = (
            cvcuda.as_tensor(cp.asarray(np.ascontiguousarray(values)), container)
            if values.size
            else cvcuda.Tensor(values.shape, dtype, container)
        )
        args = (shape, image_format(dtype, channels), interp)
    return src, args


def pillow_output(result, container, channels):
    planar = "CHW" in container or (container == "VarShapePlanar" and channels > 1)
    if container.startswith("VarShape"):
        storage = next(iter(result)).cuda()
        actual = (
            np.stack(
                [cp.asnumpy(cp.asarray(plane)).squeeze() for plane in storage], axis=-1
            )
            if isinstance(storage, list)
            else cp.asnumpy(cp.asarray(storage))
        )
        if planar and not isinstance(storage, list):
            actual = actual.transpose(1, 2, 0)
    else:
        actual = cp.asnumpy(cp.asarray(result.cuda()))
        if container.startswith("N"):
            actual = actual[0]
        if planar:
            actual = actual.transpose(1, 2, 0)
    return np.ascontiguousarray(actual).tobytes()


@pytest.mark.parametrize("case", FIXTURES["cases"])
@pytest.mark.parametrize(
    "container", ["HWC", "CHW", "NHWC", "NCHW", "VarShape", "VarShapePlanar"]
)
def test_pillowresize_pillow_oracle(case, container):
    dtype = np.dtype(case["dtype"])
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=dtype).reshape(
        case["shape"]
    )
    method = {"BILINEAR": "LINEAR", "BICUBIC": "CUBIC"}.get(
        case["filter"], case["filter"]
    )
    interp = getattr(cvcuda.Interp, method) if method else None
    options = {
        "mode": case["mode"],
        "box": case["box"],
        "reducing_gap": case["reducing_gap"],
    }
    image = pillow_image(source, case["mode"])
    resample = getattr(Image.Resampling, case["filter"]) if case["filter"] else None
    src, args = pillow_input(source, container, case["size"], interp)
    frozen = frozen_since_contract(case["mode"], case["shape"], case["reducing_gap"])
    if case.get("error"):
        if not frozen:
            with pytest.raises((ValueError, TypeError)):
                image.resize(
                    tuple(case["size"]), resample, case["box"], case["reducing_gap"]
                )
        with pytest.raises((ValueError, RuntimeError)):
            cvcuda.pillowresize(src, *args, **options)
        return
    expected = (
        fixture_output(case)
        if frozen
        else image.resize(
            tuple(case["size"]), resample, case["box"], case["reducing_gap"]
        )
    )
    result = cvcuda.pillowresize(src, *args, **options)
    assert_pillow_output(
        pillow_output(result, container, source.shape[-1]), expected, source
    )


@pytest.mark.parametrize(
    "container", ["HWC", "CHW", "NHWC", "NCHW", "VarShape", "VarShapePlanar"]
)
def test_pillowresize_inferred_unchanged_axis(container):
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == "F"
        and case["shape"] == [5, 7, 1]
        and case["size"] == [9, 5]
        and case["filter"] == "LANCZOS"
    )
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=np.float32).reshape(
        case["shape"]
    )
    tensor, args = pillow_input(source, container, case["size"], cvcuda.Interp.LANCZOS)
    expected = Image.fromarray(source[..., 0]).resize(
        tuple(case["size"]), Image.Resampling.LANCZOS
    )
    result = cvcuda.pillowresize(tensor, *args)
    assert_pillow_output(pillow_output(result, container, 1), expected, source)


@pytest.mark.parametrize("container", ["NHWC", "NCHW", "VarShape", "VarShapePlanar"])
@pytest.mark.parametrize("method", ["BILINEAR", "LANCZOS"])
@pytest.mark.parametrize(
    "mode,gap",
    [
        ("F", None),
        ("F", 1.0),
        ("F", 2.0),
        ("I;16", None),
        ("I;16B", None),
        ("I;16N", None),
        ("I", None),
    ],
)
def test_pillowresize_numeric_precision(container, method, mode, gap):
    random = np.random.default_rng(317)
    shape = (2160, 3840, 1) if np.equal(gap, 1.0) else (720, 1280, 1)
    if np.equal(gap, 1.0):
        source = np.full(shape, 3162.2776, dtype=np.float32)
    elif mode == "F":
        source = random.uniform(-1, 1, shape).astype(np.float32)
    elif mode == "I":
        source = random.integers(-(2**28), 2**28, shape, dtype=np.int32)
    else:
        source = random.integers(0, 65536, shape, dtype=np.uint16)
    size = (224, 224) if gap else (864, 480)
    box = (0.25, 0.5, 1279.75, 719.5) if np.equal(gap, 2.0) else None
    interp = cvcuda.Interp.LINEAR if method == "BILINEAR" else cvcuda.Interp.LANCZOS
    image = pillow_image(source, mode)
    expected = image.resize(size, getattr(Image.Resampling, method), box, gap)
    tensor, args = pillow_input(source, container, size, interp)
    options = (
        {"mode": mode, "box": box, "reducing_gap": gap}
        if gap or mode in ("I;16B", "I;16N")
        else {}
    )
    result = cvcuda.pillowresize(tensor, *args, **options)
    assert_pillow_output(pillow_output(result, container, 1), expected, source)


@pytest.mark.parametrize("container", ["NHWC", "NCHW", "VarShape", "VarShapePlanar"])
@pytest.mark.parametrize("box", [None, (0.25, 0, 1279.75, 1)])
def test_pillowresize_long_filter_precision(container, box):
    source = np.ones((1, 1280, 1), dtype=np.float32)
    expected = pillow_image(source, "F").resize((1, 1), Image.Resampling.HAMMING, box)
    tensor, args = pillow_input(source, container, (1, 1), cvcuda.Interp.HAMMING)
    result = cvcuda.pillowresize(tensor, *args, box=box)
    assert_pillow_output(pillow_output(result, container, 1), expected, source)


@pytest.mark.parametrize("container", ["NHWC", "VarShape"])
@pytest.mark.parametrize(
    "width,height,method,value",
    [
        (32, 1, "BILINEAR", 0.013335214),
        (32, 32, "BILINEAR", 0.013335214),
        (64, 64, "BILINEAR", 0.013335214),
        (128, 128, "HAMMING", 0.00001),
    ],
)
def test_pillowresize_fp32_precision_budget(container, width, height, method, value):
    source = np.full((height, width, 1), value, dtype=np.float32)
    expected = pillow_image(source, "F").resize(
        (1, 1), getattr(Image.Resampling, method)
    )
    interp = cvcuda.Interp.LINEAR if method == "BILINEAR" else cvcuda.Interp.HAMMING
    tensor, args = pillow_input(source, container, (1, 1), interp)
    result = cvcuda.pillowresize(tensor, *args)
    assert_pillow_output(pillow_output(result, container, 1), expected, source)


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "unknown"},
        {"mode": "RGBA"},
        {"box": (0, 0, 8, 5)},
        {"box": (2, 0, 1, 4)},
        {"box": (0, 0, float("inf"), 5)},
        {"reducing_gap": 0.5},
        {"reducing_gap": float("nan")},
    ],
)
def test_pillowresize_invalid_parameters(options):
    source = cvcuda.Tensor((5, 7, 3), np.uint8, "HWC")
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.pillowresize(source, (2, 3, 3), cvcuda.Format.RGB8, **options)


@pytest.mark.parametrize("planar", [False, True])
def test_pillowresize_infers_lab_image_mode(planar):
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == "LAB"
        and case["filter"] == "BICUBIC"
        and case["box"] is None
        and case["reducing_gap"] is None
        and case["size"] == [9, 7]
    )
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=np.uint8).reshape(
        case["shape"]
    )
    image = cvcuda.Image(
        (source.shape[1], source.shape[0]),
        cvcuda.Format.LAB8p if planar else cvcuda.Format.LAB8,
    )
    storage = cp.asarray(image.cuda())
    storage[...] = cp.asarray(source.transpose(2, 0, 1) if planar else source).reshape(
        storage.shape
    )
    cp.cuda.get_current_stream().synchronize()
    batch = cvcuda.ImageBatchVarShape(1)
    batch.pushback(image)
    output = cvcuda.pillowresize(batch, [tuple(case["size"])])
    expected = pillow_image(source, "LAB").resize(tuple(case["size"]))
    actual = cp.asnumpy(cp.asarray(next(iter(output)).cuda()))
    if planar:
        actual = actual.transpose(1, 2, 0)
    assert np.ascontiguousarray(actual).tobytes() == canonical(expected).tobytes()


def test_pillowresize_into_and_per_sample_boxes():
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == "RGB"
        and case["filter"] == "BICUBIC"
        and case["box"]
        and case["size"] == [3, 2]
    )
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=np.uint8).reshape(
        case["shape"]
    )
    tensor = cvcuda.as_tensor(cp.asarray(np.stack([source, source])), "NHWC")
    destination = cvcuda.Tensor((2, 2, 3, 3), np.uint8, "NHWC")
    boxes = [case["box"], [0, 0, 7, 5]]
    assert (
        cvcuda.pillowresize_into(
            destination,
            tensor,
            cvcuda.Format.RGB8,
            mode="RGB",
            box=boxes,
        )
        is destination
    )
    image = pillow_image(source, "RGB")
    expected = np.stack(
        [canonical(image.resize(tuple(case["size"]), box=box)) for box in boxes]
    )
    assert cp.asnumpy(cp.asarray(destination.cuda())).tobytes() == expected.tobytes()
    with pytest.raises((ValueError, RuntimeError)):
        cvcuda.pillowresize_into(tensor, tensor, cvcuda.Format.RGB8, mode="RGB")


@pytest.mark.parametrize("mode", ["RGB", "F", "I;16"])
@pytest.mark.parametrize("layout", ["NHWC", "NCHW", "VarShape", "VarShapePlanar"])
@pytest.mark.parametrize("batch_size", [3, 192])
def test_pillowresize_uniform_batch_pillow_oracle(mode, layout, batch_size):
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == mode
        and case["filter"] == "BICUBIC"
        and case["box"] is None
        and case["reducing_gap"] is None
        and case["size"] == [9, 7]
    )
    dtype = np.dtype(case["dtype"])
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=dtype).reshape(
        case["shape"]
    )
    width, height = case["size"]
    channels = source.shape[-1]
    source = np.stack([source, np.zeros_like(source), source])
    expected = np.stack(
        [
            canonical(pillow_image(image, mode).resize(tuple(case["size"])))
            for image in source
        ]
    )
    source = np.tile(source, (batch_size // 3, 1, 1, 1))
    expected = np.tile(expected, (batch_size // 3, 1, 1, 1))
    if layout.startswith("VarShape"):
        images = [
            next(
                iter(pillow_input(image, layout, case["size"], cvcuda.Interp.CUBIC)[0])
            )
            for image in source
        ]
        batch = cvcuda.ImageBatchVarShape(batch_size)
        for image in reversed(images):
            batch.pushback(image)
        result = cvcuda.pillowresize(
            batch, [tuple(case["size"])] * batch_size, mode=mode
        )
        actual = []
        for image in result:
            single = cvcuda.ImageBatchVarShape(1)
            single.pushback(image)
            actual.append(pillow_output(single, layout, channels))
        assert_pillow_output(b"".join(actual), expected, source)
        return
    if layout == "NCHW":
        source = source.transpose(0, 3, 1, 2).copy()
    tensor = cvcuda.as_tensor(cp.asarray(source), layout)
    shape = (
        (batch_size, channels, height, width) if layout == "NCHW" else expected.shape
    )
    result = cvcuda.pillowresize(
        tensor, shape, image_format(dtype, channels), mode=mode
    )
    actual = cp.asnumpy(cp.asarray(result.cuda()))
    if layout == "NCHW":
        actual = actual.transpose(0, 2, 3, 1)
    assert_pillow_output(actual.tobytes(), expected, source)


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "LAB", "I", "F", "I;16", "I;16B"])
@pytest.mark.parametrize("container", ["NHWC", "NCHW"])
@pytest.mark.parametrize(
    "interp,size",
    [("BICUBIC", (512, 24)), ("BILINEAR", (2048, 96)), ("BILINEAR", (2045, 95))],
)
def test_pillowresize_aligned_pillow_oracle(mode, container, interp, size):
    case = next(case for case in FIXTURES["cases"] if case["mode"] == mode)
    dtype = np.dtype(case["dtype"])
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=dtype).reshape(
        case["shape"]
    )
    source = np.ascontiguousarray(np.tile(source, (48, 1024, 1))[:48, :1024])
    expected = pillow_image(source, mode).resize(
        size, getattr(Image.Resampling, interp)
    )
    tensor, args = pillow_input(
        source,
        container,
        size,
        cvcuda.Interp.CUBIC if interp == "BICUBIC" else cvcuda.Interp.LINEAR,
    )
    result = cvcuda.pillowresize(tensor, *args, mode=mode)
    assert_pillow_output(
        pillow_output(result, container, source.shape[-1]), expected, source
    )


@pytest.mark.parametrize("height", [2, 524281])
@pytest.mark.parametrize("mode", [None, "RGB"])
def test_pillowresize_linear2x_rounding_and_grid_limit(height, mode):
    source = np.tile(np.array([[[0, 6, 0], [6, 0, 6]]], dtype=np.uint8), (height, 1, 1))
    size = (4, 2 * height)
    expected = Image.fromarray(source).resize(size, Image.Resampling.BILINEAR)
    tensor, args = pillow_input(source, "NHWC", size, cvcuda.Interp.LINEAR)
    output = cvcuda.pillowresize(tensor, *args, mode=mode)
    assert pillow_output(output, "NHWC", 3) == expected.tobytes()


def test_pillowresize_one_axis_overlap_snapshot():
    pixels = np.array([[[0, 0, 0], [100, 100, 100]]], dtype=np.uint8)
    storage = cp.asarray(pixels.reshape(-1))
    source = cvcuda.as_tensor(storage.reshape(1, 2, 3), "HWC")
    destination = cvcuda.as_tensor(storage[1:4].reshape(1, 1, 3), "HWC")
    cvcuda.pillowresize_into(destination, source, cvcuda.Format.RGB8, cvcuda.Interp.BOX)
    expected = Image.fromarray(pixels).resize((1, 1), Image.Resampling.BOX)
    assert cp.asnumpy(storage[1:4]).tobytes() == expected.tobytes()


def test_pillowresize_vertical_first_cross_sample_snapshot():
    pixels = [cp.full((101, 1, 3), value, dtype=cp.uint8) for value in (0, 255)]
    sources = [cvcuda.as_image(pixel, cvcuda.Format.RGB8) for pixel in pixels]
    source = cvcuda.ImageBatchVarShape(2)
    source.pushback(sources)
    destination = cvcuda.ImageBatchVarShape(2)
    for pixel in reversed(pixels):
        destination.pushback(
            cvcuda.as_image(
                pixel.reshape(-1)[:6].reshape(1, 2, 3),
                cvcuda.Format.RGB8,
            )
        )
    cvcuda.pillowresize_into(destination, source, cvcuda.Interp.BOX)
    for pixel, value in zip(reversed(pixels), (0, 255)):
        expected = Image.new("RGB", (1, 101), (value,) * 3).resize(
            (2, 1), Image.Resampling.BOX
        )
        assert cp.asnumpy(pixel.reshape(-1)[:6]).tobytes() == expected.tobytes()


def test_pillowresize_varshape_large_row_stride():
    stride = 1 << 30
    required = 2 * stride + 2
    if cp.cuda.runtime.memGetInfo()[0] < required + (128 << 20):
        pytest.skip("Requires 2 GiB of free device memory")
    storage = cp.empty(required, dtype=cp.uint8)
    pixels = cp.ndarray(
        (3, 2, 1), dtype=cp.uint8, memptr=storage.data, strides=(stride, 1, 1)
    )
    source = np.array([[0, 6], [6, 0], [0, 6]], dtype=np.uint8)
    pixels[...] = cp.asarray(source[..., None])
    batch = cvcuda.ImageBatchVarShape(1)
    batch.pushback(cvcuda.as_image(pixels, cvcuda.Format.U8))
    output = cvcuda.pillowresize(batch, [(3, 4)], cvcuda.Interp.LINEAR, mode="L")
    expected = Image.fromarray(source).resize((3, 4), Image.Resampling.BILINEAR)
    assert pillow_output(output, "VarShape", 1) == expected.tobytes()


@pytest.mark.parametrize("mode", ["L", "La", "RGB", "RGBa", "I", "F", "I;16"])
def test_pillowresize_inferred_default(mode):
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == mode and case["filter"] is None
    )
    dtype = np.dtype(case["dtype"])
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=dtype).reshape(
        case["shape"]
    )
    tensor = cvcuda.as_tensor(cp.asarray(source), "HWC")
    result = cvcuda.pillowresize(
        tensor, (2, 3, source.shape[-1]), image_format(dtype, source.shape[-1])
    )
    expected = pillow_image(source, mode).resize(tuple(case["size"]))
    assert_pillow_output(
        cp.asnumpy(cp.asarray(result.cuda())).tobytes(), expected, source
    )


@pytest.mark.parametrize(
    "mode,method", [("L", "NEAREST"), ("P", "BICUBIC"), ("RGBA", "BICUBIC")]
)
def test_pillowresize_nan_gap_bypass(mode, method):
    case = next(
        case
        for case in FIXTURES["cases"]
        if case["mode"] == mode and case["filter"] == method and case["size"] == [9, 7]
    )
    source = np.frombuffer(bytes.fromhex(case["source"]), dtype=np.uint8).reshape(
        case["shape"]
    )
    tensor = cvcuda.as_tensor(cp.asarray(source), "HWC")
    interp = cvcuda.Interp.NEAREST if method == "NEAREST" else cvcuda.Interp.CUBIC
    result = cvcuda.pillowresize(
        tensor,
        (7, 9, source.shape[-1]),
        image_format(source.dtype, source.shape[-1]),
        interp,
        mode=mode,
        reducing_gap=float("nan"),
    )
    # 12.3.0 ignores reducing_gap for RGBA, so the case's own gap-free output is
    # the reference; later Pillow releases raise on a NaN gap there instead.
    expected = (
        fixture_output(case)
        if frozen_since_contract(mode, case["shape"], float("nan"))
        else canonical(
            pillow_image(source, mode).resize(
                tuple(case["size"]),
                getattr(Image.Resampling, method),
                reducing_gap=float("nan"),
            )
        )
    )
    assert cp.asnumpy(cp.asarray(result.cuda())).tobytes() == expected.tobytes()
