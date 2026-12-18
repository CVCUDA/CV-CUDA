# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for Python benchmark data fills."""

import importlib.util
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest


BENCH_DIR = Path(__file__).resolve().parent.parent


def _load_python_bench_utils(monkeypatch):
    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.Tensor = object
    fake_cvcuda.Stream = types.SimpleNamespace(
        current=types.SimpleNamespace(sync=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)

    fake_cupy = types.ModuleType("cupy")
    fake_cupy.cuda = types.SimpleNamespace(set_allocator=lambda _: None)
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    spec = importlib.util.spec_from_file_location(
        "python_bench_utils_fill_test",
        BENCH_DIR / "python" / "python_bench_utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "dtype_name",
    ["uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64"],
)
@pytest.mark.parametrize("input_kind", ["Tensor", "VarShape"])
def test_random_integer_fill_uses_dtype_bounds(monkeypatch, dtype_name, input_kind):
    bench_utils = _load_python_bench_utils(monkeypatch)
    bench_utils.cvcuda.Type = types.SimpleNamespace(U8="uint8")
    fake_cupy = sys.modules["cupy"]
    fake_cupy.iinfo = np.iinfo
    random_state = np.random.default_rng(0)
    bounds = []

    def randint(low, high, shape, dtype):
        bounds.append((low, high))
        return random_state.integers(low, high, shape, dtype=dtype)

    fake_cupy.random = types.SimpleNamespace(randint=randint)
    shape = (3, 5)
    dtype = np.dtype(dtype_name)
    if input_kind == "Tensor":
        data = bench_utils._make_tensor_data(shape, dtype, True, "HW", "random")
    else:
        data = bench_utils._make_image_data(shape, "random", dtype, True, 0)

    max_value = min(65536, np.iinfo(dtype).max + 1)
    assert bounds == [(0, max_value)]
    assert data.dtype == dtype
    assert data.shape == shape
    assert np.all(data >= 0)
    np.testing.assert_array_equal(
        data, np.random.default_rng(0).integers(0, max_value, shape, dtype=dtype)
    )


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_random_float_fill_keeps_unit_interval(monkeypatch, dtype):
    bench_utils = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.random = types.SimpleNamespace(random=lambda shape: np.full(shape, 0.5))

    data = bench_utils._random_fill((3, 5), dtype, False)

    assert data.dtype == dtype
    np.testing.assert_array_equal(data, np.full((3, 5), 0.5, dtype=dtype))


@pytest.mark.parametrize(
    "fill_mode", ["random", "gradient_h", {"random_int": (2, 5)}, 3]
)
def test_fill_image_data_uses_only_array_dtype(monkeypatch, fill_mode):
    bench_utils = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    for name in ("iinfo", "int32", "arange", "broadcast_to", "full"):
        setattr(fake_cupy, name, getattr(np, name))
    random_state = np.random.default_rng(0)
    fake_cupy.random = types.SimpleNamespace(
        randint=lambda low, high, shape, dtype: random_state.integers(
            low, high, shape, dtype=dtype
        )
    )
    shape = (3, 5, 1)
    dtype = np.uint16
    data = np.empty(shape, dtype=dtype)

    bench_utils._fill_image_data(data, fill_mode, dtype, True, 2)

    if fill_mode == "random":
        expected = np.random.default_rng(0).integers(0, 65536, shape, dtype=dtype)
    elif fill_mode == "gradient_h":
        expected = np.broadcast_to(
            (255 - np.arange(5)).astype(dtype).reshape(1, 5, 1), shape
        )
    elif isinstance(fill_mode, dict):
        expected = np.random.default_rng(0).integers(2, 6, shape, dtype=dtype)
    else:
        expected = np.full(shape, fill_mode, dtype=dtype)
    assert data.shape == shape
    assert data.dtype == dtype
    np.testing.assert_array_equal(data, expected)


@pytest.mark.parametrize(
    "input_kind, layout",
    [(kind, layout) for kind in ("Tensor", "VarShape") for layout in ("NHWC", "NCHW")]
    + [("Tensor", "NCHW_FAKE")],
)
def test_inpaint_masks_preserve_each_input_kind_workload(
    monkeypatch, input_kind, layout
):
    bench_utils = _load_python_bench_utils(monkeypatch)
    monkeypatch.setitem(sys.modules, "python_bench_utils", bench_utils)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.cuda.Device = lambda _device: nullcontext()
    fake_cupy.zeros = np.zeros
    fake_cupy.uint8 = np.uint8
    masks = []

    def capture_mask(data, _format):
        masks.append(data.copy())
        return data

    bench_utils.cvcuda.as_tensor = capture_mask
    bench_utils.cvcuda.as_image = capture_mask
    bench_utils.cvcuda.Format = types.SimpleNamespace(U8="U8")
    bench_utils.cvcuda.ImageBatchVarShape = lambda _count: types.SimpleNamespace(
        pushback=lambda _image: None
    )
    spec = importlib.util.spec_from_file_location(
        "bench_inpaint_fill_test", BENCH_DIR / "python/ops/bench_inpaint.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_dtype", lambda _dtype: "uint8")
    monkeypatch.setattr(module, "get_dtype_size", lambda _dtype: 1)
    monkeypatch.setattr(module, "get_format_from_dtype", lambda *_args, **_kwargs: "U8")
    monkeypatch.setattr(module, "create_tensor", lambda *_args, **_kwargs: object())
    monkeypatch.setattr(
        module, "create_image_batch_varshape", lambda *_args, **_kwargs: object()
    )
    axes = {
        "shape": "2x3x5",
        "InOutDataType": "uint8",
        "inputKind": input_kind,
        "layout": layout,
    }
    state = types.SimpleNamespace(
        get_string=axes.__getitem__,
        get_device=lambda: 0,
        get_float64=lambda _name: 1.0,
        add_global_memory_reads=lambda _count: None,
        add_global_memory_writes=lambda _count: None,
    )

    assert callable(module.inpaint(state))

    expected = np.zeros((3, 5), dtype=np.uint8)
    if input_kind == "Tensor":
        expected[1::2, :] = 1
        assert len(masks) == 1
        for sample in masks[0]:
            np.testing.assert_array_equal(sample[..., 0], expected)
    else:
        expected[:, 1::2] = 1
        assert len(masks) == 2
        for mask in masks:
            np.testing.assert_array_equal(mask, expected)


def test_run_warmup_does_not_require_torch(monkeypatch):
    bench_utils = _load_python_bench_utils(monkeypatch)
    calls = []
    syncs = []
    monkeypatch.setitem(sys.modules, "torch", None)
    bench_utils.cvcuda.Stream.current.sync = lambda: syncs.append(None)

    bench_utils.run_warmup(lambda launch: calls.append(launch), 2)

    assert calls == [None, None]
    assert syncs == [None]


def test_checkerboard_fill_writes_strided_view_without_ravel(monkeypatch):
    bench_utils = _load_python_bench_utils(monkeypatch)
    launches = []

    class StridedArray:
        shape = (3, 11, 17)
        strides = (1056, 96, 4)
        itemsize = 4
        size = 3 * 11 * 17
        dtype = "float32"

        def ravel(self):
            raise AssertionError("pitched image fill must not materialize a dense copy")

    def kernel(grid, block, args):
        launches.append((grid, block, args))

    monkeypatch.setattr(bench_utils, "_checkerboard_kernel_for", lambda _dtype: kernel)

    array = StridedArray()
    bench_utils._checkerboard_fill(array)

    assert len(launches) == 1
    grid, block, args = launches[0]
    assert grid == (3,)
    assert block == (256,)
    assert args[0] is array
    assert tuple(int(value) for value in args[6:10]) == (264, 24, 1, 0)


def test_checkerboard_image_fill_uses_pixel_parity_for_packed_channels(monkeypatch):
    bench_utils = _load_python_bench_utils(monkeypatch)
    fills = []

    class PackedImage:
        shape = (11, 17, 3)

        def __getitem__(self, key):
            return key

    monkeypatch.setattr(bench_utils, "_checkerboard_fill", fills.append)

    bench_utils._checkerboard_fill_image(PackedImage())

    assert fills == [
        (Ellipsis, 0),
        (Ellipsis, 1),
        (Ellipsis, 2),
    ]


@pytest.mark.parametrize(
    "name, expected", [("F16", "float16"), ("S64", "int64"), ("U64", "uint64")]
)
def test_create_tensor_preserves_dtype(monkeypatch, name, expected):
    bench_utils = _load_python_bench_utils(monkeypatch)
    type_names = (
        "U8",
        "U16",
        "U32",
        "S8",
        "S16",
        "S32",
        "F16",
        "F32",
        "F64",
        "S64",
        "U64",
    )
    fake_type = types.SimpleNamespace(**{name: object() for name in type_names})
    bench_utils.cvcuda.Type = fake_type

    fake_cupy = sys.modules["cupy"]
    for cupy_name in (
        "int64",
        "uint64",
        "uint8",
        "uint16",
        "uint32",
        "int8",
        "int16",
        "int32",
        "float16",
        "float32",
        "float64",
    ):
        setattr(fake_cupy, cupy_name, cupy_name)
    fake_cupy.cuda.Device = lambda _device: nullcontext()
    allocated = []
    fake_cupy.full = lambda _shape, _value, dtype: allocated.append(dtype) or object()
    bench_utils.cvcuda.as_tensor = lambda array, _layout: array

    bench_utils.create_tensor((1,), getattr(fake_type, name), layout="N", fill_mode=0)

    assert allocated == [expected]


@pytest.mark.parametrize(
    ("format_name", "expected_dtype"),
    (("F16", "float16"), ("F64", "float64")),
)
def test_create_varshape_infers_float_dtype(monkeypatch, format_name, expected_dtype):
    bench_utils = _load_python_bench_utils(monkeypatch)
    type_names = (
        "U8",
        "U16",
        "U32",
        "S8",
        "S16",
        "S32",
        "F16",
        "F32",
        "F64",
        "S64",
        "U64",
    )
    fake_type = types.SimpleNamespace(**{name: object() for name in type_names})
    bench_utils.cvcuda.Type = fake_type

    fake_cupy = sys.modules["cupy"]
    for name in (
        "int64",
        "uint64",
        "uint8",
        "uint16",
        "uint32",
        "int8",
        "int16",
        "int32",
        "float16",
        "float32",
        "float64",
    ):
        setattr(fake_cupy, name, name)
    fake_cupy.cuda.Device = lambda _device: nullcontext()
    allocated = []
    fake_cupy.empty = lambda _shape, dtype: allocated.append(dtype) or object()

    class FakeView(dict):
        shape = (1, 1)

    fake_cupy.asarray = lambda _buffer: FakeView()
    monkeypatch.setattr(bench_utils, "_lcg_fill", lambda _array, _seed: None)
    bench_utils.cvcuda.Image = lambda _size, _format: types.SimpleNamespace(
        cuda=lambda: object()
    )
    bench_utils.cvcuda.ImageBatchVarShape = lambda _capacity: types.SimpleNamespace(
        pushback=lambda _image: None
    )

    bench_utils.create_image_batch_varshape(
        (1, 1, 1),
        0,
        types.SimpleNamespace(planes=1, name=format_name),
        dtype=None,
        fill_mode="lcg",
    )

    assert allocated == [expected_dtype]


def test_preallocated_varshape_batch_rejects_nonempty_without_mutation(monkeypatch):
    bench_utils = _load_python_bench_utils(monkeypatch)

    class FakeBatch:
        capacity = 2

        def __init__(self):
            self.images = [object()]

        def __len__(self):
            return len(self.images)

        def pushback(self, image):
            if len(self.images) == self.capacity:
                raise RuntimeError("capacity exceeded")
            self.images.append(image)

    type_names = (
        "U8",
        "U16",
        "U32",
        "S8",
        "S16",
        "S32",
        "F16",
        "F32",
        "F64",
        "S64",
        "U64",
    )
    fake_type = types.SimpleNamespace(**{name: object() for name in type_names})
    bench_utils.cvcuda.Type = fake_type
    bench_utils.cvcuda.Image = lambda _size, _format: types.SimpleNamespace(
        cuda=lambda: object()
    )
    fake_cupy = sys.modules["cupy"]
    for name in (
        "int64",
        "uint64",
        "uint8",
        "uint16",
        "uint32",
        "int8",
        "int16",
        "int32",
        "float16",
        "float32",
        "float64",
    ):
        setattr(fake_cupy, name, name)
    fake_cupy.cuda.Device = lambda _device: nullcontext()
    fake_cupy.asarray = lambda _buffer: types.SimpleNamespace(fill=lambda _value: None)

    batch = FakeBatch()
    with pytest.raises(ValueError, match="must be empty"):
        bench_utils.create_image_batch_varshape(
            (2, 1, 1),
            0,
            types.SimpleNamespace(planes=1),
            dtype=fake_type.U8,
            fill_mode=0,
            batch=batch,
        )

    assert len(batch) == 1
