# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-free coverage for AlphaComposite benchmark submissions and configs."""

import importlib.util
import json
import sys
import types
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from _internal.baselines import expected_case_keys_for_entry, fake_planar_pairing_issues

BENCH_DIR = Path(__file__).resolve().parent.parent


@pytest.fixture
def benchmark(monkeypatch):
    resources = []
    calls = []
    stream = object()
    endpoint_writes = []

    class Array:
        def __init__(self, resource):
            self.resource = resource

        def __getitem__(self, _key):
            return self

        def __setitem__(self, key, value):
            if isinstance(value, np.ndarray):
                self.resource.input_values = value
            else:
                endpoint_writes.append((key, value))

    class Resource(types.SimpleNamespace):
        def cuda(self):
            return self

        def __iter__(self):
            return iter([self] * self.shape[0])

    class Format:
        def __init__(self, name, alpha=None):
            self.name = name
            self.alpha = alpha

        def with_alpha_type(self, alpha):
            return Format(self.name, alpha)

    def create_resource(shape, dtype, device, **kwargs):
        resource = Resource(shape=shape, dtype=dtype, device=device, **kwargs)
        resources.append(resource)
        return resource

    def create_batch(shape, variation, img_format, dtype, device, **kwargs):
        assert variation == 0
        return create_resource(shape, dtype, device, img_format=img_format, **kwargs)

    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.Format = types.SimpleNamespace(
        **{name: Format(name) for name in ("LA8", "LA8p", "RGBA8", "RGBA8p")}
    )
    fake_cvcuda.AlphaType = types.SimpleNamespace(UNASSOCIATED="straight")
    fake_cvcuda.alpha_composite_into = lambda dst, bg, fg, **kwargs: calls.append(
        ("composite", dst, bg, fg, kwargs["stream"])
    )
    fake_cvcuda.reformat_into = lambda dst, src, **kwargs: calls.append(
        ("reformat", dst, src, kwargs["stream"])
    )
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)
    fake_cupy = types.ModuleType("cupy")
    fake_cupy.asarray = lambda resource: Array(resource)
    fake_cupy.arange = np.arange
    fake_cupy.uint32 = np.uint32
    fake_cupy.uint8 = np.uint8
    fake_cupy.cuda = types.SimpleNamespace(
        get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    fake_utils = types.ModuleType("python_bench_utils")
    fake_utils.get_input_kind = lambda value: value
    fake_utils.parse_shape = lambda value: tuple(map(int, value.split("x")))
    fake_utils.get_dtype = lambda _value: "U8"
    fake_utils.get_dtype_size = lambda value: int(value[-1])
    fake_utils.get_num_channels = lambda value: int(value[-1])
    fake_utils.create_tensor = create_resource
    fake_utils.create_image_batch_varshape = create_batch
    fake_utils.create_stream_cache = lambda: lambda _launch: stream
    fake_utils.run_benchmark = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "python_bench_utils", fake_utils)

    spec = importlib.util.spec_from_file_location(
        "bench_alphacomposite_test",
        BENCH_DIR / "python/ops/bench_alphacomposite.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.alphacomposite, resources, calls, stream, endpoint_writes


class State:
    def __init__(self, dtype, layout, input_kind):
        self.axes = {
            "shape": "2x3x5",
            "InOutDataType": dtype,
            "layout": layout,
            "inputKind": input_kind,
        }
        self.reads = []
        self.writes = []
        self.skips = []

    def get_string(self, name):
        return self.axes[name]

    def get_device(self):
        return 0

    def add_global_memory_reads(self, count):
        self.reads.append(count)

    def add_global_memory_writes(self, count):
        self.writes.append(count)

    def skip(self, message):
        self.skips.append(message)


@pytest.mark.parametrize(
    "channels,layout,input_kind",
    [
        *product((2, 4), ("NHWC", "NCHW"), ("Tensor", "VarShape")),
        (2, "NCHW_FAKE", "Tensor"),
        (4, "NCHW_FAKE", "Tensor"),
    ],
)
def test_submission_and_memory_traffic(benchmark, channels, layout, input_kind):
    submit, resources, calls, stream, endpoint_writes = benchmark
    state = State(f"uchar{channels}", layout, input_kind)
    run = submit(state)
    assert not state.skips
    assert calls == []
    assert endpoint_writes == [((0, 0), 0), ((0, 1), 255)]
    assert len(resources) == (6 if layout == "NCHW_FAKE" else 3)
    background, foreground, dst = resources[:3]
    assert background is not foreground
    assert background.fill_mode == foreground.fill_mode == 0
    assert not np.array_equal(background.input_values, foreground.input_values)
    assert dst.fill_mode == 0
    if input_kind == "Tensor":
        expected_layout = "NHWC" if layout == "NHWC" else "NCHW"
        expected_shape = (
            (2, 3, 5, channels) if layout == "NHWC" else (2, channels, 3, 5)
        )
        assert all(resource.layout == expected_layout for resource in resources[:3])
        assert all(resource.shape == expected_shape for resource in resources[:3])
    else:
        expected_format = ("LA8" if channels == 2 else "RGBA8") + (
            "p" if layout == "NCHW" else ""
        )
        assert all(resource.shape == (2, 3, 5, channels) for resource in resources)
        assert all(
            resource.img_format.name == expected_format for resource in resources
        )
        assert all(resource.img_format.alpha == "straight" for resource in resources)

    run(object())
    if layout == "NCHW_FAKE":
        inter_background, inter_foreground, inter_dst = resources[3:]
        assert all(resource.layout == "NHWC" for resource in resources[3:])
        assert all(resource.shape == (2, 3, 5, channels) for resource in resources[3:])
        assert calls == [
            ("reformat", inter_background, background, stream),
            ("reformat", inter_foreground, foreground, stream),
            ("composite", inter_dst, inter_background, inter_foreground, stream),
            ("reformat", dst, inter_dst, stream),
        ]
        assert state.reads == [5 * 2 * 3 * 5 * channels]
        assert state.writes == [4 * 2 * 3 * 5 * channels]
    else:
        assert calls == [("composite", dst, background, foreground, stream)]
        assert state.reads == [2 * 2 * 3 * 5 * channels]
        assert state.writes == [2 * 3 * 5 * channels]


@pytest.mark.parametrize(
    "dtype,layout,input_kind",
    [
        ("float4", "NHWC", "Tensor"),
        ("uchar3", "NHWC", "Tensor"),
        ("uchar4", "INVALID", "Tensor"),
        ("uchar4", "NCHW_FAKE", "VarShape"),
    ],
)
def test_invalid_rows_skip_before_allocation(benchmark, dtype, layout, input_kind):
    submit, resources, calls, _stream, endpoint_writes = benchmark
    state = State(dtype, layout, input_kind)
    assert submit(state) is None
    assert state.skips
    assert resources == calls == state.reads == state.writes == []
    assert endpoint_writes == []


@pytest.mark.parametrize("channels", [2, 4])
def test_input_values_cover_full_alpha_pairs_and_match_layouts(benchmark, channels):
    submit, *_resources = benchmark
    input_values = submit.__globals__["_input_values"]
    shape = (2, 32, 2048, channels)
    background = input_values(shape, False, False)
    foreground = input_values(shape, False, True)
    assert background.dtype == foreground.dtype == np.uint8
    assert background.shape == foreground.shape == shape
    assert not np.array_equal(background, foreground)
    alpha_pairs = background[..., -1].astype(np.uint32) * 256 + foreground[
        ..., -1
    ].astype(np.uint32)
    assert np.unique(alpha_pairs).size == 256 * 256
    for is_foreground, interleaved in ((False, background), (True, foreground)):
        planar = input_values(shape, True, is_foreground)
        assert np.array_equal(planar, interleaved.transpose(0, 3, 1, 2))
        assert np.array_equal(input_values(shape, False, is_foreground), interleaved)
        assert np.array_equal(
            input_values((1, *shape[1:]), False, is_foreground, 1)[0],
            interleaved[1],
        )


def test_config_surface_is_small_and_paired():
    configs = json.loads(
        (BENCH_DIR / "config/operators/alphacomposite.json").read_text()
    )["configs"]
    rows = {
        tier: sum(
            len(expected_case_keys_for_entry(key, entry))
            for key, entry in configs.items()
            if entry["tier"] == tier
        )
        for tier in ("basic", "advanced")
    }
    assert rows == {"basic": 4, "advanced": 7}
    assert fake_planar_pairing_issues(configs) == ()
    shapes_by_dtype = {}
    for entry in configs.values():
        assert isinstance(entry["baselines"], dict)
        assert set(entry["dtypes"]) <= {"uchar2", "uchar4"}
        if entry["tier"] == "basic":
            assert entry["dtypes"] == ["uchar4"]
        shapes_by_dtype.setdefault(entry["dtypes"][0], set()).update(
            entry["string_axes"]["shape"]
        )
    assert all(len(shapes) == 1 for shapes in shapes_by_dtype.values())
