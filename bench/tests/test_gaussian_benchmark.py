# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-free regression coverage for Gaussian benchmark storage equivalence."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent


def _load_gaussian_benchmark(monkeypatch):
    monkeypatch.setattr(sys, "path", sys.path[:])
    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.Type = types.SimpleNamespace(U8=object(), F16=object(), F32=object())
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)

    fake_utils = types.ModuleType("python_bench_utils")
    fake_utils.get_layout = lambda state: state.get_string("layout")
    fake_utils.get_input_kind = lambda value: value
    fake_utils.parse_shape = lambda value: tuple(map(int, value.split("x")))
    fake_utils.get_dtype = lambda value: {
        "uchar3": fake_cvcuda.Type.U8,
        "half3": fake_cvcuda.Type.F16,
        "float3": fake_cvcuda.Type.F32,
    }[value]
    fake_utils.get_dtype_size = lambda value: {
        "uchar3": 3,
        "half3": 6,
        "float3": 12,
    }[value]
    fake_utils.get_num_channels = lambda _value: 3
    fake_utils.get_format_from_dtype = lambda *_args, **_kwargs: object()
    fake_utils.get_border_type = lambda value: value
    fake_utils.create_image_batch_varshape = lambda *_args, **_kwargs: object()
    fake_utils.create_stream_cache = lambda: object()
    fake_utils.run_benchmark = lambda *_args, **_kwargs: None
    allocations = []

    def create_tensor(
        shape, dtype, device, *, layout, fill_mode, native_allocation=False
    ):
        allocations.append(
            {
                "shape": shape,
                "dtype": dtype,
                "device": device,
                "layout": layout,
                "fill_mode": fill_mode,
                "native_allocation": native_allocation,
            }
        )
        return object()

    fake_utils.create_tensor = create_tensor
    monkeypatch.setitem(sys.modules, "python_bench_utils", fake_utils)
    spec = importlib.util.spec_from_file_location(
        "bench_gaussian_storage_test",
        BENCH_DIR / "python" / "ops" / "bench_gaussian.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, allocations


class State:
    def __init__(self, layout, dtype, input_kind="Tensor"):
        self.values = {
            "shape": "2x16x1279",
            "InOutDataType": dtype,
            "border": "REFLECT",
            "inputKind": input_kind,
            "layout": layout,
        }
        self.skipped = None

    def get_string(self, name):
        return self.values[name]

    def get_float64(self, name):
        assert name == "sigma"
        return 0.5

    def get_device(self):
        return 0

    def add_global_memory_reads(self, _count):
        return None

    def add_global_memory_writes(self, _count):
        return None

    def skip(self, reason):
        self.skipped = reason


@pytest.mark.parametrize("layout", ["NHWC", "NCHW", "NCHW_FAKE"])
@pytest.mark.parametrize("dtype", ["uchar3", "half3", "float3"])
def test_gaussian_tensor_storage_matches_cpp_native_allocation(
    monkeypatch, layout, dtype
):
    module, allocations = _load_gaussian_benchmark(monkeypatch)
    state = State(layout, dtype)

    assert callable(module.gaussian(state))
    assert state.skipped is None
    assert len(allocations) == (4 if layout == "NCHW_FAKE" else 2)
    assert all(allocation["native_allocation"] for allocation in allocations)


def test_gaussian_fake_planar_varshape_skips_before_allocation(monkeypatch):
    module, allocations = _load_gaussian_benchmark(monkeypatch)
    state = State("NCHW_FAKE", "uchar3", "VarShape")

    assert module.gaussian(state) is None
    assert state.skipped == "Fake-planar (NCHW_FAKE) Gaussian benchmark is tensor-only"
    assert allocations == []
