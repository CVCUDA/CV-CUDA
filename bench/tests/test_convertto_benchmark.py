# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-free coverage for explicit dense ConvertTo workloads and legacy defaults."""

import hashlib
import importlib.util
import json
import sys
import types
from itertools import product
from pathlib import Path
from unittest.mock import Mock

import pytest
import pandas as pd
import run_bench

from _internal.baselines import expected_case_keys_for_entry, load_config_index
from config.load_config import generate_axis_args, load_bench_config


BENCH_DIR = Path(__file__).resolve().parent.parent
NEW_CONFIG = "convertto_planar_rgb_u8_f32_vlm_advanced"
SHAPES = ("464x448x448", "240x480x854", "48x1080x1920")
MODES = ("identity", "scale255", "affine")


def _config():
    return json.loads((BENCH_DIR / "config/operators/convertto.json").read_text())


def _load_benchmark(monkeypatch):
    monkeypatch.setitem(sys.modules, "cvcuda", types.ModuleType("cvcuda"))
    utils = types.ModuleType("python_bench_utils")
    utils.get_input_kind = lambda value: value
    utils.parse_shape = lambda value: tuple(map(int, value.split("x")))
    utils.get_dtype = lambda value: value
    utils.get_dtype_size = lambda value: 3
    utils.get_num_channels = lambda value: 3
    utils.create_stream_cache = lambda: lambda launch: "stream"
    utils.run_benchmark = lambda *args, **kwargs: None
    utils.create_tensor = lambda *args, **kwargs: object()
    monkeypatch.setitem(sys.modules, "python_bench_utils", utils)
    spec = importlib.util.spec_from_file_location(
        "bench_convertto_test", BENCH_DIR / "python/ops/bench_convertto.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _state(**changes):
    values = {
        "execution": "BlockedCold",
        "storage": "Contiguous",
        "InOutDataType": "uchar3",
        "layout": "NCHW",
        "inputKind": "Tensor",
        "outDataType": "float32",
        "shape": "32x480x854",
        "scaleMode": "affine",
    }
    values.update(changes)
    reasons = []
    return types.SimpleNamespace(
        values=values,
        get_string=values.__getitem__,
        skip=reasons.append,
        skipped=reasons,
        get_device=lambda: 0,
        add_global_memory_reads=lambda value: None,
        add_global_memory_writes=lambda value: None,
    )


def test_legacy_case_keys_and_default_axis_selection_are_preserved():
    config = _config()
    index = load_config_index(
        paths=[BENCH_DIR / "config/operators/convertto.json"],
        sku_map_path=BENCH_DIR / "config/sku_map.json",
    )
    keys = sorted(
        case
        for ref in index.refs_by_key.values()
        if ref.key not in (NEW_CONFIG, "convertto_uchar3_limited_range_advanced")
        for case in expected_case_keys_for_entry(ref.key, ref.entry)
    )
    assert len(keys) == 46
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == (
        "e70d21d3fcf5891668b8f72238e1f1e51ecef46c7347588fef0b7f55773f3d65"
    )
    for name, entry in config["configs"].items():
        if name == NEW_CONFIG:
            continue
        axes = generate_axis_args(name, {name: dict(entry, benchmark="convertto")})
        assert axes.count("storage=Native") == 1
        assert axes.count("execution=Sync") == 1
        assert "storage=Contiguous" not in axes
        assert "execution=BlockedCold" not in axes


def test_dense_cases_expand_to_exact_nine_explicit_keys():
    entry = _config()["configs"][NEW_CONFIG]
    assert entry["tier"] == "advanced"
    assert entry["dtypes"] == ["uchar3"]
    assert entry["warmup_iterations"] == 200
    assert entry["metadata"]["calibration_target_us"] == [1000, 1500]
    assert entry["string_axes"] == {
        "shape": list(SHAPES),
        "outDataType": ["float32"],
        "scaleMode": list(MODES),
        "layout": ["NCHW"],
        "inputKind": ["Tensor"],
        "storage": ["Contiguous"],
        "execution": ["BlockedCold"],
    }
    expected = {
        f"{NEW_CONFIG}[InOutDataType=uchar3][shape={shape}]"
        f"[outDataType=float32][scaleMode={mode}][layout=NCHW]"
        "[inputKind=Tensor][storage=Contiguous][execution=BlockedCold]"
        for shape, mode in product(SHAPES, MODES)
    }
    assert set(expected_case_keys_for_entry(NEW_CONFIG, entry)) == expected
    axes = generate_axis_args(
        NEW_CONFIG, {NEW_CONFIG: dict(entry, benchmark="convertto")}, sku="default"
    )
    assert axes.count("storage=Contiguous") == axes.count("execution=BlockedCold") == 1
    assert "storage=Native" not in axes and "execution=Sync" not in axes


@pytest.mark.parametrize("execution", [None, "Sync"])
def test_legacy_execution_and_storage_default_to_native_sync(monkeypatch, execution):
    module = _load_benchmark(monkeypatch)
    state = _state(execution=execution)
    state.values.pop("storage")
    if execution is None:
        state.values.pop("execution")
    assert module.convertto_execution(state) == "Sync"
    assert callable(module.convertto(state))
    assert not state.skipped


@pytest.mark.parametrize("shape,mode", product(SHAPES, MODES))
def test_blocked_execution_accepts_all_nine_configured_cases(monkeypatch, shape, mode):
    module = _load_benchmark(monkeypatch)
    state = _state(shape=shape, scaleMode=mode)
    assert module.convertto_execution(state) == "BlockedCold"
    assert not state.skipped


@pytest.mark.parametrize(
    "shape,mode",
    product(
        (
            "464x448x448",
            "240x480x854",
            "48x1080x1920",
            "672x448x448",
            "304x480x854",
            "72x1080x1920",
        ),
        MODES,
    ),
)
def test_blocked_execution_accepts_reference_sized_workloads(monkeypatch, shape, mode):
    module = _load_benchmark(monkeypatch)
    state = _state(shape=shape, scaleMode=mode)
    assert module.convertto_execution(state) == "BlockedCold"
    assert not state.skipped


@pytest.mark.parametrize(
    "shape",
    ["1x17x33", "2x448x448", "31x448x448", "32x480x855", "891x448x448"],
)
def test_blocked_execution_accepts_general_valid_sizes(monkeypatch, shape):
    module = _load_benchmark(monkeypatch)
    state = _state(shape=shape)
    assert module.convertto_execution(state) == "BlockedCold"
    assert not state.skipped


@pytest.mark.parametrize(
    "change",
    [
        {"execution": "invalid"},
        {"execution": "blockedcold"},
        {"storage": "Native"},
        {"layout": "NHWC"},
        {"layout": "NCHW_FAKE"},
        {"inputKind": "VarShape"},
        {"InOutDataType": "uchar4"},
        {"outDataType": "uint8"},
        {"shape": "0x448x448"},
        {"shape": "-32x448x448"},
        {"shape": "32x0x448"},
        {"shape": "32x448x0"},
        {"shape": "32x-1x448"},
        {"shape": "32x448x-1"},
        {"shape": "892x448x448"},
        {"shape": "87x1080x1920"},
        {"scaleMode": "invalid"},
    ],
)
def test_blocked_execution_rejects_unproven_paths(monkeypatch, change):
    module = _load_benchmark(monkeypatch)
    state = _state(**change)
    assert module.convertto_execution(state) is None
    assert len(state.skipped) == 1


def test_contiguous_storage_rejects_padding_before_timing(monkeypatch):
    module = _load_benchmark(monkeypatch)
    cupy = types.ModuleType("cupy")
    cupy.asarray = lambda tensor: tensor
    monkeypatch.setitem(sys.modules, "cupy", cupy)
    module.create_tensor = lambda *args, **kwargs: types.SimpleNamespace(
        cuda=lambda: types.SimpleNamespace(strides=(96 * 480 * 864, 480 * 864, 864, 1))
    )
    with pytest.raises(AssertionError):
        module.convertto(_state())


def test_legacy_native_sync_columns_preserve_cpp_python_parity():
    row = {
        "config_key": "legacy",
        "Benchmark": "convertto",
        "InOutDataType": "uchar3",
        "shape": "32x480x854",
        "layout": "NCHW",
        "inputKind": "Tensor",
        "outDataType": "float32",
        "scaleMode": "affine",
        "GPU Time (µs)": 10.0,
        "GPU Noise (%)": 1.0,
    }
    cpp = pd.DataFrame([dict(row, Language="cpp", storage="Native", execution="Sync")])
    python = pd.DataFrame([dict(row, Language="python")])
    cpp = run_bench._legacy_benchmark_axis_defaults("convertto", {}, cpp)
    processor = run_bench.ResultsProcessor(10.0, 10.0, 100.0)
    results = processor.process([cpp, python])
    assert results["Status"].eq("PASS").all()
    assert not processor.validate(results).has_errors


@pytest.mark.parametrize(
    "axis,value", [("storage", "Contiguous"), ("execution", "BlockedCold")]
)
@pytest.mark.parametrize("declared", [False, True])
def test_explicit_or_nondefault_axes_remain_visible(axis, value, declared):
    entry = {"string_axes": {axis: [value]}} if declared else {}
    frame = pd.DataFrame([{axis: value}])
    result = run_bench._legacy_benchmark_axis_defaults("convertto", entry, frame)
    assert result[axis].tolist() == [value]


def _load_limited_range_benchmark(monkeypatch):
    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.convertto_into = Mock()
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)
    fake_utils = types.ModuleType("python_bench_utils")
    fake_utils.get_input_kind = lambda name: name
    fake_utils.parse_shape = lambda shape: tuple(map(int, shape.split("x")))
    fake_utils.get_dtype = lambda dtype: dtype
    fake_utils.get_dtype_size = lambda dtype: {"uchar3": 3, "uint8": 1}[dtype]
    fake_utils.get_num_channels = lambda dtype: 3
    fake_utils.create_tensor = lambda *args, **kwargs: object()
    fake_utils.create_stream_cache = lambda: lambda launch: launch
    fake_utils.run_benchmark = lambda *args: None
    monkeypatch.setitem(sys.modules, "python_bench_utils", fake_utils)
    spec = importlib.util.spec_from_file_location(
        "bench_convertto_test", BENCH_DIR / "python/ops/bench_convertto.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "mode,coefficients",
    [
        ("affine", (0.123, 0.456)),
        ("identity", (1.0, 0.0)),
        ("limited_range", (219.0 / 255.0, 16.0)),
    ],
)
def test_convertto_scale_modes_reach_submission(monkeypatch, mode, coefficients):
    benchmark = _load_limited_range_benchmark(monkeypatch)

    class State:
        def get_string(self, name):
            return {
                "shape": "1x224x224",
                "InOutDataType": "uchar3",
                "outDataType": "uint8",
                "scaleMode": mode,
                "layout": "NHWC",
                "inputKind": "Tensor",
            }[name]

        def get_device(self):
            return 0

        def add_global_memory_reads(self, size):
            assert size == 224 * 224 * 3

        def add_global_memory_writes(self, size):
            assert size == 224 * 224 * 3

    launch = object()
    benchmark.convertto(State())(launch)
    submission = benchmark.cvcuda.convertto_into.call_args.kwargs
    assert (submission["scale"], submission["offset"]) == coefficients
    assert submission["stream"] is launch


def test_convertto_limited_range_uses_calibrated_workload():
    config_key = "convertto_uchar3_limited_range_advanced"
    entry = load_bench_config()[config_key]
    assert entry["tier"] == "advanced"
    assert entry["dtypes"] == ["uchar3"]
    assert entry["string_axes"] == {
        "shape": ["152x1080x1920"],
        "outDataType": ["uint8"],
        "scaleMode": ["limited_range"],
        "layout": ["NHWC"],
        "inputKind": ["Tensor"],
    }
    keys = expected_case_keys_for_entry(config_key, entry)
    assert len(keys) == len(set(keys)) == 1
    assert all("[scaleMode=limited_range]" in key for key in keys)
    assert set(entry.get("baselines", {})).issubset(keys)
