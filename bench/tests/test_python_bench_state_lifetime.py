# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regression coverage for Python benchmark state resource lifetime."""

from __future__ import annotations

from unittest.mock import Mock
import gc
import importlib.util
import sys
import types
import weakref
from pathlib import Path

import pytest


BENCH_DIR = Path(__file__).resolve().parent.parent


def _load_python_bench_utils(monkeypatch):
    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.Tensor = object
    cache_clears = []
    fake_cvcuda.clear_cache = lambda: cache_clears.append(None)
    fake_cvcuda.Stream = types.SimpleNamespace(
        current=types.SimpleNamespace(sync=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)

    fake_cupy = types.ModuleType("cupy")
    fake_cupy.cuda = types.SimpleNamespace(
        set_allocator=lambda _: None,
        Device=lambda: types.SimpleNamespace(attributes={"MultiProcessorCount": 8}),
        runtime=types.SimpleNamespace(deviceSynchronize=lambda: None),
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    spec = importlib.util.spec_from_file_location(
        "python_bench_utils_lifetime_test",
        BENCH_DIR / "python" / "python_bench_utils.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, cache_clears


def _raise_system_exit(code):
    raise SystemExit(code)


@pytest.mark.parametrize(
    "selection, expected_kwargs",
    [
        ("default", {"sync": True}),
        ("Sync", {"sync": True}),
        ("BlockedCold", {"sync": False, "batched": False}),
        (None, None),
        ("invalid", None),
        ("sync", None),
        (False, None),
        (["Sync"], None),
        ({"sync": False}, None),
    ],
)
@pytest.mark.parametrize("verified_target", [None, 1005])
def test_execution_selector_runs_once_before_shared_lifecycle(
    monkeypatch, selection, expected_kwargs, verified_target
):
    utils, _ = _load_python_bench_utils(monkeypatch)
    events = []
    callbacks = []
    fake_bench = types.ModuleType("cuda.bench")
    fake_bench.register = lambda fn: (
        callbacks.append(fn) or types.SimpleNamespace(add_string_axis=lambda *_: None)
    )

    class State:
        def get_throttle_threshold(self):
            events.append("read gate")
            return 0.75

        def set_throttle_threshold(self, threshold):
            events.append(("set gate", threshold))

        def exec(self, fn, **kwargs):
            events.append(("exec", kwargs))
            fn("measurement")

    fake_bench.run_all_benchmarks = lambda _args: callbacks[0](State())
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bench = fake_bench
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bench", fake_bench)
    config = types.SimpleNamespace(warmup_iterations=200, dtypes=[])
    monkeypatch.setattr(utils, "load_operator_config", lambda _: (config, []))
    monkeypatch.setattr(utils, "register_axes_from_config", lambda *_: None)
    monkeypatch.setattr(utils.cvcuda, "clear_cache", lambda: events.append("clear"))
    monkeypatch.setattr(
        utils,
        "run_warmup",
        lambda fn, count: (events.append(("warmup", count)), fn(None)),
    )
    monkeypatch.setattr(
        utils,
        "_verify_expected_sm_clock",
        lambda: (events.append("clock"), verified_target)[1],
    )
    sys.modules["cupy"].cuda.Device = lambda: types.SimpleNamespace(
        attributes={"ClockRate": 2_070_000}
    )

    def setup(_state):
        events.append("setup")
        return lambda launch: events.append(("call", launch))

    def selector(_state):
        events.append("select")
        return selection

    kwargs = {} if selection == "default" else {"execution_selector": selector}
    was_enabled = gc.isenabled()
    try:
        if expected_kwargs is None and selection is not None:
            with pytest.raises(ValueError, match="execution_selector must return"):
                utils.run_benchmark("normalize", setup, **kwargs)
        else:
            utils.run_benchmark("normalize", setup, **kwargs)
    finally:
        if was_enabled:
            gc.enable()

    expected = ["clear"]
    if selection != "default":
        expected.append("select")
    if expected_kwargs is not None:
        expected += [
            "setup",
            ("warmup", 200),
            ("call", None),
            "clock",
        ]
        if selection == "BlockedCold" and verified_target is not None:
            expected += ["read gate", ("set gate", 0.75 * 1005 / 2070)]
        expected += [("exec", expected_kwargs), ("call", "measurement")]
    assert events == expected + ["clear"]


@pytest.mark.parametrize("selector", [False, 0, "BlockedCold", {}])
def test_execution_selector_must_be_callable(monkeypatch, selector):
    utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bench = types.ModuleType("cuda.bench")
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bench", fake_cuda.bench)

    with pytest.raises(TypeError, match="execution_selector must be callable"):
        utils.run_benchmark("normalize", pytest.fail, execution_selector=selector)


@pytest.mark.parametrize("layout", ["NHWC", "NCHW", "NCHW_FAKE"])
def test_get_layout_preserves_explicit_value(monkeypatch, layout):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    state = types.SimpleNamespace(get_string=Mock(return_value=layout))

    assert bench_utils.get_layout(state) == layout
    state.get_string.assert_called_once_with("layout")


@pytest.mark.parametrize("exception", [KeyError("layout"), RuntimeError("layout")])
def test_get_layout_defaults_only_when_axis_is_absent(monkeypatch, exception):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    state = types.SimpleNamespace(get_string=Mock(side_effect=exception))

    assert bench_utils.get_layout(state) == "NHWC"
    assert bench_utils.get_layout(state, default="NCHW") == "NCHW"


def test_get_layout_propagates_unexpected_failures(monkeypatch):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    state = types.SimpleNamespace(get_string=Mock(side_effect=ValueError("broken")))

    with pytest.raises(ValueError, match="broken"):
        bench_utils.get_layout(state)


@pytest.mark.parametrize(
    "layout_result, expected",
    [
        ("NHWC", "NHWC"),
        ("NCHW", "NCHW"),
        ("NCHW_FAKE", "NCHW_FAKE"),
        (KeyError("layout"), "NHWC"),
        (RuntimeError("layout"), "NHWC"),
        (ValueError("broken layout"), None),
        (TypeError("broken layout"), None),
    ],
)
def test_erase_layout_lookup_uses_shared_contract(monkeypatch, layout_result, expected):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    monkeypatch.setitem(sys.modules, "python_bench_utils", bench_utils)
    spec = importlib.util.spec_from_file_location(
        "bench_erase_layout_test", BENCH_DIR / "python/ops/bench_erase.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_dtype", lambda _dtype: object())
    layouts = []
    monkeypatch.setattr(
        module,
        "_erase_layout_options",
        lambda _state, layout, *_args: layouts.append(layout),
    )
    axes = {
        "shape": "1x3x5",
        "InOutDataType": "uint8",
        "randomMode": "constant",
        "inputKind": "Tensor",
    }

    def get_string(name):
        if name == "layout":
            if isinstance(layout_result, Exception):
                raise layout_result
            return layout_result
        return axes[name]

    state = types.SimpleNamespace(
        get_string=get_string, get_device=lambda: 0, get_int64=lambda _name: 1
    )
    if expected is None:
        with pytest.raises(type(layout_result), match="broken layout"):
            module.erase(state)
        assert layouts == []
    else:
        assert module.erase(state) is None
        assert layouts == [expected]


def test_run_benchmark_releases_cyclic_resources_before_next_state(monkeypatch, capsys):
    bench_utils, cache_clears = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    clock_checks = []
    kernel_compiles = []
    events = []

    class ClockResult:
        def get(self):
            return [1012.0]

    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: ClockResult()

    def compile_kernel(source, name):
        kernel_compiles.append((source, name))

        def run_kernel(grid, block, _args):
            events.append("clock")
            clock_checks.append((grid, block))

        return run_kernel

    fake_cupy.RawKernel = compile_kernel
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    callbacks = []
    fake_bench = types.ModuleType("cuda.bench")

    class Registration:
        def add_string_axis(self, _name, _values):
            return self

    def register(callback):
        callbacks.append(callback)
        return Registration()

    class State:
        def __init__(self, index):
            self.index = index

        def exec(self, callback, sync):
            assert sync is True
            events.append("exec")
            callback(object())

    def run_all_benchmarks(_args):
        for index in range(2):
            callbacks[0](State(index))

    fake_bench.register = register
    fake_bench.run_all_benchmarks = run_all_benchmarks
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.__path__ = []
    fake_cuda.bench = fake_bench
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bench", fake_bench)

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(synchronize=lambda: None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    config = types.SimpleNamespace(warmup_iterations=1, dtypes=[])
    monkeypatch.setattr(
        bench_utils, "load_operator_config", lambda _operator: (config, [])
    )
    monkeypatch.setattr(
        bench_utils, "register_axes_from_config", lambda _bench, _config: None
    )

    resources = []

    class CyclicResource:
        def __init__(self):
            self.cycle = self

    def benchmark(state):
        if state.index:
            assert resources[-1]() is None
        resource = CyclicResource()
        resources.append(weakref.ref(resource))

        def run(_launch):
            if _launch is None:
                events.append("warmup")
            return resource

        return run

    was_enabled = gc.isenabled()
    gc.collect()
    try:
        bench_utils.run_benchmark("test", benchmark)
    finally:
        gc.collect()
        if was_enabled:
            gc.enable()
        else:
            gc.disable()

    assert gc.isenabled() is was_enabled
    assert len(resources) == 2
    assert all(resource() is None for resource in resources)
    assert len(cache_clears) == 4
    assert len(clock_checks) == 2
    assert events == ["warmup", "clock", "exec"] * 2
    assert kernel_compiles == [(bench_utils._SM_CLOCK_SRC, "measure_sm_clock")]
    assert capsys.readouterr().out.count("SM clock verified: 1012 MHz") == 2
    assert (
        clock_checks
        == [
            (
                (8 * bench_utils._SM_CLOCK_BLOCKS_PER_SM,),
                (bench_utils._SM_CLOCK_THREADS,),
            )
        ]
        * 2
    )


@pytest.mark.parametrize(
    "raw_expected",
    ["", "abc", "0", "-5", "1005 MHz", "0x400", str(2**31)],
)
def test_invalid_expected_sm_clock_is_rejected(monkeypatch, capsys, raw_expected):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", raw_expected)

    with pytest.raises(SystemExit) as exc:
        bench_utils._verify_expected_sm_clock()

    assert exc.value.code == 1
    assert (
        f"SM clock verification error: invalid expected clock '{raw_expected}'"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("raw_expected", ["+1005", " 1005 "])
def test_valid_expected_sm_clock_normalization(monkeypatch, capsys, raw_expected):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [1012.0])
    fake_cupy.RawKernel = lambda _source, _name: lambda _grid, _block, _args: None
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", raw_expected)

    assert bench_utils._verify_expected_sm_clock() == 1005

    assert capsys.readouterr().out == "SM clock verified: 1012 MHz\n"


def test_sm_clock_first_value_outside_tolerance_fails(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]

    class Result:
        def get(self):
            return [1013.0]

    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: Result()
    fake_cupy.RawKernel = lambda _source, _name: lambda _grid, _block, _args: None
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit) as exc:
        bench_utils._verify_expected_sm_clock()

    assert exc.value.code == 1
    assert "SM clock mismatch:" in capsys.readouterr().err


def test_lazy_compile_failure_is_a_probe_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]

    class CompileException(Exception):
        pass

    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [0.0])
    fake_cupy.RawKernel = lambda _source, _name: (
        Mock(side_effect=CompileException("NVRTC unavailable"))
    )
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert (
        "SM clock verification error: device probe could not run: NVRTC unavailable"
        in capsys.readouterr().err
    )


def test_cuda_runtime_failure_is_a_verification_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]

    class CUDARuntimeError(Exception):
        pass

    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [0.0])
    fake_cupy.cuda.runtime.CUDARuntimeError = CUDARuntimeError
    fake_cupy.RawKernel = lambda _source, _name: (
        Mock(side_effect=CUDARuntimeError("launch failed"))
    )
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "SM clock verification error: device probe could not run: launch failed" in (
        capsys.readouterr().err
    )


def test_invalid_multiprocessor_count_is_a_device_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [0.0])
    fake_cupy.RawKernel = lambda _source, _name: lambda _grid, _block, _args: None
    fake_cupy.cuda.Device = lambda: types.SimpleNamespace(
        attributes={"MultiProcessorCount": 0}
    )
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "SM clock device error: invalid multiprocessor count: 0" in (
        capsys.readouterr().err
    )


def test_nonpositive_probe_result_is_a_verification_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.float64 = object()
    fake_cupy.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [0.0])
    fake_cupy.RawKernel = lambda _source, _name: lambda _grid, _block, _args: None
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "SM clock verification error: device probe returned 0 MHz" in (
        capsys.readouterr().err
    )


def test_ambient_cuda_error_is_not_a_clock_protocol_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.cuda.runtime.deviceSynchronize = Mock(
        side_effect=RuntimeError("launch failed")
    )
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert capsys.readouterr().err == "Pre-existing CUDA error: launch failed\n"


def test_missing_cupy_is_a_probe_setup_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "SM clock verification error: probe setup failed:" in (
        capsys.readouterr().err
    )


def test_missing_cuda_synchronize_is_a_probe_setup_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    del fake_cupy.cuda.runtime.deviceSynchronize
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "probe setup failed: CUDA runtime synchronization unavailable" in (
        capsys.readouterr().err
    )


def test_kernel_construction_failure_is_a_probe_setup_error(monkeypatch, capsys):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    fake_cupy = sys.modules["cupy"]
    fake_cupy.RawKernel = Mock(side_effect=RuntimeError("NVRTC unavailable"))
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", "1005")

    with pytest.raises(SystemExit):
        bench_utils._verify_expected_sm_clock()

    assert "SM clock verification error: probe setup failed: NVRTC unavailable" in (
        capsys.readouterr().err
    )


def test_unset_expected_sm_clock_skips_probe(monkeypatch):
    bench_utils, _ = _load_python_bench_utils(monkeypatch)
    monkeypatch.setitem(sys.modules, "cupy", None)
    monkeypatch.setattr(bench_utils.os, "_exit", _raise_system_exit)
    monkeypatch.delenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", raising=False)

    assert bench_utils._verify_expected_sm_clock() is None


@pytest.mark.parametrize("fraction", [0.0, 0.25, 0.75, 1.0])
def test_blocked_cold_gate_preserves_fraction_of_verified_target(monkeypatch, fraction):
    utils, _ = _load_python_bench_utils(monkeypatch)
    sys.modules["cupy"].cuda.Device = lambda: types.SimpleNamespace(
        attributes={"ClockRate": 2_070_000}
    )
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(return_value=fraction),
        set_throttle_threshold=Mock(),
    )

    utils._configure_blocked_cold_clock(state, 1005)

    threshold = state.set_throttle_threshold.call_args.args[0]
    assert threshold * 2_070_000_000 == pytest.approx(fraction * 1_005_000_000)


def test_blocked_cold_without_verified_target_preserves_default_gate(monkeypatch):
    utils, _ = _load_python_bench_utils(monkeypatch)
    monkeypatch.setitem(sys.modules, "cupy", None)
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(side_effect=AssertionError("read gate")),
        set_throttle_threshold=Mock(side_effect=AssertionError("changed gate")),
    )

    utils._configure_blocked_cold_clock(state, None)


@pytest.mark.parametrize("clock", [0, -1, float("nan"), float("inf"), "2070000", True])
def test_blocked_cold_invalid_default_clock_fails_closed(monkeypatch, clock, capsys):
    utils, _ = _load_python_bench_utils(monkeypatch)
    sys.modules["cupy"].cuda.Device = lambda: types.SimpleNamespace(
        attributes={"ClockRate": clock}
    )
    monkeypatch.setattr(utils.os, "_exit", _raise_system_exit)
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(return_value=0.75), set_throttle_threshold=Mock()
    )

    with pytest.raises(SystemExit) as exc:
        utils._configure_blocked_cold_clock(state, 1005)

    assert exc.value.code == 1
    state.set_throttle_threshold.assert_not_called()
    assert "SM clock verification error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    "fraction", [-0.01, 1.01, float("nan"), float("inf"), "0.75", True]
)
def test_blocked_cold_invalid_fraction_fails_closed(monkeypatch, fraction):
    utils, _ = _load_python_bench_utils(monkeypatch)
    sys.modules["cupy"].cuda.Device = lambda: types.SimpleNamespace(
        attributes={"ClockRate": 2_070_000}
    )
    monkeypatch.setattr(utils.os, "_exit", _raise_system_exit)
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(return_value=fraction),
        set_throttle_threshold=Mock(),
    )

    with pytest.raises(SystemExit) as exc:
        utils._configure_blocked_cold_clock(state, 1005)

    assert exc.value.code == 1
    state.set_throttle_threshold.assert_not_called()


@pytest.mark.parametrize("expected", [0, -1005, True, 1005.0, 2**31])
def test_blocked_cold_invalid_verified_target_fails_closed(monkeypatch, expected):
    utils, _ = _load_python_bench_utils(monkeypatch)
    sys.modules["cupy"].cuda.Device = lambda: types.SimpleNamespace(
        attributes={"ClockRate": 2_070_000}
    )
    monkeypatch.setattr(utils.os, "_exit", _raise_system_exit)
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(return_value=0.75), set_throttle_threshold=Mock()
    )

    with pytest.raises(SystemExit):
        utils._configure_blocked_cold_clock(state, expected)

    state.set_throttle_threshold.assert_not_called()


@pytest.mark.parametrize(
    "expected, measured", [("", 1005), ("bad", 1005), ("1005", 1013)]
)
def test_blocked_cold_failed_probe_never_adjusts_or_executes(
    monkeypatch, expected, measured
):
    utils, _ = _load_python_bench_utils(monkeypatch)
    callbacks = []
    fake_bench = types.ModuleType("cuda.bench")
    fake_bench.register = lambda fn: (
        callbacks.append(fn) or types.SimpleNamespace(add_string_axis=lambda *_: None)
    )
    state = types.SimpleNamespace(
        get_throttle_threshold=Mock(), set_throttle_threshold=Mock(), exec=Mock()
    )
    fake_bench.run_all_benchmarks = lambda _args: callbacks[0](state)
    fake_cuda = types.ModuleType("cuda")
    fake_cuda.bench = fake_bench
    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bench", fake_bench)
    monkeypatch.setattr(
        utils,
        "load_operator_config",
        lambda _: (types.SimpleNamespace(warmup_iterations=200, dtypes=[]), []),
    )
    monkeypatch.setattr(utils, "register_axes_from_config", lambda *_: None)
    monkeypatch.setattr(utils, "run_warmup", lambda *_: None)
    monkeypatch.setattr(utils.os, "_exit", _raise_system_exit)
    monkeypatch.setenv("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", expected)
    cp = sys.modules["cupy"]
    cp.float64 = object()
    cp.zeros = lambda _size, dtype: types.SimpleNamespace(get=lambda: [measured])
    cp.RawKernel = lambda *_: lambda *_: None
    was_enabled = gc.isenabled()
    try:
        with pytest.raises(SystemExit):
            utils.run_benchmark(
                "normalize",
                lambda _: lambda _: None,
                execution_selector=lambda _: "BlockedCold",
            )
    finally:
        if was_enabled:
            gc.enable()
    state.get_throttle_threshold.assert_not_called()
    state.set_throttle_threshold.assert_not_called()
    state.exec.assert_not_called()
