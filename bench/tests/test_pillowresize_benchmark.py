# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Storage parity coverage for the PillowResize benchmark."""

import importlib.util
from pathlib import Path

import pytest


BENCH_DIR = Path(__file__).resolve().parent.parent


class _State:
    def __init__(self, layout, storage):
        self.layout = layout
        self.storage = storage

    def get_string(self, name):
        return {
            "shape": "1x6x19",
            "InOutDataType": "uchar3",
            "resizeType": "CONTRACT",
            "interpolation": "LINEAR",
            "inputKind": "Tensor",
            "layout": self.layout,
            "storage": self.storage,
        }[name]

    def get_device(self):
        return 0

    def get_string_or_default(self, name, default):
        try:
            return self.get_string(name)
        except KeyError:
            return default

    def add_global_memory_reads(self, value):
        self.memory_reads = value

    def add_global_memory_writes(self, value):
        self.memory_writes = value


@pytest.mark.parametrize(
    "layout,storage",
    [
        ("NHWC", "Native"),
        ("NCHW", "Native"),
        ("NCHW_FAKE", "Native"),
        ("NHWC", "Padded"),
        ("NCHW", "Padded"),
    ],
)
def test_pillowresize_tensors_match_native_allocation_strides(
    monkeypatch, layout, storage
):
    cvcuda = pytest.importorskip("cvcuda")
    cupy = pytest.importorskip("cupy")
    try:
        if not cupy.cuda.runtime.getDeviceCount():
            pytest.skip("A CUDA device is required")
    except cupy.cuda.runtime.CUDARuntimeError as error:
        pytest.skip(f"CUDA runtime unavailable: {error}")

    monkeypatch.syspath_prepend(str(BENCH_DIR / "python"))
    spec = importlib.util.spec_from_file_location(
        "bench_pillowresize_storage_test",
        BENCH_DIR / "python" / "ops" / "bench_pillowresize.py",
    )
    benchmark = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(benchmark)
    calls = []

    def capture(destination, source, *_args, **_kwargs):
        calls.append((destination, source))
        return destination

    monkeypatch.setattr(cvcuda, "pillowresize_into", capture)
    monkeypatch.setattr(cvcuda, "reformat_into", capture)
    monkeypatch.setattr(benchmark, "create_stream_cache", lambda: lambda _launch: None)

    with cupy.cuda.Device(0):
        run = benchmark.pillowresize(_State(layout, storage))
        run(None)
        assert len(calls) == (3 if layout == "NCHW_FAKE" else 1)
        for destination, source in calls:
            for tensor in (source, destination):
                native_shape = list(tensor.shape)
                if storage == "Padded":
                    native_shape[3 if str(tensor.layout) == "NCHW" else 2] += 16
                native = cvcuda.Tensor(tuple(native_shape), tensor.dtype, tensor.layout)
                assert tensor.cuda().strides == native.cuda().strides, (
                    f"{layout}: shape={tensor.shape}, layout={tensor.layout}, "
                    f"benchmark strides={tensor.cuda().strides}, "
                    f"native strides={native.cuda().strides}"
                )
