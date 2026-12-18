# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-free regression coverage for TvResize benchmark batch patterns."""

import ast
import hashlib
import json
import os
import shlex
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import pandas as pd
import run_bench

from _internal.baselines import expected_case_keys_for_entry, load_config_index
from config.load_config import generate_axis_args


BENCH_DIR = Path(__file__).resolve().parent.parent
ORIGINAL_SIZES = {
    ("ordinary", False): [(1080, 1920), (2160, 3840), (7, 7)],
    ("mixed-singleton", False): [(1080, 1920), (2160, 3840), (1, 7)],
    ("ordinary", True): [(720, 1280), (1080, 1920), (4, 3)],
    ("mixed-singleton", True): [(720, 1280), (1080, 1920), (4, 3)],
}


@pytest.fixture(scope="module")
def python_helpers():
    path = BENCH_DIR / "python/ops/bench_tvresize.py"
    module = ast.parse(path.read_text())
    module.body = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name in ("_sizes", "_ramp")
    ]
    namespace = {"cp": np}
    exec(compile(module, str(path), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def cpp_helpers(tmp_path_factory):
    original = (BENCH_DIR / "cpp/ops/BenchTvResize.cpp").read_text()
    start = original.index("template<typename T>\nT TvResizeRamp(")
    end = original.index("template<typename T>\nvoid FillTvResizeTensor(", start)
    directory = tmp_path_factory.mktemp("tvresize-host")
    source = directory / "tvresize.cpp"
    executable = directory / "tvresize"
    source.write_text(
        """
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

struct int2 { int x; int y; };
"""
        + original[start:end]
        + r"""
int main(int, char **arguments)
{
    if (std::string_view(arguments[1]) == "ramp")
    {
        const auto sample = std::stol(arguments[2]);
        std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
        for (long index = 0; index < 42; ++index)
        {
            std::cout << static_cast<int>(TvResizeRamp<uint8_t>(index, sample)) << ' '
                      << TvResizeRamp<float>(index, sample) << '\n';
        }
        return 0;
    }
    try
    {
        const auto sizes = TvResizeSizes(std::stoi(arguments[2]), std::stoi(arguments[3]),
                                        std::stoi(arguments[4]), arguments[5],
                                        std::stoi(arguments[6]) != 0);
        for (const auto &size : sizes)
        {
            std::cout << size.x << ' ' << size.y << '\n';
        }
    }
    catch (const std::invalid_argument &error)
    {
        std::cerr << error.what();
        return 2;
    }
}
"""
    )
    subprocess.run(
        [
            *shlex.split(os.environ.get("CXX", "c++")),
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            str(source),
            "-o",
            str(executable),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return executable


@pytest.fixture(params=["python", "cpp"])
def sizes(request):
    if request.param == "python":
        return request.getfixturevalue("python_helpers")["_sizes"]
    executable = request.getfixturevalue("cpp_helpers")

    def run(count, height, width, batch_case, output):
        result = subprocess.run(
            [
                str(executable),
                "sizes",
                str(count),
                str(height),
                str(width),
                batch_case,
                str(int(output)),
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode == 2:
            raise ValueError(result.stderr)
        result.check_returncode()
        return [tuple(map(int, line.split())) for line in result.stdout.splitlines()]

    return run


@pytest.mark.parametrize("count", [3, 6, 12, 24])
@pytest.mark.parametrize("batch_case,output", ORIGINAL_SIZES)
def test_heterogeneous_repeats_original_three_sizes(sizes, count, batch_case, output):
    expected = ORIGINAL_SIZES[batch_case, output] * (count // 3)
    assert sizes(count, 17, 29, batch_case, output) == expected


@pytest.mark.parametrize("count", [-6, -3, -1, 0, 1, 2, 4, 5, 7])
@pytest.mark.parametrize("batch_case,output", ORIGINAL_SIZES)
def test_heterogeneous_rejects_invalid_counts(sizes, count, batch_case, output):
    with pytest.raises(ValueError, match="Invalid TvResize batchCase/count"):
        sizes(count, 17, 29, batch_case, output)


@pytest.mark.parametrize("count", [0, 3, 6])
@pytest.mark.parametrize("batch_case", ["", "unknown"])
@pytest.mark.parametrize("output", [False, True])
def test_rejects_unknown_case(sizes, count, batch_case, output):
    with pytest.raises(ValueError, match="Invalid TvResize batchCase/count"):
        sizes(count, 17, 29, batch_case, output)


@pytest.mark.parametrize("count", [0, 1, 2, 3, 6, 12, 24])
@pytest.mark.parametrize("output", [False, True])
def test_uniform_sizes_unchanged(sizes, count, output):
    assert sizes(count, 17, 29, "uniform", output) == [(17, 29)] * count


@pytest.mark.parametrize("count", [-6, -3, -1])
@pytest.mark.parametrize("output", [False, True])
def test_uniform_rejects_negative_counts(sizes, count, output):
    with pytest.raises(ValueError, match="Invalid TvResize batchCase/count"):
        sizes(count, 17, 29, "uniform", output)


@pytest.mark.parametrize("language", ["python", "cpp"])
@pytest.mark.parametrize("sample", [0, 1, 2, 3, 5, 11, 23])
def test_ramp_preserves_absolute_sample_index(request, language, sample):
    expected = np.array([(index * 17 + sample * 13) % 251 for index in range(42)])
    if language == "python":
        ramp = request.getfixturevalue("python_helpers")["_ramp"]
        integers = ramp(2, 7, 3, sample, np.uint8).reshape(-1)
        floats = ramp(2, 7, 3, sample, np.float32).reshape(-1)
    else:
        executable = request.getfixturevalue("cpp_helpers")
        result = subprocess.run(
            [str(executable), "ramp", str(sample)],
            check=True,
            capture_output=True,
            text=True,
        )
        values = [line.split() for line in result.stdout.splitlines()]
        integers = np.array([int(value[0]) for value in values], dtype=np.uint8)
        floats = np.array([float(value[1]) for value in values], dtype=np.float32)
    np.testing.assert_array_equal(integers, expected.astype(np.uint8))
    np.testing.assert_array_equal(floats, expected.astype(np.float32) / np.float32(251))


def test_float_output_preserves_legacy_case_keys_and_axis_selection():
    path = BENCH_DIR / "config/operators/tvresize.json"
    index = load_config_index(
        paths=[path], sku_map_path=BENCH_DIR / "config/sku_map.json"
    )
    original = [
        ref
        for ref in index.refs_by_key.values()
        if not ref.key.startswith("tvresize_float_output_")
    ]
    keys = sorted(
        case
        for ref in original
        for case in expected_case_keys_for_entry(ref.key, ref.entry)
    )
    assert len(keys) == 333
    assert hashlib.sha256("\n".join(keys).encode()).hexdigest() == (
        "7386fb5d1d8d1dcca6af4d0475964550848a77d4439f87468cc00fd33266a918"
    )
    for ref in original:
        args = generate_axis_args(
            ref.key, {ref.key: dict(ref.entry, benchmark="tvresize")}
        )
        assert args.count("outDataType=same") == 1


@pytest.mark.parametrize(
    "out_type,explicit,drop",
    [
        ("same", False, True),
        ("float32", False, False),
        ("same", True, False),
        ("float32", True, False),
    ],
)
def test_float_output_result_collection_retains_explicit_dtype(
    out_type, explicit, drop
):
    frame = pd.DataFrame({"outDataType": [out_type], "GPU Time (sec)": [0.001]})
    entry = {"string_axes": {"outDataType": [out_type]}} if explicit else {}
    result = run_bench._legacy_benchmark_axis_defaults("tvresize", entry, frame)
    assert ("outDataType" not in result.columns) == drop


def test_mixed_output_configs_include_requested_dtype_in_case_keys():
    path = BENCH_DIR / "config/operators/tvresize.json"
    index = load_config_index(
        paths=[path], sku_map_path=BENCH_DIR / "config/sku_map.json"
    )
    entries = [
        r
        for r in index.refs_by_key.values()
        if r.key.startswith("tvresize_float_output_")
    ]
    assert len(entries) == 64
    assert sum(len(expected_case_keys_for_entry(r.key, r.entry)) for r in entries) == 64
    for ref in entries:
        assert ref.entry["string_axes"]["inputKind"] == ["Tensor"]
        args = generate_axis_args(
            ref.key, {ref.key: dict(ref.entry, benchmark="tvresize")}
        )
        out_type = ref.entry["string_axes"]["outDataType"][0]
        assert args.count(f"outDataType={out_type}") == 1
        keys = expected_case_keys_for_entry(ref.key, ref.entry)
        assert all("[outDataType=" in key for key in keys)
    doc = json.loads(path.read_text())
    nemotron = [
        entry
        for entry in doc["configs"].values()
        if entry.get("metadata", {}).get("calibration_family")
        == "tvresize_float_output_nemotron_basic"
    ]
    assert len(nemotron) == 4
    assert all(entry["string_axes"]["outputShape"] == ["384x672"] for entry in nemotron)
    assert {entry["string_axes"]["layout"][0] for entry in nemotron} == {"NHWC", "NCHW"}
    assert {entry["string_axes"]["outDataType"][0] for entry in nemotron} == {
        "same",
        "float32",
    }


@pytest.mark.parametrize("planar,fake", [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.int16, np.float16])
def test_mixed_output_buffer_allocation_preserves_input_and_uses_float_destination(
    planar, fake, dtype
):
    path = BENCH_DIR / "python/ops/bench_tvresize.py"
    module = ast.parse(path.read_text())
    module.body = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and node.name in ("_ramp", "_tvresize_tensor_buffers")
    ]

    def tensor(shape, dtype, layout):
        data = np.zeros(shape, dtype=dtype)
        return SimpleNamespace(
            cuda=lambda: data, dtype=dtype, shape=shape, layout=layout
        )

    namespace = {"cp": np, "cvcuda": SimpleNamespace(Tensor=tensor)}
    exec(compile(module, str(path), "exec"), namespace)
    src, dst, inter_src, inter_dst = namespace["_tvresize_tensor_buffers"](
        (2, 7, 11), (3, 5), ("unused", dtype, 3), ("Tensor", planar, fake), np.float32
    )
    assert src.dtype == dtype and dst.dtype == np.float32
    assert dst.shape == ((2, 3, 3, 5) if planar else (2, 3, 5, 3))
    expected = namespace["_ramp"](7, 11, 3, 1, dtype)
    np.testing.assert_array_equal(
        src.cuda()[1], expected.transpose(2, 0, 1) if planar else expected
    )
    if fake:
        assert inter_src.dtype == dtype and inter_dst.dtype == np.float32


@pytest.mark.parametrize("out_type", [None, "same", "float32"])
@pytest.mark.parametrize(
    "layout,kind",
    [
        ("NHWC", "Tensor"),
        ("NCHW", "Tensor"),
        ("NCHW_FAKE", "Tensor"),
        ("NHWC", "VarShape"),
    ],
)
def test_python_resize_legacy_output_dtype_defaults_to_input(
    python_helpers, out_type, layout, kind
):
    if kind == "VarShape" and out_type == "float32":
        pytest.skip("Mixed output is supported only for tensor inputs")
    path = BENCH_DIR / "python/ops/bench_tvresize.py"
    tree = ast.parse(path.read_text())
    tree.body = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "tvresize"
    ]
    strings = dict(
        shape="2x13x17",
        outputShape="7x11",
        InOutDataType="uchar3",
        layout=layout,
        inputKind=kind,
        batchCase="uniform",
        interpolation="CUBIC",
    )
    if out_type is not None:
        strings["outDataType"] = out_type
    calls = []
    buffers = (object(), object(), object(), object())

    def make_buffers(*args):
        calls.append(("buffers", args))
        return buffers

    def submit(*args, **kwargs):
        calls.append(("resize", args, kwargs))

    namespace = dict(
        _sizes=python_helpers["_sizes"],
        parse_shape=lambda s: tuple(map(int, s.split("x"))),
        get_dtype=lambda dtype: np.float32 if dtype == "float32" else np.uint8,
        get_dtype_size=lambda dtype: np.dtype(dtype).itemsize,
        get_num_channels=lambda dtype: 3,
        create_stream_cache=lambda: lambda launch: "stream",
        _tvresize_buffers=make_buffers,
        cvcuda=SimpleNamespace(
            Interp=SimpleNamespace(CUBIC="cubic"),
            tvresize_into=submit,
            reformat_into=lambda *args, **kwargs: None,
        ),
    )
    exec(compile(tree, str(path), "exec"), namespace)
    state = SimpleNamespace(
        get_string=lambda key: strings[key],
        get_string_or_default=lambda key, default: strings.get(key, default),
        get_int64=lambda key: {"numChannels": 3, "antialias": 1}[key],
        add_global_memory_reads=lambda value: None,
        add_global_memory_writes=lambda value: None,
        skip=lambda reason: pytest.fail(reason),
    )
    run = namespace["tvresize"](state)
    expected_dtype = np.float32 if out_type == "float32" else np.uint8
    assert calls[0][0] == "buffers"
    assert calls[0][1][-1] == expected_dtype
    run(object())
    assert calls[1][0] == "resize"
    expected_src, expected_dst = (
        (buffers[2], buffers[3]) if layout == "NCHW_FAKE" else buffers[:2]
    )
    assert calls[1][1] == (expected_dst, expected_src)
    assert calls[1][2] == {"interp": "cubic", "antialias": True, "stream": "stream"}
