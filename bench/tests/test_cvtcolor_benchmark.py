# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Build-free regression coverage for the CvtColor benchmark."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent


def _load_cvtcolor_benchmark(monkeypatch):
    fake_cvcuda = types.ModuleType("cvcuda")
    fake_cvcuda.Type = types.SimpleNamespace(U8="U8", F16="F16", F32="F32")
    fake_cvcuda.Format = types.SimpleNamespace(
        **{
            name: name
            for name in (
                "RGB8",
                "RGB8p",
                "BGR8",
                "BGR8p",
                "RGBA8",
                "RGBA8p",
                "Y8",
                "Y8_ER",
                "YUV8",
                "HSV8",
                "LAB8",
                "LAB8p",
                "LABf16",
                "LABf16p",
                "LABf32",
                "LABf32p",
                "YUV8p",
                "NV12",
                "BGRf16",
                "BGRf16p",
                "BGRf32",
                "BGRf32p",
                "RGBf16",
                "RGBf16p",
                "RGBf32",
                "RGBf32p",
            )
        }
    )
    fake_cvcuda.ColorConversion = types.SimpleNamespace(
        **{
            name: name
            for name in (
                "RGB2BGR",
                "RGB2YCbCr_BT601_LIMITED",
                "BGR2YCbCr_BT601_LIMITED",
                "YCbCr2RGB_BT601_LIMITED",
                "YCbCr2BGR_BT601_LIMITED",
                "GRAY2YCbCr_BT601_LIMITED",
                "YCbCr2GRAY_BT601_LIMITED",
                "RGB2RGBA",
                "RGBA2RGB",
                "RGB2GRAY",
                "GRAY2RGB",
                "RGB2HSV",
                "HSV2RGB",
                "BGR2Lab",
                "RGB2Lab",
                "Lab2BGR",
                "Lab2RGB",
                "LBGR2Lab",
                "LRGB2Lab",
                "Lab2LBGR",
                "Lab2LRGB",
                "RGB2YUV",
                "YUV2RGB",
                "RGB2YUV_NV12",
                "YUV2RGB_NV12",
                "RGBA2mRGBA",
                "mRGBA2RGBA",
                "LA2mLA",
                "mLA2LA",
            )
        }
    )
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)

    tensor_calls = []
    image_calls = []
    allocation_events = []

    class FakeArray:
        def __init__(self, path=()):
            self.path = path

        def __getitem__(self, key):
            return FakeArray(self.path + (key,))

        def __setitem__(self, key, value):
            allocation_events.append(("alpha", self.path + (key,), value))

    class FakeTensor:
        def cuda(self):
            return FakeArray()

    class FakeImageBatchVarShape:
        def __init__(self, capacity):
            self.capacity = capacity
            allocation_events.append(("batch", self))

        def __len__(self):
            return 0

        def __iter__(self):
            return iter((FakeTensor(),))

    fake_cvcuda.ImageBatchVarShape = FakeImageBatchVarShape

    fake_utils = types.ModuleType("python_bench_utils")
    fake_utils.get_layout = lambda state: state.get_string("layout")
    fake_utils.get_input_kind = lambda value: value
    fake_utils.parse_shape = lambda _shape: (2, 3, 4)
    fake_utils.get_dtype = lambda dtype: {
        "uint8": fake_cvcuda.Type.U8,
        "float16": fake_cvcuda.Type.F16,
        "float32": fake_cvcuda.Type.F32,
    }[dtype]
    fake_utils.get_dtype_size = lambda dtype: {
        fake_cvcuda.Type.U8: 1,
        fake_cvcuda.Type.F16: 2,
        fake_cvcuda.Type.F32: 4,
    }[dtype]
    fake_utils.get_format_from_dtype = lambda dtype, channels, planar=False: (
        f"{fake_utils.get_dtype(dtype)}_C{channels}{'_PLANAR' if planar else ''}"
    )

    def create_tensor(*args, **kwargs):
        tensor_calls.append((args, kwargs))
        return FakeTensor()

    fake_utils.create_tensor = create_tensor

    def create_image_batch_varshape(*args, **kwargs):
        image_calls.append((args, kwargs))
        allocation_events.append(
            ("images", kwargs.get("fill_mode"), kwargs.get("batch"))
        )
        return kwargs.get("batch")

    fake_utils.create_image_batch_varshape = create_image_batch_varshape
    fake_utils.create_stream_cache = lambda: lambda _launch: None
    fake_utils.run_benchmark = lambda *_args, **_kwargs: None
    monkeypatch.setitem(sys.modules, "python_bench_utils", fake_utils)
    fake_cupy = types.ModuleType("cupy")
    fake_cupy.asarray = lambda array: array
    fake_cupy.cuda = types.SimpleNamespace(
        get_current_stream=lambda: types.SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setitem(sys.modules, "cupy", fake_cupy)

    spec = importlib.util.spec_from_file_location(
        "bench_cvtcolor_test", BENCH_DIR / "python" / "ops" / "bench_cvtcolor.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, tensor_calls, image_calls, allocation_events


class State:
    def __init__(self, code, input_kind, dtype="float16", layout="NHWC"):
        self.values = {
            "shape": "2x3x4",
            "InOutDataType": dtype,
            "code": code,
            "inputKind": input_kind,
            "layout": layout,
        }
        self.reads = []
        self.writes = []
        self.skipped = None

    def get_string(self, name):
        return self.values[name]

    def get_device(self):
        return 0

    def add_global_memory_reads(self, value):
        self.reads.append(value)

    def add_global_memory_writes(self, value):
        self.writes.append(value)

    def skip(self, message):
        self.skipped = message


def test_f16_allocation_formats_channels_and_accounting(monkeypatch):
    bench_cvtcolor, tensor_calls, image_calls, allocation_events = (
        _load_cvtcolor_benchmark(monkeypatch)
    )

    tensor_state = State("RGB2GRAY", "Tensor")
    bench_cvtcolor.cvtcolor(tensor_state)
    assert [(args[0], args[1]) for args, _kwargs in tensor_calls] == [
        ((2, 3, 4, 3), "F16"),
        ((2, 3, 4, 1), "F16"),
    ]
    assert (tensor_state.reads, tensor_state.writes) == ([144], [48])

    varshape_state = State("RGB2RGBA", "VarShape")
    bench_cvtcolor.cvtcolor(varshape_state)
    assert [(args[0], args[2], args[3]) for args, _kwargs in image_calls] == [
        ((2, 3, 4, 3), "F16_C3", "F16"),
        ((2, 3, 4, 4), "F16_C4", "F16"),
    ]
    assert [event[0] for event in allocation_events] == [
        "batch",
        "batch",
        "images",
        "images",
    ]
    src_batch = allocation_events[0][1]
    dst_batch = allocation_events[1][1]
    assert allocation_events[2:] == [
        ("images", "checkerboard", src_batch),
        ("images", 0, dst_batch),
    ]
    assert (varshape_state.reads, varshape_state.writes) == ([144], [192])

    tensor_calls.clear()
    nv12_f16_state = State("RGB2YUV_NV12", "Tensor")
    bench_cvtcolor.cvtcolor(nv12_f16_state)
    assert nv12_f16_state.skipped == "NV12 CvtColor benchmarks support only U8"
    assert tensor_calls == []

    nv12_state = State("RGB2YUV_NV12", "Tensor", dtype="uint8")
    bench_cvtcolor.cvtcolor(nv12_state)
    assert [args[1] for args, _kwargs in tensor_calls] == ["U8", "U8"]
    assert (nv12_state.reads, nv12_state.writes) == ([72], [36])

    image_calls.clear()
    bgr_state = State("RGB2BGR", "VarShape")
    bench_cvtcolor.cvtcolor(bgr_state)
    assert [args[2] for args, _kwargs in image_calls] == ["F16_C3", "BGRf16"]

    image_calls.clear()
    lab_state = State("RGB2Lab", "VarShape")
    bench_cvtcolor.cvtcolor(lab_state)
    assert [args[2] for args, _kwargs in image_calls] == ["F16_C3", "LABf16"]

    image_calls.clear()
    lab_f32_state = State("Lab2RGB", "VarShape", dtype="float32", layout="NCHW")
    bench_cvtcolor.cvtcolor(lab_f32_state)
    assert [args[2] for args, _kwargs in image_calls] == ["LABf32p", "F32_C3_PLANAR"]

    image_calls.clear()
    linear_bgr_state = State("BGR2Lab", "VarShape", layout="NCHW")
    bench_cvtcolor.cvtcolor(linear_bgr_state)
    assert [args[2] for args, _kwargs in image_calls] == ["BGRf16p", "LABf16p"]

    image_calls.clear()
    lab_linear_bgr_state = State("Lab2LBGR", "VarShape", dtype="uint8", layout="NCHW")
    bench_cvtcolor.cvtcolor(lab_linear_bgr_state)
    assert [args[2] for args, _kwargs in image_calls] == ["LAB8p", "BGR8p"]


def _assert_alpha_allocations(
    tensor_calls, image_calls, events, channels, input_kind, layout
):
    if input_kind == "Tensor":
        shape = (2, channels, 3, 4) if layout == "NCHW" else (2, 3, 4, channels)
        assert [args[0] for args, _kwargs in tensor_calls] == [shape, shape]
        assert [kwargs["fill_mode"] for _args, kwargs in tensor_calls] == ["lcg", 0]
    else:
        image_format = {
            (2, "NHWC"): "U8_C2",
            (2, "NCHW"): "U8_C2_PLANAR",
            (4, "NHWC"): "RGBA8",
            (4, "NCHW"): "RGBA8p",
        }[(channels, layout)]
        assert [args[2] for args, _kwargs in image_calls] == [
            image_format,
            image_format,
        ]
        assert [kwargs["fill_mode"] for _args, kwargs in image_calls] == ["lcg", 0]
    alpha_path = (0,) if input_kind == "Tensor" else ()
    alpha_path += ((Ellipsis, -1),) if layout == "NHWC" else ((-1, Ellipsis),)
    assert [event for event in events if event[0] == "alpha"] == [
        ("alpha", alpha_path + ((0, 0),), 0),
        ("alpha", alpha_path + ((0, 1),), 255),
    ]


def test_alpha_allocation_formats_channels_and_accounting(monkeypatch):
    bench_cvtcolor, tensor_calls, image_calls, events = _load_cvtcolor_benchmark(
        monkeypatch
    )

    for code in ("RGBA2mRGBA", "mRGBA2RGBA", "LA2mLA", "mLA2LA"):
        channels = 2 if "LA" in code else 4
        for input_kind in ("Tensor", "VarShape"):
            for layout in ("NHWC", "NCHW"):
                tensor_calls.clear()
                image_calls.clear()
                events.clear()
                state = State(code, input_kind, dtype="uint8", layout=layout)
                bench_cvtcolor.cvtcolor(state)
                assert (state.reads, state.writes) == ([24 * channels], [24 * channels])
                _assert_alpha_allocations(
                    tensor_calls, image_calls, events, channels, input_kind, layout
                )
            tensor_calls.clear()
            image_calls.clear()
            events.clear()
            bench_cvtcolor.cvtcolor(
                State(code, input_kind, dtype="uint8", layout="NCHW_FAKE")
            )
            if input_kind == "Tensor":
                assert [kwargs["fill_mode"] for _args, kwargs in tensor_calls] == [
                    "lcg",
                    0,
                    0,
                    0,
                ]
                assert [event[2] for event in events if event[0] == "alpha"] == [0, 255]
            else:
                assert tensor_calls == image_calls == events == []
        tensor_calls.clear()
        state = State(code, "Tensor", dtype="float32")
        bench_cvtcolor.cvtcolor(state)
        assert state.skipped == "Alpha CvtColor benchmarks support only U8"
        assert tensor_calls == []


@pytest.mark.parametrize("code", ["RGB2RGBA", "RGBA2RGB", "RGB2BGR", "RGB2GRAY"])
@pytest.mark.parametrize("input_kind", ["Tensor", "VarShape"])
@pytest.mark.parametrize("layout", ["NHWC", "NCHW", "NCHW_FAKE"])
def test_nonalpha_inputs_remain_checkerboard(monkeypatch, code, input_kind, layout):
    benchmark, tensors, images, events = _load_cvtcolor_benchmark(monkeypatch)
    benchmark.cvtcolor(State(code, input_kind, dtype="uint8", layout=layout))
    calls = tensors if input_kind == "Tensor" else images
    if input_kind == "VarShape" and (
        layout == "NCHW_FAKE" or (layout == "NCHW" and code == "RGB2GRAY")
    ):
        assert calls == []
    else:
        expected = (
            ["checkerboard", 0, 0, 0] if layout == "NCHW_FAKE" else ["checkerboard", 0]
        )
        assert [kwargs["fill_mode"] for _args, kwargs in calls] == expected
    assert not any(event[0] == "alpha" for event in events)


def test_cpp_alpha_fills_reuse_shared_lcg_and_seed_endpoints_before_timing():
    source = (BENCH_DIR / "cpp/ops/BenchCvtColor.cpp").read_text()
    tensor_fill = source.split("void FillCvtColorTensor", 1)[1].split(
        "void FillAlphaImageBatch", 1
    )[0]
    image_fill = source.split("void FillAlphaImageBatch", 1)[1].split(
        "} // namespace", 1
    )[0]
    assert "benchutils::CheckerboardValues<BaseT>()" in tensor_fill
    assert "benchutils::LcgValues<BaseT>()" in tensor_fill
    assert "SetAlphaEndpoints" in tensor_fill
    assert "benchutils::launchRandomFillTyped<uint8_t>" in image_fill
    assert "format.numPlanes()" in image_fill
    assert "SetAlphaEndpoints" in image_fill
    assert "cudaStreamSynchronize(nullptr)" in image_fill
    varshape = source.split("inline static void RunVarShapeBenchmark", 1)[1].split(
        "template<typename T>", 1
    )[0]
    assert "if (IsAlphaConversion(code))" in varshape
    assert varshape.index("FillAlphaImageBatch(src, shape, inFormat)") < varshape.index(
        "warmup_and_exec"
    )


def test_cpp_varshape_fill_is_typed_and_shared():
    source = (BENCH_DIR / "cpp" / "ops" / "BenchCvtColor.cpp").read_text()
    entrypoint = source.partition("inline void cvtcolor")[2]

    assert "std::vector<uint8_t>" not in source
    assert "nvcv::cuda::MakeType<BaseT, Channels>" in source
    assert "benchutils::FillImageBatch<PixelT>" in source
    assert "benchutils::FillPlanarImageBatch<PixelT>" in source
    assert "RunVarShapeBenchmark<BaseT>" in source
    assert "NVCV_IMAGE_FORMAT_RGBf32" in source
    assert "NVCV_IMAGE_FORMAT_LABf32" in source
    assert "nvcv::FMT_LABf32p" in source
    remap = entrypoint.index("FormatForBaseType<BaseT>")
    assert (
        entrypoint.index("HasSubsampledFormat(nvcv::ImageFormat{inFormatValue}") < remap
    )
    assert entrypoint.index("inFormatValue == NVCV_IMAGE_FORMAT_YUV8") < remap


@pytest.mark.parametrize(
    "code",
    ("RGB2YCbCr", "BGR2YCbCr", "YCbCr2RGB", "YCbCr2BGR", "GRAY2YCbCr", "YCbCr2GRAY"),
)
@pytest.mark.parametrize("layout", ("NHWC", "NCHW"))
@pytest.mark.parametrize("input_kind", ("Tensor", "VarShape"))
def test_bt601_limited_all_benchmark_branches(monkeypatch, code, layout, input_kind):
    module, tensor_calls, image_calls, allocation_events = _load_cvtcolor_benchmark(
        monkeypatch
    )

    state = State(code + "_BT601_LIMITED", input_kind, "uint8", layout)
    module.cvtcolor(state)
    assert state.skipped is None
    input_channels = 1 if code.startswith("GRAY2") else 3
    output_channels = 1 if code.endswith("2GRAY") else 3
    assert (state.reads, state.writes) == (
        [24 * input_channels],
        [24 * output_channels],
    )
    calls = tensor_calls if input_kind == "Tensor" else image_calls
    assert len(calls) == 2
    assert sum(event[0] == "images" for event in allocation_events) == (
        2 if input_kind == "VarShape" else 0
    )
    if input_kind == "VarShape":
        formats = [args[2] for args, _kwargs in calls]
        assert "YUV8p" in formats if layout == "NCHW" else "YUV8" in formats
        if "GRAY" in code:
            assert "Y8_ER" in formats


def test_alpha_configuration_matrix():
    import json

    config = json.loads(
        (BENCH_DIR / "config" / "operators" / "cvtcolor.json").read_text()
    )
    for key, tier, codes in (
        ("cvtcolor_alpha_basic", "basic", ["RGBA2mRGBA", "mRGBA2RGBA"]),
        ("cvtcolor_alpha_luma_advanced", "advanced", ["LA2mLA", "mLA2LA"]),
    ):
        entry = config["configs"][key]
        assert entry["tier"] == tier
        assert entry["dtypes"] == ["uint8"]
        axes = entry["string_axes"]
        assert axes["code"] == codes
        assert axes["inputKind"] == ["Tensor", "VarShape"]
        assert axes["layout"] == ["NHWC", "NCHW"]
        assert axes["shape"]
        for shape in axes["shape"]:
            dimensions = [int(extent) for extent in shape.split("x")]
            assert len(dimensions) == 3 and min(dimensions) > 0


def test_bt601_cpp_and_python_configure_the_same_warmup_count(tmp_path):
    import json
    import subprocess

    config_path = BENCH_DIR / "config" / "operators" / "cvtcolor.json"
    header = tmp_path / "BenchCvtColorConfig.hpp"
    subprocess.run(
        [
            "cmake",
            f"-DJSON_FILE={config_path}",
            "-DOPERATOR=cvtcolor",
            "-DOPERATOR_CAMEL=CvtColor",
            f"-DOUTPUT_FILE={header}",
            f"-DAXIS_ORDER_HELPER={BENCH_DIR / 'config' / 'axis_order.py'}",
            "-P",
            str(BENCH_DIR / "cpp" / "GenerateBenchConfig.cmake"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    definition = next(
        line
        for line in header.read_text().splitlines()
        if line.startswith("#define BENCH_CVTCOLOR_WARMUP_ITERATIONS ")
    )
    cpp_warmup = int(definition.rsplit(" ", 1)[1])
    config = json.loads(config_path.read_text())
    python_warmup = config["configs"]["cvtcolor_bt601_limited_basic"][
        "warmup_iterations"
    ]
    assert cpp_warmup == python_warmup
