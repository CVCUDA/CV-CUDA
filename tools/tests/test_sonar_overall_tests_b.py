# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def _load_function(path, name, namespace):
    function = next(
        node
        for node in ast.parse((ROOT / path).read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    function.decorator_list = []
    exec(compile(ast.Module(body=[function], type_ignores=[]), path, "exec"), namespace)
    return namespace[name]


class _Batch:
    def __init__(self, count, image_format, size):
        self.capacity = count
        self.uniqueformat = image_format
        self.maxsize = size

    def __len__(self):
        return self.capacity

    def __iter__(self):
        return iter(
            [SimpleNamespace(width=self.maxsize[0], height=self.maxsize[1])]
            * self.capacity
        )


class _Stream:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.parametrize("operator", ["resize", "pillowresize"])
@pytest.mark.parametrize("corrupt", [False, True])
def test_resize_user_stream_rejects_wrong_format(operator, corrupt):
    src = _Batch(5, "RGBA8", (192, 108))
    dst = _Batch(5, "RGB8" if corrupt else "RGBA8", (192, 108))
    calls = []

    def resize(source, sizes, interpolation):
        calls.append((source, sizes, interpolation))
        return dst

    function = _load_function(
        f"tests/cvcuda/python/test_op{operator}.py",
        f"test_op_{operator}_user_stream_with_image_batch",
        {
            "RNG": object(),
            "util": SimpleNamespace(create_image_batch=lambda *args, **kwargs: src),
            "cvcuda": SimpleNamespace(
                Stream=_Stream,
                Format=SimpleNamespace(RGBA8="RGBA8"),
                Interp=SimpleNamespace(NEAREST="NEAREST", BOX="BOX"),
                **{operator: resize},
            ),
        },
    )
    if corrupt:
        with pytest.raises(AssertionError):
            function(5)
    else:
        function(5)
    assert calls == [
        (src, [(192, 108)] * 5, "BOX" if operator == "pillowresize" else "NEAREST")
    ]


@pytest.mark.parametrize("corrupt", [False, True])
def test_pillowresize_into_rejects_wrong_maxsize(corrupt):
    calls = []

    def resize(src, sizes, *args):
        calls.append("resize")
        return _Batch(len(src), src.uniqueformat, (12, 35))

    def resize_into(*, src, dst, **kwargs):
        calls.append("resize_into")
        dst.maxsize = (99, 99) if corrupt else (12, 35)
        return dst

    function = _load_function(
        "tests/cvcuda/python/test_oppillowresize.py",
        "test_op_pillowresizevarshape",
        {
            "RNG": object(),
            "util": SimpleNamespace(
                create_image_batch=lambda count, image_format, **kwargs: _Batch(
                    count, image_format, (12, 35)
                )
            ),
            "cvcuda": SimpleNamespace(
                Stream=_Stream, pillowresize=resize, pillowresize_into=resize_into
            ),
        },
    )
    if corrupt:
        with pytest.raises(AssertionError):
            function(2, "RGBA8", (12, 35), 255, "BOX")
    else:
        function(2, "RGBA8", (12, 35), 255, "BOX")
    assert calls == ["resize", "resize", "resize_into"]


class _IntegerScalar:
    def __int__(self):
        return 7


@pytest.mark.parametrize("rank", [None, 0, (), 3, (2,)])
def test_rand_shape_preserves_python_int_or_array(rank):
    array = object()
    calls = []

    def integers(**kwargs):
        calls.append(kwargs)
        if kwargs["size"] is not None:
            return array
        return 7 if kwargs.get("dtype") is int else _IntegerScalar()

    function = _load_function(
        "tests/cvcuda/python/test_tensor_batch.py",
        "rand_shape",
        {
            "RNG": SimpleNamespace(integers=integers),
            "np": SimpleNamespace(
                random=SimpleNamespace(
                    randint=lambda **kwargs: 7 if kwargs["size"] is None else array
                )
            ),
        },
    )
    value = function(rank, low=1, high=10)
    if rank is None:
        assert type(value) is int
        assert value == 7
    else:
        assert value is array
    if calls:
        assert calls == [{"low": 1, "high": 10, "size": rank, "dtype": int}]


@pytest.mark.parametrize("returncode", [0, 1, 17])
def test_stress_converter_preserves_message_and_reports_runtime_failure(returncode):
    source = "tests/cvcuda/stressTest/stress_test_inference.py"
    condition = next(
        node
        for node in ast.walk(ast.parse((ROOT / source).read_text()))
        if isinstance(node, ast.If)
        and any(
            isinstance(child, ast.Call)
            and isinstance(child.func, ast.Attribute)
            and isinstance(child.func.value, ast.Name)
            and child.func.value.id == "subprocess"
            and child.func.attr == "run"
            for child in ast.walk(node.test)
        )
    )
    calls = []
    messages = []

    def run(command, *, check):
        calls.append((command, check))
        return SimpleNamespace(returncode=returncode)

    namespace = {
        "conversion_cmd": ["converter"],
        "subprocess": SimpleNamespace(run=run),
        "self": SimpleNamespace(logger=SimpleNamespace(info=messages.append)),
        "trt_engine_file_path": "fixture.engine",
    }
    code = compile(ast.Module(body=[condition], type_ignores=[]), source, "exec")
    if returncode:
        with pytest.raises(RuntimeError, match=r"^Conversion failed\.$") as caught:
            exec(code, namespace)
        assert type(caught.value) is RuntimeError
        assert messages == []
    else:
        exec(code, namespace)
        assert messages == ["Conversion complete. Saved to: fixture.engine"]
    assert calls == [(["converter"], False)]
