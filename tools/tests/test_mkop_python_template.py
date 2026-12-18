# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("broken_call", [None, "operator", "into"])
def test_python_scaffold_checks_results_before_intentional_failure(
    tmp_path, monkeypatch, broken_call
):
    template = Path(__file__).resolve().parents[1] / "mkop" / "PythonTest.py"
    generated = tmp_path / "test_op_sonarprobe.py"
    generated.write_text(template.read_text().replace("__OPNAMELOW__", "sonarprobe"))
    operator_calls = []
    into_calls = []

    def operator(src, dtype, **kwargs):
        operator_calls.append((src, dtype, kwargs))
        result = SimpleNamespace(shape=src.shape, dtype=dtype, layout=src.layout)
        if broken_call == "operator" and len(operator_calls) == 2:
            result.shape = ()
        return result

    def operator_into(dst, src, **kwargs):
        into_calls.append((dst, src, kwargs))
        if broken_call == "into" and len(into_calls) == 2:
            return object()
        return dst

    fake_cvcuda = SimpleNamespace(
        Tensor=lambda shape, dtype, layout: SimpleNamespace(
            shape=shape, dtype=dtype, layout=layout
        ),
        sonarprobe=operator,
        sonarprobe_into=operator_into,
        Stream=object,
    )
    monkeypatch.setitem(sys.modules, "cvcuda", fake_cvcuda)
    monkeypatch.setitem(
        sys.modules, "numpy", SimpleNamespace(uint8="uint8", int8="int8", int32="int32")
    )
    spec = importlib.util.spec_from_file_location("sonarprobe_template", generated)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    expected_exception = (
        pytest.fail.Exception if broken_call is None else AssertionError
    )
    expected_message = "Test failed intentionally" if broken_call is None else None
    with pytest.raises(expected_exception, match=expected_message):
        module.test_op_sonarprobe(((5, 16, 23, 4), "uint8", "NHWC"), "int8")
