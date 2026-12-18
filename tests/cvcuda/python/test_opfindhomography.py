# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import subprocess
import sys
import textwrap

import cvcuda
import cvcuda_util
import numpy as np
import pytest
import cvcuda_types as cv_types
import cvcuda_tools as cv_tools


def _run_findhomography_subprocess(source):
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(source)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0 and "PASS" in result.stdout, (
        f"FindHomography subprocess failed (returncode={result.returncode})\n"
        f"stdout: {result.stdout[:1000]}\n"
        f"stderr: {result.stderr[:2000]}"
    )


@pytest.mark.parametrize(
    "capsule_name",
    [b"NotFindHomographyOperator", b"FindHomographyOperator"],
)
def test_findhomography_reusable_operator_rejects_invalid_capsule(capsule_name):
    _run_findhomography_subprocess(
        f"""\
        import ctypes

        import cvcuda
        import numpy as np

        capsule_new = ctypes.pythonapi.PyCapsule_New
        capsule_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
        capsule_new.restype = ctypes.py_object
        invalid_operator = capsule_new(1, {capsule_name!r}, None)

        src = cvcuda.Tensor((1, 8, 2), np.float32, "NWC")
        dst = cvcuda.Tensor(src.shape, src.dtype, src.layout)
        models = cvcuda.Tensor((1, 3, 3), np.float32, "NHW")
        try:
            cvcuda.findhomography_into_with_op(models, src, dst, invalid_operator)
        except TypeError as exc:
            assert "Invalid FindHomography operator capsule" in str(exc), str(exc)
        else:
            raise AssertionError("invalid reusable operator capsule was accepted")

        print("PASS", flush=True)
        """
    )


@pytest.mark.parametrize(
    "request_shape",
    [(2, 8, 2), (1, 16, 2)],
    ids=["batch_size", "num_points"],
)
def test_findhomography_reusable_operator_rejects_undersized_operator(
    request_shape,
):
    _run_findhomography_subprocess(
        f"""\
        import cvcuda
        import numpy as np

        request_shape = {request_shape}
        operator = cvcuda.get_findhomography_operator(1, 8)
        src = cvcuda.Tensor(request_shape, np.float32, "NWC")
        dst = cvcuda.Tensor(request_shape, np.float32, "NWC")
        models = cvcuda.Tensor((request_shape[0], 3, 3), np.float32, "NHW")
        try:
            cvcuda.findhomography_into_with_op(models, src, dst, operator)
        except ValueError as exc:
            assert "operator dimensions do not match" in str(exc), str(exc)
        else:
            raise AssertionError("mismatched reusable operator was accepted")

        print("PASS", flush=True)
        """
    )


@pytest.mark.parametrize(
    "num_samples, num_points",
    [
        (16, 1024),
        (32, 1024),
        (64, 1024),
    ],
)
def test_op_findhomography(num_samples, num_points):
    tensor_args = ((num_samples, num_points * 2), cvcuda.Type._2F32, "NW")
    src = cvcuda.Tensor(*tensor_args)
    dst = cvcuda.Tensor(*tensor_args)
    out = cvcuda.findhomography(src, dst)
    assert out.shape == (num_samples, 3, 3)
    assert out.dtype == np.float32

    create_tensor_args = ((num_samples, num_points, 2), np.float32, "NWC")
    src = cvcuda_util.create_tensor(*create_tensor_args)
    dst = cvcuda_util.create_tensor(*create_tensor_args)

    stream = cvcuda.Stream()
    out_tensor_args = ((num_samples, 3, 3), np.float32, "NHW")
    out = cvcuda.Tensor(*out_tensor_args)
    tmp = cvcuda.findhomography_into(
        models=out,
        srcPts=src,
        dstPts=dst,
        stream=stream,
    )
    assert tmp is out
    assert out.shape == (num_samples, 3, 3)
    assert out.dtype == cvcuda.Type.F32


@pytest.mark.parametrize(
    "num_samples, num_points",
    [
        (16, 1024),
        (32, 1024),
        (64, 1024),
    ],
)
def test_op_findhomographyvarshape(num_samples, num_points):
    tensor_args = ((1, num_points * 2), cvcuda.Type._2F32, "NW")
    src_batch = cvcuda.TensorBatch(num_samples)
    dst_batch = cvcuda.TensorBatch(num_samples)
    for _ in range(num_samples):
        src = cvcuda.Tensor(*tensor_args)
        dst = cvcuda.Tensor(*tensor_args)
        src_batch.pushback(src)
        dst_batch.pushback(dst)

    out_batch = cvcuda.findhomography(srcPts=src_batch, dstPts=dst_batch)
    assert out_batch.dtype == cvcuda.Type.F32
    assert out_batch.layout == "NHW"

    stream = cvcuda.Stream()
    out_tensor_args = ((1, 3, 3), np.float32, "NHW")
    out_batch = cvcuda.TensorBatch(num_samples)
    for _ in range(num_samples):
        out = cvcuda.Tensor(*(out_tensor_args))
        out_batch.pushback(out)

    tmp_batch = cvcuda.findhomography_into(
        models=out_batch,
        srcPts=src_batch,
        dstPts=dst_batch,
        stream=stream,
    )
    assert tmp_batch is out_batch
    assert out_batch.ndim == 3
    assert out_batch.dtype == cvcuda.Type.F32
    assert out_batch.capacity == src_batch.capacity


def _op(src: cvcuda.Tensor) -> cvcuda.Tensor:
    dst = cvcuda.Tensor(src.shape, src.dtype, src.layout)
    return cvcuda.findhomography(src, dst)


_num_samples = 4
_num_points = 16

_supported_input_configs = [
    (cvcuda.Type._2F32, "NW", 1),
    (cvcuda.Type.F32, "NWC", 2),
]


@pytest.mark.parametrize("dtype,layout,channels", _supported_input_configs)
def test_op_findhomography_input(dtype, layout, channels):
    cv_tools.assert_layouts(
        _op, layout, dtype=dtype, wrapper="tensor", channels=channels
    )


@pytest.mark.parametrize("dtype", cv_types.SCALAR_TYPES_SET - {cvcuda.Type.F32})
def test_op_findhomography_dtype_negative(dtype):
    cv_tools.assert_layouts(
        _op, "NWC", dtype=dtype, wrapper="tensor", channels=2, negative=True
    )
