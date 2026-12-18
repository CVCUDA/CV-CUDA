# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

import cvcuda

import pytest
import numpy as np
import cupy
import cvcuda_tools as cv_tools
import cvcuda_util as util


@pytest.mark.parametrize(
    "input_args,dtype,scale,offset",
    [
        (((5, 16, 23, 4), np.uint8, "NHWC"), np.float32, 1.2, 10.2),
        (((16, 23, 2), np.uint8, "HWC"), np.int32, -1.2, -5.5),
    ],
)
def test_op_convertto(input_args, dtype, scale, offset):
    input_tensor = cvcuda.Tensor(*input_args)
    out = cvcuda.convertto(input_tensor, dtype)
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == dtype

    out = cvcuda.Tensor(input_tensor.shape, dtype, input_tensor.layout)
    tmp = cvcuda.convertto_into(out, input_tensor)
    assert tmp is out
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == dtype

    scaled_out = cvcuda.convertto(input_tensor, dtype, scale)
    offset_out = cvcuda.convertto(input_tensor, dtype, scale, offset)
    del scaled_out

    out = cvcuda.Tensor(input_tensor.shape, dtype, input_tensor.layout)
    del offset_out
    scaled_tmp = cvcuda.convertto_into(out, input_tensor, scale)
    del tmp
    offset_tmp = cvcuda.convertto_into(out, input_tensor, scale, offset)
    del scaled_tmp

    stream = cvcuda.Stream()
    out = cvcuda.convertto(
        src=input_tensor, dtype=dtype, scale=scale, offset=offset, stream=stream
    )
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == dtype

    tmp = cvcuda.convertto_into(
        dst=out, src=input_tensor, scale=scale, offset=offset, stream=stream
    )
    del offset_tmp
    assert tmp is out
    assert out.layout == input_tensor.layout
    assert out.shape == input_tensor.shape
    assert out.dtype == dtype


def test_op_convertto_round_mode():
    # NEAREST rounds float->int to nearest, TRUNCATE drops the fraction; values
    # (incl. negatives) chosen so the two modes differ.
    src = util.to_cvcuda_tensor(
        np.array([[[2.7], [-2.7], [3.4], [-3.4]]], dtype=np.float32), "HWC"
    )

    def convert(**kw):
        out = cvcuda.convertto(src, cvcuda.Type.S32, **kw)
        return cupy.asarray(out.cuda()).get().reshape(-1)

    np.testing.assert_array_equal(convert(round=cvcuda.Round.NEAREST), [3, -3, 3, -3])
    np.testing.assert_array_equal(convert(round=cvcuda.Round.TRUNCATE), [2, -2, 3, -3])
    np.testing.assert_array_equal(convert(), [3, -3, 3, -3])  # default == NEAREST


@pytest.mark.parametrize(
    "dtype,round_mode,inputs,expected",
    [
        # Values straddling every boundary that matters: in-range, just past the top, a full
        # period past the top, negative, and the half-way ties that distinguish the two modes.
        (
            cvcuda.Type.U16,
            cvcuda.Round.TRUNCATE_WRAP,
            [92414.59, 70000.0, -5000.0, -70000.0, 65535.9, 32768.0, 3.5, 2.5],
            # Unsigned maps negatives to zero, truncates (so 65535.9→65535, 3.5→3, 2.5→2),
            # and reduces positives modulo 65536.
            [26878, 4464, 0, 0, 65535, 32768, 3, 2],
        ),
        (
            cvcuda.Type.S16,
            cvcuda.Round.NEAREST_WRAP,
            [92414.59, 70000.0, -5000.0, -70000.0, 65535.9, 32768.0, 3.5, 2.5],
            # Signed wraps in both directions; nearest ties-to-even (3.5→4, 2.5→2).
            [26879, 4464, -5000, -4464, 0, -32768, 4, 2],
        ),
        (
            cvcuda.Type.U8,
            cvcuda.Round.TRUNCATE_WRAP,
            # Use values outside [0, 255] to exercise wrapping; span=256.
            [300.0, 256.0, -50.0, -300.0, 255.0, 255.9, 3.5, 2.5],
            # 300→44, 256→0, negatives→0, 255→255, 255.9 truncated→255, 3.5→3, 2.5→2.
            [44, 0, 0, 0, 255, 255, 3, 2],
        ),
        (
            cvcuda.Type.S8,
            cvcuda.Round.NEAREST_WRAP,
            # span=256, half=128; 200→-56; -200→56; 100→100; -50→-50; 127→127; -128→-128.
            [200.0, -200.0, 100.0, -50.0, 127.0, -128.0, 3.5, 2.5],
            [-56, 56, 100, -50, 127, -128, 4, 2],
        ),
    ],
)
def test_op_convertto_wrap_round_modes(dtype, round_mode, inputs, expected):
    src = util.to_cvcuda_tensor(
        np.array([[inputs]], dtype=np.float32).reshape(1, len(inputs), 1),
        "HWC",
    )
    out = cvcuda.convertto(src, dtype, round=round_mode)
    np.testing.assert_array_equal(cupy.asarray(out.cuda()).get().reshape(-1), expected)


def test_op_convertto_wrap_saturates_elsewhere():
    """The saturating modes are untouched by the addition of the wrapping ones."""
    src = util.to_cvcuda_tensor(
        np.array([[[92414.59], [-5000.0]]], dtype=np.float32), "HWC"
    )
    out = cvcuda.convertto(src, cvcuda.Type.U16, round=cvcuda.Round.NEAREST)
    np.testing.assert_array_equal(
        cupy.asarray(out.cuda()).get().reshape(-1), [65535, 0]
    )


@pytest.mark.parametrize(
    "round_mode", [cvcuda.Round.NEAREST_WRAP, cvcuda.Round.TRUNCATE_WRAP]
)
def test_op_gamma_contrast_rejects_wrap_round_modes(round_mode):
    """gamma_contrast shares NVCVRoundMode but implements only the saturating modes."""
    src = util.to_cvcuda_tensor(np.zeros((4, 4, 3), dtype=np.uint8), "HWC")
    with pytest.raises(RuntimeError):
        cvcuda.gamma_contrast(src, 1.0, round=round_mode)


@pytest.mark.parametrize(
    "round_mode", [cvcuda.Round.NEAREST_WRAP, cvcuda.Round.TRUNCATE_WRAP]
)
def test_op_convertto_wrap_rejects_s32_destination(round_mode):
    """Wrap modes are rejected for S32: float32 working arithmetic cannot represent the
    2^31 wrap period without quantization error."""
    src = util.to_cvcuda_tensor(np.zeros((1, 4, 1), dtype=np.float32), "HWC")
    with pytest.raises(RuntimeError):
        cvcuda.convertto(src, cvcuda.Type.S32, round=round_mode)


def _is_float(dt):
    return np.issubdtype(dt, np.floating)


_CONVERSION_CASES = [
    # Each supported source and destination dtype appears exactly once. Boundary
    # values exercise integer saturation and float-to-integer truncation; the
    # float16 source values are exactly half-representable.
    (np.uint8, np.float16, cvcuda.Type.F16, [0, 1, 127, 255], 1.0 / 255.0),
    (np.int8, np.uint8, cvcuda.Type.U8, [-128, -1, 0, 127], 1.0),
    (np.uint16, np.int16, cvcuda.Type.S16, [0, 32767, 32768, 65535], 1.0),
    (np.int16, np.uint16, cvcuda.Type.U16, [-32768, -1, 0, 32767], 1.0),
    (np.int32, np.float64, cvcuda.Type.F64, [-16777216, -1, 0, 16777216], 0.5),
    (np.float16, np.float32, cvcuda.Type.F32, [-2.5, -0.5, 0.5, 3.5], 0.5),
    (np.float32, np.int32, cvcuda.Type.S32, [-3.7, -2.5, 2.5, 3.7], 1.0),
    (np.float64, np.int8, cvcuda.Type.S8, [-200.9, -2.7, 2.7, 200.9], 1.0),
]


@pytest.mark.parametrize("layout", ["HWC", "CHW", "NHWC", "NCHW"])
@pytest.mark.parametrize(
    "in_np,out_np,out_t,values,scale",
    _CONVERSION_CASES,
    ids=[f"{i.__name__}->{o.__name__}" for i, o, _, _, _ in _CONVERSION_CASES],
)
def test_op_convertto_dtype_axes(in_np, out_np, out_t, values, scale, layout):
    shape = {
        "HWC": (1, len(values), 1),
        "CHW": (1, 1, len(values)),
        "NHWC": (1, 1, len(values), 1),
        "NCHW": (1, 1, 1, len(values)),
    }[layout]
    arr = np.asarray(values, dtype=in_np).reshape(shape)
    work = arr.astype(np.float64) * scale
    if _is_float(out_np):
        gold = work.astype(out_np)
    else:
        info = np.iinfo(out_np)
        gold = np.clip(np.trunc(work), info.min, info.max).astype(out_np)

    src = util.to_cvcuda_tensor(arr, layout)
    allocated = cvcuda.convertto(src, out_t, scale, round=cvcuda.Round.TRUNCATE)

    into = cvcuda.Tensor(src.shape, out_t, src.layout)
    returned = cvcuda.convertto_into(into, src, scale, round=cvcuda.Round.TRUNCATE)
    assert returned is into

    # float16 outputs round once to half after a float32 mul, while the gold scales in
    # float64 before rounding, so allow one F16 ULP at the [0, 1] result magnitude
    # (2^-10); wider float outputs and exact integer conversions keep the tight bounds.
    if out_np == np.float16:
        atol = 1e-3
    elif _is_float(out_np):
        atol = 1e-7
    else:
        atol = 0
    for result in (allocated, into):
        np.testing.assert_allclose(
            cupy.asarray(result.cuda()).get().reshape(-1).astype(np.float64),
            gold.reshape(-1).astype(np.float64),
            atol=atol,
            rtol=0,
        )


@pytest.mark.parametrize("layout", ["HWC", "NHWC"])
@pytest.mark.parametrize("width", [1, 15, 16, 17, 47, 48, 49, 255, 256, 257, 4097])
@pytest.mark.parametrize("pitched", [False, True])
def test_op_convertto_limited_range_rgb8(layout, width, pitched):
    batch = 2 if layout == "NHWC" else 1
    height = 3
    row_stride = width * 3 + (5 if pitched else 0)
    sample_stride = height * row_stride + (13 if pitched else 0)
    offset = 1 if pitched else 0
    source_storage = cupy.full(
        offset + batch * sample_stride + 32, 0xA5, dtype=np.uint8
    )
    source = cupy.ndarray(
        (batch, height, width, 3),
        dtype=np.uint8,
        memptr=source_storage.data + offset,
        strides=(sample_stride, row_stride, 3, 1),
    )
    pixels = np.arange(batch * height * width, dtype=np.int64).reshape(
        batch, height, width, 1
    )
    values = ((pixels * 73 + np.array([0, 61, 122])) % 256).astype(np.uint8)
    source[...] = cupy.asarray(values)
    source_before = source_storage.get()
    source_tensor = cvcuda.as_tensor(source if layout == "NHWC" else source[0], layout)
    gold = (16 + (219 * values.astype(np.int32) + 127) // 255).astype(np.uint8)
    allocated = cvcuda.convertto(
        source_tensor, cvcuda.Type.U8, scale=219.0 / 255.0, offset=16.0
    )

    destination_row = width * 3 + (11 if pitched else 0)
    destination_sample = height * destination_row + (19 if pitched else 0)
    destination_offset = 3 if pitched else 0
    destination_storage = cupy.full(
        destination_offset + batch * destination_sample + 32, 0xA5, dtype=np.uint8
    )
    destination = cupy.ndarray(
        (batch, height, width, 3),
        dtype=np.uint8,
        memptr=destination_storage.data + destination_offset,
        strides=(destination_sample, destination_row, 3, 1),
    )
    destination_tensor = cvcuda.as_tensor(
        destination if layout == "NHWC" else destination[0], layout
    )
    returned = cvcuda.convertto_into(
        destination_tensor, source_tensor, scale=219.0 / 255.0, offset=16.0
    )
    assert returned is destination_tensor
    cupy.cuda.runtime.deviceSynchronize()
    np.testing.assert_array_equal(
        cupy.asarray(allocated.cuda()).get().reshape(gold.shape), gold
    )
    np.testing.assert_array_equal(destination.get(), gold)
    expected_storage = np.full(destination_storage.size, 0xA5, dtype=np.uint8)
    expected_view = np.ndarray(
        gold.shape,
        dtype=np.uint8,
        buffer=expected_storage,
        offset=destination_offset,
        strides=(destination_sample, destination_row, 3, 1),
    )
    expected_view[...] = gold
    np.testing.assert_array_equal(destination_storage.get(), expected_storage)
    np.testing.assert_array_equal(source_storage.get(), source_before)


@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("width", [17, 65537])
@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize(
    "round_mode",
    [
        cvcuda.Round.NEAREST,
        cvcuda.Round.TRUNCATE,
        cvcuda.Round.NEAREST_WRAP,
        cvcuda.Round.TRUNCATE_WRAP,
    ],
)
def test_op_convertto_packed_four_byte_alignment(
    batch, width, channels, in_place, round_mode
):
    shape = (batch, 3, width, channels)
    count = int(np.prod(shape))
    values = (np.arange(count, dtype=np.uint32) % 256).astype(np.uint8).reshape(shape)
    source_offset = 4
    source_storage = cupy.full(source_offset + count + 32, 0xA5, dtype=np.uint8)
    source = cupy.ndarray(
        shape, dtype=np.uint8, memptr=source_storage.data + source_offset
    )
    source.set(values)
    source_before = source_storage.get()
    source_tensor = cvcuda.as_tensor(source, "NHWC")
    assert source_tensor.cuda().__cuda_array_interface__["data"][0] == source.data.ptr
    assert source.data.ptr % 8 == 4
    destination_offset = source_offset if in_place else 12
    destination_storage = (
        source_storage
        if in_place
        else cupy.full(destination_offset + count + 32, 0xA5, dtype=np.uint8)
    )
    destination = cupy.ndarray(
        shape, dtype=np.uint8, memptr=destination_storage.data + destination_offset
    )
    destination_tensor = cvcuda.as_tensor(destination, "NHWC")
    assert (
        destination_tensor.cuda().__cuda_array_interface__["data"][0]
        == destination.data.ptr
    )
    assert destination.data.ptr % 8 == 4
    converted = values.astype(np.float32) * np.float32(1.5) - np.float32(64.25)
    rounded = (
        np.rint(converted)
        if round_mode in (cvcuda.Round.NEAREST, cvcuda.Round.NEAREST_WRAP)
        else np.trunc(converted)
    )
    if round_mode in (cvcuda.Round.NEAREST_WRAP, cvcuda.Round.TRUNCATE_WRAP):
        gold = (np.maximum(rounded, 0).astype(np.uint16) % 256).astype(np.uint8)
    else:
        gold = np.clip(rounded, 0, 255).astype(np.uint8)
    returned = cvcuda.convertto_into(
        destination_tensor, source_tensor, scale=1.5, offset=-64.25, round=round_mode
    )
    assert returned is destination_tensor
    cupy.cuda.runtime.deviceSynchronize()
    np.testing.assert_array_equal(destination.get(), gold)
    expected_storage = np.full(destination_storage.size, 0xA5, dtype=np.uint8)
    destination_end = destination_offset + count
    expected_storage[destination_offset:destination_end] = gold.reshape(-1)
    np.testing.assert_array_equal(destination_storage.get(), expected_storage)
    if not in_place:
        np.testing.assert_array_equal(source_storage.get(), source_before)


def _convertto_params(dtype, layout, channels, **extra):
    return {"dtype": cvcuda.Type.F64, **extra}


globals().update(
    cv_tools.make_op_tests(
        name="convertto",
        runner_info=[("tensor", cvcuda.convertto, _convertto_params)],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes={
            cvcuda.Type.U8,
            cvcuda.Type.S8,
            cvcuda.Type.U16,
            cvcuda.Type.S16,
            cvcuda.Type.S32,
            cvcuda.Type.F16,
            cvcuda.Type.F32,
            cvcuda.Type.F64,
        },
        supported_layouts={"NHWC", "HWC", "NCHW", "CHW"},
        supported_channels={1, 2, 3, 4},
        extra_params={"round": {cvcuda.Round.NEAREST, cvcuda.Round.TRUNCATE}},
    )
)
