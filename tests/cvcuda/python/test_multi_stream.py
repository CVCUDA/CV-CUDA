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

import numpy as np
import pytest as t

import cvcuda
import cupy


def test_multiple_streams():
    stream1 = cvcuda.Stream()  # create a new stream
    stream2 = cvcuda.Stream()  # create a new stream
    stream3 = cvcuda.Stream()  # create a new stream
    assert stream1 is not stream2
    assert stream1 is not stream3
    assert stream2 is not stream3
    assert cvcuda.Stream.current is cvcuda.Stream.default
    assert cvcuda.Stream.current is not stream1
    assert cvcuda.Stream.current is not stream2
    assert cvcuda.Stream.current is not stream3


def test_stream_context():
    stream1 = cvcuda.Stream()  # create a new stream
    stream2 = cvcuda.Stream()  # create a new stream
    with stream1:
        assert cvcuda.Stream.current is stream1
    with stream2:
        assert cvcuda.Stream.current is stream2
    assert cvcuda.Stream.current is cvcuda.Stream.default


def test_stream_context_nested():
    stream1 = cvcuda.Stream()  # create a new stream
    stream2 = cvcuda.Stream()  # create a new stream
    with stream1:
        assert cvcuda.Stream.current is stream1
        with stream2:
            assert cvcuda.Stream.current is stream2
        assert cvcuda.Stream.current is stream1
    assert cvcuda.Stream.current is cvcuda.Stream.default
    with stream2:
        assert cvcuda.Stream.current is stream2
    assert cvcuda.Stream.current is cvcuda.Stream.default


class _CatchThisException(Exception):
    """A test specific Exception to check that we raise the correct Exception."""


def test_stream_context_exception():
    stream1 = cvcuda.Stream()  # create a new stream
    stream2 = cvcuda.Stream()  # create a new stream
    with t.raises(_CatchThisException):
        try:
            with stream1:
                assert cvcuda.Stream.current is stream1
                try:
                    with stream2:
                        assert cvcuda.Stream.current is stream2
                        raise _CatchThisException()
                finally:
                    assert cvcuda.Stream.current is stream1
        finally:
            assert cvcuda.Stream.current is cvcuda.Stream.default
    with stream2:
        assert cvcuda.Stream.current is stream2
    assert cvcuda.Stream.current is cvcuda.Stream.default


def test_operator_stream():
    stream1 = cvcuda.Stream()  # create a new stream
    stream2 = cvcuda.Stream()  # create a new stream
    stream3 = cvcuda.Stream()  # create a new stream
    assert stream1 is not stream2
    assert stream1 is not stream3
    assert stream2 is not stream3
    assert cvcuda.Stream.current is cvcuda.Stream.default
    assert cvcuda.Stream.current is not stream1
    assert cvcuda.Stream.current is not stream2
    assert cvcuda.Stream.current is not stream3
    with stream1:
        assert cvcuda.Stream.current is stream1
        img = cupy.asarray(np.zeros((10, 10, 3), dtype=np.uint8))
        img = cvcuda.as_tensor(img, "HWC")
        cvcuda.cvtcolor(img, cvcuda.ColorConversion.BGR2GRAY)
        assert cvcuda.Stream.current is stream1
    with stream2:
        assert cvcuda.Stream.current is stream2
        img = cupy.asarray(np.zeros((10, 10, 3), dtype=np.uint8))
        img = cvcuda.as_tensor(img, "HWC")
        cvcuda.cvtcolor(img, cvcuda.ColorConversion.BGR2GRAY)
        assert cvcuda.Stream.current is stream2
    with stream3:
        assert cvcuda.Stream.current is stream3
        img = cupy.asarray(np.zeros((10, 10, 3), dtype=np.uint8))
        img = cvcuda.as_tensor(img, "HWC")
        cvcuda.cvtcolor(img, cvcuda.ColorConversion.BGR2GRAY)
        assert cvcuda.Stream.current is stream3
    assert cvcuda.Stream.current is cvcuda.Stream.default
    stream1.sync()
    stream2.sync()
    stream3.sync()


def test_operator_changing_stream():

    rng = np.random.default_rng(0)

    N = 10
    H = 1080
    W = 1080
    C = 3
    loop = 50
    streams = [cvcuda.Stream() for _ in range(4)]  # create a list of streams

    input_tensor = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    output_tensor = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    # Perform deep copy
    input_tensor_copy = input_tensor.copy()

    in_tensor = cvcuda.as_tensor(input_tensor, "NHWC")
    out_tensor = cvcuda.as_tensor(output_tensor, "NHWC")

    prev_stream = None
    for _ in range(loop):
        for stream in streams:
            if prev_stream is not None:
                stream.wait_stream(prev_stream)
            cvcuda.flip_into(
                out_tensor, in_tensor, -1, stream=stream
            )  # output x flipped
            cvcuda.flip_into(
                in_tensor, out_tensor, -1, stream=stream
            )  # output y flipped
            prev_stream = stream

    streams[-1].sync()
    final_out = cupy.asarray(in_tensor.cuda()).get()
    assert np.all(final_out == input_tensor_copy.get())


def test_operator_changing_stream_loaded():

    rng = np.random.default_rng(0)

    N = 10
    H = 1080
    W = 1080
    C = 3
    loop = 50
    stream1 = cvcuda.Stream()
    stream2 = cvcuda.Stream()

    input_tensor = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    input_tensor_tmp = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    output_tensor = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    # Perform deep copy
    input_tensor_copy = input_tensor.copy()

    in_tensor = cvcuda.as_tensor(input_tensor, "NHWC")
    in_tensor_tmp = cvcuda.as_tensor(input_tensor_tmp, "NHWC")
    out_tensor = cvcuda.as_tensor(output_tensor, "NHWC")

    for _ in range(loop):
        # put a bunch of work on stream 1
        for _ in range(loop * 2):
            cvcuda.flip(in_tensor_tmp, 0, stream=stream1)
        # put a bunch of work on stream 1 this will happen after the above work on stream 1
        cvcuda.flip_into(
            in_tensor_tmp, in_tensor, -1, stream=stream1
        )  # output x/y flipped
        stream2.wait_stream(stream1)
        cvcuda.flip_into(
            out_tensor, in_tensor_tmp, -1, stream=stream2
        )  # output y/y flipped

    stream2.sync()
    final_out = cupy.asarray(out_tensor.cuda()).get()
    assert np.all(final_out == input_tensor_copy.get())


def test_wait_stream_self():
    stream = cvcuda.Stream()
    # Waiting on yourself must be a no-op, not a deadlock.
    stream.wait_stream(stream)


def test_wait_stream_fanout():
    rng = np.random.default_rng(0)

    N, H, W, C = 2, 64, 64, 3
    stream1 = cvcuda.Stream()
    stream2 = cvcuda.Stream()
    stream3 = cvcuda.Stream()

    input_tensor = cupy.asarray(rng.integers(0, 256, (N, H, W, C), dtype=np.uint8))
    scratch_tensor = cupy.asarray(np.zeros((N, H, W, C), dtype=np.uint8))
    output_tensor2 = cupy.asarray(np.zeros((N, H, W, C), dtype=np.uint8))
    output_tensor3 = cupy.asarray(np.zeros((N, H, W, C), dtype=np.uint8))
    input_tensor_copy = input_tensor.copy()

    in_tensor = cvcuda.as_tensor(input_tensor, "NHWC")
    scratch = cvcuda.as_tensor(scratch_tensor, "NHWC")
    out_tensor2 = cvcuda.as_tensor(output_tensor2, "NHWC")
    out_tensor3 = cvcuda.as_tensor(output_tensor3, "NHWC")

    # stream1 writes a flipped version into scratch
    cvcuda.flip_into(scratch, in_tensor, -1, stream=stream1)
    # stream2 and stream3 each wait for stream1, then double-flip back to the original
    stream2.wait_stream(stream1)
    stream3.wait_stream(stream1)
    cvcuda.flip_into(out_tensor2, scratch, -1, stream=stream2)
    cvcuda.flip_into(out_tensor3, scratch, -1, stream=stream3)

    stream2.sync()
    stream3.sync()

    assert np.all(cupy.asarray(out_tensor2.cuda()).get() == input_tensor_copy.get())
    assert np.all(cupy.asarray(out_tensor3.cuda()).get() == input_tensor_copy.get())
