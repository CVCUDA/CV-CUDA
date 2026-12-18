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

import cvcuda

import pytest
import numpy as np
import random
import cvcuda_types as cv_types
import cvcuda_tools as cv_tools


random.seed(1)


@pytest.mark.parametrize(
    "input, dtype, number",
    [
        (((5, 16, 23, 4), np.uint8, "NHWC"), np.int8, 2),
        (((1, 160, 221, 2), np.uint8, "NHWC"), np.int8, 3),
        (((1, 60, 1, 1), np.uint8, "NHWC"), np.int8, 1),
        (((6, 61, 12, 3), np.uint8, "NHWC"), np.int8, 5),
        (((5, 161, 23, 4), np.uint8, "NCHW"), np.int8, 2),
        (((1, 160, 221, 2), np.uint8, "NCHW"), np.int8, 3),
        (((1, 1, 2, 1), np.uint8, "NCHW"), np.int8, 1),
        (((6, 13, 1, 3), np.uint8, "NCHW"), np.int8, 5),
        (((16, 23, 4), np.uint8, "HWC"), np.int8, 2),
        (((160, 221, 2), np.uint8, "HWC"), np.int8, 3),
        (((60, 1, 1), np.uint8, "HWC"), np.int8, 1),
        (((61, 12, 3), np.uint8, "HWC"), np.int8, 5),
        (((161, 23, 4), np.uint8, "CHW"), np.int8, 2),
        (((160, 221, 2), np.uint8, "CHW"), np.int8, 3),
        (((1, 2, 1), np.uint8, "CHW"), np.int8, 1),
        (((13, 1, 3), np.uint8, "CHW"), np.int8, 5),
    ],
)
def test_op_stack(input, dtype, number):

    input_tensors = []

    number_of_tensors = 0

    updated_input = list(input)
    for _ in range(number):
        if updated_input[2] == "NHWC" or updated_input[2] == "NCHW":
            updated_input[0] = (
                random.randint(1, input[0][0]),  # NOSONAR(S2245) test data only.
            ) + input[0][
                1:
            ]  # Update the first value
            number_of_tensors += updated_input[0][0]
        else:
            number_of_tensors += 1
        input_tensor = cvcuda.Tensor(*updated_input)
        input_tensors.append(input_tensor)

    out = cvcuda.stack(input_tensors)

    assert out.shape[0] == number_of_tensors
    assert out.dtype == input_tensors[0].dtype

    if input_tensors[0].shape == 3:
        assert out.shape[1] == input_tensors[0].shape[0]
        assert out.shape[2] == input_tensors[0].shape[1]
        assert out.shape[3] == input_tensors[0].shape[2]
    if input_tensors[0].shape == 4:
        assert out.layout == input_tensors[0].layout
        assert out.shape[1] == input_tensors[0].shape[1]
        assert out.shape[2] == input_tensors[0].shape[2]
        assert out.shape[3] == input_tensors[0].shape[3]

    # check stack into
    output_tensor_def = list(updated_input)
    if updated_input[2] == "NHWC" or updated_input[2] == "NCHW":
        output_tensor_def[0] = (number_of_tensors,) + input[0][1:]
    else:
        output_tensor_def[0] = (number_of_tensors,) + input[0][0:]
        if updated_input[2] == "HWC":
            output_tensor_def[2] = "NHWC"
        else:
            output_tensor_def[2] = "NCHW"

    output_tensor = cvcuda.Tensor(*output_tensor_def)
    cvcuda.stack_into(output_tensor, input_tensors)

    assert output_tensor.shape[0] == number_of_tensors
    assert output_tensor.dtype == input_tensors[0].dtype

    if input_tensors[0].shape == 3:
        assert output_tensor.shape[1] == input_tensors[0].shape[0]
        assert output_tensor.shape[2] == input_tensors[0].shape[1]
        assert output_tensor.shape[3] == input_tensors[0].shape[2]
    if input_tensors[0].shape == 4:
        assert output_tensor.layout == input_tensors[0].layout
        assert output_tensor.shape[1] == input_tensors[0].shape[1]
        assert output_tensor.shape[2] == input_tensors[0].shape[2]
        assert output_tensor.shape[3] == input_tensors[0].shape[3]


@pytest.mark.parametrize("input_kind", ["list", "tensor_batch"])
@pytest.mark.parametrize(
    "dst_args",
    [
        ((1, 4, 4, 4), cvcuda.Type.U8, "NCHW"),
        ((1, 4, 4, 4), cvcuda.Type.F32, "NHWC"),
    ],
    ids=["layout", "dtype"],
)
def test_op_stack_into_rejects_mismatched_output_metadata(input_kind, dst_args):
    src = cvcuda.Tensor((1, 4, 4, 4), cvcuda.Type.U8, "NHWC")
    if input_kind == "list":
        input_tensors = [src]
    else:
        input_tensors = cvcuda.TensorBatch(1)
        input_tensors.pushback(src)

    dst = cvcuda.Tensor(*dst_args)
    with pytest.raises(
        RuntimeError,
        match="Output tensor layout and data type must match the input tensors",
    ):
        cvcuda.stack_into(dst, input_tensors)


@pytest.mark.parametrize(
    "input_kind, mismatched_args",
    [
        ("list", ((1, 4, 6, 3), cvcuda.Type.U8, "NHWC")),
        ("list", ((1, 4, 5, 3), cvcuda.Type.U8, "NCHW")),
        ("list", ((1, 4, 5, 3), cvcuda.Type.F32, "NHWC")),
        ("tensor_batch", ((1, 4, 6, 3), cvcuda.Type.U8, "NHWC")),
    ],
    ids=["list-shape", "list-layout-family", "list-dtype", "tensor-batch-shape"],
)
@pytest.mark.parametrize("into", [False, True], ids=["allocating", "into"])
def test_op_stack_rejects_mixed_input_metadata(input_kind, mismatched_args, into):
    tensors = [
        cvcuda.Tensor((1, 4, 5, 3), cvcuda.Type.U8, "NHWC"),
        cvcuda.Tensor(*mismatched_args),
    ]
    if input_kind == "tensor_batch":
        inputs = cvcuda.TensorBatch(len(tensors))
        inputs.pushback(tensors)
    else:
        inputs = tensors

    with pytest.raises(RuntimeError, match="same sample shape, layout family"):
        if into:
            dst = cvcuda.Tensor((2, 4, 5, 3), cvcuda.Type.U8, "NHWC")
            cvcuda.stack_into(dst, inputs)
        else:
            cvcuda.stack(inputs)


def test_op_stack_into_rejects_mismatched_rank3_tensor_batch_shape():
    inputs = cvcuda.TensorBatch(2)
    inputs.pushback(
        [
            cvcuda.Tensor((4, 5, 3), cvcuda.Type.U8, "HWC"),
            cvcuda.Tensor((4, 6, 3), cvcuda.Type.U8, "HWC"),
        ]
    )
    dst = cvcuda.Tensor((2, 4, 5, 3), cvcuda.Type.U8, "NHWC")

    with pytest.raises(
        RuntimeError, match="Input tensors must have the same H, W, and C"
    ):
        cvcuda.stack_into(dst, inputs)


@pytest.mark.parametrize("input_kind", ["list", "tensor_batch"])
@pytest.mark.parametrize(
    "dst_shape",
    [(1, 5, 5, 3), (1, 4, 6, 3), (1, 4, 5, 4)],
    ids=["dim-1", "dim-2", "dim-3"],
)
def test_op_stack_into_rejects_mismatched_output_shape(input_kind, dst_shape):
    src = cvcuda.Tensor((1, 4, 5, 3), cvcuda.Type.U8, "NHWC")
    if input_kind == "tensor_batch":
        inputs = cvcuda.TensorBatch(1)
        inputs.pushback(src)
    else:
        inputs = [src]

    dst = cvcuda.Tensor(dst_shape, cvcuda.Type.U8, "NHWC")
    with pytest.raises(RuntimeError, match="Invalid output tensor shape"):
        cvcuda.stack_into(dst, inputs)


def test_op_stack_into_rejects_empty_tensor_batch():
    inputs = cvcuda.TensorBatch(1)
    dst = cvcuda.Tensor((1, 4, 5, 3), cvcuda.Type.U8, "NHWC")

    with pytest.raises(RuntimeError, match="Invalid input tensor batch: empty batch"):
        cvcuda.stack_into(dst, inputs)


globals().update(
    cv_tools.make_op_tests(
        name="stack",
        runner_info=[("tensor_batch", cvcuda.stack, None)],
        keystone_dlc=(cvcuda.Type.U8, "NHWC", 3),
        supported_dtypes=cv_types.SCALAR_TYPES_SET,
        supported_layouts={"NHWC", "NCHW", "HWC", "CHW"},
        supported_channels=cv_types.CHANNELS,
    )
)


@pytest.mark.parametrize(
    "input, dtype, number",
    [
        (((5, 16, 23, 4), np.uint8, "NHWC"), np.int8, 2),
        (((1, 160, 221, 2), np.uint8, "NHWC"), np.int8, 3),
        (((6, 61, 12, 3), np.uint8, "NHWC"), np.int8, 5),
        (((5, 161, 23, 4), np.uint8, "NCHW"), np.int8, 2),
        (((16, 23, 4), np.uint8, "HWC"), np.int8, 2),
        (((161, 23, 4), np.uint8, "CHW"), np.int8, 2),
    ],
)
def test_op_stack_tensorbatch(input, dtype, number):
    """Test stack with TensorBatch input directly."""
    input_tensors = []
    number_of_tensors = 0

    updated_input = list(input)
    for _ in range(number):
        if updated_input[2] == "NHWC" or updated_input[2] == "NCHW":
            updated_input[0] = (
                random.randint(1, input[0][0]),  # NOSONAR(S2245) test data only.
            ) + input[0][1:]
            number_of_tensors += updated_input[0][0]
        else:
            number_of_tensors += 1
        input_tensor = cvcuda.Tensor(*updated_input)
        input_tensors.append(input_tensor)

    # Create TensorBatch from list of tensors
    tensor_batch = cvcuda.TensorBatch(len(input_tensors))
    for tensor in input_tensors:
        tensor_batch.pushback(tensor)

    # Test stack with TensorBatch
    out = cvcuda.stack(tensor_batch)

    assert out.shape[0] == number_of_tensors
    assert out.dtype == input_tensors[0].dtype

    # Test stack_into with TensorBatch
    output_tensor_def = list(updated_input)
    if updated_input[2] == "NHWC" or updated_input[2] == "NCHW":
        output_tensor_def[0] = (number_of_tensors,) + input[0][1:]
    else:
        output_tensor_def[0] = (number_of_tensors,) + input[0][0:]
        if updated_input[2] == "HWC":
            output_tensor_def[2] = "NHWC"
        else:
            output_tensor_def[2] = "NCHW"

    output_tensor = cvcuda.Tensor(*output_tensor_def)
    tmp = cvcuda.stack_into(output_tensor, tensor_batch)

    assert tmp is output_tensor
    assert output_tensor.shape[0] == number_of_tensors
    assert output_tensor.dtype == input_tensors[0].dtype


@pytest.mark.parametrize(
    "format, num_images, width, height",
    [
        (cvcuda.Format.U8, 5, 64, 48),
        (cvcuda.Format.RGB8, 3, 128, 96),
        (cvcuda.Format.RGBA8, 2, 32, 24),
        (cvcuda.Format.RGBf32, 4, 64, 64),
        (cvcuda.Format.U8, 1, 16, 16),
    ],
)
def test_op_stack_varshape(format, num_images, width, height):
    """Test stack with ImageBatchVarShape input."""
    # Create ImageBatchVarShape with same-size images
    input_batch = cvcuda.ImageBatchVarShape(num_images)

    images = [cvcuda.Image((width, height), format) for _ in range(num_images)]
    input_batch.pushback(images)

    # Test stack with ImageBatchVarShape
    out = cvcuda.stack(input_batch)

    assert out.shape[0] == num_images
    # Check output dimensions match input image dimensions
    if format.planes == 1:
        # Interleaved format (NHWC)
        assert out.shape[1] == height
        assert out.shape[2] == width
    else:
        # Planar format (NCHW)
        assert out.shape[2] == height
        assert out.shape[3] == width

    # Test stack_into with ImageBatchVarShape
    output_tensor = cvcuda.Tensor(num_images, (width, height), format)
    tmp = cvcuda.stack_into(output_tensor, input_batch)

    assert tmp is output_tensor
    assert output_tensor.shape[0] == num_images

    # Test with stream
    stream = cvcuda.Stream()
    out_stream = cvcuda.stack(input_batch, stream=stream)
    assert out_stream.shape[0] == num_images
