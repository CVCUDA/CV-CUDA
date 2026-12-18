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

import numpy as np
import cvcuda
import random
import time

import cupy

time_of_test_in_min = 0.1


def preprocess(input, out_size):
    frame_nhwc = cvcuda.as_tensor(input, "NHWC")
    resized = cvcuda.resize(
        frame_nhwc,
        (
            frame_nhwc.shape[0],
            out_size[1],
            out_size[0],
            frame_nhwc.shape[3],
        ),
        cvcuda.Interp.LINEAR,
    )
    # Convert to floating point range 0-1.
    normalized = cvcuda.convertto(resized, np.float32, scale=1 / 255)
    # Convert it to NCHW layout and return it.
    normalized = cvcuda.reformat(normalized, "NCHW")
    return normalized


def preprocess_into(input, out_size):
    cvcuda_rgbtensor = cvcuda.as_tensor(input, "NHWC")

    cuda_rgbtensor_resized = cupy.asarray(
        np.zeros(
            (input.shape[0], out_size[1], out_size[0], input.shape[3]), dtype=np.uint8
        )
    )
    cvcuda_rgbtensor_resized = cvcuda.as_tensor(
        cuda_rgbtensor_resized,
        "NHWC",
    )
    cvcuda.resize_into(
        cvcuda_rgbtensor_resized,
        cvcuda_rgbtensor,
        cvcuda.Interp.LINEAR,
    )

    cvcuda_nchw = cvcuda.as_tensor(
        cupy.asarray(
            np.zeros((input.shape[0], 3, out_size[1], out_size[0]), dtype=np.uint8)
        ),
        "NCHW",
    )
    cvcuda.reformat_into(cvcuda_nchw, cvcuda_rgbtensor_resized)
    return cvcuda_nchw


def generate_images(num_images, width=None, height=None, random_size=False):
    rng = np.random.default_rng(0)

    if random_size:
        w = random.randint(100, 500)  # NOSONAR(S2245) test data only.
        h = random.randint(100, 500)  # NOSONAR(S2245) test data only.
    else:
        w = width
        h = height
    return cupy.asarray(rng.random((num_images, h, w, 3)).astype(np.uint8))


def test_random_image_size():
    target_img_width = 224
    target_img_height = 224
    batch_size = 20

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        result = preprocess(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.float32
    print("Random Image Size Test Complete")


def test_increasing_batch_size():
    target_img_width = 224
    target_img_height = 224
    batch_size = 1

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        result = preprocess(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.float32
        batch_size += 1
    print("Increasing Batch Size Test Complete")


def test_random_batch_size():
    target_img_width = 224
    target_img_height = 224
    batch_size = 1

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(
            width=1080, height=1920, num_images=batch_size
        )
        image_size = (target_img_width, target_img_height)
        result = preprocess(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.float32
        batch_size = random.randint(1, 80)  # NOSONAR(S2245) test data only.
    print("Random Batch Size Test Complete")


def test_random_image_size_into():
    target_img_width = 224
    target_img_height = 224
    batch_size = 20

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        result = preprocess_into(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.uint8
    print("Into operator Random Image Size Test Complete")


def test_increasing_batch_size_into():
    target_img_width = 224
    target_img_height = 224
    batch_size = 1

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        result = preprocess_into(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.uint8
        batch_size += 1
    print("Into operator Random Image Size Test Complete")


def test_random_batch_size_into():
    target_img_width = 224
    target_img_height = 224
    batch_size = 1

    duration = time_of_test_in_min * 60  # 5 minutes
    start_time = time.time()

    while time.time() - start_time < duration:
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        result = preprocess_into(gradient_img_batch, image_size)
        assert result.shape == (batch_size, 3, target_img_height, target_img_width)
        assert result.layout == "NCHW"
        assert result.dtype == np.uint8
        batch_size = random.randint(1, 80)  # NOSONAR(S2245) test data only.
    print("Into Operator Increasing Batch Size Test Complete")


def main():
    test_random_image_size()
    test_random_batch_size()
    test_random_image_size_into()
    test_random_batch_size_into()

    test_increasing_batch_size()
    test_increasing_batch_size_into()


if __name__ == "__main__":
    main()
