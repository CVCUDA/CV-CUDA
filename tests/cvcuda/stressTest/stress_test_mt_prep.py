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
import threading
import queue
import time

import cupy


RNG = np.random.default_rng(0)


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
    cvcuda.Stream.current.sync()
    cvcuda_rgb_tensor = cvcuda.as_tensor(input, "NHWC")
    cvcuda.Stream.current.sync()
    cvcuda_rgb_tensor_resized = cvcuda.as_tensor(
        cupy.asarray(
            np.zeros(
                (input.shape[0], out_size[1], out_size[0], input.shape[3]),
                dtype=np.uint8,
            )
        ),
        "NHWC",
    )
    cvcuda.resize_into(
        cvcuda_rgb_tensor_resized,
        cvcuda_rgb_tensor,
        cvcuda.Interp.LINEAR,
    )

    cvcuda_nchw = cvcuda.as_tensor(
        cupy.asarray(
            np.zeros((input.shape[0], 3, out_size[1], out_size[0]), dtype=np.uint8)
        ),
        "NCHW",
    )
    cvcuda.reformat_into(cvcuda_nchw, cvcuda_rgb_tensor_resized)
    return cvcuda_nchw


def generate_images(num_images, width=None, height=None, random_size=False):
    if random_size:
        w = random.randint(1, 10)  # NOSONAR(S2245) test data only.
        h = random.randint(1, 10)  # NOSONAR(S2245) test data only.
    else:
        w = width
        h = height
    return cupy.asarray(RNG.random((num_images, h, w, 3)).astype(np.uint8))


def worker(device_id, task_queue, result_queue):
    while True:
        task = task_queue.get()
        if task is None:
            break
        gradient_img_batch, image_size = task
        result = preprocess(gradient_img_batch, image_size)
        result_queue.put(result)
        task_queue.task_done()


def worker_into(device_id, task_queue, result_queue):
    while True:
        task = task_queue.get()
        if task is None:
            break
        gradient_img_batch, image_size = task
        result = preprocess_into(gradient_img_batch, image_size)
        result_queue.put(result)
        task_queue.task_done()


def test_random_image_size():
    device_id = 0
    num_threads = 15

    task_queue = queue.Queue()
    result_queue = queue.Queue()

    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=worker, args=(device_id, task_queue, result_queue))
        t.start()
        threads.append(t)

    # Set the duration to run the function (in seconds)
    duration = 10
    start_time = time.time()

    while time.time() - start_time < duration:
        batch_size = 10
        target_img_width = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        target_img_height = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        task_queue.put((gradient_img_batch, image_size))

    # Signal the threads to stop
    for _ in range(num_threads):
        task_queue.put(None)

    for t in threads:
        t.join()

    print("Random Output Image Size test complete")


def test_random_batch_size():
    device_id = 0
    num_threads = 10

    task_queue = queue.Queue()
    result_queue = queue.Queue()

    threads = []
    for _ in range(num_threads):
        t = threading.Thread(target=worker, args=(device_id, task_queue, result_queue))
        t.start()
        threads.append(t)

    # Set the duration to run the function (in seconds)
    duration = 10
    start_time = time.time()

    while time.time() - start_time < duration:
        batch_size = random.randint(5, 10)  # NOSONAR(S2245) test data only.
        target_img_width = random.randint(110, 115)  # NOSONAR(S2245) test data only.
        target_img_height = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        task_queue.put((gradient_img_batch, image_size))

    # Signal the threads to stop
    for _ in range(num_threads):
        task_queue.put(None)

    for t in threads:
        t.join()

    print("Random Batch Size test complete")


def test_random_image_size_into():
    device_id = 0
    num_threads = 15

    task_queue = queue.Queue()
    result_queue = queue.Queue()

    threads = []
    for _ in range(num_threads):
        t = threading.Thread(
            target=worker_into, args=(device_id, task_queue, result_queue)
        )
        t.start()
        threads.append(t)

    # Set the duration to run the function (in seconds)
    duration = 10
    start_time = time.time()

    while time.time() - start_time < duration:
        batch_size = 10
        target_img_width = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        target_img_height = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        image_size = (target_img_width, target_img_height)
        task_queue.put((gradient_img_batch, image_size))

    # Signal the threads to stop
    for _ in range(num_threads):
        task_queue.put(None)

    for t in threads:
        t.join()

    print("Into Random Output Image Size test complete")


def test_random_batch_size_into():
    device_id = 0
    num_threads = 10

    task_queue = queue.Queue()
    result_queue = queue.Queue()

    threads = []
    for _ in range(num_threads):
        t = threading.Thread(
            target=worker_into, args=(device_id, task_queue, result_queue)
        )
        t.start()
        threads.append(t)

    # Set the duration to run the function (in seconds)
    duration = 10
    start_time = time.time()

    while time.time() - start_time < duration:
        batch_size = random.randint(5, 10)  # NOSONAR(S2245) test data only.
        target_img_width = random.randint(110, 115)  # NOSONAR(S2245) test data only.
        target_img_height = random.randint(220, 230)  # NOSONAR(S2245) test data only.
        gradient_img_batch = generate_images(num_images=batch_size, random_size=True)
        # print(gradient_img_batch.size())
        image_size = (target_img_width, target_img_height)
        task_queue.put((gradient_img_batch, image_size))

    # Signal the threads to stop
    for _ in range(num_threads):
        task_queue.put(None)

    for t in threads:
        t.join()

    print("Into Random Batch Size test complete")


def main():
    # test_random_image_size()
    test_random_batch_size_into()
    time.sleep(10)
    test_random_batch_size()
    # test_random_image_size_into()


if __name__ == "__main__":
    main()
