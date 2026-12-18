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

import gc
import weakref

import numpy as np
import pytest as t

import cvcuda
import cvcuda_util as util
import cupy


def test_imgbatchvarshape_are_cached():
    rng = np.random.default_rng(0)

    created_ids = set()

    # Create first VarShape
    pt_imgs = []
    for n in range(2):
        pt_img = cupy.asarray(rng.random((1 + n, 2 + n)).astype(np.float32))
        pt_imgs.append(pt_img)

    batch = cvcuda.as_images(pt_imgs)

    for img in batch:
        created_ids.add(img.id)
    del img
    del batch

    # Create more VarShapes, that reuse cache
    for i in range(50):
        pt_imgs = []
        for _ in range(2):
            pt_img = cupy.asarray(rng.random((1 + i, 2 + i)).astype(np.float32))
            pt_imgs.append(pt_img)

        batch = cvcuda.as_images(pt_imgs)

        for img in batch:
            assert img.id in created_ids
        del img
        del batch


def test_imgbatchvarshape_creation_works():
    batch = cvcuda.ImageBatchVarShape(15)
    assert batch.capacity == 15
    assert len(batch) == 0
    assert batch.uniqueformat is None
    assert batch.maxsize == (0, 0)

    # range must be empty
    cnt = 0
    for _ in batch:
        cnt += 1
    assert cnt == 0


def test_imgbatchvarshape_one_image():
    batch = cvcuda.ImageBatchVarShape(15)

    img = cvcuda.Image((64, 32), cvcuda.Format.RGBA8)
    batch.pushback(img)
    assert len(batch) == 1
    assert batch.uniqueformat == cvcuda.Format.RGBA8
    assert batch.maxsize == (64, 32)

    # range must contain one
    cnt = 0
    for bimg in batch:
        assert bimg is img
        cnt += 1
    assert cnt == 1

    # remove added image
    batch.popback()

    # check if its indeed removed
    assert len(batch) == 0
    cnt = 0
    for bimg in batch:
        cnt += 1
    assert cnt == 0


def test_imgbatchvarshape_several_images():
    batch = cvcuda.ImageBatchVarShape(15)

    # add 4 images with different dimensions
    imgs = [cvcuda.Image((m * 2, m), cvcuda.Format.RGBA8) for m in range(2, 10, 2)]
    batch.pushback(imgs)
    assert len(batch) == 4
    assert batch.maxsize == (16, 8)
    assert batch.uniqueformat == cvcuda.Format.RGBA8

    # check if they were really added
    cnt = 0
    for bimg in batch:
        assert bimg is imgs[cnt]
        cnt += 1
    assert cnt == 4

    # now remove the last 2
    batch.popback(2)
    assert len(batch) == 2
    cnt = 0
    for bimg in batch:
        cnt += 1
    assert cnt == 2

    assert batch.maxsize == (8, 4)

    # add one with a different format
    batch.pushback(cvcuda.Image((58, 26), cvcuda.Format.NV12))
    assert batch.maxsize == (58, 26)
    assert batch.uniqueformat is None

    # clear everything
    batch.clear()
    assert len(batch) == 0
    cnt = 0
    for bimg in batch:
        cnt += 1
    assert cnt == 0

    assert batch.maxsize == (0, 0)


def test_imgbatchvarshape_bulk_pushback_failure_preserves_batch():
    batch = cvcuda.ImageBatchVarShape(2)
    images = [cvcuda.Image((2, 2), cvcuda.Format.U8) for _ in range(3)]
    batch.pushback(images[:1])

    with t.raises(RuntimeError, match="NVCV_ERROR_OVERFLOW"):
        batch.pushback(images[1:])

    iterator = iter(batch)
    assert next(iterator) is images[0]
    with t.raises(StopIteration):
        next(iterator)
    assert len(batch) == 1

    batch.pushback(images[1:2])
    assert list(batch) == images[:2]


def test_imgbatchvarshape_iterator_keeps_batch_alive():
    batch = cvcuda.ImageBatchVarShape(2)
    images = [cvcuda.Image((2, 2), cvcuda.Format.U8) for _ in range(2)]
    batch.pushback(images)

    iterator = iter(batch)
    batch_ref = weakref.ref(batch)
    del batch
    gc.collect()

    assert batch_ref() is not None
    assert list(iterator) == images


buffmt_common = [
    ([5, 7, 1], np.uint8, cvcuda.Format.U8),
    ([5, 7, 1], np.uint8, cvcuda.Format.U8),
    ([5, 7, 1], np.uint8, cvcuda.Format.U8),
    ([5, 7], np.uint8, cvcuda.Format.U8),
    ([5, 7, 1], np.int8, cvcuda.Format.S8),
    ([5, 7, 1], np.int16, cvcuda.Format.S16),
    ([5, 7, 1], np.float16, cvcuda.Format.F16),
    ([5, 7, 2], np.int16, cvcuda.Format._2S16),
    ([5, 7, 2], np.float16, cvcuda.Format._2F16),
    ([5, 7, 1], np.float32, cvcuda.Format.F32),
    ([5, 7, 1], np.float64, cvcuda.Format.F64),
    ([5, 7, 2], np.float32, cvcuda.Format._2F32),
    ([5, 7, 3], np.uint8, cvcuda.Format.RGB8),
    ([5, 7, 4], np.uint8, cvcuda.Format.RGBA8),
    ([5, 7], np.csingle, cvcuda.Format.C64),
    ([5, 7], np.cdouble, cvcuda.Format.C128),
    ([5, 7], np.dtype("2f"), cvcuda.Format._2F32),
    ([5, 7], np.dtype("2e"), cvcuda.Format._2F16),
    ([5, 7, 1], np.uint16, cvcuda.Format.U16),
]


@t.mark.parametrize("base_shape,dt,format", buffmt_common)
def test_wrap_buffer_list(base_shape, dt, format):
    nimages = 3
    ndim = len(base_shape)
    shapes = []
    for i in range(nimages):
        ith_shape = []
        for d in range(ndim):
            if d < 2:
                ith_shape.append(base_shape[d] + i)
            else:
                ith_shape.append(base_shape[d])
        shapes.append(ith_shape)
    max_height = base_shape[0] + nimages - 1
    max_width = base_shape[1] + nimages - 1
    host_buffers = [np.ndarray(shape, dt) for shape in shapes]
    cuda_buffers = [util.to_cuda_buffer(buf) for buf in host_buffers]
    batch = cvcuda.as_images(cuda_buffers)
    assert batch.capacity == 3
    assert batch.maxsize == (max_width, max_height)
    assert batch.uniqueformat == format

    images = list(batch)
    for i in range(len(shapes)):
        sh = shapes[i]
        assert images[i].width == sh[1]
        assert images[i].height == sh[0]
        assert images[i].format == format


def test_imgbatchvarshape_wrapper_nodeletion():
    """
    Check if imgbatchvarshape wrappers deletes memory that's not ours.
    """

    # run twice, first run is without cache re-usage, second is with cache re-usage
    rng = np.random.default_rng(0)

    for i in range(2):
        np_img = rng.random((1 + i, 2 + i)).astype(np.float32)
        pt_img = cupy.asarray(np_img)

        batch = cvcuda.as_images([pt_img])
        del batch

        try:
            assert (pt_img.get() == np_img).all()
        except RuntimeError:
            assert False, "Invalid memory"


def test_imagebatchvarshape_size_in_bytes():
    """
    Checks if the computation of the ImageBatchVarShape size in bytes is correct
    """
    batch_create = cvcuda.ImageBatchVarShape(5)
    assert cvcuda.internal.nbytes_in_cache(batch_create) > 0

    pt_img = cupy.asarray(np.ndarray((16, 32, 4), dtype=np.float32))
    batch_as_images = cvcuda.as_images([pt_img])
    assert cvcuda.internal.nbytes_in_cache(batch_as_images) > 0


@t.mark.parametrize("arg", util.NON_BUFFER_SCALARS)
def test_as_images_scalar_rejects_without_crash(arg):
    """as_images must raise for a non-buffer scalar rather than segfault.

    The registration carries keep_alive<0, 1>, and a non-buffer argument makes
    the binding fall through to the next overload. A binding layer that runs the
    postcall policy on that failed overload dereferences its try-next sentinel
    and takes the process down instead of raising, so assert the rejection.
    """
    with t.raises(TypeError):
        cvcuda.as_images(arg)


# The list itself is accepted by the signature, so both rejections come from
# inside the wrap rather than from overload resolution, and from two different
# guards: an empty list trips the batch's own emptiness check, a list of
# non-buffers trips ExternalBuffer::load.
@t.mark.parametrize("arg", [[], [42]])
def test_as_images_bad_list_rejects_without_crash(arg):
    """as_images([non-buffer]) must raise rather than segfault."""
    with t.raises(RuntimeError):
        cvcuda.as_images(arg)
