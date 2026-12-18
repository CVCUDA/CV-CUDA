# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import weakref

import cupy
import cvcuda
import numpy as np
import pytest


class DLPackOnly:
    def __init__(self, tensor):
        self.tensor = tensor

    def __dlpack__(self, *args, **kwargs):
        return self.tensor.__dlpack__(*args, **kwargs)


class CudaArrayOnly:
    def __init__(self, tensor):
        self.tensor = tensor
        self.__cuda_array_interface__ = {
            "shape": tuple(tensor.shape),
            "typestr": "|u1",
            "data": (tensor.data.ptr, False),
            "version": 3,
            "stream": None,
        }


def test_dlpack_without_device_rejects_cpu_capsule():
    class CpuCapsule(DLPackOnly):
        def __dlpack__(self, *args, **kwargs):
            return self.tensor.__dlpack__()

    producer = CpuCapsule(np.zeros((1, 4, 8, 3), dtype=np.uint8))
    with pytest.raises(RuntimeError, match="CUDA"):
        cvcuda.as_tensor(producer, "NHWC")
    assert producer.tensor.sum() == 0


@pytest.mark.parametrize("address", [None, 0])
def test_cai_rejects_non_cuda_pointer(address):
    allocation = np.zeros((1, 4, 8, 3), dtype=np.uint8)
    producer = CudaArrayOnly(cupy.zeros_like(allocation))
    producer.__cuda_array_interface__["data"] = (allocation.ctypes.data, False)
    if address is not None:
        producer.__cuda_array_interface__["data"] = (address, False)
    with pytest.raises(RuntimeError, match="CUDA"):
        cvcuda.as_tensor(producer, "NHWC")


@pytest.mark.parametrize("protocol", ["cai", "dlpack", "external"])
@pytest.mark.parametrize("reshape", [None, "method", "module"])
def test_import_keeps_only_allocation_owner_alive(protocol, reshape):
    host = np.arange(96, dtype=np.uint8).reshape(1, 4, 8, 3)
    allocation = cupy.asarray(host)
    owner_ref = weakref.ref(allocation)
    producer = (
        CudaArrayOnly(allocation) if protocol == "cai" else DLPackOnly(allocation)
    )
    wrapped = cvcuda.as_tensor(producer, "NHWC")
    if protocol == "external":
        wrapped = cvcuda.as_tensor(wrapped.cuda(), "NHWC")
    if reshape == "method":
        wrapped = wrapped.reshape((4, 8, 3), "HWC")
    elif reshape == "module":
        wrapped = cvcuda.reshape(wrapped, (4, 8, 3), "HWC")
    del allocation, producer
    cvcuda.clear_cache()
    gc.collect()
    assert owner_ref() is not None
    out = cvcuda.flip(wrapped, flipCode=1)
    cvcuda.Stream.current.sync()
    actual = cupy.asnumpy(cupy.from_dlpack(out.cuda()))
    expected = host[:, :, ::-1, :] if not reshape else host[0, :, ::-1, :]
    np.testing.assert_array_equal(actual, expected)
    del wrapped, out
    cvcuda.clear_cache()
    gc.collect()
    assert owner_ref() is None


# BF16 bit patterns: signed zeros, a subnormal, normals, infinity and NaN payloads.
_BF16_BITS = [0, -32768, 1, 16256, -16512, 32640, -128, 32705]


@pytest.fixture
def bf16_source():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA torch is required")
    bits = torch.tensor(_BF16_BITS, dtype=torch.int16, device="cuda").reshape(2, 4)
    return torch, bits, bits.view(torch.bfloat16)


def test_bf16_round_trips_through_dlpack_only(bf16_source):
    torch, bits, source = bf16_source
    # Force DLPack across torch versions; older torch advertises BF16 as FP16 in CAI.
    wrapped = cvcuda.as_tensor(DLPackOnly(source), "HW")
    assert wrapped.dtype == cvcuda.Type.BF16

    external = wrapped.cuda()
    assert not hasattr(external, "__cuda_array_interface__")
    result = torch.from_dlpack(external)
    assert result.dtype == torch.bfloat16
    assert result.data_ptr() == source.data_ptr()
    assert torch.equal(result.view(torch.int16), bits)

    allocated = cvcuda.Tensor((2, 4), cvcuda.Type.BF16, "HW")
    assert torch.from_dlpack(allocated.cuda()).dtype == torch.bfloat16


def test_bf16_opaque_cai_typestr_falls_back_to_dlpack(bf16_source):
    torch, bits, source = bf16_source
    producer = DLPackOnly(source)
    # ml_dtypes-based producers spell BF16 as an opaque two-byte void type.
    producer.__cuda_array_interface__ = {
        "shape": tuple(source.shape),
        "typestr": "<V2",
        "data": (source.data_ptr(), False),
        "version": 3,
        "stream": None,
    }
    wrapped = cvcuda.as_tensor(producer, "HW")
    assert wrapped.dtype == cvcuda.Type.BF16
    assert torch.equal(torch.from_dlpack(wrapped.cuda()).view(torch.int16), bits)


@pytest.mark.parametrize(
    "torch_dtype, expected",
    [("float16", cvcuda.Type.F16), ("uint16", cvcuda.Type.U16)],
)
def test_same_width_dtypes_are_not_bf16(bf16_source, torch_dtype, expected):
    torch, _, source = bf16_source
    if not hasattr(torch, torch_dtype):
        pytest.skip(f"this torch has no {torch_dtype} tensors")
    view = source.view(getattr(torch, torch_dtype))
    assert cvcuda.as_tensor(view, "HW").dtype == expected
