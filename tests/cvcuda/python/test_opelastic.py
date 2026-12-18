# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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
import cvcuda_types as cv_types
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA torch is required", allow_module_level=True)

DTYPES = [torch.uint8, torch.float16, torch.float32]
MODES = {"nearest": cvcuda.Interp.NEAREST, "bilinear": cvcuda.Interp.LINEAR}
FILLS = [None, 7.0, [255.0, 0.5, -3.25, 99.5]]
# (H, W, displacement scale): 1x1 and thin images, odd and >2048 widths (inexact half linspace step),
# and scales from sub-pixel to mostly out of bounds.
SHAPES = [
    (1, 1, 0.6),
    (5, 1, 0.6),
    (17, 23, 0.1),
    (31, 64, 0.6),
    (224, 224, 0.1),
    (64, 48, 6.0),
    (767, 1023, 0.1),
    (3, 2501, 0.1),
]


def _image(n, c, h, w, dtype, gen):
    if dtype == torch.uint8:
        return torch.randint(0, 256, (n, c, h, w), generator=gen, device="cuda").to(
            dtype
        )
    x = torch.rand((n, c, h, w), generator=gen, device="cuda") * 1.5 - 0.25
    return x.to(dtype)


def _disp(n, h, w, scale, gen):
    return torch.rand((n, h, w, 2), generator=gen, device="cuda") * (2 * scale) - scale


def _fill_for(fill, c, dtype):
    # torchvision wraps an out-of-range uint8 fill; cvcuda saturates (see the saturation test).
    if isinstance(fill, list) and dtype == torch.uint8:
        fill = [min(max(v, 0.0), 255.0) for v in fill]
    if isinstance(fill, list):
        return fill[:c] if c > 1 else fill[:1]
    return fill


def _to_torch(t):
    return torch.from_dlpack(t.cuda())


def _cv_image(chw, planar):
    if planar:
        fmt = {
            (torch.uint8, 3): cvcuda.Format.RGB8p,
            (torch.uint8, 4): cvcuda.Format.RGBA8p,
            (torch.float16, 3): cvcuda.Format.RGBf16p,
            (torch.float16, 4): cvcuda.Format.RGBAf16p,
            (torch.float32, 3): cvcuda.Format.RGBf32p,
            (torch.float32, 4): cvcuda.Format.RGBAf32p,
        }[(chw.dtype, chw.shape[0])]
        return cvcuda.as_image([p.contiguous() for p in chw], fmt)
    return cvcuda.as_image(chw.permute(1, 2, 0).contiguous())


def _from_cv_image(img, planar):
    buf = img.cuda()
    if planar:
        planes = buf if isinstance(buf, list) else [buf]
        chw = torch.cat(
            [torch.from_dlpack(p).reshape(-1, img.height, img.width) for p in planes]
        )
        return chw
    hwc = torch.from_dlpack(buf)
    return (hwc.unsqueeze(-1) if hwc.ndim == 2 else hwc).permute(2, 0, 1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("c,planar", [(1, False), (3, False), (3, True)])
def test_op_elastic_wrapped_image_round_trip(dtype, c, planar):
    source = torch.arange(c * 3 * 5, device="cuda").reshape(c, 3, 5).to(dtype)
    image = _cv_image(source, planar)
    actual = _from_cv_image(image, planar)
    assert actual.dtype == source.dtype
    assert actual.device == source.device
    assert torch.equal(actual, source)


# ------------------------------------------------------------------------------------------------
# Torchvision parity (atol=0): tensor layouts NCHW/CHW/NHWC/HWC and var-shape batches.

tvf = pytest.importorskip("torchvision.transforms.v2.functional")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fill", FILLS, ids=["none", "scalar", "list"])
@pytest.mark.parametrize("h,w,scale", SHAPES)
@pytest.mark.parametrize("c", [1, 3, 4])
def test_op_elastic_tensor_matches_torchvision(dtype, mode, fill, h, w, scale, c):
    gen = torch.Generator(device="cuda").manual_seed(h * 7919 + w * 31 + c)
    n = 2
    img = _image(n, c, h, w, dtype, gen)
    disp = _disp(1, h, w, scale, gen)
    fill = _fill_for(fill, c, dtype)
    ref = tvf.elastic(img, disp, interpolation=tvf.InterpolationMode(mode), fill=fill)

    cdisp = cvcuda.as_tensor(disp, "NHWC")
    planar = cvcuda.elastic(cvcuda.as_tensor(img, "NCHW"), cdisp, MODES[mode], fill)
    assert torch.equal(_to_torch(planar), ref)

    hwc = img.permute(0, 2, 3, 1).contiguous()
    inter = cvcuda.elastic(cvcuda.as_tensor(hwc, "NHWC"), cdisp, MODES[mode], fill)
    assert torch.equal(_to_torch(inter).permute(0, 3, 1, 2), ref)

    # Rank-3 layouts, with into-variants writing an existing tensor.
    out = cvcuda.Tensor((c, h, w), cv_types.as_cvcuda_dtype(dtype), "CHW")
    res = cvcuda.elastic_into(
        out, cvcuda.as_tensor(img[1].contiguous(), "CHW"), cdisp, MODES[mode], fill
    )
    assert res is out
    assert torch.equal(_to_torch(out), ref[1])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fill", FILLS, ids=["none", "scalar", "list"])
def test_op_elastic_per_sample_displacement_matches_torchvision(dtype, mode, fill):
    gen = torch.Generator(device="cuda").manual_seed(3)
    n, c, h, w = 3, 3, 37, 52
    img = _image(n, c, h, w, dtype, gen)
    disp = _disp(n, h, w, 0.6, gen)
    fill = _fill_for(fill, c, dtype)
    out = _to_torch(
        cvcuda.elastic(
            cvcuda.as_tensor(img, "NCHW"),
            cvcuda.as_tensor(disp, "NHWC"),
            MODES[mode],
            fill,
        )
    )
    for i in range(n):
        ref = tvf.elastic(
            img[i],
            disp[i].unsqueeze(0),
            interpolation=tvf.InterpolationMode(mode),
            fill=fill,
        )
        assert torch.equal(out[i], ref)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fill", [None, 7.0])
@pytest.mark.parametrize(
    "c,planar", [(1, False), (3, False), (4, False), (3, True), (4, True)]
)
@pytest.mark.parametrize("per_sample", [False, True])
def test_op_elastic_varshape_matches_torchvision(
    dtype, mode, fill, c, planar, per_sample
):
    if planar and c == 4 and dtype == torch.uint8:
        pytest.skip(
            "as_image cannot wrap four U8 planes as RGBA8p; TestOpElastic.cpp covers it"
        )
    gen = torch.Generator(device="cuda").manual_seed(c * 2 + planar)
    sizes = [(21, 37), (40, 8), (64, 64), (1, 1), (33, 2)]
    hmax, wmax = max(s[0] for s in sizes), max(s[1] for s in sizes)
    disp = _disp(len(sizes) if per_sample else 1, hmax, wmax, 0.6, gen)
    imgs = [_image(1, c, h, w, dtype, gen)[0] for h, w in sizes]

    batch = cvcuda.ImageBatchVarShape(len(sizes))
    for im in imgs:
        batch.pushback(_cv_image(im, planar))
    out = cvcuda.elastic(batch, cvcuda.as_tensor(disp, "NHWC"), MODES[mode], fill)

    for i, (got, im, (h, w)) in enumerate(zip(out, imgs, sizes)):
        d = disp[i if per_sample else 0, :h, :w].unsqueeze(0).contiguous()
        ref = tvf.elastic(im, d, interpolation=tvf.InterpolationMode(mode), fill=fill)
        assert got.size == (w, h)
        assert torch.equal(_from_cv_image(got, planar), ref), f"image {i}"

    # into-variant on a preallocated batch
    dst = cvcuda.ImageBatchVarShape(len(sizes))
    for im in imgs:
        dst.pushback(_cv_image(torch.zeros_like(im), planar))
    assert (
        cvcuda.elastic_into(
            dst, batch, cvcuda.as_tensor(disp, "NHWC"), MODES[mode], fill
        )
        is dst
    )
    for got, ref in zip(dst, out):
        assert torch.equal(_from_cv_image(got, planar), _from_cv_image(ref, planar))


def test_op_elastic_f16_displacement_matches_torchvision():
    gen = torch.Generator(device="cuda").manual_seed(1)
    img = _image(2, 3, 30, 40, torch.float16, gen)
    disp = _disp(1, 30, 40, 0.6, gen).half()
    ref = tvf.elastic(img, disp, fill=1.0)
    out = cvcuda.elastic(
        cvcuda.as_tensor(img, "NCHW"), cvcuda.as_tensor(disp, "NHWC"), border_value=1.0
    )
    assert torch.equal(_to_torch(out), ref)


# ------------------------------------------------------------------------------------------------
# API behaviour without torchvision.


def test_op_elastic_stream_and_defaults():
    gen = torch.Generator(device="cuda").manual_seed(0)
    img = _image(1, 3, 16, 20, torch.uint8, gen)
    disp = cvcuda.as_tensor(_disp(1, 16, 20, 0.1, gen), "NHWC")
    src = cvcuda.as_tensor(img, "NCHW")

    stream = cvcuda.Stream()
    out = cvcuda.elastic(src=src, displacement=disp, stream=stream)
    assert (
        out.layout == src.layout and out.shape == src.shape and out.dtype == src.dtype
    )
    stream.sync()
    explicit = cvcuda.elastic(src, disp, cvcuda.Interp.LINEAR, None)
    assert torch.equal(_to_torch(out), _to_torch(explicit))

    dst = cvcuda.Tensor(src.shape, src.dtype, src.layout)
    assert (
        cvcuda.elastic_into(dst=dst, src=src, displacement=disp, stream=stream) is dst
    )
    stream.sync()
    assert torch.equal(_to_torch(dst), _to_torch(explicit))


def test_op_elastic_uint8_fill_saturates():
    img = torch.full((1, 1, 4, 4), 100, dtype=torch.uint8, device="cuda")
    disp = torch.full((1, 4, 4, 2), 5.0, device="cuda")  # every sample lands outside
    src, d = cvcuda.as_tensor(img, "NCHW"), cvcuda.as_tensor(disp, "NHWC")
    for fill, expected in [(300.0, 255), (-3.25, 0)]:
        for interp in MODES.values():
            out = _to_torch(cvcuda.elastic(src, d, interp, fill))
            assert torch.all(out == expected)


def test_op_elastic_zero_displacement_is_identity():
    gen = torch.Generator(device="cuda").manual_seed(0)
    img = _image(2, 4, 13, 17, torch.float32, gen)
    disp = torch.zeros((1, 13, 17, 2), device="cuda")
    # Only nearest is exact: bilinear weights like (1 - 0) * (1 - 1e-8) need not round to 1.
    out = cvcuda.elastic(
        cvcuda.as_tensor(img, "NCHW"),
        cvcuda.as_tensor(disp, "NHWC"),
        cvcuda.Interp.NEAREST,
    )
    assert torch.equal(_to_torch(out), img)


@pytest.mark.parametrize(
    "case",
    [
        "dtype",
        "interp",
        "channels",
        "disp_shape",
        "disp_dtype",
        "disp_samples",
        "size_mismatch",
        "fill_length",
    ],
)
def test_op_elastic_rejects_invalid(case):
    img = torch.zeros((2, 3, 8, 6), dtype=torch.uint8, device="cuda")
    disp = torch.zeros((1, 8, 6, 2), device="cuda")
    interp, fill = cvcuda.Interp.LINEAR, None
    dst = None
    if case == "dtype":
        img = img.to(torch.int16)
    elif case == "interp":
        interp = cvcuda.Interp.CUBIC
    elif case == "channels":
        img = torch.zeros((2, 5, 8, 6), dtype=torch.uint8, device="cuda")
    elif case == "disp_shape":
        disp = torch.zeros((1, 8, 7, 2), device="cuda")
    elif case == "disp_dtype":
        disp = disp.double()
    elif case == "disp_samples":
        disp = torch.zeros((3, 8, 6, 2), device="cuda")
    elif case == "size_mismatch":
        dst = cvcuda.Tensor((2, 3, 8, 7), cvcuda.Type.U8, "NCHW")
    elif case == "fill_length":
        fill = [1.0, 2.0]
    src, d = cvcuda.as_tensor(img, "NCHW"), cvcuda.as_tensor(disp, "NHWC")
    with pytest.raises((RuntimeError, ValueError)):
        if dst is None:
            cvcuda.elastic(src, d, interp, fill)
        else:
            cvcuda.elastic_into(dst, src, d, interp, fill)
