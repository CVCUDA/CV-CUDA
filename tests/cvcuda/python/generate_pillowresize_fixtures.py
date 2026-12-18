# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gzip
import json
from pathlib import Path

import numpy as np
from PIL import Image, __version__

MODES = [
    "1",
    "L",
    "LA",
    "La",
    "P",
    "PA",
    "RGB",
    "RGBX",
    "RGBA",
    "RGBa",
    "CMYK",
    "YCbCr",
    "LAB",
    "HSV",
    "I",
    "F",
    "I;16",
    "I;16L",
    "I;16B",
    "I;16N",
]
FILTERS = ["NEAREST", "BOX", "BILINEAR", "HAMMING", "BICUBIC", "LANCZOS"]


def canonical(image):
    values = np.asarray(image.convert("L") if image.mode == "1" else image)
    values = values.astype(values.dtype.newbyteorder("<"))
    return values.reshape(image.height, image.width, len(image.getbands()))


def image_for_mode(random, mode, size=(7, 5)):
    width, height = size
    bands = len(Image.getmodebandnames(mode))
    if mode == "I":
        return Image.fromarray(
            random.integers(-80000, 80000, (height, width), dtype=np.int32)
        )
    if mode == "F":
        return Image.fromarray(
            (random.standard_normal((height, width)) * 64).astype(np.float32)
        )
    if mode.startswith("I;16"):
        values = random.integers(0, 65536, (height, width), dtype=np.uint16)
        return Image.frombytes(
            mode, size, values.astype(">u2" if mode == "I;16B" else "<u2").tobytes()
        )
    if mode == "1":
        return Image.fromarray(
            random.integers(0, 2, (height, width), dtype=np.uint8) * 255
        ).convert("1")
    values = random.integers(0, 256, (height, width, bands), dtype=np.uint8)
    if mode in ["LA", "La", "RGBA", "RGBa", "PA"]:
        values[0, :2, -1] = [0, 255]
    return Image.frombytes(mode, size, values.tobytes())


def record(cases, image, size, method, box=None, gap=None):
    source = canonical(image)
    case = {
        "mode": image.mode,
        "filter": method,
        "size": size,
        "box": box,
        "reducing_gap": gap,
        "shape": source.shape,
        "dtype": source.dtype.str,
        "source": source.tobytes().hex(),
    }
    try:
        output = image.resize(
            size, getattr(Image.Resampling, method) if method else None, box, gap
        )
        case["output"] = canonical(output).tobytes().hex()
    except (ValueError, OverflowError):
        case["error"] = True
    cases.append(case)


def generate():
    if __version__ != "12.3.0":
        raise RuntimeError(
            "Regenerate with Pillow 12.3.0 (canonical x86-64 build, or -ffp-contract=off)"
        )
    random = np.random.default_rng(317)
    cases = []
    for mode in MODES:
        image = image_for_mode(random, mode)
        for method in FILTERS:
            record(cases, image, (9, 7), method)
            record(cases, image, (3, 2), method, (0.5, 0.25, 6.75, 4.8))
            record(cases, image, (2, 1), method, (0.3, 0.8, 6.75, 4.2), 1.0)
        record(cases, image, (3, 2), None)
        record(cases, image, (7, 5), "BICUBIC")
        record(cases, image, (3, 2), "BICUBIC", (2, 1, 2, 4))
    for mode in ["L", "RGB", "I", "F"]:
        image = image_for_mode(random, mode, (3, 521))
        for method in FILTERS:
            record(cases, image, (2, 257), method)
    for size in [(0, 0), (0, 5), (5, 0)]:
        for method in ["NEAREST", "BICUBIC"]:
            record(cases, Image.new("L", size), (3, 2), method)
    nearest_values = np.arange(4, dtype=np.uint8)[None]
    record(cases, Image.fromarray(nearest_values), (6, 1), "NEAREST")
    record(cases, Image.fromarray(nearest_values.astype(np.uint16)), (6, 1), "NEAREST")
    record(
        cases,
        Image.fromarray(np.arange(5, dtype=np.float32)[None]),
        (6, 1),
        "BILINEAR",
        (0.1, 0, 4.7, 1),
    )
    identity_values = np.full((5, 7), 1e-10, dtype=np.float32)
    identity_values[2] = 100
    record(cases, Image.fromarray(identity_values), (9, 5), "LANCZOS")
    payload = json.dumps(
        {"pillow_version": __version__, "cases": cases}, separators=(",", ":")
    ).encode()
    Path(__file__).with_name("pillowresize_fixtures.json.gz").write_bytes(
        gzip.compress(payload, mtime=0)
    )


if __name__ == "__main__":
    generate()
