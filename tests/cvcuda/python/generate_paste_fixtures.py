# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate exact Paste oracle fixtures with Pillow 12.3.0 and clang-format 14."""

from pathlib import Path
import subprocess

import numpy as np
import PIL
from PIL import Image


def paste_pixels(mode, channels, background, source, coverage, fill):
    canvas = Image.frombytes(mode, (5, 4), background.tobytes())
    image = Image.frombytes(mode, (2, 3), source.tobytes())
    color = tuple(range(23, 23 + channels)) if channels > 1 else 23
    if fill and coverage is not None and coverage.mode == "LA":
        coverage = coverage.getchannel("A")
    canvas.paste(color if fill else image, (-1, 2, 1, 5), coverage)
    return list(canvas.tobytes())


def fixtures():
    if PIL.__version__ != "12.3.0":
        raise RuntimeError("Fixture generation requires Pillow 12.3.0")
    result = []
    for channels, mode in enumerate(("L", "LA", "RGB", "RGBA"), 1):
        background = (np.arange(4 * 5 * channels) * 31 + 7).astype(np.uint8)
        source = (np.arange(3 * 2 * channels) * 31 + 19).astype(np.uint8)
        for mask_channels, mask_mode in ((0, None), (1, "L"), (2, "LA"), (4, "RGBA")):
            mask = (np.arange(3 * 2 * mask_channels) * 31 + 3).astype(np.uint8)
            coverage = (
                Image.frombytes(mask_mode, (2, 3), mask.tobytes())
                if mask_mode
                else None
            )
            for fill in (False, True):
                expected = paste_pixels(
                    mode, channels, background, source, coverage, fill
                )
                result.append((channels, mask_channels, fill, expected))
    return result


if __name__ == "__main__":
    output = Path(__file__).parents[1] / "system" / "PastePillowFixtures.hpp"
    header = """/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef CVCUDA_TEST_PASTE_PILLOW_FIXTURES_HPP
#define CVCUDA_TEST_PASTE_PILLOW_FIXTURES_HPP

#include <array>
#include <cstdint>
#include <vector>

namespace pastefixture {
struct Case
{
    int                  channels;
    int                  maskChannels;
    bool                 fill;
    std::vector<uint8_t> expected;
};
"""
    rows = []
    for channels, mask_channels, fill, expected in fixtures():
        pixels = ", ".join(map(str, expected))
        rows.append(
            f"    {{{channels}, {mask_channels}, {str(fill).lower()}, {{{pixels}}}}},"
        )
    header += f"\ninline const std::array<Case, {len(rows)}> cases = {{{{\n"
    header += "\n".join(rows) + "\n}};\n} // namespace pastefixture\n#endif\n"
    formatted = subprocess.run(
        ["clang-format", "--style=file", f"--assume-filename={output}"],
        input=header,
        text=True,
        capture_output=True,
        check=True,
    )
    output.write_text(formatted.stdout)
