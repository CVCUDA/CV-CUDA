# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate tiny same-mode Image.point fixtures using exactly Pillow 12.3.0."""

from pathlib import Path
import subprocess

import PIL
from PIL import Image


def make_fixture(image, source, per_channel):
    channels = Image.getmodebands(image.mode)
    table = bytes(
        ((value * 73 + channel * 41 + 19) ^ 165) & 255
        for channel in range(channels if per_channel else 1)
        for value in range(256)
    )
    pillow_table = list(table if per_channel else table * channels)
    result = image.point(pillow_table)
    if result.mode != image.mode:
        raise RuntimeError(f"Image.point changed mode {image.mode}")
    expected = list(result.tobytes())
    host_gold = [
        table[(index % channels) * 256 + value] if per_channel else table[value]
        for index, value in enumerate(source)
    ]
    if expected != host_gold:
        raise RuntimeError(f"Image.point disagrees with scalar lookup: {image.mode}")
    return "    {%d, %s, {%s}, {%s}}" % (
        channels,
        str(per_channel).lower(),
        ", ".join(map(str, source)),
        ", ".join(map(str, expected)),
    )


def main():
    if PIL.__version__ != "12.3.0":
        raise RuntimeError(f"Requires Pillow 12.3.0, found {PIL.__version__}")
    fixtures = []
    values = (0, 1, 2, 127, 128, 254, 255, 37)
    for mode in ("L", "LA", "RGB", "RGBA"):
        channels = Image.getmodebands(mode)
        source = bytes(
            values[(pixel + channel) % len(values)]
            for pixel in range(8)
            for channel in range(channels)
        )
        image = Image.frombytes(mode, (4, 2), source)
        for per_channel in (False, True):
            fixtures.append(make_fixture(image, source, per_channel))
    destination = Path(__file__).parents[1] / "system" / "LUTPillowFixtures.hpp"
    destination.write_text(
        "/*\n"
        " * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n"
        " * SPDX-License-Identifier: Apache-2.0\n"
        " */\n\n"
        "#ifndef CVCUDA_TEST_LUT_PILLOW_FIXTURES_HPP\n"
        "#define CVCUDA_TEST_LUT_PILLOW_FIXTURES_HPP\n\n"
        "#include <array>\n#include <cstdint>\n\n"
        "namespace lut_pillow {\n\n"
        "struct Fixture\n{\n    int channels;\n    bool perChannel;\n"
        "    std::array<uint8_t, 32> source;\n    std::array<uint8_t, 32> expected;\n};\n\n"
        "inline constexpr std::array<Fixture, 8> kFixtures{{\n"
        + ",\n".join(fixtures)
        + "\n}};\n\n}\n\n#endif\n"
    )
    subprocess.run(["clang-format", "-i", str(destination)], check=True)


if __name__ == "__main__":
    main()
