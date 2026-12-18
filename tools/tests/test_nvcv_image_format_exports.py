# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GENERATOR = ROOT / "python/mod_cvcuda/gen_imgformat_list.sh"


def test_packed_ycbcr_image_format_is_exported():
    result = subprocess.check_output(
        ["bash", str(GENERATOR), str(ROOT / "src/nvcv/src/include/nvcv/ImageFormat.h")],
        text=True,
    )
    assert "DEF(YUV8)" in result.splitlines()


def test_image_format_generator_accepts_multiple_spaces_and_tabs(tmp_path):
    header = tmp_path / "image formats.h"
    header.write_text(
        "#define NVCV_IMAGE_FORMAT_YUV8  NVCV_DETAIL_MAKE_YCbCr_FMT1(...)\n"
        "#define\tNVCV_IMAGE_FORMAT_2U8\tNVCV_DETAIL_MAKE_NONCOLOR_FMT1(...)\n"
    )
    result = subprocess.check_output(["bash", str(GENERATOR), str(header)], text=True)
    assert set(result.splitlines()) == {"DEF(YUV8)", "DEF_NUM(2U8)"}
