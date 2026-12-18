#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Old-glibc symbol pins in src/nvcv/util/compat_symbols.txt.

The wheels are built against glibc 2.28 but tagged manylinux_2_17, which holds
only because ENABLE_COMPAT_OLD_GLIBC redirects every re-versioned libc/libm
symbol the libraries import to its original version. glibc 2.27 re-versioned
five float math functions. With GCC the libraries never called exp2f or logf,
so only three were pinned; Clang 14 emits a host call to exp2f from OpSIFT,
which pulled in exp2f@GLIBC_2.27 and silently raised the wheel's platform tag
to manylinux_2_27.
"""

import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
SYMBOLS_CANDIDATES = (
    SCRIPT_PATH.parents[2] / "src" / "nvcv" / "util" / "compat_symbols.txt",
    SCRIPT_PATH.parents[1]
    / "share"
    / "cvcuda"
    / "tests"
    / "cmake"
    / "compat_symbols.txt",
)
SYMBOLS = next((p for p in SYMBOLS_CANDIDATES if p.is_file()), SYMBOLS_CANDIDATES[0])

# libm functions whose default symbol version is GLIBC_2.27 on glibc 2.27-2.28.
GLIBC_2_27_LIBM = ("expf", "exp2f", "logf", "log2f", "powf")


def pinned_versions():
    entries = {}
    for line in SYMBOLS.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            name, _, version = line.partition("@")
            entries[name] = version
    return entries


class CompatSymbolsTest(unittest.TestCase):
    def test_glibc_2_27_libm_functions_are_pinned_to_the_original_version(self):
        pins = pinned_versions()
        for name in GLIBC_2_27_LIBM:
            with self.subTest(name=name):
                self.assertEqual(pins.get(name), "GLIBC_2.2.5")


if __name__ == "__main__":
    unittest.main()
