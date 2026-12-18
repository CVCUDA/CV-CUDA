#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


class CLAHEDeclarationsTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("nvcc"), "CUDA compiler required; no GPU needed")
    def test_clahe_color_header_compiles_with_missing_declarations_errors(self):
        repo = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "clahe_declarations.cu"
            source.write_text(
                "#include <nvcv/util/CheckError.hpp>\n"
                '#include "cvcuda/priv/CLAHEColor.cuh"\n',
                encoding="utf-8",
            )
            command = [
                shutil.which("nvcc"),
                "-Wno-tautological-compare",
                "-forward-unknown-to-host-compiler",
                "--extended-lambda",
                "-std=c++17",
                "-O3",
                "-DNDEBUG",
                "-Werror",
                "all-warnings",
                "-Wall",
                "-Wmissing-declarations",
                "-Wno-unknown-pragmas",
                f"-I{repo / 'src/nvcv/src/include'}",
                f"-I{repo / 'src'}",
                f"-I{repo / 'src/cvcuda/include'}",
                "-c",
                str(source),
                "-arch=sm_80",
                "-o",
                str(Path(temporary) / "clahe_declarations.o"),
            ]
            if os.environ.get("CUDAHOSTCXX"):
                command.extend(["-ccbin", os.environ["CUDAHOSTCXX"]])
            result = subprocess.run(
                command, capture_output=True, text=True, timeout=120
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
