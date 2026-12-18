# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Optional GPU integration regression for grayscale planar CLAHE benchmarks."""

import csv
import os
from pathlib import Path
import subprocess

import pytest


@pytest.fixture
def clahe_benchmark_binary():
    binary = os.environ.get("CVCUDA_BENCH_CLAHE")
    if not binary:
        pytest.skip("Set CVCUDA_BENCH_CLAHE to a compiled bench_clahe binary")
    path = Path(binary).resolve()
    assert path.is_file() and os.access(
        path, os.X_OK
    ), f"CVCUDA_BENCH_CLAHE is not an executable file: {path}"
    return path


@pytest.mark.parametrize("tiles", [8, 16])
@pytest.mark.parametrize("clip10", [20, 400])
def test_clahe_grayscale_nchw_varshape_runs(
    clahe_benchmark_binary, tmp_path, tiles, clip10
):
    csv_path = tmp_path / "clahe.csv"
    command = [
        str(clahe_benchmark_binary),
        "--axis",
        "InOutDataType=U8",
        "--axis",
        "shape=1x32x32",
        "--axis",
        "layout=NCHW",
        "--axis",
        "inputKind=VarShape",
        "--axis",
        "colorMode=LUMA",
        "--axis",
        f"tilesX={tiles}",
        "--axis",
        f"tilesY={tiles}",
        "--axis",
        f"clip10={clip10}",
        "--min-time",
        "0.01",
        "--csv",
        str(csv_path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60)
    diagnostics = f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert result.returncode == 0, diagnostics
    assert csv_path.is_file(), diagnostics
    with csv_path.open(newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))
    assert len(rows) == 1, f"Expected one benchmark result, got {rows}\n{diagnostics}"
    assert (
        rows[0].get("Skipped") == "No"
    ), f"CLAHE grayscale NCHW VarShape benchmark did not run: {rows[0]}\n{diagnostics}"
