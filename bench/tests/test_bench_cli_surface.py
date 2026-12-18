# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Smoke tests for the supported benchmark command-line tools."""

from __future__ import annotations

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parent.parent


def test_build_tree_stages_all_run_bench_internal_imports():
    runner = ast.parse((BENCH_DIR / "run_bench.py").read_text())
    required = {"__init__.py"}
    for node in ast.walk(runner):
        if not isinstance(node, ast.ImportFrom) or not node.module:
            continue
        if node.module == "_internal":
            required.update(f"{alias.name}.py" for alias in node.names)
        elif node.module.startswith("_internal."):
            module = node.module.removeprefix("_internal.").split(".", 1)[0]
            required.add(f"{module}.py")

    cmake = (BENCH_DIR / "cpp" / "CMakeLists.txt").read_text()
    match = re.search(r"set\(BENCH_INTERNAL_MODULES\b(.*?)\)", cmake, re.DOTALL)
    assert match, "CMake build/install staging list for benchmark internals is missing"
    staged = set(match.group(1).split())
    assert required <= staged


@pytest.mark.parametrize(
    "script",
    ("baseline_stability.py", "update_baseline.py", "validate_baselines.py"),
)
def test_baseline_maintenance_commands_are_internal(script):
    assert not (BENCH_DIR / script).exists()
    assert (BENCH_DIR / "_internal" / script).is_file()


@pytest.mark.parametrize(
    ("script", "signatures"),
    [
        ("run_bench.py", ("BENCH_FOLDER",)),
        ("compare_wheels.py", ("REFERENCE_WHEEL", "CANDIDATE_WHEEL")),
        ("compare_to_baseline.py", ("--current", "JSON")),
        ("binding_bench.py", ("--case", "--object-iterations", "--output")),
        ("compare_binding_bench.py", ("--reference", "--candidate", "--junit")),
    ],
)
def test_supported_command_help_is_self_contained(tmp_path, script, signatures):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, str(BENCH_DIR / script), "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert all(signature in result.stdout for signature in signatures)
    assert "Examples:" in result.stdout
    assert "Exit status:" in result.stdout
