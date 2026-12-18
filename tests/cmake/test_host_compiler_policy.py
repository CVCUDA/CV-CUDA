#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CMake fixtures for the host-compiler default policy (cmake/HostCompilerPolicy.cmake).

The fixture includes the policy and calls ``cvcuda_select_host_compiler()`` BEFORE
``project(... NONE)`` -- the root CMakeLists.txt order -- so no real compiler or
GPU is needed. Contracts asserted:

* with no non-empty hint, the unversioned clang/clang++ pair on PATH is selected
  and a missing clang is fatal (no silent GCC fallback); empty CC/CXX or an
  empty CMAKE_TOOLCHAIN_FILE env count as unset, so the default still applies;
* any non-empty cache, toolchain-file, or CC/CXX env hint is deferred to CMake's
  native resolution (the policy injects nothing);
* NVCC's host compiler follows the selected C++ compiler unless the user set
  ``CMAKE_CUDA_HOST_COMPILER`` or a non-empty ``CUDAHOSTCXX`` env, with the
  cache variable taking precedence over the env var.

The NONE fixture proves selection order and override routing, not compilation:
deferred cases assert the policy injects nothing rather than that CMake resolved
a specific compiler.
"""

import os
import shutil
import stat
import subprocess
import tempfile
import textwrap
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
POLICY_MODULE_CANDIDATES = (
    SCRIPT_PATH.parents[2] / "cmake" / "HostCompilerPolicy.cmake",
    SCRIPT_PATH.parents[1]
    / "share"
    / "cvcuda"
    / "tests"
    / "cmake"
    / "HostCompilerPolicy.cmake",
)
POLICY_MODULE = next(
    (path for path in POLICY_MODULE_CANDIDATES if path.is_file()),
    POLICY_MODULE_CANDIDATES[0],
)


def _cmake_version():
    output = subprocess.run(
        ["cmake", "--version"], check=True, capture_output=True, text=True
    ).stdout
    return tuple(int(part) for part in output.split()[2].split("-")[0].split(".")[:2])


CMAKE_VERSION = _cmake_version()


def _make_dummy_compiler(path: Path) -> None:
    """Create a no-op executable standing in for a real compiler.

    The policy only probes existence (no ``--version`` is run), so the dummy
    never executes; it just has to be findable and executable.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)


class HostCompilerPolicyTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.source_dir = self.root / "source"
        self.build_dir = self.root / "build"
        self.bin_dir = self.root / "bin"  # dummy compilers live here
        self.source_dir.mkdir()
        self.bin_dir.mkdir()
        # Production order: include + select BEFORE project(), then a NONE
        # project so no real compiler is required, then set the NVCC host.
        self.source_dir.joinpath("CMakeLists.txt").write_text(
            textwrap.dedent(
                f"""\
                cmake_minimum_required(VERSION 3.20.1)
                include("{POLICY_MODULE}")
                cvcuda_select_host_compiler()
                project(host_compiler_policy NONE)
                cvcuda_set_cuda_host_compiler()
                file(WRITE "${{CMAKE_BINARY_DIR}}/policy-result.txt"
                    "c_compiler=${{CMAKE_C_COMPILER}}\\n"
                    "cxx_compiler=${{CMAKE_CXX_COMPILER}}\\n"
                    "cuda_host=${{CMAKE_CUDA_HOST_COMPILER}}\\n")
                """
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp_dir.cleanup()

    def _env(self, *, inherit_host_path=True, **extra):
        env = os.environ.copy()
        # Dummy compilers must win over any real clang on the host.
        if inherit_host_path:
            env["PATH"] = f"{self.bin_dir}:{env.get('PATH', '')}"
        else:
            # For negative tests that require clang to be absent: restrict PATH
            # to bin_dir plus a cmake-only symlink directory so the subprocess
            # can still find cmake without picking up any real clang from the
            # host.  Placing a plain cmake/ dir next to bin/ avoids the problem
            # of cmake and clang sharing /usr/bin on many distributions.
            cmake_path = shutil.which("cmake") or "cmake"
            cmake_only_dir = self.root / "cmake_only"
            cmake_only_dir.mkdir(exist_ok=True)
            cmake_link = cmake_only_dir / "cmake"
            if not cmake_link.exists():
                cmake_link.symlink_to(cmake_path)
            env["PATH"] = f"{self.bin_dir}:{cmake_only_dir}"
        for key in ("CC", "CXX", "CUDAHOSTCXX", "CUDA_NVCC", "CMAKE_TOOLCHAIN_FILE"):
            env.pop(key, None)
        env.update(extra)
        return env

    def configure(
        self, *arguments, env_extra=None, expect_success=True, inherit_host_path=True
    ):
        result = subprocess.run(
            [
                "cmake",
                "-S",
                str(self.source_dir),
                "-B",
                str(self.build_dir),
                *arguments,
            ],
            check=False,
            capture_output=True,
            env=self._env(inherit_host_path=inherit_host_path, **(env_extra or {})),
            text=True,
            timeout=60,
        )
        if expect_success:
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            lines = (self.build_dir / "policy-result.txt").read_text(encoding="utf-8")
            results = {}
            for line in lines.splitlines():
                key, value = line.split("=", maxsplit=1)
                results[key] = value
            return results
        self.assertNotEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    # -- generated default -------------------------------------------------

    def test_generated_default_picks_unversioned_clang(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure()
        self.assertEqual(result["c_compiler"], str(self.bin_dir / "clang"))
        self.assertEqual(result["cxx_compiler"], str(self.bin_dir / "clang++"))
        # NVCC host compiler follows the selected C++ compiler.
        self.assertEqual(result["cuda_host"], str(self.bin_dir / "clang++"))

    def test_generated_default_missing_clang_is_fatal(self):
        # No clang in bin_dir and PATH is restricted to bin_dir + cmake's dir
        # so any real clang on the runner is invisible: the policy must fail
        # loudly rather than silently fall back to GCC or /usr/bin/cc.
        result = self.configure(expect_success=False, inherit_host_path=False)
        combined = result.stdout + result.stderr
        self.assertIn("clang", combined)
        self.assertIn("CMAKE_TOOLCHAIN_FILE", combined)

    def test_generated_default_ignores_versioned_clang(self):
        # Only a versioned clang-N exists in bin_dir; PATH is restricted so the
        # unversioned clang from the runner is invisible. The unversioned pair
        # is required, so the policy must not pick clang-17 as a substitute.
        _make_dummy_compiler(self.bin_dir / "clang-17")
        _make_dummy_compiler(self.bin_dir / "clang++-17")
        result = self.configure(expect_success=False, inherit_host_path=False)
        self.assertIn("clang", result.stdout + result.stderr)

    # -- empty env hints count as unset (default still applies) -------------

    def test_empty_cc_env_applies_default(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure(env_extra={"CC": ""})
        self.assertEqual(result["c_compiler"], str(self.bin_dir / "clang"))
        self.assertEqual(result["cxx_compiler"], str(self.bin_dir / "clang++"))

    def test_empty_cxx_env_applies_default(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure(env_extra={"CXX": ""})
        self.assertEqual(result["c_compiler"], str(self.bin_dir / "clang"))
        self.assertEqual(result["cxx_compiler"], str(self.bin_dir / "clang++"))

    def test_empty_cc_cxx_env_applies_default(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure(env_extra={"CC": "", "CXX": ""})
        self.assertEqual(result["c_compiler"], str(self.bin_dir / "clang"))
        self.assertEqual(result["cxx_compiler"], str(self.bin_dir / "clang++"))

    def test_empty_env_toolchain_file_applies_default(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure(env_extra={"CMAKE_TOOLCHAIN_FILE": ""})
        self.assertEqual(result["c_compiler"], str(self.bin_dir / "clang"))
        self.assertEqual(result["cxx_compiler"], str(self.bin_dir / "clang++"))

    def test_empty_cudahostcxx_env_aligns_host(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure(env_extra={"CUDAHOSTCXX": ""})
        self.assertEqual(result["cuda_host"], str(self.bin_dir / "clang++"))

    # -- overrides are deferred (policy injects nothing) -------------------

    def test_cc_env_is_deferred(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gcc = self.bin_dir / "gcc-12"
        _make_dummy_compiler(gcc)
        result = self.configure(env_extra={"CC": str(gcc)})
        # The policy must not inject clang over the env-named compiler.
        self.assertEqual(result["c_compiler"], "")
        self.assertEqual(result["cxx_compiler"], "")

    def test_cxx_env_is_deferred(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gxx = self.bin_dir / "g++-12"
        _make_dummy_compiler(gxx)
        result = self.configure(env_extra={"CXX": str(gxx)})
        self.assertEqual(result["c_compiler"], "")
        self.assertEqual(result["cxx_compiler"], "")

    def test_both_cc_cxx_env_are_deferred(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gcc = self.bin_dir / "gcc-12"
        gxx = self.bin_dir / "g++-12"
        _make_dummy_compiler(gcc)
        _make_dummy_compiler(gxx)
        result = self.configure(env_extra={"CC": str(gcc), "CXX": str(gxx)})
        self.assertEqual(result["c_compiler"], "")
        self.assertEqual(result["cxx_compiler"], "")

    def test_cache_compiler_is_deferred(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gxx = self.bin_dir / "g++-12"
        _make_dummy_compiler(gxx)
        result = self.configure(f"-DCMAKE_CXX_COMPILER={gxx}")
        self.assertEqual(result["cxx_compiler"], str(gxx))
        # C was not named and a sibling hint exists -> defer to CMake's native
        # default rather than injecting a mismatched clang.
        self.assertEqual(result["c_compiler"], "")

    def test_cache_c_compiler_is_deferred(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gcc = self.bin_dir / "gcc-12"
        _make_dummy_compiler(gcc)
        result = self.configure(f"-DCMAKE_C_COMPILER={gcc}")
        self.assertEqual(result["c_compiler"], str(gcc))
        self.assertEqual(result["cxx_compiler"], "")

    def test_toolchain_file_is_deferred_and_used(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gcc = self.bin_dir / "gcc-12"
        gxx = self.bin_dir / "g++-12"
        _make_dummy_compiler(gcc)
        _make_dummy_compiler(gxx)
        toolchain = self.source_dir / "toolchain.cmake"
        toolchain.write_text(
            f'set(CMAKE_C_COMPILER "{gcc}" CACHE FILEPATH "" FORCE)\n'
            f'set(CMAKE_CXX_COMPILER "{gxx}" CACHE FILEPATH "" FORCE)\n',
            encoding="utf-8",
        )
        result = self.configure(f"-DCMAKE_TOOLCHAIN_FILE={toolchain}")
        # The policy defers; project() loads the toolchain, which names the
        # compilers. A toolchain that names no compiler is an explicit opt-out
        # that may leave GCC as the host compiler.
        self.assertEqual(result["c_compiler"], str(gcc))
        self.assertEqual(result["cxx_compiler"], str(gxx))

    def test_env_toolchain_file_is_deferred_and_used(self):
        # Regression: CMAKE_TOOLCHAIN_FILE set as an env var (not -D) is honored
        # by CMake before project(), so the policy must defer and inject nothing;
        # the toolchain's cache compilers win.
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        gcc = self.bin_dir / "gcc-12"
        gxx = self.bin_dir / "g++-12"
        _make_dummy_compiler(gcc)
        _make_dummy_compiler(gxx)
        toolchain = self.source_dir / "toolchain_env.cmake"
        toolchain.write_text(
            f'set(CMAKE_C_COMPILER "{gcc}" CACHE FILEPATH "" FORCE)\n'
            f'set(CMAKE_CXX_COMPILER "{gxx}" CACHE FILEPATH "" FORCE)\n',
            encoding="utf-8",
        )
        result = self.configure(env_extra={"CMAKE_TOOLCHAIN_FILE": str(toolchain)})
        if CMAKE_VERSION < (3, 21):
            # CMake reads the env var only from 3.21, so the 3.20.1 minimum (the
            # Jetson legs install it) loads no toolchain; the policy must still
            # defer rather than inject clang.
            self.assertEqual(result["c_compiler"], "")
            self.assertEqual(result["cxx_compiler"], "")
            return
        self.assertEqual(result["c_compiler"], str(gcc))
        self.assertEqual(result["cxx_compiler"], str(gxx))

    def test_toolchain_file_normal_vars_is_deferred(self):
        # A toolchain that sets compilers as normal (non-cache) variables still
        # triggers deferral (no clang injected); the toolchain's compilers win.
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        cc = self.bin_dir / "mycc"
        cxx = self.bin_dir / "mycxx"
        _make_dummy_compiler(cc)
        _make_dummy_compiler(cxx)
        toolchain = self.source_dir / "toolchain_normal.cmake"
        toolchain.write_text(
            f'set(CMAKE_C_COMPILER "{cc}")\nset(CMAKE_CXX_COMPILER "{cxx}")\n',
            encoding="utf-8",
        )
        result = self.configure(f"-DCMAKE_TOOLCHAIN_FILE={toolchain}")
        self.assertEqual(result["c_compiler"], str(cc))
        self.assertEqual(result["cxx_compiler"], str(cxx))

    # -- NVCC host compiler -------------------------------------------------

    def test_cuda_host_compiler_follows_selected_cxx(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        result = self.configure()
        self.assertEqual(result["cuda_host"], str(self.bin_dir / "clang++"))

    def test_cuda_host_compiler_cache_override_is_preserved(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        ccbin = self.bin_dir / "custom-ccbin"
        _make_dummy_compiler(ccbin)
        result = self.configure(f"-DCMAKE_CUDA_HOST_COMPILER={ccbin}")
        self.assertEqual(result["cuda_host"], str(ccbin))

    def test_cuda_host_compiler_cudahostcxx_env_is_preserved(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        hostcxx = self.bin_dir / "hostcxx-14"
        _make_dummy_compiler(hostcxx)
        result = self.configure(env_extra={"CUDAHOSTCXX": str(hostcxx)})
        # The policy must defer to CUDAHOSTCXX and not clobber it.
        self.assertEqual(result["cuda_host"], "")

    def test_cuda_host_compiler_cache_beats_cudahostcxx_env(self):
        _make_dummy_compiler(self.bin_dir / "clang")
        _make_dummy_compiler(self.bin_dir / "clang++")
        ccbin = self.bin_dir / "cache-ccbin"
        envcxx = self.bin_dir / "env-ccbin"
        _make_dummy_compiler(ccbin)
        _make_dummy_compiler(envcxx)
        result = self.configure(
            f"-DCMAKE_CUDA_HOST_COMPILER={ccbin}",
            env_extra={"CUDAHOSTCXX": str(envcxx)},
        )
        # Cache -D wins over the CUDAHOSTCXX env var.
        self.assertEqual(result["cuda_host"], str(ccbin))


if __name__ == "__main__":
    unittest.main()
