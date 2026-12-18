#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sanitizer flag contract for cmake/ConfigCompiler.cmake.

The ENABLE_SANITIZER block in ConfigCompiler.cmake builds the sanitizer flags
that ride CMAKE_CXX_FLAGS / CMAKE_C_FLAGS into every target, including the
standalone nvcv_types test (tests/nvcv_types/CMakeLists.txt forwards
COMPILER_SANITIZER_FLAGS verbatim) and, transitively, every DSO-loading test
wrapper. Two of the historical flags are GCC-only link options:

    -static-libasan   (already commented out; GCC bug 64234)
    -static-liblsan
    -static-libubsan

Clang's driver does not recognize the per-sanitizer ``-static-lib*`` spellings
(its option table has only the generic ``-static-libsan`` and, since LLVM 19, a
``-static-libasan`` alias). clang-14 -- the host compiler of the Clang14
Sanitize Ubuntu 22.04 tar producer -- rejects them outright:

    clang: error: unknown argument '-static-liblsan'; did you mean '-static-libsan'?

That is a hard error during argument parsing, so it fails the very first
compile and the sanitize tar producer ships no artifacts. Clang already links
its sanitizer runtimes statically by default, so omitting these flags for Clang
loses nothing and avoids the runtime dependency on the libasan6 / libubsan1
shared libraries that the GCC path still needs.

This test is a source-level contract check (no compiler or GPU required, so it
runs in the Sanitize tar test itself): the GCC-only ``-static-lib*`` flags must
be gated on ``CMAKE_CXX_COMPILER_ID ... GNU``, must never reach a Clang build,
``-static-libasan`` must stay commented out, and the base sanitizer flag list
must remain compiler-agnostic.
"""

import re
import unittest
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve()
MODULE_CANDIDATES = (
    SCRIPT_PATH.parents[2] / "cmake" / "ConfigCompiler.cmake",
    SCRIPT_PATH.parents[1]
    / "share"
    / "cvcuda"
    / "tests"
    / "cmake"
    / "ConfigCompiler.cmake",
)
MODULE = next((p for p in MODULE_CANDIDATES if p.is_file()), MODULE_CANDIDATES[0])

# Flags that are GCC-only link options Clang rejects as unknown arguments.
GCC_ONLY_STATIC_LIB_FLAGS = ("-static-libasan", "-static-liblsan", "-static-libubsan")

_IF_RE = re.compile(r"^\s*if\s*\((.*)\)\s*$")
_ELSEIF_RE = re.compile(r"^\s*elseif\s*\((.*)\)\s*$")
_ELSE_RE = re.compile(r"^\s*else\s*\(\s*\)\s*$|^\s*else\s*$")
_ENDIF_RE = re.compile(r"^\s*endif\s*\((.*)\)\s*$|^\s*endif\s*$")


def _is_gnu_guard(condition: str) -> bool:
    """True when an if() condition tests the C++ compiler id against GNU."""
    return "CMAKE_CXX_COMPILER_ID" in condition and "GNU" in condition


def _extract_sanitizer_block(lines):
    """Return the lines of the outermost if(ENABLE_SANITIZER) ... endif()."""
    start = None
    for i, ln in enumerate(lines):
        if re.match(r"^\s*if\s*\(\s*ENABLE_SANITIZER\s*\)\s*$", ln):
            start = i
            break
    if start is None:
        raise AssertionError("no if(ENABLE_SANITIZER) block in ConfigCompiler.cmake")

    depth = 0
    for j in range(start, len(lines)):
        if _IF_RE.match(lines[j]):
            depth += 1
        elif _ENDIF_RE.match(lines[j]):
            depth -= 1
            if depth == 0:
                end = j + 1
                return lines[start:end]
    raise AssertionError("unbalanced if(ENABLE_SANITIZER) block")


def _update_if_stack(line, if_stack):
    """Apply an if()/elseif()/else()/endif() line to ``if_stack``.

    Returns False for any other line. elseif() and else() replace the active
    branch's condition; an else() branch is never the GNU-guarded one.
    """
    m_if = _IF_RE.match(line)
    if m_if:
        if_stack.append(m_if.group(1))
        return True
    m_elseif = _ELSEIF_RE.match(line)
    is_else = m_elseif is not None or _ELSE_RE.match(line) is not None
    if not is_else and not _ENDIF_RE.match(line):
        return False
    if if_stack:
        if_stack.pop()
    if is_else:
        if_stack.append(m_elseif.group(1) if m_elseif else "else")
    return True


def _classify(block_lines):
    """Walk the block tracking the active if() stack.

    Yields (line, is_commented, in_gnu_guard, static_lib_tokens) for every
    content line (non-if/elseif/else/endif). ``static_lib_tokens`` holds the
    GCC-only -static-lib* flags that appear *actively* (non-commented) on that line.
    """
    if_stack = []
    for ln in block_lines:
        if _update_if_stack(ln, if_stack):
            continue
        stripped = ln.strip()
        # A line whose first non-blank character is '#' is a CMake comment. The
        # commented-out #-static-libasan must not count as active.
        is_commented = not stripped or stripped.startswith("#")
        in_gnu = any(_is_gnu_guard(c) for c in if_stack)
        # Only non-commented lines can carry active flags.
        tokens = [] if is_commented else re.findall(r"-static-lib[a-z]+", ln)
        yield ln, is_commented, in_gnu, tokens


class SanitizerFlagsTests(unittest.TestCase):
    def setUp(self):
        self.text = MODULE.read_text(encoding="utf-8")
        self.block = _extract_sanitizer_block(self.text.splitlines())

    def test_sanitizer_block_exists_and_has_core_flags(self):
        joined = "\n".join(self.block)
        self.assertIn("-fsanitize=address", joined)
        self.assertIn("-fsanitize=undefined", joined)
        self.assertIn("-DENABLE_SANITIZER", joined)

    def test_static_libasan_stays_commented_out(self):
        # -static-libasan is GCC-broken (bug 64234) and must never be active.
        for ln, is_commented, _in_gnu, tokens in _classify(self.block):
            self.assertNotIn(
                "-static-libasan",
                tokens,
                f"-static-libasan is active on: {ln!r}",
            )
        # And it must still be present as a comment so the GCC bug reference is
        # preserved for the GCC path.
        self.assertTrue(
            any(
                ln.strip().startswith("#") and "-static-libasan" in ln
                for ln in self.block
            ),
            "-static-libasan comment/bug-reference dropped",
        )

    def test_gcc_only_static_lib_flags_are_gnu_gated(self):
        # Every active -static-lib* flag must sit inside a CMAKE_CXX_COMPILER_ID
        # GNU guard, so a Clang build never receives it.
        for ln, _is_commented, in_gnu, tokens in _classify(self.block):
            for tok in tokens:
                self.assertIn(
                    tok,
                    GCC_ONLY_STATIC_LIB_FLAGS,
                    f"unexpected -static-lib flag {tok!r} on {ln!r}",
                )
                self.assertTrue(
                    in_gnu,
                    f"{tok} is active outside a CMAKE_CXX_COMPILER_ID GNU guard: {ln!r}",
                )

    def test_clang_build_carries_no_static_lib_flags(self):
        # Simulate the Clang path: with no GNU guard active, no -static-lib*
        # flag is active. (Equivalent to the gating test above, stated as the
        # contract a Clang sanitize build relies on.)
        clang_active = [
            tok
            for _ln, _is_commented, in_gnu, tokens in _classify(self.block)
            if not in_gnu
            for tok in tokens
        ]
        self.assertEqual(
            clang_active,
            [],
            f"Clang build would receive GCC-only flags: {clang_active!r}",
        )

    def test_clang_build_disables_only_the_enum_check(self):
        # Clang's UBSan enum check flags the C API's own validation of out-of-range enum
        # values; GCC has no such check, so it stays off only for Clang.
        joined = "\n".join(self.block)
        guard = 'elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")'
        self.assertIn(guard, joined)
        pos = joined.index(guard)
        clang_branch = joined[pos:]
        self.assertIn("-fno-sanitize=enum", clang_branch.split("endif()")[0])

    def test_classify_follows_elseif_and_else_branches(self):
        block = [
            'if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")',
            "    -static-liblsan",
            'elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")',
            "    -static-libubsan",
            "else()",
            "    -static-libasan",
            "endif()",
        ]
        gated = {
            tokens[0]: in_gnu for _ln, _c, in_gnu, tokens in _classify(block) if tokens
        }
        self.assertEqual(
            gated,
            {
                "-static-liblsan": True,
                "-static-libubsan": False,
                "-static-libasan": False,
            },
        )

    def test_gcc_build_keeps_static_liblsan_and_ubsan(self):
        # No regression for the GCC path: -static-liblsan / -static-libubsan
        # remain active inside the GNU guard (so GCC still avoids the libasan6 /
        # libubsan1 shared-library runtime dependency).
        gnu_active = [
            tok
            for _ln, _is_commented, in_gnu, tokens in _classify(self.block)
            if in_gnu
            for tok in tokens
        ]
        self.assertIn("-static-liblsan", gnu_active)
        self.assertIn("-static-libubsan", gnu_active)


class SharedLibraryLinkTests(unittest.TestCase):
    """Clang links sanitizer runtimes only into executables, so an instrumented
    shared library carries undefined __asan_*/__ubsan_* references that the
    loading executable resolves. -Wl,--no-undefined must therefore be skipped
    for Clang sanitize builds (it failed libnvcv_types.so with clang-14), and
    kept everywhere else."""

    def setUp(self):
        # The top-level tree and the nvcv sub-project each carry a ConfigBuildTree.cmake.
        # Installed test packages ship neither, so there is nothing to check there.
        root = SCRIPT_PATH.parents[2]
        paths = (
            root / "cmake" / "ConfigBuildTree.cmake",
            root / "src" / "nvcv" / "cmake" / "ConfigBuildTree.cmake",
        )
        self.texts = {p: p.read_text(encoding="utf-8") for p in paths if p.is_file()}
        if not self.texts:
            self.skipTest("ConfigBuildTree.cmake is not part of this test layout")

    def test_no_undefined_is_not_unconditional(self):
        for path, text in self.texts.items():
            unconditional = [
                ln
                for ln in text.splitlines()
                if "--no-undefined" in ln and "--exclude-libs" in ln
            ]
            self.assertEqual(unconditional, [], path)

    def test_no_undefined_is_skipped_only_for_clang_sanitize(self):
        guard = 'if(NOT (ENABLE_SANITIZER AND CMAKE_CXX_COMPILER_ID MATCHES "Clang"))'
        for path, text in self.texts.items():
            self.assertIn(guard, text, path)
            pos = text.index(guard)
            after = text[pos:]
            self.assertLess(
                after.index("-Wl,--no-undefined"), after.index("endif()"), path
            )


if __name__ == "__main__":
    unittest.main()
