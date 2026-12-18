# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Read, search and cite repository source.

The per-operator gate scripts (``tools/refactor_op.py``, ``tools/review_op.py``,
``tools/optimize_op.py``) all probe the tree the same way: read a file that may not
exist, grep it, and quote the first hit as ``path:line: text`` evidence. Each carried
its own byte-identical copy of these helpers. They live here so the three cannot drift.

Repo-relative helpers take ``repo`` explicitly rather than reading a module global.
Each script owns its own ``REPO``, and its tests inject a temporary tree by patching
that name — a global here would silently bypass the injection and probe the real
checkout instead.
"""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from operator_source_map import SHARED_KERNEL_SOURCES, all_op_names, legacy_belongs


def read(p: Path):
    """File text, or None when it is missing or unreadable. Callers treat a missing
    file as "no evidence" rather than an error, so this never raises."""
    try:
        return p.read_text(encoding="utf-8", errors="replace")
    except (OSError, AttributeError):
        return None


def rel(p: Path, repo: Path) -> str:
    """Repo-relative path for display, falling back to absolute when outside the repo."""
    try:
        return str(p.relative_to(repo))
    except ValueError:
        return str(p)


def grep(pattern: str, text, flags=0):
    """List of (lineno, line) matching pattern. Empty if text is None."""
    if not text:
        return []
    rx = re.compile(pattern, flags)
    return [(i + 1, ln) for i, ln in enumerate(text.splitlines()) if rx.search(ln)]


def git(repo: Path, *args):
    """git stdout, or "" on any failure. Findings degrade to "no evidence" rather
    than crashing the gate when the tree is not a usable checkout."""
    try:
        proc = subprocess.run(
            ["git", *args], cwd=str(repo), capture_output=True, text=True
        )
        return proc.stdout if proc.returncode == 0 else ""
    except OSError:
        return ""


def first_evidence(path: Path, hits, repo: Path):
    """Quote the first grep hit as `path:line: text`, truncated for report width."""
    if not hits:
        return ""
    ln, line = hits[0]
    return f"{rel(path, repo)}:{ln}: {line.strip()[:120]}"


def resolve_pyname(pybind: Path, op: str) -> str:
    """The operator's primary Python function name, from its pybind registrations.
    Falls back to the operator name when the binding cannot be read."""
    text = read(pybind)
    if text:
        names = re.findall(r'm\.def\(\s*"([a-z0-9_]+)"', text)
        base = [n for n in names if not n.endswith("_into")]
        if base:
            # the shortest base name is the operator's primary function
            return sorted(base, key=len)[0]
    return op


@dataclass
class OpPaths:
    """Resolved file locations for one operator across the source tree."""

    op: str
    Op: str
    pyname: str
    header: Path
    hpp: Path
    pybind: Path
    test_cpp: Path
    test_py: Path
    bench_cpp: Path
    bench_py: Path
    bench_cfg: Path
    priv: list = field(default_factory=list)


def resolve_op(
    arg: str, repo: Path, *, test_py_fallback: bool = False, pyname_resolver=None
) -> OpPaths:
    """Resolve <Operator> to its op/Op/pyname and file paths, matching the public
    header case-insensitively.

    ``test_py_fallback`` looks for ``test_op<pyname>.py`` when ``test_op<op>.py`` is
    absent. Python tests are named after the flattened op name (mkop.sh scaffolds
    ``test_op$namelower.py``); only a few legacy files use the pybind API name
    instead (``test_opnms.py``, ``test_opmatch.py``). review_op passes True and
    refactor_op passes False — preserved rather than unified, because changing which
    file refactor_op resolves would move its findings.

    ``pyname_resolver`` defaults to this module's ``resolve_pyname``. Callers pass their
    own module-level binding so that patching it there still takes effect, which the
    gate test suites rely on.
    """
    stem = arg.strip()
    op = stem.lower()
    hdr_dir = repo / "src/cvcuda/include/cvcuda"
    header = next(
        (h for h in sorted(hdr_dir.glob("Op*.h")) if h.stem[2:].lower() == op), None
    )
    Op = header.stem[2:] if header else stem  # "Op<Name>.h" -> <Name>
    header = header or hdr_dir / f"Op{stem}.h"

    pybind = repo / f"python/mod_cvcuda/operators/Op{Op}.cpp"
    pyname = (pyname_resolver or resolve_pyname)(pybind, op)

    priv_dir = repo / "src/cvcuda/priv"
    priv = [
        cand
        for cand in (priv_dir / f"Op{Op}.cu", priv_dir / f"Op{Op}.cpp")
        if cand.exists()
    ]
    legacy = priv_dir / "legacy"
    if legacy.is_dir():
        all_ops = all_op_names(repo)
        for g in sorted(legacy.glob("*.c*")):
            if legacy_belongs(g.stem, op, all_ops):
                priv.append(g)
    # Shared/legacy kernel sources the op-name globs miss (filter.cu for Gaussian,
    # warp.cu for the Warp* ops, the HQResize kernel headers).
    for extra in SHARED_KERNEL_SOURCES.get(op, []):
        cand = priv_dir / extra
        if cand.exists() and cand not in priv:
            priv.append(cand)

    test_py = repo / f"tests/cvcuda/python/test_op{op}.py"
    if test_py_fallback and not test_py.exists():
        alt = repo / f"tests/cvcuda/python/test_op{pyname}.py"
        if alt.exists():
            test_py = alt

    return OpPaths(
        op=op,
        Op=Op,
        pyname=pyname,
        header=header,
        hpp=hdr_dir / f"Op{Op}.hpp",
        pybind=pybind,
        test_cpp=repo / f"tests/cvcuda/system/TestOp{Op}.cpp",
        test_py=test_py,
        bench_cpp=repo / f"bench/cpp/ops/Bench{Op}.cpp",
        bench_py=repo / f"bench/python/ops/bench_{op}.py",
        bench_cfg=repo / f"bench/config/operators/{op}.json",
        priv=priv,
    )
