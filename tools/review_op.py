#!/usr/bin/env python3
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
"""Deterministic per-operator review checker for CV-CUDA.

Implements the checklist defined in .agents/guidance/REVIEW_OP_GUIDELINES.md across four domains
(support / test / bench / docs). Emits a structured report (markdown or json) with a
status + evidence + guideline id per item, and exits non-zero on any GAP.

The checker is read-only, deterministic and idempotent: no network, no clocks, no
randomness, so the same tree yields a byte-identical report. Corrective actions are named
per finding (the `fix` field); applying them is the wrapper/agent's job (see the skills).

Usage:
    python3 tools/review_op.py <Operator> [--domain support|test|bench|docs|all]
                               [--format md|json] [--out PATH] [--run] [--fix]
"""

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REVIEW_OP_GUIDE = ".agents/guidance/REVIEW_OP_GUIDELINES.md"
CURATED_DATA = ".agents/tools/review_op_data.json"
AGENT_TOOLS = REPO / ".agents" / "tools"
sys.path.insert(0, str(AGENT_TOOLS))
sys.path.insert(0, str(REPO / "bench"))
from _internal.baselines import (  # noqa: E402
    BaselineError,
    expected_case_keys_for_entry,
    fake_planar_pairing_issues,
    load_sku_policies,
)
from finding_report import (  # noqa: E402
    GAP,
    MANUAL,
    NA,
    PASS,
    REC,
    render_finding,
)
from operator_source_map import (  # noqa: E402,F401
    SHARED_KERNEL_SOURCES,
    all_op_names,
    legacy_belongs,
)
from source_probe import (  # noqa: E402,F401
    grep,
    read,
    resolve_pyname,
    first_evidence as _first_evidence,
    rel as _rel,
    OpPaths,
    resolve_op as _resolve_op,
)

TENSOR_ONLY_PYTHON_VARSHAPE_N_A_TEXT = "Tensor-only -> Python varshape N-A"
A_STRING_TEXT = "a string"


def resolve_op(arg: str) -> OpPaths:
    return _resolve_op(arg, REPO, test_py_fallback=True, pyname_resolver=resolve_pyname)


def rel(p: Path) -> str:
    return _rel(p, REPO)


def first_evidence(path: Path, hits):
    return _first_evidence(path, hits, REPO)


DOMAINS = ("support", "test", "bench", "docs")

# dtype table rows in the Doxygen Limitations table -> canonical dtype tokens
# How a dtype cell is spelled where the operator actually instantiates it (SUP-12). The repo
# dispatches through per-operator X-macros (`NVCV_<OP>_RUN_TYPED(U8, uchar)`), through
# `nvcv::TYPE_*` comparisons, and through `NVCV_DATA_TYPE_*` case labels; the optional 2/3/4
# infix is the packed-channel form of the same base type.
INSTANTIATION_PATTERNS = [
    re.compile(r"_RUN_TYPED\s*\(\s*([USF]\d{1,2})\s*,"),
    re.compile(r"_BASE\s*\(\s*([USF]\d{1,2})\s*,"),
    re.compile(r"\b(?:nvcv::)?TYPE_(?:[234])?([USF]\d{1,2})\b"),
    re.compile(r"\bNVCV_DATA_TYPE_(?:[234])?([USF]\d{1,2})\b"),
]

DTYPE_ROW = {
    ("8bit", "Unsigned"): "u8",
    ("8bit", "Signed"): "s8",
    ("16bit", "Unsigned"): "u16",
    ("16bit", "Signed"): "s16",
    ("32bit", "Unsigned"): "u32",
    ("32bit", "Signed"): "s32",
    ("16bit", "Float"): "f16",
    ("32bit", "Float"): "f32",
    ("64bit", "Float"): "f64",
}


@dataclass
class Finding:
    id: str
    domain: str
    status: str
    summary: str
    evidence: str = ""
    guideline: str = ""
    fix: str = ""


@dataclass(frozen=True)
class SubmitSignature:
    """Container-relevant facts parsed from one public C Submit declaration."""

    name: str
    primary_container: str | None
    line: int
    declaration: str


@dataclass
class CAPIContainers:
    """C-API input-container support derived from Submit signatures."""

    tensor: list[SubmitSignature] = field(default_factory=list)
    varshape: list[SubmitSignature] = field(default_factory=list)
    generic_varshape: list[SubmitSignature] = field(default_factory=list)


# --------------------------------------------------------------------------- io helpers
def parse_submit_signatures(
    operator_name: str, header_text: str | None
) -> list[SubmitSignature]:
    """Parse this operator's public Submit declarations and their primary data input.

    The primary container is the first Tensor/TensorBatch/ImageBatch handle after the
    operator and stream parameters. This deliberately ignores tensor outputs and auxiliary
    tensors: legacy APIs such as CropFlipNormalizeReformat and PadAndStack have an image-batch
    input, a tensor output, and no Tensor-input variant.
    """
    if not header_text:
        return []

    pattern = re.compile(
        rf"\bCVCUDA_PUBLIC\s+NVCVStatus\s+"
        rf"(cvcuda{re.escape(operator_name)}(?:VarShape|ImageBatch|TensorBatch)?Submit)\s*\((.*?)\)\s*;",
        re.I | re.S,
    )
    handle_pattern = re.compile(r"\b(NVCV(?:ImageBatch|TensorBatch|Tensor)Handle)\b")
    signatures = []
    for match in pattern.finditer(header_text):
        handles = handle_pattern.findall(match.group(2))
        signatures.append(
            SubmitSignature(
                name=match.group(1),
                primary_container=handles[0] if handles else None,
                line=header_text.count("\n", 0, match.start(1)) + 1,
                declaration=" ".join(match.group(0).split()),
            )
        )
    return signatures


def detect_c_api_containers(
    operator_name: str, header_text: str | None
) -> CAPIContainers:
    """Classify Tensor vs VarShape support from public C Submit signatures.

    A generic ``Submit`` is classified by its primary input handle. A named
    ``VarShapeSubmit`` and ``ImageBatchSubmit`` remain explicit VarShape forms,
    including non-image TensorBatch APIs whose established public name carries
    that distinction.
    """
    result = CAPIContainers()
    generic_name = f"cvcuda{operator_name}Submit".lower()
    for signature in parse_submit_signatures(operator_name, header_text):
        lower_name = signature.name.lower()
        is_named_varshape = lower_name.endswith(("varshapesubmit", "imagebatchsubmit"))
        if is_named_varshape or signature.primary_container == "NVCVImageBatchHandle":
            result.varshape.append(signature)
            if signature.name.lower() == generic_name:
                result.generic_varshape.append(signature)
        elif signature.primary_container in {
            "NVCVTensorHandle",
            "NVCVTensorBatchHandle",
        }:
            result.tensor.append(signature)
    return result


def submit_evidence(path: Path, signature: SubmitSignature) -> str:
    return f"{rel(path)}:{signature.line}: {signature.declaration[:180]}"


# --------------------------------------------------------------------- operator resolution
# --------------------------------------------------------------- deterministic curated data
_MISSING = object()


def _curated_schema_error(field: str, expected: str) -> None:
    raise ValueError(f"{CURATED_DATA}: `{field}` must be {expected}")


def _curated_string_list(data: dict, field: str) -> list[str]:
    value = data.get(field, _MISSING)
    if value is _MISSING:
        return []
    if not isinstance(value, list):
        _curated_schema_error(field, "a list of strings")
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            _curated_schema_error(f"{field}[{idx}]", A_STRING_TEXT)
    return value


def _curated_basic_expected(data: dict) -> dict[str, list[str]]:
    value = data.get("basic_expected", _MISSING)
    if value is _MISSING:
        return {}
    if not isinstance(value, dict):
        _curated_schema_error(
            "basic_expected", "an object mapping operator names to string lists"
        )
    normalized = {}
    for op, expected in value.items():
        if not isinstance(op, str):
            _curated_schema_error("basic_expected key", A_STRING_TEXT)
        if not isinstance(expected, list):
            _curated_schema_error(f"basic_expected.{op}", "a list of strings")
        for idx, item in enumerate(expected):
            if not isinstance(item, str):
                _curated_schema_error(f"basic_expected.{op}[{idx}]", A_STRING_TEXT)
        normalized[op.lower()] = expected
    return normalized


def load_curated():
    """Load non-derivable review facts without putting operator names in guidance."""
    data = load_bench_cfg(REPO / CURATED_DATA)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        _curated_schema_error("root", "an object")
    tensor_only = {op.lower() for op in _curated_string_list(data, "tensor_only")}
    varshape_only = {op.lower() for op in _curated_string_list(data, "varshape_only")}
    bench_layout_na = {
        op.lower() for op in _curated_string_list(data, "bench_layout_na")
    }
    bench_rgb_na = {op.lower() for op in _curated_string_list(data, "bench_rgb_na")}
    basic_expected = _curated_basic_expected(data)
    return tensor_only, varshape_only, basic_expected, bench_layout_na, bench_rgb_na


# --------------------------------------------------------------- Limitations table parsing
def _input_limitations_region(header_text):
    _, marker, remainder = header_text.partition("Limitations:")
    blob = remainder.partition("*/")[0] if marker else header_text
    dependency = re.search(r"\n[^\S\n]*\*[^\S\n]*Input/Output dependency", blob)
    if dependency:
        blob = blob[: dependency.start()]
    _, marker, input_block = blob.partition("Input:")
    region = input_block.partition("Output:")[0] if marker else blob
    return region


def _limitations_layouts(region):
    lay = re.search(r"Data Layout:\s*\[([^\]]*)\]", region)
    layouts = set()
    if lay:
        for tok in re.findall(r"(?:k|NVCV_TENSOR_)?([A-Z]+)", lay.group(1)):
            if tok in {"HW", "NHW", "HWC", "NHWC", "CHW", "NCHW"}:
                layouts.add(tok)
    # Planar layouts may be declared in prose/macro form (e.g. HQResize's
    # "NVCV_TENSOR_[N]CHW (planar, 2D only)") that the [kNCHW,...] bracket parse above misses.
    if re.search(r"NVCV_TENSOR_[\[\]A-Z]*CHW", region):
        layouts.update({"NCHW", "CHW"})
    return layouts


def _limitations_dtypes(region):
    dtypes = set()
    for bits, sign, allowed in re.findall(
        r"(?<!\d)(\d+bit)\s+(Unsigned|Signed|Float)\s*\|\s*(Yes|No)", region
    ):
        if allowed == "Yes":
            key = DTYPE_ROW.get((bits, sign))
            if key:
                dtypes.add(key)
    return dtypes


def parse_limitations(header_text):
    """Parse the Input Limitations block -> {layouts:set, channels:set, dtypes:set} or None."""
    if not header_text:
        return None
    # isolate the Input: ... up to Output: (the first Limitations block)
    region = _input_limitations_region(header_text)

    layouts = _limitations_layouts(region)
    ch = re.search(r"Channels:\s*\[([^\]]*)\]", region)
    channels = set()
    if ch:
        for tok in re.findall(r"\d+", ch.group(1)):
            channels.add(int(tok))
    dtypes = _limitations_dtypes(region)
    if not layouts and not channels and not dtypes:
        return None
    return {"layouts": layouts, "channels": channels, "dtypes": dtypes}


def parse_planar_policy(header_text):
    """Parse an operator-local planar inapplicability declaration from C-API Doxygen."""
    policy = {
        "not_applicable": False,
        "reason": "",
        "error": "",
        "line": None,
    }
    if not header_text:
        return policy

    lines = header_text.splitlines()
    declarations = []
    for idx, line in enumerate(lines):
        clean = re.sub(r"^\s*(?:/\*+|\*+)?\s?", "", line).strip()
        if clean.startswith("Planar image layouts:"):
            declarations.append((idx, clean.split(":", 1)[1].strip()))

    if not declarations:
        return policy
    if len(declarations) != 1:
        policy["error"] = "declare 'Planar image layouts' exactly once"
        return policy

    idx, value = declarations[0]
    policy["line"] = idx + 1
    if value != "Not applicable":
        policy["error"] = (
            "the only supported declaration is "
            "'Planar image layouts: Not applicable'"
        )
        return policy

    for following_idx, following in enumerate(lines):
        if following_idx <= idx:
            continue
        clean = re.sub(r"^\s*(?:/\*+|\*+)?\s?", "", following).strip()
        if not clean:
            continue
        if clean.startswith("Reason:"):
            policy["reason"] = clean.split(":", 1)[1].strip()
        break

    if not policy["reason"]:
        policy["error"] = "a planar inapplicability declaration requires a Reason"
        return policy

    policy["not_applicable"] = True
    return policy


def planar_policy_verdict(operator_paths: OpPaths, header_text, declared):
    """Require channel-first image layouts unless the operator declares why they do not apply."""
    policy = parse_planar_policy(header_text)
    location = rel(operator_paths.header)
    if policy["line"]:
        location += f":{policy['line']}"

    if policy["error"]:
        return Finding(
            "SUP-10",
            "support",
            GAP,
            "Invalid planar layout policy declaration",
            f"{location}: {policy['error']}",
            REVIEW_OP_GUIDE,
            "Use the exact operator-local declaration and provide a non-empty Reason.",
        )
    if policy["not_applicable"] and declared:
        return Finding(
            "SUP-10",
            "support",
            GAP,
            "Planar layouts are both declared and marked not applicable",
            f"{location}: {policy['reason']}",
            REVIEW_OP_GUIDE,
            "Remove the inapplicability declaration or remove NCHW/CHW from the support contract.",
        )
    if policy["not_applicable"]:
        return Finding(
            "SUP-10",
            "support",
            NA,
            "Planar image layouts are not applicable",
            f"{location}: {policy['reason']}",
            REVIEW_OP_GUIDE,
        )
    if declared:
        return Finding(
            "SUP-10",
            "support",
            PASS,
            "Planar image layouts are declared",
            "header Limitations include NCHW/CHW",
            REVIEW_OP_GUIDE,
        )
    return Finding(
        "SUP-10",
        "support",
        GAP,
        "Planar image layouts are required by default",
        f"{location}: no NCHW/CHW layout or inapplicability declaration",
        REVIEW_OP_GUIDE,
        "Add NCHW/CHW support or declare 'Planar image layouts: Not applicable' with a Reason.",
    )


# --------------------------------------------------------------------- bench config helpers
def load_bench_cfg(path: Path):
    text = read(path)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def rows_for_entry(entry: dict) -> int:
    count = len(entry.get("dtypes", [])) or 1
    for grp in ("string_axes", "int64_axes", "float64_axes"):
        for vals in entry.get(grp, {}).values():
            count *= max(len(vals), 1)
    return count


# =========================================================================== SUPPORT domain
def _tensor_support_findings(operator_paths, capi, varshape_only, htext, guidance):
    out = []
    has_tensor = bool(capi.tensor)
    generic_varshape = bool(capi.generic_varshape)
    tensor_absence_is_declared = generic_varshape or operator_paths.op in varshape_only
    if has_tensor:
        tensor_status = PASS
        tensor_summary = (
            "Tensor container declared (cvcuda%sSubmit)" % operator_paths.Op
        )
        tensor_evidence = first_evidence(
            operator_paths.header,
            grep(rf"cvcuda{operator_paths.Op}Submit", htext, re.I),
        )
    elif generic_varshape:
        tensor_status = NA
        tensor_summary = (
            "Tensor absent; generic Submit declares a VarShape primary input"
        )
        tensor_evidence = submit_evidence(
            operator_paths.header, capi.generic_varshape[0]
        )
    elif operator_paths.op in varshape_only:
        tensor_status = NA
        tensor_summary = (
            "Tensor absent; op is marked var-shape-only in deterministic review data"
        )
        tensor_evidence = f"{rel(operator_paths.header)} (not found)"
    else:
        tensor_status = GAP
        tensor_summary = "Tensor container missing"
        tensor_evidence = f"{rel(operator_paths.header)} (not found)"
    out.append(
        Finding(
            "SUP-1",
            "support",
            tensor_status,
            tensor_summary,
            tensor_evidence,
            guidance,
            (
                ""
                if has_tensor or tensor_absence_is_declared
                else "Declare the Tensor Submit entry point."
            ),
        )
    )
    return out


def _varshape_support_findings(operator_paths, capi, tensor_only, guidance):
    out = []
    has_vs = bool(capi.varshape)
    if has_vs:
        out.append(
            Finding(
                "SUP-2",
                "support",
                PASS,
                "VarShape container declared",
                submit_evidence(operator_paths.header, capi.varshape[0]),
                guidance,
            )
        )
    elif operator_paths.op in tensor_only:
        out.append(
            Finding(
                "SUP-2",
                "support",
                NA,
                "VarShape absent; op is marked tensor-only in deterministic review data",
                "",
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "SUP-2",
                "support",
                GAP,
                "VarShape overload absent and op not marked tensor-only in deterministic review data",
                f"{rel(operator_paths.header)}: no cvcuda{operator_paths.Op}VarShapeSubmit",
                guidance,
                "Add VarShape support, or record deterministic/operator-local evidence "
                "that the op is tensor-only.",
            )
        )
    return out


def _cpp_support_findings(operator_paths, hpptext, has_tensor, has_vs, guidance):
    out = []
    if hpptext is None:
        out.append(
            Finding(
                "SUP-3",
                "support",
                GAP,
                "C++ .hpp not found",
                f"{rel(operator_paths.hpp)} (missing)",
                guidance,
                "Add the C++ operator header.",
            )
        )
    else:
        hpp_tensor = bool(
            re.search(
                r"operator\([^;{]*\bnvcv::Tensor\s*&\s*(?:in|src|input)[^;{]*"
                r"\bnvcv::Tensor\s*&\s*(?:out|dst|output)",
                hpptext,
                re.S,
            )
        )
        # C++ var-shape overloads take nvcv::ImageBatch& or nvcv::ImageBatchVarShape& (param, not the include)
        hpp_vs = bool(grep(r"ImageBatch\w*\s*&", hpptext))
        ok = (hpp_tensor == has_tensor) and (hpp_vs == has_vs)
        out.append(
            Finding(
                "SUP-3",
                "support",
                PASS if ok else MANUAL,
                "C++ .hpp operator() overloads match C-API containers",
                f"{rel(operator_paths.hpp)}: hpp(T={hpp_tensor},VS={hpp_vs}) "
                f"capi(T={has_tensor},VS={has_vs})",
                guidance,
                "" if ok else "Reconcile C++ overloads with the C-API container set.",
            )
        )
    return out


def _python_support_findings(operator_paths, pytext, guidance):
    out = []
    if pytext is None:
        out.append(
            Finding(
                "SUP-4",
                "support",
                GAP,
                "Python binding not found",
                f"{rel(operator_paths.pybind)} (missing)",
                guidance,
                "Add the Python binding.",
            )
        )
    else:
        defs = set(re.findall(r'm\.def\(\s*"([a-z0-9_]+)"', pytext))
        has_alloc = any(not definition.endswith("_into") for definition in defs)
        has_into = any(definition.endswith("_into") for definition in defs)
        ok = has_alloc and has_into
        out.append(
            Finding(
                "SUP-4",
                "support",
                PASS if ok else GAP,
                "Python binds allocating + _into variants",
                f"{rel(operator_paths.pybind)}: defs={sorted(defs)}",
                guidance,
                "" if ok else "Bind the missing allocating/_into variant.",
            )
        )
    return out


def _enforcement_support_findings(operator_paths, guidance):
    out = []
    enforce_hits = []
    for pv in operator_paths.priv:
        enforce_hits += [
            (pv, hit)
            for hit in grep(
                r"ERROR_INVALID_ARGUMENT|Invalid (DataFormat|channel|data type|format)",
                read(pv),
            )
        ]
    if enforce_hits:
        pv, (ln, line) = enforce_hits[0]
        out.append(
            Finding(
                "SUP-9",
                "support",
                MANUAL,
                "Enforcement present; declared-vs-enforced match needs human read",
                f"{rel(pv)}:{ln}: {line.strip()[:100]}",
                guidance,
                "Confirm the runtime guards match the declared Limitations matrix.",
            )
        )
    else:
        out.append(
            Finding(
                "SUP-9",
                "support",
                MANUAL,
                "No obvious input-validation guard found in priv; verify manually",
                f"priv files: {[rel(path) for path in operator_paths.priv] or 'none located'}",
                guidance,
                "Ensure unsupported layout/dtype/channel are rejected with ERROR_INVALID_ARGUMENT.",
            )
        )
    return out


def _instantiation_support_detail(lim, instantiated):
    undeclared = sorted(instantiated - lim["dtypes"])
    uninstantiated = sorted(lim["dtypes"] - instantiated)
    detail = (
        f"declared={sorted(lim['dtypes'])} instantiated={sorted(instantiated)}"
        f"{'; declared-only=' + str(uninstantiated) if uninstantiated else ''}"
        f"{'; instantiated-only=' + str(undeclared) if undeclared else ''}"
    )
    return undeclared, uninstantiated, detail


def _instantiation_support_findings(operator_paths, lim, guidance):
    out = []
    instantiated = set()
    for pv in operator_paths.priv:
        ptext = read(pv) or ""
        for rx in INSTANTIATION_PATTERNS:
            instantiated.update(match.group(1).lower() for match in rx.finditer(ptext))
    if not instantiated or not lim["dtypes"]:
        out.append(
            Finding(
                "SUP-12",
                "support",
                NA,
                "No dtype dispatch table recognised to compare with the declared matrix",
                f"declared={sorted(lim['dtypes']) or 'none'}; priv files: "
                f"{[rel(path) for path in operator_paths.priv] or 'none located'}",
                guidance,
            )
        )
    else:
        undeclared, uninstantiated, detail = _instantiation_support_detail(
            lim, instantiated
        )
        if uninstantiated or undeclared:
            out.append(
                Finding(
                    "SUP-12",
                    "support",
                    MANUAL,
                    "Declared dtype matrix and instantiated dispatch cells disagree",
                    detail,
                    guidance,
                    "Reconcile the header Limitations table with the dispatch arms. Note the "
                    "scan cannot tell an image dtype from an auxiliary parameter-tensor dtype "
                    "(e.g. an F32/F64 argument tensor), so confirm each cell before acting.",
                )
            )
        else:
            out.append(
                Finding(
                    "SUP-12",
                    "support",
                    PASS,
                    "Declared dtype matrix matches the instantiated dispatch cells",
                    detail,
                    guidance,
                )
            )
    return out


def _cross_surface_support_findings(hpptext, pytext, guidance):
    out = []
    note = []
    if hpptext is not None and pytext is not None:
        note.append("containers checked across header/.hpp/python (see SUP-3/4)")
        out.append(
            Finding(
                "SUP-11",
                "support",
                PASS,
                "Cross-surface container consistency (see SUP-3/SUP-4)",
                "; ".join(note),
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "SUP-11",
                "support",
                MANUAL,
                "Cross-surface consistency: a surface file is missing",
                f".hpp={'ok' if hpptext else 'missing'} python={'ok' if pytext else 'missing'}",
                guidance,
            )
        )
    return out


def _limitations_support_findings(operator_paths, htext, guidance):
    out = []
    lim = parse_limitations(htext)
    if lim is None:
        out.append(
            Finding(
                "SUP-5",
                "support",
                GAP,
                "Limitations tables not present/parseable",
                f"{rel(operator_paths.header)}: no parseable Data Layout/Channels/Data Type table",
                guidance,
                "Add the Doxygen Limitations table (layout/channels/dtype, in+out).",
            )
        )
        out.append(
            Finding(
                "SUP-6/7/8",
                "support",
                MANUAL,
                "Declared layout/dtype/channel matrix not auto-parsed",
                f"Inspect the Limitations table in {rel(operator_paths.header)}",
                guidance,
            )
        )
        lim = {"layouts": set(), "channels": set(), "dtypes": set()}
    else:
        out.append(
            Finding(
                "SUP-5",
                "support",
                PASS,
                "Limitations tables present",
                f"lay={sorted(lim['layouts'])} dt={sorted(lim['dtypes'])} ch={sorted(lim['channels'])}",
                guidance,
            )
        )
        out.append(
            Finding(
                "SUP-6/7/8",
                "support",
                PASS,
                "Declared matrix parsed",
                f"lay={sorted(lim['layouts'])} dt={sorted(lim['dtypes'])} ch={sorted(lim['channels'])}",
                guidance,
            )
        )
    return out, lim


def check_support(operator_paths: OpPaths, curated):
    tensor_only, varshape_only, _, bench_layout_na, bench_rgb_na = curated
    out = []
    htext = read(operator_paths.header)
    g = ".agents/guidance/REVIEW_OP_GUIDELINES.md#support / make_operator.rst"

    # Case-insensitive: C symbol casing can differ from the header stem (HQResize ->
    # cvcudaHqResizeSubmit). Classify by the primary data-input handle rather than the symbol
    # suffix because a few legacy generic Submit APIs take ImageBatch input and Tensor output.
    capi = detect_c_api_containers(operator_paths.Op, htext)
    has_tensor = bool(capi.tensor)
    has_vs = bool(capi.varshape)
    generic_varshape = bool(capi.generic_varshape)
    tensor_absence_is_declared = generic_varshape or operator_paths.op in varshape_only
    out.extend(_tensor_support_findings(operator_paths, capi, varshape_only, htext, g))

    out.extend(_varshape_support_findings(operator_paths, capi, tensor_only, g))

    # SUP-3 C++ .hpp overloads
    hpptext = read(operator_paths.hpp)
    out.extend(_cpp_support_findings(operator_paths, hpptext, has_tensor, has_vs, g))

    # SUP-4 Python allocating + _into
    pytext = read(operator_paths.pybind)
    out.extend(_python_support_findings(operator_paths, pytext, g))

    # SUP-5..8 Limitations table parse
    limitations_findings, lim = _limitations_support_findings(operator_paths, htext, g)
    out.extend(limitations_findings)

    # SUP-9 enforcement (presence of input validation in priv)
    out.extend(_enforcement_support_findings(operator_paths, g))

    # SUP-12 declared-vs-instantiated dtype cells. SUP-9 only checks that *some* validation
    # exists; nothing compares the declared table against the dtypes the dispatch code actually
    # instantiates. Both directions matter: a declared-but-uninstantiated cell is support the
    # header promises and the kernel may not have, and an instantiated-but-undeclared cell is
    # either dead specialization (compile time and binary size for nothing) or real support that
    # users cannot rely on and that no test or benchmark is obliged to cover.
    out.extend(_instantiation_support_findings(operator_paths, lim, g))

    # Planar layouts are part of the default support contract. Only operators whose tensors do
    # not represent images may opt out, and that decision lives beside the operator Limitations.
    planar_declared = bool(lim["layouts"] & {"NCHW", "CHW"})
    planar_policy = parse_planar_policy(htext)
    out.append(planar_policy_verdict(operator_paths, htext, planar_declared))

    # SUP-11 cross-surface consistency (container sets)
    out.extend(_cross_surface_support_findings(hpptext, pytext, g))
    return out, {
        "planar": planar_declared and not planar_policy["not_applicable"],
        "planar_declared": planar_declared,
        "planar_not_applicable": planar_policy["not_applicable"],
        "planar_reason": planar_policy["reason"],
        "limitations": lim,
        "has_tensor": has_tensor,
        "has_vs": has_vs,
        "generic_varshape": generic_varshape,
        "tensor_absence_is_declared": tensor_absence_is_declared,
        "bench_layout_na": operator_paths.op in bench_layout_na,
        "bench_rgb_na": operator_paths.op in bench_rgb_na,
    }


# ============================================================================== TEST domain
_NONPOSITIVE_TENSOR_TEST_TOKENS = (
    "negative",
    "incorrect",
    "invalid",
    "reject",
    "smoke",
    "unsupported",
    "mismatch",
    "null",
    "error",
    "failure",
    "overflow",
    "exceed",
    "out_of_range",
    "outofrange",
)


def _tensor_positive_test_hits(operator_name: str, text: str | None):
    """Return parsed positive Tensor test macros with source-line evidence.

    The generic ``Op<Op>`` suite and Tensor-specialized suites are candidates,
    but their test names still have to describe a non-negative execution case.
    This prevents a smoke or rejection-only suite from satisfying TST-2 while
    preserving established positive names such as ``CustomCrop_packed``.
    """
    if not text:
        return []

    def blank_comment(match):
        return re.sub(r"[^\n]", " ", match.group(0))

    parsed_text = re.sub(r"//[^\n]*|/\*.*?\*/", blank_comment, text, flags=re.S)
    macro = re.compile(
        r"\b(?:TEST|TEST_P|TYPED_TEST)\s*\(\s*"
        r"(?P<suite>[A-Za-z_]\w*)\s*,\s*(?P<name>[A-Za-z_]\w*)\s*\)"
    )
    prefix = f"Op{operator_name}"
    lines = text.splitlines()
    hits = []
    for match in macro.finditer(parsed_text):
        suite = match.group("suite")
        name = match.group("name")
        if not suite.startswith(prefix):
            continue
        suffix = suite.removeprefix(prefix)
        if suffix and not suffix.lower().startswith("tensor"):
            continue

        suite_and_name = f"{suite}_{name}".lower()
        if any(token in suite_and_name for token in _NONPOSITIVE_TENSOR_TEST_TOKENS):
            continue
        if "varshape" in suite_and_name or "imagebatch" in suite_and_name:
            continue
        if name.lower() in {"op", "operator_creation", "creation"}:
            continue

        line_number = text.count("\n", 0, match.start()) + 1
        hits.append((line_number, lines[line_number - 1]))
    return hits


def _varshape_positive_test_pattern(operator_name: str, generic_varshape: bool) -> str:
    """Return the positive VarShape-test heuristic for one operator.

    A generic suite is accepted only when its test name is correctness-bearing. This keeps
    unrelated smoke or negative tests from satisfying TST-3 for legacy VarShape-only APIs.
    """
    correctness_token = r"(?<![A-Za-z])[Cc]orrect(?![A-Za-z])"
    generic_suite = (
        rf"|(?:TEST|TEST_P|TYPED_TEST)\(\s*Op{re.escape(operator_name)}\s*,\s*[^)]*{correctness_token}"
        if generic_varshape
        else ""
    )
    image_batch_suite = (
        rf"|(?:TEST|TEST_P|TYPED_TEST)\(\s*Op{re.escape(operator_name)}ImageBatch\s*,"
        rf"\s*[Vv]ar[Bb]atch[^)]*{correctness_token}"
    )
    return (
        rf"varshape_correct_output|TEST(_P)?\(\s*Op{re.escape(operator_name)}Var[Ss]hape\s*,"
        rf"|[Vv]ar[Ss]hape.*{correctness_token}{generic_suite}{image_batch_suite}"
    )


def python_image_layout_na(support_info: dict) -> bool:
    """Return whether image-layout Python coverage is semantically inapplicable."""
    return bool(
        support_info.get("bench_layout_na") and support_info.get("bench_rgb_na")
    )


def _positive_test_findings(operator_paths, text, support_info, guidance):
    out = []
    has_tensor = support_info.get("has_tensor")
    has_vs = support_info.get("has_vs")
    generic_varshape = support_info.get("generic_varshape", False)
    # TST-2 / TST-3 — a positive test on the op's (non-Negative) suite, any naming convention
    if support_info.get("tensor_absence_is_declared") and not has_tensor:
        out.append(
            Finding(
                "TST-2", "test", NA, "VarShape-only op -> tensor test N-A", "", guidance
            )
        )
    else:
        tensor_hits = _tensor_positive_test_hits(operator_paths.Op, text)
        out.append(
            Finding(
                "TST-2",
                "test",
                PASS if tensor_hits else GAP,
                (
                    "tensor positive/correctness test present"
                    if tensor_hits
                    else "tensor positive/correctness test MISSING"
                ),
                first_evidence(operator_paths.test_cpp, tensor_hits)
                or f"{rel(operator_paths.test_cpp)}: no positive Tensor TEST macro found",
                guidance,
                "" if tensor_hits else "Add tensor positive/correctness test.",
            )
        )
    if has_vs:
        out.append(
            _present(
                operator_paths.test_cpp,
                text,
                "TST-3",
                "test",
                _varshape_positive_test_pattern(operator_paths.Op, generic_varshape),
                "varshape positive/correctness test",
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "TST-3", "test", NA, "Tensor-only op -> varshape test N-A", "", guidance
            )
        )
    return out


def _layout_parity_test_findings(operator_paths, text, support_info, guidance):
    out = []
    planar = support_info.get("planar")
    planar_not_applicable = support_info.get("planar_not_applicable", False)
    if planar:
        fp = grep(r"PlanarParityUtils|matches_interleaved", text)
        out.append(
            Finding(
                "TST-7",
                "test",
                PASS if fp else GAP,
                (
                    "Equivalent image-layout parity test present"
                    if fp
                    else "Equivalent image-layout parity test MISSING"
                ),
                first_evidence(operator_paths.test_cpp, fp)
                or "no PlanarParityUtils/matches_interleaved",
                REVIEW_OP_GUIDE,
                (
                    ""
                    if fp
                    else "Add Op%sPlanar.*_matches_interleaved." % operator_paths.Op
                ),
            )
        )
    elif planar_not_applicable:
        out.append(
            Finding(
                "TST-7",
                "test",
                NA,
                "Image layouts are not applicable -> parity N-A",
                support_info.get("planar_reason", ""),
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "TST-7",
                "test",
                GAP,
                "Layout policy is incomplete; parity cannot be verified",
                "SUP-10 requires NCHW/CHW or an operator-local inapplicability declaration",
                guidance,
                "Complete the operator's image-layout support contract.",
            )
        )
    return out


def _deterministic_test_findings(operator_paths, text, guidance):
    out = []
    rng = grep(
        r"\brand\(\)|std::random_device|std::mt19937(?!.*\()|setSeed|RandomValues|\bsrand\b",
        text,
    )
    seeded = grep(
        r"mt19937[^;]*\(\s*\d|seed|Seed|deterministic|FillDeterministic", text
    )
    if grep(r"random_device", text):
        out.append(
            Finding(
                "TST-10",
                "test",
                MANUAL,
                "Possible unseeded RNG (random_device) — verify determinism",
                first_evidence(operator_paths.test_cpp, grep(r"random_device", text)),
                guidance,
                "Use a fixed seed / deterministic fill.",
            )
        )
    else:
        out.append(
            Finding(
                "TST-10",
                "test",
                PASS if (seeded or not rng) else MANUAL,
                (
                    "Inputs appear deterministic"
                    if (seeded or not rng)
                    else "RNG without obvious seed — verify"
                ),
                first_evidence(operator_paths.test_cpp, seeded or rng)
                or "no RNG detected",
                guidance,
            )
        )
    return out


def _missing_python_test_findings(operator_paths, support_info, guidance):
    out = []
    has_vs = support_info.get("has_vs")
    for tid, desc in [
        ("TST-11", "Python Tensor NHWC/HWC"),
        ("TST-12", "Python VarShape"),
        ("TST-13", "Python allocating + _into"),
        ("TST-14", "Python negative"),
    ]:
        if tid == "TST-11" and python_image_layout_na(support_info):
            out.append(
                Finding(
                    tid,
                    "test",
                    NA,
                    "Coordinate-list Tensor input -> Python image layouts N-A",
                    "",
                    guidance,
                )
            )
        elif tid == "TST-12" and not has_vs:
            out.append(
                Finding(
                    tid, "test", NA, TENSOR_ONLY_PYTHON_VARSHAPE_N_A_TEXT, "", guidance
                )
            )
        else:
            out.append(
                Finding(
                    tid,
                    "test",
                    GAP,
                    f"{desc}: python test file missing",
                    f"{rel(operator_paths.test_py)} (missing)",
                    guidance,
                    "Add the Python API test.",
                )
            )
    return out


def _generated_python_test_findings(operator_paths, py, support_info, guidance):
    out = []
    has_vs = support_info.get("has_vs")
    # The repo's standard generator covers layouts / _into / negative API-surface tests.
    sl = re.search(r"supported_layouts\s*=\s*\{([^}]*)\}", py)
    ev = (
        f"{rel(operator_paths.test_py)}: make_op_tests("
        + (f"supported_layouts={{{sl.group(1).strip()}}}" if sl else "...")
        + ")"
    )
    out.append(
        Finding(
            "TST-11",
            "test",
            PASS,
            "Python Tensor layouts via make_op_tests",
            ev,
            guidance,
        )
    )
    out.append(
        Finding(
            "TST-12",
            "test",
            PASS if has_vs else NA,
            (
                "Python VarShape via make_op_tests"
                if has_vs
                else TENSOR_ONLY_PYTHON_VARSHAPE_N_A_TEXT
            ),
            ev if has_vs else "",
            guidance,
        )
    )
    out.append(
        Finding(
            "TST-13",
            "test",
            PASS,
            "Python allocating + _into via make_op_tests",
            ev,
            guidance,
        )
    )
    out.append(
        Finding(
            "TST-14", "test", PASS, "Python negative via make_op_tests", ev, guidance
        )
    )
    return out


def _explicit_python_test_findings(operator_paths, py, support_info, guidance):
    out = []
    has_vs = support_info.get("has_vs")
    if python_image_layout_na(support_info):
        out.append(
            Finding(
                "TST-11",
                "test",
                NA,
                "Coordinate-list Tensor input -> Python image layouts N-A",
                "",
                guidance,
            )
        )
    else:
        out.append(
            _present(
                operator_paths.test_py,
                py,
                "TST-11",
                "test",
                r"NHWC|HWC|supported_layouts",
                "Python Tensor layouts exercised",
                guidance,
            )
        )
    if has_vs:
        out.append(
            _present(
                operator_paths.test_py,
                py,
                "TST-12",
                "test",
                r"VarShape|ImageBatch|var_shape|varshape",
                "Python VarShape exercised",
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "TST-12", "test", NA, TENSOR_ONLY_PYTHON_VARSHAPE_N_A_TEXT, "", guidance
            )
        )
    out.append(
        _present(
            operator_paths.test_py,
            py,
            "TST-13",
            "test",
            rf"{operator_paths.pyname}_into|_into",
            "Python allocating + _into",
            guidance,
        )
    )
    out.append(
        _present(
            operator_paths.test_py,
            py,
            "TST-14",
            "test",
            r"pytest\.raises|raises\(",
            "Python negative cases",
            guidance,
        )
    )
    return out


def check_test(operator_paths: OpPaths, support_info):
    out = []
    t = read(operator_paths.test_cpp)
    g = (
        ".agents/guidance/REVIEW_OP_GUIDELINES.md#test / make_operator.rst / "
        ".agents/guidance/OPTIMIZATION_GUIDELINES.md"
    )

    if t is None:
        out.append(
            Finding(
                "TST-1",
                "test",
                GAP,
                "C++ system test file not found",
                f"{rel(operator_paths.test_cpp)} (missing)",
                g,
                "Add the C++ system test.",
            )
        )
        t = ""

    # TST-1 reference fn (heuristic: a Gold/Reference/Ref helper or a goldX)
    ref_hits = grep(r"Gold|gold|[Rr]eference|setGold|MatchesGold", t)
    out.append(
        Finding(
            "TST-1",
            "test",
            PASS if ref_hits else MANUAL,
            (
                "Independent CPU reference present"
                if ref_hits
                else "No obvious CPU reference; verify"
            ),
            first_evidence(operator_paths.test_cpp, ref_hits)
            or "no Gold/Reference symbol found",
            g,
            "" if ref_hits else "Add/confirm an independent CPU reference.",
        )
    )

    out.extend(_positive_test_findings(operator_paths, t, support_info, g))

    # TST-4 parametrized or typed suite
    out.append(
        _present(
            operator_paths.test_cpp,
            t,
            "TST-4",
            "test",
            r"NVCV_(?:TEST_SUITE_P|TYPED_TEST_SUITE)",
            "parametrized or typed test suite",
            g,
        )
    )

    # TST-5 matrix-mirror (axis coverage) — best-effort; MANUAL residual for modes
    out.append(matrix_mirror(operator_paths, t, support_info, g))

    # TST-6 negative suite
    out.append(
        _present(
            operator_paths.test_cpp,
            t,
            "TST-6",
            "test",
            rf"Op{operator_paths.Op}.*_Negative|_Negative",
            "negative test suite",
            g,
            fix="Add negative tests asserting NVCV_ERROR_INVALID_ARGUMENT.",
        )
    )

    # TST-7 equivalent image-layout parity
    out.extend(_layout_parity_test_findings(operator_paths, t, support_info, g))

    # TST-8 tolerance discipline
    out.append(tolerance_discipline(operator_paths, t))

    # TST-9 reference independence + edge adequacy
    out.append(
        Finding(
            "TST-9",
            "test",
            MANUAL,
            "Reference independence + edge-case adequacy need human read",
            f"Inspect {rel(operator_paths.test_cpp)}",
            g,
        )
    )

    # TST-10 deterministic inputs
    out.extend(_deterministic_test_findings(operator_paths, t, g))

    # Python TST-11..14
    py = read(operator_paths.test_py)
    if py is None:
        out.extend(_missing_python_test_findings(operator_paths, support_info, g))
    elif grep(r"make_op_tests", py):
        out.extend(_generated_python_test_findings(operator_paths, py, support_info, g))
    else:
        out.extend(_explicit_python_test_findings(operator_paths, py, support_info, g))
    return out


def _present(path, text, tid, domain, pattern, desc, guideline, fix=None):
    hits = grep(pattern, text)
    if hits:
        return Finding(
            tid, domain, PASS, desc + " present", first_evidence(path, hits), guideline
        )
    return Finding(
        tid,
        domain,
        GAP,
        desc + " MISSING",
        f"{rel(path)}: pattern /{pattern}/ not found",
        guideline,
        fix or f"Add {desc}.",
    )


def matrix_mirror(operator_paths, t, support_info, g):
    """Best-effort axis-coverage: which declared dtypes/channels/layouts appear in the test."""
    lim = support_info.get("limitations") or {}
    if not t or not lim.get("dtypes"):
        return Finding(
            "TST-5",
            "test",
            MANUAL,
            "Matrix-mirror not auto-evaluated (no parsed matrix or empty test)",
            f"Inspect test cases in {rel(operator_paths.test_cpp)}",
            g,
        )
    # crude format-token presence: FMT_RGB8 (u8/3ch), FMT_RGBA8 (u8/4ch), FMT_*f32 (f32) ...
    fmt_tokens = set(re.findall(r"FMT_[A-Za-z0-9]+", t))
    covered_layouts = set()
    if grep(r"FMT_[A-Za-z0-9]+p\b|NCHW|CHW", t):
        covered_layouts.add("NCHW")
    if fmt_tokens or grep(r"NHWC|HWC", t):
        covered_layouts.add("NHWC")
    missing_layout = sorted(
        (lim.get("layouts") or set()) - covered_layouts - {"HWC", "CHW"}
    )
    if missing_layout:
        return Finding(
            "TST-5",
            "test",
            MANUAL,
            "Axis-coverage partial; verify modes/dtypes; layouts not clearly covered: "
            + ",".join(missing_layout),
            f"format tokens in test: {sorted(fmt_tokens)[:8]}",
            g,
            "Add positive cases for the uncovered axis values.",
        )
    return Finding(
        "TST-5",
        "test",
        MANUAL,
        "Axis-coverage (layout/dtype) looks present; MODE coverage needs human confirmation",
        f"format tokens: {sorted(fmt_tokens)[:8]}; layouts covered: {sorted(covered_layouts)}",
        g,
    )


def tolerance_discipline(operator_paths, t):
    near = grep(r"EXPECT_NEAR|ASSERT_NEAR", t)
    if not near:
        return Finding(
            "TST-8",
            "test",
            PASS,
            "Bit-exact comparisons (no EXPECT_NEAR)",
            "no EXPECT_NEAR/ASSERT_NEAR found",
            ".agents/guidance/OPTIMIZATION_GUIDELINES.md",
        )
    # any EXPECT_NEAR without an adjacent rationale comment -> MANUAL/needs-human
    lines = t.splitlines()
    justified = 0
    for ln, _ in near:
        start = max(0, ln - 3)
        ctx = " ".join(lines[start:ln])
        if re.search(
            r"//.*(toler|FMA|contract|precision|rationale|because)", ctx, re.I
        ):
            justified += 1
    n = len(near)
    return Finding(
        "TST-8",
        "test",
        MANUAL,
        f"{n} EXPECT_NEAR site(s), {justified} with rationale; bit-exact is the default — review",
        first_evidence(operator_paths.test_cpp, near),
        ".agents/guidance/OPTIMIZATION_GUIDELINES.md (do not silently bump tolerances)",
        "Justify each EXPECT_NEAR with a rationale comment or switch to EXPECT_EQ; never loosen silently.",
    )


# ============================================================================= BENCH domain
def _bench_driver_findings(operator_paths, guidance):
    out = []
    cml_cpp = read(REPO / "bench/cpp/CMakeLists.txt") or ""
    cml_py = read(REPO / "bench/python/CMakeLists.txt") or ""
    cpp_ok = operator_paths.bench_cpp.exists()
    out.append(
        Finding(
            "BEN-1",
            "bench",
            PASS if cpp_ok else GAP,
            "C++ bench present"
            + (
                ""
                if f"Bench{operator_paths.Op}" in cml_cpp
                or operator_paths.op in cml_cpp.lower()
                else " (registration unverified)"
            ),
            rel(operator_paths.bench_cpp) + ("" if cpp_ok else " (missing)"),
            guidance,
            (
                ""
                if cpp_ok
                else "Add the C++ benchmark + register in bench/cpp/CMakeLists.txt."
            ),
        )
    )
    py_ok = operator_paths.bench_py.exists()
    py_reg = (
        ""
        if (
            f"bench_{operator_paths.op}" in cml_py
            or operator_paths.op in cml_py.lower()
        )
        else " (registration unverified)"
    )
    out.append(
        Finding(
            "BEN-2",
            "bench",
            PASS if py_ok else GAP,
            "Python bench present" + py_reg,
            rel(operator_paths.bench_py) + ("" if py_ok else " (missing)"),
            guidance,
            (
                ""
                if py_ok
                else "Add the Python benchmark + register in bench/python/CMakeLists.txt."
            ),
        )
    )
    return out


def _bench_manifest_findings(operator_paths, guidance):
    out = []
    manifest = load_bench_cfg(REPO / "bench/config/bench_params.json") or {}
    in_manifest = operator_paths.op in (manifest.get("operators") or {})
    out.append(
        Finding(
            "BEN-3",
            "bench",
            PASS if in_manifest else GAP,
            "Manifest entry in bench_params.json",
            f"operators.{operator_paths.op} {'present' if in_manifest else 'MISSING'}",
            guidance,
            (
                ""
                if in_manifest
                else "Add the operator entry to bench/config/bench_params.json."
            ),
        )
    )
    return out


def _required_layout_axis_findings(no_layout, guidance):
    out = []
    out.append(
        Finding(
            "BEN-5",
            "bench",
            PASS if not no_layout else GAP,
            (
                "layout axis on every config"
                if not no_layout
                else f"{len(no_layout)} config(s) missing the layout axis"
            ),
            (
                "all configs carry string_axes.layout"
                if not no_layout
                else "missing: " + ", ".join(no_layout[:6])
            ),
            guidance,
            ("" if not no_layout else 'Add a truthful "layout" axis to every config.'),
        )
    )
    return out


def _bench_layout_axis_findings(configs, support_info, guidance):
    out = []
    no_layout = [
        config_key
        for config_key, config in configs.items()
        if "layout" not in config.get("string_axes", {})
    ]
    layout_na = support_info.get("bench_layout_na")
    if layout_na:
        unexpected_layout = [
            config_key for config_key in configs if config_key not in no_layout
        ]
        out.append(
            Finding(
                "BEN-5",
                "bench",
                NA if not unexpected_layout else GAP,
                (
                    "layout axis not applicable to this benchmark's semantics"
                    if not unexpected_layout
                    else f"layout N-A but {len(unexpected_layout)} config(s) carry a dummy layout axis"
                ),
                (
                    "curated layout-axis N-A classification"
                    if not unexpected_layout
                    else "unexpected: " + ", ".join(unexpected_layout[:6])
                ),
                guidance,
                (
                    ""
                    if not unexpected_layout
                    else "Remove the misleading layout axis from these configs."
                ),
            )
        )
    else:
        out.extend(_required_layout_axis_findings(no_layout, guidance))
    return out


def _planar_bench_findings(layouts, has_fake, support_info):
    out = []
    has_tensor = support_info.get("has_tensor")
    fake_planar_applicable = bool(has_tensor and not support_info.get("bench_rgb_na"))
    has_native = bool({"NCHW", "CHW"} & layouts)
    ok = has_native and (has_fake or not fake_planar_applicable)
    if ok and fake_planar_applicable:
        summary = "Image-layout bench configs (NCHW + NCHW_FAKE)"
    elif ok and has_tensor:
        summary = "Image-layout bench configs (NCHW; NCHW_FAKE N-A for scalar/RGB-N-A tensor benchmark)"
    elif ok:
        summary = (
            "Image-layout bench configs (NCHW; NCHW_FAKE N-A for var-shape-only op)"
        )
    else:
        summary = "Image-layout bench configs incomplete"
    evidence = f"native NCHW/CHW={has_native} FakePlanar={has_fake}"
    if ok:
        bench_layout_fix = ""
    elif fake_planar_applicable:
        bench_layout_fix = "Add native NCHW and NCHW_FAKE configs (uchar4 tensor-only)."
    elif has_tensor:
        bench_layout_fix = (
            "Add native NCHW configs; "
            "NCHW_FAKE is N-A for this scalar/RGB-N-A tensor benchmark."
        )
    else:
        bench_layout_fix = "Add native NCHW configs for the var-shape-only planar path."
    out.append(
        Finding(
            "BEN-6",
            "bench",
            PASS if ok else GAP,
            summary,
            evidence,
            REVIEW_OP_GUIDE,
            bench_layout_fix,
        )
    )
    return out


def _bench_layout_pair_findings(configs, benched, support_info, guidance):
    planar = support_info.get("planar")
    planar_not_applicable = support_info.get("planar_not_applicable", False)
    out = []
    layouts = benched["all"]["layout"]
    has_fake = bool({"NCHW_FAKE", "CHW_FAKE"} & layouts)
    pair_issues = ()
    if has_fake:
        try:
            pair_issues = fake_planar_pairing_issues(configs)
        except BaselineError as exc:
            pair_issues = (f"cannot expand FakePlanar cases: {exc}",)

    # BEN-6 native and layout-conversion reference configs. A benchmark whose
    # semantics have no truthful layout-comparison axis must not grow dummy
    # NCHW/NCHW_FAKE rows even if the underlying operator accepts those layouts.
    # A declared FakePlanar row always owns its pairing contract, even when
    # support/curated inference otherwise classifies that comparison as N-A.
    if pair_issues:
        out.append(
            Finding(
                "BEN-6",
                "bench",
                GAP,
                f"{len(pair_issues)} unmatched/invalid FakePlanar case signature(s); "
                "each requires exactly one same-tier native NCHW/CHW Tensor case",
                " | ".join(pair_issues),
                REVIEW_OP_GUIDE,
                "Add one advanced Tensor native NCHW/CHW case with every axis except "
                "layout identical to each FakePlanar case.",
            )
        )
    elif support_info.get("bench_layout_na"):
        out.append(
            Finding(
                "BEN-6",
                "bench",
                NA,
                "layout comparison axis not applicable to this benchmark's semantics",
                "deterministic benchmark layout-axis N-A classification",
                guidance,
            )
        )
    elif planar:
        out.extend(_planar_bench_findings(layouts, has_fake, support_info))
    elif planar_not_applicable:
        out.append(
            Finding(
                "BEN-6",
                "bench",
                NA,
                "Image layouts are not applicable -> layout bench configs N-A",
                support_info.get("planar_reason", ""),
                guidance,
            )
        )
    else:
        out.append(
            Finding(
                "BEN-6",
                "bench",
                GAP,
                "Layout policy is incomplete; required bench configs cannot be determined",
                "SUP-10 requires NCHW/CHW or an operator-local inapplicability declaration",
                guidance,
                "Complete the operator's image-layout support contract.",
            )
        )
    return out


def _bench_config_findings(operator_paths, cfg, guidance):
    out = []
    if not cfg or "configs" not in cfg:
        out.append(
            Finding(
                "BEN-4",
                "bench",
                GAP,
                "Operator bench config missing/invalid",
                rel(operator_paths.bench_cfg) + " (missing or no 'configs')",
                guidance,
                "Add bench/config/operators/<op>.json.",
            )
        )
        # without a config, the rest of bench can't be evaluated
        for tid in ("BEN-5", "BEN-6", "BEN-7", "BEN-8", "BEN-14"):
            out.append(
                Finding(
                    tid,
                    "bench",
                    GAP,
                    "Not evaluable — bench config missing",
                    rel(operator_paths.bench_cfg),
                    guidance,
                    "Add the bench config first.",
                )
            )
        return out, None
    configs = cfg["configs"]
    bad_tier = [
        config_key
        for config_key, config in configs.items()
        if config.get("tier") not in ("basic", "advanced")
    ]
    out.append(
        Finding(
            "BEN-4",
            "bench",
            PASS if not bad_tier else GAP,
            (
                "Config present; all entries have a valid tier"
                if not bad_tier
                else "Configs with bad/missing tier: " + ",".join(bad_tier[:5])
            ),
            f"{len(configs)} configs",
            guidance,
            "" if not bad_tier else "Set tier=basic|advanced on every config.",
        )
    )
    return out, configs


def check_bench(operator_paths: OpPaths, support_info):
    out = []
    g = ".agents/guidance/REVIEW_OP_GUIDELINES.md#bench / bench/README.md"

    # BEN-1/2 drivers + registration
    out.extend(_bench_driver_findings(operator_paths, g))

    # BEN-3 manifest
    out.extend(_bench_manifest_findings(operator_paths, g))

    # BEN-4 config + tiers
    cfg = load_bench_cfg(operator_paths.bench_cfg)
    config_findings, configs = _bench_config_findings(operator_paths, cfg, g)
    out.extend(config_findings)
    if configs is None:
        return out

    # BEN-5 layout axis on every config, except where the reviewed benchmark
    # semantics have no image-layout dimension (point sets, reductions, or an
    # operator whose purpose is to define/transform layout).
    out.extend(_bench_layout_axis_findings(configs, support_info, g))

    # collect benched axis values per tier
    benched = collect_benched(configs)
    out.extend(_bench_layout_pair_findings(configs, benched, support_info, g))

    # BEN-SIZE apples-to-apples: layouts of one dtype share an input size
    out.append(bench_size_uniformity(configs))

    # BEN-7 baseline completeness
    out.append(baseline_completeness(operator_paths, configs, g))

    # BEN-8 row-count consistency
    out.append(rowcount_consistency(operator_paths, cfg, g))

    # BEN-9 validate_baselines
    out.append(
        Finding(
            "BEN-9",
            "bench",
            MANUAL,
            "Run the internal baseline validator to confirm case-key/SKU validity",
            f"python3 bench/_internal/validate_baselines.py --operator {operator_paths.op}",
            g,
            "Fix any case-key/SKU validation errors it reports.",
        )
    )

    # BEN-10 parity / BEN-11 run-dependent
    out.append(
        Finding(
            "BEN-10",
            "bench",
            PASS,
            "C++/Python config parity is structural (shared config); full parity needs a run",
            "shared bench/config/operators/%s.json drives both languages"
            % operator_paths.op,
            g,
        )
    )
    out.append(
        Finding(
            "BEN-11",
            "bench",
            MANUAL,
            "Noise/parity quality and baseline currency require a GPU run",
            f"run: python3 run_bench.py --operator {operator_paths.op} (use --run to attempt)",
            g,
        )
    )

    # BEN-14 basic-tier floor (HARD)
    out.append(basic_floor(benched, support_info, g))

    # BEN-12/13 coverage stats + BEN-15/16 recommendations (advisory)
    out += coverage_analysis(operator_paths, benched, support_info, g)
    return out


def bench_size_uniformity(configs):
    """BEN-SIZE (advisory): the interleaved (NHWC), native-planar (NCHW) and fake-planar
    (NCHW_FAKE) configs of the *same dtype* should share the SAME input `shape`, so the three
    layouts are an apples-to-apples comparison. Calibrate the interleaved config to 1-2 ms; the
    planar / fake-planar configs reuse that shape and may legitimately run longer. We group configs
    by their `dtypes` tuple and flag any group whose configs span more than one distinct shape.
    """
    target_layouts = {"NHWC", "NCHW", "NCHW_FAKE"}
    groups = {}
    for k, c in configs.items():
        dtypes = c.get("dtypes", [])
        layouts = [
            lay
            for lay in c.get("string_axes", {}).get("layout", [])
            if lay in target_layouts
        ]
        if not dtypes or not layouts:
            continue
        shape = tuple(c.get("string_axes", {}).get("shape", []))
        # Group per *individual* dtype (not the dtype-tuple) so a config's dtype is compared
        # against every other config carrying it, regardless of how dtypes are bundled.
        for dt in dtypes:
            groups.setdefault(dt, []).append((k, tuple(layouts), shape))
    offenders = []
    for dt, members in groups.items():
        # Only a genuine cross-layout comparison: the dtype must span >1 of NHWC/NCHW/NCHW_FAKE.
        layouts_seen = {lay for _, lays, _ in members for lay in lays}
        if len(layouts_seen) < 2:
            continue
        distinct = {shape for _, _, shape in members}
        if len(distinct) > 1:
            detail = "; ".join(
                f"{name}[{','.join(lays)}]={'x'.join(shape) or '?'}"
                for name, lays, shape in members
            )
            offenders.append(f"dtype {dt}: {detail}")
    if not offenders:
        return Finding(
            "BEN-SIZE",
            "bench",
            PASS,
            "Each dtype's layouts (NHWC/NCHW/NCHW_FAKE) share one input size (apples-to-apples)",
            f"{len(groups)} dtype group(s) size-consistent",
            ".agents/guidance/MAKE_OP_GUIDELINES.md",
        )
    return Finding(
        "BEN-SIZE",
        "bench",
        REC,
        "Layouts of a dtype use different input sizes -> not an apples-to-apples comparison",
        " | ".join(offenders),
        ".agents/guidance/MAKE_OP_GUIDELINES.md",
        "Give each dtype's NHWC/NCHW/NCHW_FAKE configs the SAME shape (calibrate the interleaved "
        "config to 1-2 ms; planar/fake-planar reuse that shape and may run longer).",
    )


def _update_benched_axes(tgt, sa, ia, dts):
    tgt["layout"].update(sa.get("layout", []))
    tgt["inputKind"].update(sa.get("inputKind", []))
    tgt["dtypes"].update(dts)
    # Most configs encode channels in vector dtype names (uchar3,
    # float4). HQResize and similar scalar-element benchmarks expose a
    # separate numChannels axis; that is the authoritative image
    # channel count when present.
    if "numChannels" in ia:
        tgt["channels"].update(int(value) for value in ia["numChannels"])
    else:
        for dtype in dts:
            match = re.search(r"(\d)$", dtype)
            tgt["channels"].add(int(match.group(1)) if match else 1)


def collect_benched(configs):
    """Return benched axis values overall and per tier."""

    def empty():
        return {"layout": set(), "inputKind": set(), "dtypes": set(), "channels": set()}

    res = {"all": empty(), "basic": empty(), "advanced": empty()}
    for c in configs.values():
        tier = c.get("tier")
        sa = c.get("string_axes", {})
        ia = c.get("int64_axes", {})
        dts = c.get("dtypes", [])
        targets = [res["all"]]
        if tier in ("basic", "advanced"):
            targets.append(res[tier])
        for tgt in targets:
            _update_benched_axes(tgt, sa, ia, dts)
    return res


def _basic_layout_coverage(basic_values, support_info, planar, missing):
    if not support_info.get("bench_layout_na"):
        if "NHWC" not in basic_values["layout"]:
            missing.append("interleaved NHWC")
        if planar and "NCHW" not in basic_values["layout"]:
            missing.append("planar NCHW")


def _basic_missing_coverage(basic_values, support_info):
    has_tensor = support_info.get("has_tensor")
    has_vs = support_info.get("has_vs")
    planar = support_info.get("planar")
    supported_channels = (support_info.get("limitations") or {}).get(
        "channels"
    ) or set()
    missing = []
    # RGB = a 3-channel dtype present in basic
    if (
        not support_info.get("bench_rgb_na")
        and (not supported_channels or 3 in supported_channels)
        and 3 not in basic_values["channels"]
    ):
        missing.append("RGB(3-channel dtype)")
    if has_tensor and "Tensor" not in basic_values["inputKind"]:
        missing.append("Tensor")
    if has_vs and "VarShape" not in basic_values["inputKind"]:
        missing.append("VarShape")
    _basic_layout_coverage(basic_values, support_info, planar, missing)
    return missing


def basic_floor(benched, support_info, g):
    b = benched["basic"]
    missing = _basic_missing_coverage(b, support_info)
    ok = not missing
    return Finding(
        "BEN-14",
        "bench",
        PASS if ok else GAP,
        (
            "Basic-tier minimum floor satisfied"
            if ok
            else "Basic-tier floor MISSING: " + ", ".join(missing)
        ),
        f"basic: dt={sorted(b['dtypes'])} ik={sorted(b['inputKind'])} lay={sorted(b['layout'])}",
        g,
        (
            ""
            if ok
            else "Add basic configs covering: "
            + ", ".join(missing)
            + " (RGB×Tensor×VarShape-if-applicable×NHWC×NCHW-if-applicable)."
        ),
    )


def _case_baseline_skus(case_key, bl, required_skus, missing, invalid):
    per_sku = bl.get(case_key)
    if per_sku is None:
        missing.append((case_key, "*"))
        return
    if not isinstance(per_sku, dict):
        invalid.append(
            f"{case_key}: baseline case payload must be an object keyed by SKU"
        )
        return
    for sku in required_skus:
        if sku not in per_sku:
            missing.append((case_key, sku))


def _config_baseline_completeness(config_key, config, policies, skus, missing, invalid):
    tier = config.get("tier")
    required_skus = [
        stem
        for stem in skus
        if tier not in ("basic", "advanced") or tier in policies[stem].tiers
    ]
    bl = config.get("baselines", {})
    if not isinstance(bl, dict):
        invalid.append(f"{config_key}: baselines must be an object keyed by case-key")
        return 0, 0
    try:
        if not required_skus:
            return len(expected_case_keys_for_entry(config_key, config)), 0
        required_cases = {
            sku: expected_case_keys_for_entry(config_key, config, sku=sku)
            for sku in required_skus
        }
    except BaselineError as exc:
        invalid.append(f"{config_key}: {exc}")
        return 0, 0
    for sku, cases in required_cases.items():
        for case_key in cases:
            _case_baseline_skus(case_key, bl, [sku], missing, invalid)
    return len({case for cases in required_cases.values() for case in cases}), sum(
        len(cases) for cases in required_cases.values()
    )


def baseline_completeness(operator_paths, configs, g):
    try:
        policies = load_sku_policies(REPO / "bench/config/sku_map.json", strict=True)
    except BaselineError as exc:
        return Finding(
            "BEN-7", "bench", GAP, "Invalid baseline SKU policy", str(exc), g
        )
    if not policies:
        return Finding(
            "BEN-7", "bench", MANUAL, "No SKUs in sku_map.json to check against", "", g
        )
    skus = sorted(stem for stem, policy in policies.items() if policy.required)
    missing = []
    invalid = []
    total_cases = 0
    total_entries = 0
    for k, c in configs.items():
        case_count, entry_count = _config_baseline_completeness(
            k, c, policies, skus, missing, invalid
        )
        total_cases += case_count
        total_entries += entry_count
    if not missing and not invalid:
        return Finding(
            "BEN-7",
            "bench",
            PASS,
            f"Baselines complete for all {total_cases} case-keys ({total_entries} required case/SKU entries)",
            f"SKUs={skus}",
            g,
        )
    if invalid:
        sample = "; ".join(invalid[:4])
        return Finding(
            "BEN-7",
            "bench",
            GAP,
            f"Baseline completeness could not expand {len(invalid)} config(s)",
            f"e.g. {sample}",
            g,
            "Fix malformed benchmark axes before regenerating baselines.",
        )
    sample = "; ".join(f"{ck}→{s}" for ck, s in missing[:4])
    return Finding(
        "BEN-7",
        "bench",
        GAP,
        f"Baselines incomplete: {len(missing)} missing case/SKU entries",
        f"e.g. {sample}",
        g,
        "If a declared case is unsupported, remove it from the config axes; otherwise "
        "regenerate via MR baseline-regen CI for operator '%s', then follow "
        "bench/README.md 'Import, Validate, and Recheck' — never fabricate."
        % operator_paths.op,
    )


def rowcount_consistency(operator_paths, cfg, g):
    configs = cfg["configs"]
    basic_rows = sum(
        rows_for_entry(c) for c in configs.values() if c.get("tier") == "basic"
    )
    adv_rows = sum(
        rows_for_entry(c) for c in configs.values() if c.get("tier") == "advanced"
    )
    test = read(REPO / "bench/tests/test_run_bench_config_key.py") or ""
    # look for an explicit per-op expected count if present
    m = re.search(rf'["\']{operator_paths.op}["\']\s*:\s*(\d+)', test)
    if m:
        exp = int(m.group(1))
        ok = exp in (basic_rows, basic_rows + adv_rows)
        return Finding(
            "BEN-8",
            "bench",
            PASS if ok else GAP,
            (
                "Row-count matches test_run_bench_config_key.py"
                if ok
                else f"Row-count mismatch: computed basic={basic_rows} (adv={adv_rows}) vs test {exp}"
            ),
            f"computed basic_rows={basic_rows} advanced_rows={adv_rows}",
            g,
            (
                ""
                if ok
                else "Recompute and update the per-op/global counts in test_run_bench_config_key.py."
            ),
        )
    return Finding(
        "BEN-8",
        "bench",
        MANUAL,
        f"No per-op count in test; computed basic={basic_rows} adv={adv_rows}; verify global asserts",
        "bench/tests/test_run_bench_config_key.py",
        g,
        "Ensure the global basic/advanced key+row asserts include this operator's rows.",
    )


def _coverage_axis_stat(benched, axis, supported, key):
    basic_values, advanced_values = benched["basic"][key], benched["advanced"][key]
    lines = []
    for value in (
        sorted(map(str, supported))
        if supported
        else sorted(map(str, benched["all"][key]))
    ):
        if value in map(str, basic_values):
            where = "basic"
        elif value in map(str, advanced_values):
            where = "advanced"
        else:
            where = "none"
        lines.append(f"{value}:{where}")
    return f"{axis}: " + ", ".join(lines) if lines else f"{axis}: (none)"


def _unbenched_layout_values(benched, lim, support_info):
    unbenched = []
    if not support_info.get("bench_layout_na"):
        for value in lim.get("layouts") or set():
            if value not in benched["all"]["layout"] and value not in ("HWC", "CHW"):
                unbenched.append("layout=" + value)
    return unbenched


def coverage_analysis(operator_paths, benched, support_info, g):
    out = []
    lim = support_info.get("limitations") or {}
    input_kinds = set()
    if support_info.get("has_tensor"):
        input_kinds.add("Tensor")
    if support_info.get("has_vs"):
        input_kinds.add("VarShape")
    if "TensorBatch" in benched["all"]["inputKind"]:
        input_kinds.add("TensorBatch")

    # BEN-13 statistics (per-axis, per-tier)
    layout_stats = (
        "layout: N-A (non-image/layout-defining benchmark)"
        if support_info.get("bench_layout_na")
        else _coverage_axis_stat(benched, "layout", lim.get("layouts"), "layout")
    )
    stats = [
        layout_stats,
        _coverage_axis_stat(
            benched,
            "inputKind",
            input_kinds,
            "inputKind",
        ),
        # bench dtype names (uchar3/float3...) don't match canonical Limitations tokens
        # (u8/f32...), so report the actually-benched dtype names by tier instead.
        _coverage_axis_stat(benched, "dtypes(benched)", None, "dtypes"),
        _coverage_axis_stat(benched, "channels", lim.get("channels"), "channels"),
    ]
    out.append(
        Finding(
            "BEN-13",
            "bench",
            REC,
            "Coverage statistics (per-axis × tier)",
            " | ".join(stats),
            g,
        )
    )
    # BEN-15/16 recommendations vs curated per-op basic-expected list
    _, _, basic_expected, _, _ = load_curated()
    rec = basic_expected.get(operator_paths.op)
    if rec:
        out.append(
            Finding(
                "BEN-15",
                "bench",
                REC,
                "Tiering check vs curated basic-expected list",
                f"expected in basic: {rec}",
                g,
                "Ensure listed combos are in basic; rest in advanced.",
            )
        )
    else:
        out.append(
            Finding(
                "BEN-15",
                "bench",
                REC,
                "No curated basic-expected list for this op (floor BEN-14 applies)",
                "advisory; add deterministic tool data or operator-local evidence "
                "if a stronger expectation is needed",
                g,
            )
        )
    # advisory: any supported layout/dtype entirely unbenched
    unbenched = _unbenched_layout_values(benched, lim, support_info)
    if unbenched:
        out.append(
            Finding(
                "BEN-16",
                "bench",
                REC,
                "Unbenched supported axis values (advisory)",
                ", ".join(unbenched),
                g,
                "Consider adding to advanced (or basic if popular).",
            )
        )
    return out


# ============================================================================== DOCS domain
def _autofunction_doc_findings(operator_paths, guidance):
    out = []
    ops = read(REPO / "docs/sphinx/modules/python/operators.rst") or ""
    fn = grep(
        rf"cvcuda-autofunction::\s*cvcuda\.{re.escape(operator_paths.pyname)}\b", ops
    )
    into = grep(
        rf"cvcuda-autofunction::\s*cvcuda\.{re.escape(operator_paths.pyname)}_into\b",
        ops,
    )
    ok = fn and into
    out.append(
        Finding(
            "DOC-2",
            "docs",
            PASS if ok else GAP,
            (
                "Python autofunction directives (fn + _into)"
                if ok
                else "autofunction directive(s) missing"
            ),
            f"fn={'yes' if fn else 'no'} _into={'yes' if into else 'no'}",
            guidance,
            (
                ""
                if ok
                else f"Add cvcuda-autofunction:: cvcuda.{operator_paths.pyname}{{,_into}} to operators.rst."
            ),
        )
    )
    return out


def _spdx_doc_findings(
    operator_paths,
):
    out = []
    spdx_missing = []
    for file_path in [
        operator_paths.header,
        operator_paths.hpp,
        operator_paths.pybind,
        operator_paths.test_cpp,
        operator_paths.test_py,
        operator_paths.bench_cpp,
        operator_paths.bench_py,
    ]:
        if file_path.suffix == ".json":
            continue
        txt = read(file_path)
        if txt is not None and "SPDX-License-Identifier" not in txt[:600]:
            spdx_missing.append(rel(file_path))
    out.append(
        Finding(
            "DOC-7",
            "docs",
            PASS if not spdx_missing else GAP,
            (
                "SPDX headers present on the op's files"
                if not spdx_missing
                else "SPDX header missing in: " + ", ".join(spdx_missing[:4])
            ),
            (
                "all checked files carry SPDX"
                if not spdx_missing
                else ", ".join(spdx_missing)
            ),
            "AGENTS.md",
            (
                ""
                if not spdx_missing
                else "Add the SPDX 2026 header to the listed file(s)."
            ),
        )
    )
    return out


def check_docs(operator_paths: OpPaths):
    out = []
    g = ".agents/guidance/REVIEW_OP_GUIDELINES.md#docs / make_operator.rst / AGENTS.md"

    oplist = read(REPO / "docs/sphinx/operator_list.rst") or ""
    row = grep(rf":py:func:`cvcuda\.{re.escape(operator_paths.pyname)}`", oplist)
    out.append(
        Finding(
            "DOC-1",
            "docs",
            PASS if row else GAP,
            "operator_list.rst row present" if row else "operator_list.rst row MISSING",
            first_evidence(REPO / "docs/sphinx/operator_list.rst", row)
            or f"no :py:func:`cvcuda.{operator_paths.pyname}` row",
            g,
            (
                ""
                if row
                else f"Add a row for cvcuda.{operator_paths.pyname} to operator_list.rst."
            ),
        )
    )

    out.extend(_autofunction_doc_findings(operator_paths, g))

    out.append(
        Finding(
            "DOC-3",
            "docs",
            MANUAL,
            "Confirm the operator appears in the C++ API reference",
            "check docs/sphinx C++ API listing / doxygen",
            g,
        )
    )

    # DOC-4 limitations-vs-code (cross-domain) — diff declared vs (enforced/tested) is partly in SUP-9/TST-5
    out.append(
        Finding(
            "DOC-4",
            "docs",
            MANUAL,
            "Limitations table vs code/tests consistency (cross-domain diff)",
            "compare SUP-6/7/8 declared vs SUP-9 enforced vs TST-5 tested",
            g,
            "Reconcile the Limitations table with the actual guards/tests.",
        )
    )

    pytext = read(operator_paths.pybind) or ""
    doc = grep(r'R"pbdoc|pbdoc\(|"""|Args:|Returns:', pytext)
    out.append(
        Finding(
            "DOC-5",
            "docs",
            PASS if doc else GAP,
            "Python binding docstrings present" if doc else "Python docstrings missing",
            first_evidence(operator_paths.pybind, doc) or rel(operator_paths.pybind),
            g,
            (
                ""
                if doc
                else "Add pbdoc docstrings (args/returns/layouts) for the op + _into."
            ),
        )
    )

    out.append(
        Finding(
            "DOC-6",
            "docs",
            MANUAL,
            "Doxygen param docs explain 'why' + match code",
            f"inspect {rel(operator_paths.header)}",
            g,
        )
    )

    # DOC-7 SPDX on the op's files (skip .json — JSON cannot carry comment headers)
    out.extend(
        _spdx_doc_findings(
            operator_paths,
        )
    )
    return out


# ================================================================================= driver
def run(operator_paths: OpPaths, domains, curated):
    findings = []
    sup, support_info = check_support(operator_paths, curated)
    if "support" in domains:
        findings += sup
    if "test" in domains:
        findings += check_test(operator_paths, support_info)
    if "bench" in domains:
        findings += check_bench(operator_paths, support_info)
    if "docs" in domains:
        findings += check_docs(operator_paths)
    return findings


def render_md(operator_paths, findings, domains):
    lines = [
        f"# review-op: {operator_paths.Op}  (op={operator_paths.op}, py=cvcuda.{operator_paths.pyname})",
        "",
    ]
    counts = {}
    for dom in domains:
        df = [f for f in findings if f.domain == dom]
        if not df:
            continue
        lines.append(f"## {dom}")
        for f in df:
            counts[f.status] = counts.get(f.status, 0) + 1
            lines.extend(render_finding(f, (GAP,)))
        gaps = sum(1 for f in df if f.status == GAP)
        man = sum(1 for f in df if f.status == MANUAL)
        if gaps == 0 and man == 0:
            verdict = "PASS"
        elif gaps:
            verdict = "GAPS"
        else:
            verdict = "NEEDS-REVIEW"
        lines.append(f"  → **{dom} verdict: {verdict}** ({gaps} GAP, {man} MANUAL)")
        lines.append("")
    total_gap = counts.get(GAP, 0)
    total_man = counts.get(MANUAL, 0)
    if total_gap == 0 and total_man == 0:
        overall = "PASS"
    elif total_gap:
        overall = "GAPS"
    else:
        overall = "NEEDS-REVIEW"
    lines.append("## verdict")
    lines.append(
        f"**{overall}** — " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
    )
    lines.append("")
    lines.append("Completion = a re-run shows zero GAP and zero unresolved MANUAL.")
    return "\n".join(lines)


def render_json(operator_paths, findings, domains):
    counts = {}
    for f in findings:
        counts[f.status] = counts.get(f.status, 0) + 1
    return json.dumps(
        {
            "operator": operator_paths.Op,
            "op": operator_paths.op,
            "pyname": operator_paths.pyname,
            "domains": list(domains),
            "findings": [vars(f) for f in findings],
            "counts": counts,
            "exit_gap": counts.get(GAP, 0),
        },
        indent=2,
        sort_keys=True,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Deterministic per-operator review checker (CV-CUDA)."
    )
    ap.add_argument("operator", help="Operator name (PascalCase, e.g. CenterCrop)")
    ap.add_argument(
        "--domain", default="all", help="support|test|bench|docs|all (comma-separated)"
    )
    ap.add_argument("--format", default="md", choices=["md", "json"])
    ap.add_argument(
        "--out", default=None, help="write the report to this path as well as stdout"
    )
    ap.add_argument(
        "--run",
        action="store_true",
        help="attempt run-dependent bench checks (needs a built GPU env)",
    )
    ap.add_argument(
        "--fix",
        action="store_true",
        help="(wrapper-level) emphasize fix actions; the checker stays read-only",
    )
    args = ap.parse_args(argv)

    domains = (
        DOMAINS
        if args.domain == "all"
        else tuple(d.strip() for d in args.domain.split(",") if d.strip() in DOMAINS)
    )
    if not domains:
        ap.error("no valid --domain selected (choose from support,test,bench,docs,all)")

    if args.fix:
        print(
            "note: review_op.py is read-only; --fix is applied by the /review-op "
            "wrapper/agent per .agents/guidance/REVIEW_OP_GUIDELINES.md (see each GAP's 'fix' field).",
            file=sys.stderr,
        )

    P = resolve_op(args.operator)
    curated = load_curated()
    findings = run(P, domains, curated)

    report = (
        render_md(P, findings, domains)
        if args.format == "md"
        else render_json(P, findings, domains)
    )
    print(report)
    if args.out:
        Path(args.out).write_text(report + "\n", encoding="utf-8")

    return 1 if any(f.status == GAP for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
