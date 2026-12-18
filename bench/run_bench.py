#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2023-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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

"""Run selected CV-CUDA C++ and Python benchmarks and aggregate their results.

Results are written as a combined CSV by default. JSON output can be consumed
by the baseline comparison and update commands.
"""

import os
import re
import sys
import time
import argparse
import atexit
import json
import difflib
import subprocess
import threading
import pandas as pd
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional, Tuple
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from _internal.warmup import WARMUP_CAP_ENV, parse_warmup_cap

from _internal.axes import format_axis_name, format_axis_value
from _internal.baselines import (
    DEFAULT_CONFIG_DIR,
    BaselineError,
    DEVICE_NAME_COLUMN,
    MissingClockProfileError,
    SUPPORTED_CUDA_MAJORS,
    baseline_payload_from_dataframe,
    build_baseline_document,
    load_config_index,
    load_sku_map,
    required_clock_for_profile,
    resolve_sku_from_metadata,
    sku_map_gpu_names,
)
from _internal.quality import (
    BenchmarkQualityCriteria,
    DEFAULT_BENCHMARK_QUALITY,
    exceeds_limit,
)

FORMAT_CSV_NOHEADER_TEXT = "--format=csv,noheader"
FORMAT_CSV_NOHEADER_NOUNITS_TEXT = "--format=csv,noheader,nounits"
NOISE_TEXT = "Noise.1"
DEVICE_NAME_TEXT = "Device Name"
POWER_CAP_W_TEXT = "Power Cap (W)"
LOCKED_SM_CLOCK_MHZ_TEXT = "Locked SM Clock (MHz)"
VBIOS_VERSION_TEXT = "vBIOS Version"
GPU_NOISE_TEXT = "GPU Noise (%)"
GPU_NOISE_TIME_TEXT = "GPU Noise (µs)"
GPU_TIME_TEXT = "GPU Time (µs)"
CPU_NOISE_TEXT = "CPU Noise (%)"
CPU_NOISE_TIME_TEXT = "CPU Noise (µs)"
CPU_TIME_TEXT = "CPU Time (µs)"
PY_OVERHEAD_PERCENT_TEXT = "Py overhead (%)"
PY_OVERHEAD_TIME_TEXT = "Py overhead (µs)"

# =============================================================================
# GPU CLOCK CONTROL — lock SM clocks during the run + log live clocks
# =============================================================================
#
# Nodes with the same SHA and SKU have shown 40–75% timing spread when some
# GPUs did not boost. Baseline-backed runs therefore request the exact clock in
# sku_map.json and run a loaded device check immediately before every timed
# state. This pre-state gate does not sample the timed operator itself. Clock
# requests need CAP_SYS_ADMIN or root; local runs remain best-effort when that
# privilege is unavailable. A background sampler preserves clock, power, and
# temperature diagnostics for later triage.

# Unmapped/best-effort runs prefer the shared A100/H100 PCIe base clock, then
# lower H100 PCIe bins observed in the CI pool.

_CLOCK_LOCK_PREFERRED_MHZ = [
    int(x)
    for x in os.environ.get("BENCH_LOCK_SM_CLOCK_MHZ", "1005,1095,900,750").split(",")
    if x.strip()
]
_CLOCK_SAMPLE_INTERVAL_S = float(os.environ.get("BENCH_CLOCK_SAMPLE_INTERVAL_S", "0.5"))
_CLOCK_LOG_PATH = os.environ.get("BENCH_CLOCK_LOG", "")  # set after parse_args
_CLOCK_VERIFY_MAX_ATTEMPTS = 3
_CLOCK_RESET_ATTEMPTS = 3
_CLOCK_INELIGIBLE_EXIT_CODE = 3
_SM_CLOCK_VERIFIED_PREFIX = "SM clock verified:"
_SM_CLOCK_MISMATCH_PREFIX = "SM clock mismatch:"
_SM_CLOCK_VERIFICATION_ERROR_PREFIX = "SM clock verification error:"
_SM_CLOCK_DEVICE_ERROR_PREFIX = "SM clock device error:"

_CLOCK_LOCK_OK = "ok"
_CLOCK_LOCK_NO_TARGET = "no_target"
_CLOCK_LOCK_QUERY_FAILED = "query_failed"
_CLOCK_LOCK_REQUEST_FAILED = "request_failed"
_CLOCK_LOCK_RESET_FAILED = "reset_failed"

_CLOCK_OUTCOME_SUCCESS = "success"
_CLOCK_OUTCOME_VERIFIED = "verified"
_CLOCK_OUTCOME_MISSING_ACK = "missing_ack"
_CLOCK_OUTCOME_MISMATCH = "mismatch"
_CLOCK_OUTCOME_PROBE_ERROR = "probe_error"
_CLOCK_OUTCOME_DEVICE_ERROR = "device_error"
_CLOCK_OUTCOME_FAILURE = "failure"

_clock_lock_request_accepted = False
_clock_lock_applied_mhz: Optional[int] = None
_clock_lock_required_mhz: Optional[int] = None
_clock_policy_gpu_name: Optional[str] = None
# Unlike the request state, successful device verification survives teardown
# so artifact metadata still describes the completed run.
_clock_lock_device_verified = False
_clock_sampler_stop = threading.Event()
_clock_sampler_thread: Optional[threading.Thread] = None


class _ClockIneligibleError(RuntimeError):
    """Raised when a node cannot apply its baseline-backed clock target."""


class _ClockRequestError(RuntimeError):
    """Raised when clock-control tooling cannot apply a requested target."""


def _first_line_with(text: str, prefix: str) -> Optional[str]:
    """Return the first stripped line starting with prefix, if any."""
    return next(
        (line.strip() for line in text.splitlines() if line.strip().startswith(prefix)),
        None,
    )


def _classify_clock_outcome(
    returncode: int, stdout: str, stderr: str, *, verification_required: bool
) -> Tuple[str, Optional[str]]:
    """Classify the benchmark child's clock-verification protocol."""
    if returncode == 0:
        if not verification_required:
            return _CLOCK_OUTCOME_SUCCESS, None
        acknowledgement = _first_line_with(
            f"{stdout}\n{stderr}", _SM_CLOCK_VERIFIED_PREFIX
        )
        if acknowledgement is None:
            return _CLOCK_OUTCOME_MISSING_ACK, None
        return _CLOCK_OUTCOME_VERIFIED, acknowledgement

    if not verification_required:
        return _CLOCK_OUTCOME_FAILURE, None
    for prefix, outcome in (
        (_SM_CLOCK_MISMATCH_PREFIX, _CLOCK_OUTCOME_MISMATCH),
        (_SM_CLOCK_DEVICE_ERROR_PREFIX, _CLOCK_OUTCOME_DEVICE_ERROR),
        (_SM_CLOCK_VERIFICATION_ERROR_PREFIX, _CLOCK_OUTCOME_PROBE_ERROR),
    ):
        detail = _first_line_with(stderr, prefix)
        if detail is not None:
            return outcome, detail
    return _CLOCK_OUTCOME_FAILURE, None


def _nvidia_smi(*args: str, timeout: float = 5.0) -> Optional[str]:
    """Run nvidia-smi with given args, return stdout or None on failure."""
    try:
        r = subprocess.run(
            ["nvidia-smi", *args], capture_output=True, text=True, timeout=timeout
        )
        return r.stdout if r.returncode == 0 else None
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return None


def _query_supported_sm_clocks_mhz() -> Optional[List[int]]:
    """Parse `nvidia-smi -q -d SUPPORTED_CLOCKS` to extract the SM (graphics)
    clock list the driver will actually accept for `-lgc`.

    Different H100 PCIe silicon variants ship with different supported lists;
    `-lgc <mhz>,<mhz>` silently clamps to the nearest value in the list and
    reports success either way, so picking a target without consulting this
    list can land at an unintended clock.  Returns None on parse failure.
    """
    out = _nvidia_smi("-q", "-d", "SUPPORTED_CLOCKS", "-i", "0", timeout=10.0)
    if not out:
        return None
    clocks: List[int] = []
    in_graphics = False
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("Graphics"):
            in_graphics = True
            try:
                val = s.split(":", 1)[1].strip().split()[0]
                clocks.append(int(val))
            except (IndexError, ValueError):
                pass
        elif s.startswith(("Memory", "SM")):
            in_graphics = False
        elif in_graphics and s.endswith("MHz"):
            try:
                clocks.append(int(s.split()[0]))
            except (IndexError, ValueError):
                pass
    return sorted(set(clocks)) if clocks else None


def _query_current_sm_clock_mhz() -> Optional[int]:
    """Sample `clocks.current.sm` once.  Returns None on failure."""
    out = _nvidia_smi(
        "--query-gpu=clocks.current.sm",
        FORMAT_CSV_NOHEADER_NOUNITS_TEXT,
        "-i",
        "0",
        timeout=5.0,
    )
    if not out:
        return None
    try:
        return int(out.strip().splitlines()[0].split()[0])
    except (IndexError, ValueError):
        return None


def _pick_lock_target(
    preferred: List[int], *, require_supported_clocks: bool = False
) -> Tuple[Optional[int], bool]:
    """Pick a preferred value that the device reports as supported.

    The driver silently clamps unsupported ``-lgc`` requests, so strict callers
    must not guess when the supported-clock query fails. Best-effort callers
    retain the historical ``preferred[0]`` fallback. The boolean reports
    whether the supported-clock query succeeded.
    """
    supported = _query_supported_sm_clocks_mhz()
    if supported is None:
        if require_supported_clocks:
            fallback = None
        elif preferred:
            fallback = preferred[0]
        else:
            fallback = None
        return fallback, False
    supported_set = set(supported)
    for target in preferred:
        if target in supported_set:
            return target, True
    return None, True


def _try_lock_sm_clock(
    preferred: List[int], *, require_supported_clocks: bool = False
) -> Tuple[str, Optional[int]]:
    """Prepare clock control, then request the first supported preferred clock.

    The sequence enables unrestricted clock changes (``-acp``), persistence
    across idle gaps (``-pm``), then the graphics-clock lock (``-lgc``).
    Each command tries ``sudo -n`` for configured CI runners before direct
    execution for capability-enabled containers; preparation is best-effort.
    Returns a reason code plus a diagnostic sample.
    """

    def _run(args):
        for prefix in (["sudo", "-n"], []):
            try:
                r = subprocess.run(
                    prefix + ["nvidia-smi"] + list(args),
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if r.returncode == 0:
                    return True, prefix
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        return False, None

    # Prep — best effort, ignore failures
    _run(["-acp", "UNRESTRICTED", "-i", "0"])
    _run(["-pm", "ENABLED", "-i", "0"])  # keep the lock across idle gaps

    target, supported_clocks_available = _pick_lock_target(
        preferred, require_supported_clocks=require_supported_clocks
    )
    if target is None:
        if not supported_clocks_available:
            print(
                "[clock-lock] WARN: could not query supported SM clocks",
                file=sys.stderr,
            )
            return _CLOCK_LOCK_QUERY_FAILED, _query_current_sm_clock_mhz()
        print(
            f"[clock-lock] WARN: no preferred clock {preferred} is in the "
            f"device's supported list; skipping lock",
            file=sys.stderr,
        )
        return _CLOCK_LOCK_NO_TARGET, _query_current_sm_clock_mhz()

    ok, prefix = _run(["-lgc", f"{target},{target}", "-i", "0"])
    if ok:
        applied = _query_current_sm_clock_mhz()
        mode = "sudo" if prefix == ["sudo", "-n"] else "unprivileged"
        print(
            f"[clock-lock] Lock request accepted for {target} MHz ({mode}); "
            f"post-lock sample: {applied} MHz",
            file=sys.stderr,
        )
        return _CLOCK_LOCK_OK, applied

    print(
        f"[clock-lock] WARN: could not request {target} MHz; "
        "benchmarks may show frequency drift",
        file=sys.stderr,
    )
    return _CLOCK_LOCK_REQUEST_FAILED, _query_current_sm_clock_mhz()


def _try_reset_sm_clock() -> bool:
    """Restore default clock policy.  Safe to call even if lock failed."""
    for _ in range(_CLOCK_RESET_ATTEMPTS):
        for prefix in (["sudo", "-n"], []):
            try:
                r = subprocess.run(
                    prefix + ["nvidia-smi", "-rgc", "-i", "0"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                if r.returncode == 0:
                    return True
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
    return False


def _reapply_required_sm_clock() -> str:
    """Reset and reapply the baseline-backed clock between process attempts."""
    global _clock_lock_request_accepted, _clock_lock_applied_mhz

    required = _clock_lock_required_mhz
    if required is None:
        return _CLOCK_LOCK_REQUEST_FAILED

    if not _try_reset_sm_clock():
        return _CLOCK_LOCK_RESET_FAILED
    status, sampled = _try_lock_sm_clock([required], require_supported_clocks=True)
    _clock_lock_request_accepted = status == _CLOCK_LOCK_OK
    _clock_lock_applied_mhz = required if _clock_lock_request_accepted else sampled
    return status


def _clock_sampler_loop(out_path: str, interval_s: float) -> None:
    """Background thread: periodically sample SM clock / power / temp.

    Writes one JSON object per sample. Robust to nvidia-smi transient
    failures (skips the sample on parse error).
    """
    fields = [
        "wall_time_s",
        "sm_clock_mhz",
        "mem_clock_mhz",
        "gpu_util_pct",
        "mem_util_pct",
        "power_w",
        "power_limit_w",
        "gpu_temp_c",
        "throttle_reasons",
    ]
    query_cols = (
        "clocks.current.sm,clocks.current.memory,utilization.gpu,utilization.memory,"
        "power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active"
    )

    t0 = time.time()
    try:
        with open(out_path, "w") as f:
            while not _clock_sampler_stop.is_set():
                out = _nvidia_smi(
                    f"--query-gpu={query_cols}",
                    FORMAT_CSV_NOHEADER_NOUNITS_TEXT,
                    "-i",
                    "0",
                    timeout=2.0,
                )
                if out:
                    line = out.strip().splitlines()[0] if out.strip() else ""
                    parts = [p.strip() for p in line.split(",")]
                    if len(parts) >= 8:
                        row = dict(zip(fields, [round(time.time() - t0, 2), *parts]))
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                _clock_sampler_stop.wait(interval_s)
    except Exception as e:
        print(f"[clock-sampler] thread error: {e}", file=sys.stderr)


def init_clock_control(
    out_dir: str,
    required_mhz: Optional[int] = None,
) -> None:
    """Lock SM clock + dump GPU fingerprint + start the live-clock sampler.
    Idempotent on cleanup.
    """
    global _clock_lock_request_accepted, _clock_lock_applied_mhz
    global _clock_sampler_thread
    global _clock_lock_required_mhz
    global _clock_lock_device_verified
    if _clock_lock_request_accepted or _clock_sampler_thread is not None:
        return  # already initialized
    _clock_lock_device_verified = False
    requested = (
        [required_mhz] if required_mhz is not None else _CLOCK_LOCK_PREFERRED_MHZ
    )
    status, sampled_mhz = _try_lock_sm_clock(
        requested, require_supported_clocks=required_mhz is not None
    )
    _clock_lock_request_accepted = status == _CLOCK_LOCK_OK
    atexit.register(shutdown_clock_control)
    _clock_lock_applied_mhz = (
        required_mhz
        if required_mhz is not None and status == _CLOCK_LOCK_OK
        else sampled_mhz
    )
    _write_gpu_fingerprint(out_dir)
    if required_mhz is not None and status != _CLOCK_LOCK_OK:
        if status == _CLOCK_LOCK_NO_TARGET:
            raise _ClockIneligibleError(
                f"required {required_mhz} MHz SM clock is not supported by this node"
            )
        if status == _CLOCK_LOCK_QUERY_FAILED:
            raise _ClockRequestError(
                f"could not query supported SM clocks for required {required_mhz} MHz"
            )
        raise _ClockRequestError(f"required {required_mhz} MHz SM clock request failed")
    _clock_lock_required_mhz = required_mhz
    log_path = _CLOCK_LOG_PATH or os.path.join(out_dir, "clock_log.jsonl")
    _clock_sampler_thread = threading.Thread(
        target=_clock_sampler_loop,
        args=(log_path, _CLOCK_SAMPLE_INTERVAL_S),
        daemon=True,
    )
    _clock_sampler_stop.clear()
    _clock_sampler_thread.start()
    print(
        f"[clock-sampler] sampling SM clock + power + temp every "
        f"{_CLOCK_SAMPLE_INTERVAL_S:.2f}s -> {log_path}",
        file=sys.stderr,
    )


def shutdown_clock_control() -> None:
    """Stop sampler thread and reset clock lock.  Safe to call multiple times."""
    global _clock_sampler_thread, _clock_lock_request_accepted
    global _clock_lock_applied_mhz
    global _clock_lock_required_mhz
    if _clock_sampler_thread is not None:
        _clock_sampler_stop.set()
        _clock_sampler_thread.join(timeout=3.0)
        _clock_sampler_thread = None
    if _clock_lock_request_accepted:
        if not _try_reset_sm_clock():
            node = os.environ.get("K8S_NODE_NAME", "unknown")
            residual = _query_current_sm_clock_mhz()
            log_warning(
                "Could not reset the SM clock during benchmark cleanup; "
                f"node={node} residual_sm_clock_mhz={residual}"
            )
        _clock_lock_request_accepted = False
    _clock_lock_applied_mhz = None
    _clock_lock_required_mhz = None


try:
    from tabulate import tabulate
except ImportError:
    tabulate = None


# =============================================================================
# SCHEMA DEFINITIONS
# =============================================================================

CONFIG_KEY_COLUMN = "config_key"


@dataclass
class ColumnDef:
    """Definition of a single column in benchmark results."""

    name: str
    category: str  # 'config', 'metric', 'derived', 'metadata'


# Single source of truth for all column definitions
SCHEMA = [
    # Configuration columns (used for grouping/matching)
    ColumnDef("Benchmark", "config"),
    ColumnDef("config_key", "config"),
    ColumnDef("Language", "config"),
    ColumnDef("InOutDataType", "config"),
    ColumnDef("shape", "config"),
    ColumnDef("outDataType", "config"),
    ColumnDef("distanceType", "config"),
    ColumnDef("inputKind", "config"),
    ColumnDef("batch", "config"),
    ColumnDef("antialias", "config"),
    ColumnDef("numBoxes", "config"),
    ColumnDef("kernelSize", "config"),
    ColumnDef("diameter", "config"),
    ColumnDef("cropMode", "config"),
    ColumnDef("flagsMode", "config"),
    ColumnDef("randomMode", "config"),
    ColumnDef("maskMode", "config"),
    ColumnDef("inpaintRadius", "config"),
    ColumnDef("ksize", "config"),
    ColumnDef("iteration", "config"),
    ColumnDef("numErase", "config"),
    ColumnDef("maxLocations", "config"),
    ColumnDef("numOctaveLayers", "config"),
    ColumnDef("matchesPerPoint", "config"),
    ColumnDef("numElem", "config"),
    ColumnDef("maxCapacity", "config"),
    ColumnDef("blockSize", "config"),
    # Metric columns (raw measurements)
    ColumnDef(GPU_TIME_TEXT, "metric"),
    ColumnDef(GPU_NOISE_TEXT, "metric"),
    ColumnDef(GPU_NOISE_TIME_TEXT, "metric"),
    ColumnDef(CPU_TIME_TEXT, "metric"),
    ColumnDef(CPU_NOISE_TEXT, "metric"),
    ColumnDef(CPU_NOISE_TIME_TEXT, "metric"),
    ColumnDef("GlobalMem BW (bytes/sec)", "metric"),
    ColumnDef("BWUtil", "metric"),
    # Derived columns (computed from metrics)
    ColumnDef(PY_OVERHEAD_PERCENT_TEXT, "derived"),
    ColumnDef(PY_OVERHEAD_TIME_TEXT, "derived"),
    ColumnDef("Status", "derived"),
    # Metadata columns (informational only)
    ColumnDef(DEVICE_NAME_TEXT, "metadata"),
    ColumnDef(POWER_CAP_W_TEXT, "metadata"),
    ColumnDef(LOCKED_SM_CLOCK_MHZ_TEXT, "metadata"),
    ColumnDef(VBIOS_VERSION_TEXT, "metadata"),
    ColumnDef("Samples", "metadata"),
    ColumnDef("tier", "metadata"),
]

# Columns that are NOT config columns (used for grouping/matching)
NON_CONFIG_COLS = frozenset(c.name for c in SCHEMA if c.category != "config") | {
    "Device",
    DEVICE_NAME_TEXT,
    "Skipped",
    "Samples",
    "Samples.1",
    "Batch GPU (sec)",
}

# Integer config columns that need normalization to Int64
# (inputKind is a string axis -- Tensor/VarShape -- so it is intentionally absent here)
INT_COLUMNS = [
    "batch",
    "antialias",
    "numBoxes",
    "kernelSize",
    "diameter",
    "ksize",
    "iteration",
    "numErase",
    "maxLocations",
    "numOctaveLayers",
    "matchesPerPoint",
    "numElem",
    "maxCapacity",
    "blockSize",
]

# C++ nvbench type names → Python numpy names
DTYPE_MAP = {
    "U8": "uint8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "F16": "float16",
    "F32": "float32",
    "F64": "float64",
}

# Column display order (priority columns first)
PRIORITY_COLUMNS = [
    "Benchmark",
    "tier",
    "config_key",
    "Language",
    GPU_TIME_TEXT,
    GPU_NOISE_TEXT,
    GPU_NOISE_TIME_TEXT,
    CPU_TIME_TEXT,
    CPU_NOISE_TEXT,
    CPU_NOISE_TIME_TEXT,
    PY_OVERHEAD_PERCENT_TEXT,
    PY_OVERHEAD_TIME_TEXT,
    "Status",
    "GlobalMem BW (bytes/sec)",
    "BWUtil",
]

# Internal nvbench scratch columns we require.
REQUIRED_SCRATCH_COLS = {
    "Benchmark",
    "BWUtil",
    "Skipped",
    "GPU Time (sec)",
    DEVICE_NAME_COLUMN,
}


def get_config_cols(df: pd.DataFrame) -> List[str]:
    """Get configuration columns present in dataframe (excludes Language)."""
    return [c for c in df.columns if c not in NON_CONFIG_COLS and c != "Language"]


_POWER_CAP_W_CACHE: Optional[int] = None
_POWER_CAP_W_QUERIED = False


def query_locked_sm_clock_mhz() -> Optional[int]:
    """Return the configured lock target, or a best-effort diagnostic sample."""
    if _clock_lock_applied_mhz is not None:
        return _clock_lock_applied_mhz
    return _query_current_sm_clock_mhz()


_VBIOS_CACHE: Optional[str] = None
_VBIOS_QUERIED = False


def query_vbios_version() -> Optional[str]:
    """Query the GPU's vBIOS version via nvidia-smi, cached per process.

    Used as an additional baseline-routing dimension because the silicon-side
    behaviour (atomic throughput, DRAM placement quirks, supported-clocks
    list) varies across H100 PCIe revisions even when Device Name + Power Cap
    + Locked SM Clock all match.  We observed 12% spread on histogrameq
    between two H100 PCIe 350W pools that locked identically to 1095 MHz.
    The vBIOS string (e.g. "96.00.51.00.00") is durable per silicon revision.
    """
    global _VBIOS_CACHE, _VBIOS_QUERIED
    if _VBIOS_QUERIED:
        return _VBIOS_CACHE
    _VBIOS_QUERIED = True
    out = _nvidia_smi(
        "--query-gpu=vbios_version",
        FORMAT_CSV_NOHEADER_TEXT,
        "-i",
        "0",
        timeout=5.0,
    )
    if not out:
        return None
    val = out.strip().splitlines()[0].strip() if out.strip() else None
    _VBIOS_CACHE = val or None
    return _VBIOS_CACHE


def _write_gpu_fingerprint(out_dir: str) -> None:
    """Dump a richer hardware fingerprint alongside clock_log.jsonl.

    Captures vBIOS, UUID, product name/brand, the full `clocks.gr.supported`
    list, and the K8s `spec.nodeName` (per-build ephemeral name; the
    stable physical hostname lives in the node's `kubernetes.io/hostname`
    label, which the pod's default ServiceAccount can't read — physical
    host identification is done out-of-band).  Every
    signal we have for distinguishing silicon variants in a multi-host
    K8s pool.  Purely diagnostic; routing keys do not consume these
    fields.
    """
    path = os.path.join(out_dir, "gpu_fingerprint.txt")
    queries = [
        ("vbios_version", "--query-gpu=vbios_version"),
        ("uuid", "--query-gpu=uuid"),
        ("name", "--query-gpu=name"),
        ("driver_version", "--query-gpu=driver_version"),
        ("memory.total", "--query-gpu=memory.total"),
        ("compute_cap", "--query-gpu=compute_cap"),
    ]
    try:
        with open(path, "w") as f:
            for label, q in queries:
                out = _nvidia_smi(q, FORMAT_CSV_NOHEADER_TEXT, "-i", "0", timeout=5.0)
                f.write(f"{label}: {(out or '').strip()}\n")
            supported = _query_supported_sm_clocks_mhz() or []
            f.write(f"clocks.gr.supported: {supported}\n")
            # Read K8S_NODE_NAME (not NODE_NAME) — the CI orchestrator
            # reserves NODE_NAME and overwrites the pod-level Downward API
            # var of that name with its own agent name (= the pod name).
            # K8S_NODE_NAME is the Downward API spec.nodeName value the K8s
            # scheduler placed the pod on.  That is the ephemeral
            # agent-shaped name, not the underlying physical host; the
            # stable physical hostname is in the node's
            # `kubernetes.io/hostname` label, readable only via the K8s API
            # (which the pod is not authorized for), so it is looked up
            # out-of-band.
            f.write(f"k8s_node_name: {os.environ.get('K8S_NODE_NAME', '')}\n")
    except OSError as e:
        print(f"[gpu-fingerprint] failed to write {path}: {e}", file=sys.stderr)


def query_power_cap_w() -> Optional[int]:
    """Query the GPU's max power cap (W) via nvidia-smi, cached per process.

    Used to key per-(SKU, power-cap) baselines: the same Device Name can
    appear at different TDP configurations (e.g. H100 PCIe at 350W vs 310W),
    and they perform meaningfully differently.
    """
    global _POWER_CAP_W_CACHE, _POWER_CAP_W_QUERIED
    if _POWER_CAP_W_QUERIED:
        return _POWER_CAP_W_CACHE
    _POWER_CAP_W_QUERIED = True
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=power.max_limit",
                FORMAT_CSV_NOHEADER_NOUNITS_TEXT,
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        first_line = out.strip().splitlines()[0]
        _POWER_CAP_W_CACHE = int(round(float(first_line)))
    except (subprocess.SubprocessError, ValueError, IndexError, FileNotFoundError):
        _POWER_CAP_W_CACHE = None
    return _POWER_CAP_W_CACHE


# =============================================================================
# DISPLAY UTILITIES
# =============================================================================


class Colors:
    """ANSI color codes for terminal output."""

    RESET = "\033[0m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    CYAN = "\033[96m"
    GRAY = "\033[90m"
    BOLD = "\033[1m"

    @staticmethod
    def disable():
        """Disable all colors."""
        Colors.RESET = ""
        Colors.GREEN = ""
        Colors.RED = ""
        Colors.YELLOW = ""
        Colors.CYAN = ""
        Colors.GRAY = ""
        Colors.BOLD = ""


# Symbols
SUCCESS = "✓"
ERROR = "✗"
WARNING = "⚠"
INFO = "→"

# Global output control
VERBOSE = False
QUIET = False


def log_info(msg: str):
    if not QUIET:
        print(f"{Colors.GRAY}{INFO}{Colors.RESET} {msg}")


def log_success(msg: str):
    if not QUIET:
        print(f"{Colors.GREEN}{SUCCESS}{Colors.RESET} {msg}")


def log_warning(msg: str):
    print(f"{Colors.YELLOW}{WARNING}{Colors.RESET} {msg}")


def log_error(msg: str):
    print(f"{Colors.RED}{ERROR}{Colors.RESET} {msg}")


def print_table(rows: List[List[str]], headers: List[str]):
    """Print table using tabulate or fallback to simple formatting."""
    if tabulate:
        print(tabulate(rows, headers=headers, tablefmt="pipe"))
    else:
        print("| " + " | ".join(headers) + " |")
        print("|" + "|".join(["-" * (len(h) + 2) for h in headers]) + "|")
        for row in rows:
            print("| " + " | ".join(str(v) for v in row) + " |")


# =============================================================================
# VALIDATION
# =============================================================================


@dataclass
class ValidationError:
    """A single validation error."""

    error_type: str  # 'high_noise', 'missing_cpp', 'missing_python', 'perf_diff'
    config: str
    details: dict = field(default_factory=dict)


@dataclass
class ValidationResult:
    """Result of all validation checks."""

    noise_errors: List[ValidationError] = field(default_factory=list)
    # Excluded from has_errors/total_errors: an advisory row must not fail the run.
    noise_warnings: List[ValidationError] = field(default_factory=list)
    config_errors: List[ValidationError] = field(default_factory=list)
    perf_errors: List[ValidationError] = field(default_factory=list)

    @property
    def has_errors(self) -> bool:
        return bool(self.noise_errors or self.config_errors or self.perf_errors)

    @property
    def total_errors(self) -> int:
        return len(self.noise_errors) + len(self.config_errors) + len(self.perf_errors)


# =============================================================================
# RESULTS PROCESSOR
# =============================================================================


def _set_pair_parity(processor, df, processed_indices, indices, measurements):
    cpp_idx, py_idx = indices
    cpp_time, py_time, cpp_noise, py_noise = measurements
    overhead_pct = (py_time / cpp_time - 1.0) * 100
    overhead_us = py_time - cpp_time

    # Set overhead on both rows
    for idx in [cpp_idx, py_idx]:
        df.at[idx, PY_OVERHEAD_PERCENT_TEXT] = overhead_pct
        df.at[idx, PY_OVERHEAD_TIME_TEXT] = overhead_us

    # Compute combined status for paired rows
    fail_reasons = []
    if processor.quality.noise_exceeds_limit(cpp_noise):
        fail_reasons.append(f"C++ noise {cpp_noise:.1f}%")
    if processor.quality.noise_exceeds_limit(py_noise):
        fail_reasons.append(f"Py noise {py_noise:.1f}%")
    if processor.quality.relative_parity_exceeds_limit(overhead_pct):
        fail_reasons.append(f"parity {overhead_pct:+.1f}%")
    # Absolute parity floor — catches large path
    # divergences on long kernels that the relative
    # gate would miss.
    if processor.quality.absolute_parity_exceeds_limit(overhead_us):
        fail_reasons.append(f"parity {overhead_us:+.0f}us")

    status = f"FAIL ({', '.join(fail_reasons)})" if fail_reasons else "PASS"
    df.at[cpp_idx, "Status"] = status
    df.at[py_idx, "Status"] = status
    processed_indices.update([cpp_idx, py_idx])


def _compute_group_parity(processor, df, group, processed_indices):
    cpp_rows = group[group["Language"] == "cpp"]
    py_rows = group[group["Language"] == "python"]

    if len(cpp_rows) == 0 or len(py_rows) == 0:
        return
    cpp_idx, py_idx = cpp_rows.index[0], py_rows.index[0]
    cpp_time = df.at[cpp_idx, GPU_TIME_TEXT]
    py_time = df.at[py_idx, GPU_TIME_TEXT]
    cpp_noise = df.at[cpp_idx, GPU_NOISE_TEXT]
    py_noise = df.at[py_idx, GPU_NOISE_TEXT]

    # Check for missing/invalid timing data
    cpp_time_valid = pd.notna(cpp_time) and cpp_time > 0
    py_time_valid = pd.notna(py_time) and py_time > 0

    if not cpp_time_valid or not py_time_valid:
        # Mark as FAIL if timing data is missing
        fail_msg = "FAIL (missing timing data:"
        if not cpp_time_valid:
            fail_msg += " C++"
        if not py_time_valid:
            fail_msg += " Python"
        fail_msg += ")"
        df.at[cpp_idx, "Status"] = fail_msg
        df.at[py_idx, "Status"] = fail_msg
        processed_indices.update([cpp_idx, py_idx])
    elif cpp_time_valid and py_time_valid:
        _set_pair_parity(
            processor,
            df,
            processed_indices,
            (cpp_idx, py_idx),
            (cpp_time, py_time, cpp_noise, py_noise),
        )


def _compute_paired_status(processor, df, processed_indices):
    config_cols = get_config_cols(df)
    if config_cols:
        for _, group in df.groupby(config_cols, dropna=False):
            _compute_group_parity(processor, df, group, processed_indices)


def _compute_unpaired_status(processor, df, processed_indices, compute_parity):
    for idx in df.index:
        if idx not in processed_indices:
            gpu_time = df.at[idx, GPU_TIME_TEXT]
            noise = df.at[idx, GPU_NOISE_TEXT]
            lang = df.at[idx, "Language"]

            # Check for missing timing data in THIS row
            if pd.isna(gpu_time) or gpu_time <= 0:
                df.at[idx, "Status"] = f"FAIL (missing {lang} timing)"
            # In parity mode, unpaired rows mean the counterpart is missing
            elif compute_parity:
                other = "C++" if lang == "python" else "Python"
                df.at[idx, "Status"] = f"FAIL (missing {other})"
            elif pd.notna(noise) and processor.quality.noise_exceeds_limit(noise):
                df.at[idx, "Status"] = f"FAIL (noise {noise:.1f}%)"


class ResultsProcessor:
    """Processes benchmark results through a clean transform pipeline."""

    def __init__(
        self,
        max_noise_pct: float,
        max_perf_diff_pct: float,
        max_perf_diff_us: float,
        noise_scope: Optional[set] = None,
    ):
        # None means every operator answers for its own noise, which is the
        # behaviour of a run that was not told what the change under test is.
        self.noise_scope = noise_scope
        self.quality = BenchmarkQualityCriteria(
            max_noise_pct=max_noise_pct,
            max_perf_diff_pct=max_perf_diff_pct,
            max_perf_diff_us=max_perf_diff_us,
        )
        self.max_noise_pct = self.quality.max_noise_pct
        self.max_perf_diff_pct = self.quality.max_perf_diff_pct
        # Absolute Py-overhead floor. The relative gate alone misses anomalies
        # on long kernels; those are typically real path divergences (different
        # kernel selection, different launch params, or bench harness mismatch).
        self.max_perf_diff_us = self.quality.max_perf_diff_us

    def process(
        self, dfs: List[pd.DataFrame], compute_parity: bool = True
    ) -> pd.DataFrame:
        """Run full transform pipeline on list of result dataframes."""
        if not dfs:
            return pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)
        df = self._normalize_dtypes(df)
        df = self._compute_noise_absolute(df)
        df = self._compute_status_and_parity(df, compute_parity)
        df = self._sort_results(df)
        df = self._reorder_columns(df)
        return df

    def _normalize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Normalize C++ dtype names to Python names."""
        if "InOutDataType" in df.columns:
            df["InOutDataType"] = df["InOutDataType"].replace(DTYPE_MAP)
        return df

    def _compute_noise_absolute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute absolute noise values in microseconds."""
        if GPU_NOISE_TEXT in df.columns and GPU_TIME_TEXT in df.columns:
            df[GPU_NOISE_TIME_TEXT] = (
                df[GPU_TIME_TEXT] * df[GPU_NOISE_TEXT] / 100
            ).round(2)
        if CPU_NOISE_TEXT in df.columns and CPU_TIME_TEXT in df.columns:
            df[CPU_NOISE_TIME_TEXT] = (
                df[CPU_TIME_TEXT] * df[CPU_NOISE_TEXT] / 100
            ).round(2)
        return df

    def _compute_status_and_parity(
        self, df: pd.DataFrame, compute_parity: bool
    ) -> pd.DataFrame:
        """Compute status for all rows, and parity metrics for paired configs.

        For unpaired rows (or when compute_parity=False): status based on noise only.
        For paired rows: status includes noise and parity checks.
        """
        # Initialize status and parity columns
        df["Status"] = "PASS"
        df[PY_OVERHEAD_PERCENT_TEXT] = pd.NA
        df[PY_OVERHEAD_TIME_TEXT] = pd.NA

        # Track which rows have been processed (for paired configs)
        processed_indices = set()

        if compute_parity:
            _compute_paired_status(self, df, processed_indices)

        # Set status for unpaired rows based on noise and missing data
        _compute_unpaired_status(self, df, processed_indices, compute_parity)

        return df

    def _sort_results(self, df: pd.DataFrame) -> pd.DataFrame:
        """Sort to interleave C++ and Python entries for easy comparison."""
        config_cols = get_config_cols(df)
        sort_cols = [c for c in config_cols + ["Language"] if c in df.columns]
        return df.sort_values(by=sort_cols, ignore_index=True) if sort_cols else df

    def _reorder_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Reorder columns: priority first, then remaining."""
        all_cols = df.columns.tolist()
        ordered = [c for c in PRIORITY_COLUMNS if c in all_cols]
        ordered += [c for c in all_cols if c not in ordered]
        return df[ordered]

    def finalize_for_output(self, df: pd.DataFrame) -> pd.DataFrame:
        """Final cleanup for CSV output and display summaries."""
        # Drop Device index column if present
        if "Device" in df.columns:
            df = df.drop(columns=["Device"])

        # Round numeric columns
        round_2 = [
            GPU_TIME_TEXT,
            CPU_TIME_TEXT,
            GPU_NOISE_TEXT,
            CPU_NOISE_TEXT,
            GPU_NOISE_TIME_TEXT,
            CPU_NOISE_TIME_TEXT,
            PY_OVERHEAD_PERCENT_TEXT,
            PY_OVERHEAD_TIME_TEXT,
        ]
        for col in round_2:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").round(2)
        if "BWUtil" in df.columns:
            df["BWUtil"] = pd.to_numeric(df["BWUtil"], errors="coerce").round(4)

        return df

    # -------------------------------------------------------------------------
    # Validation methods
    # -------------------------------------------------------------------------

    def validate(self, df: pd.DataFrame, check_parity: bool = True) -> ValidationResult:
        """Run all validations and return structured result."""
        result = ValidationResult()
        result.noise_errors, result.noise_warnings = self._check_noise(df)
        if check_parity:
            result.config_errors = self._check_config_parity(df)
            result.perf_errors = self._check_perf_parity(df)
        return result

    def _build_config_str(self, row: pd.Series) -> str:
        """Build human-readable config string from row."""
        parts = [row.get("Benchmark", "unknown")]
        for col in ["InOutDataType", "shape", "inputKind"]:
            if col in row and pd.notna(row[col]):
                parts.append(
                    f"{format_axis_name(col)}={format_axis_value(col, row[col])}"
                )
        return ", ".join(parts)

    def _check_noise(
        self, df: pd.DataFrame
    ) -> Tuple[List[ValidationError], List[ValidationError]]:
        """Split excessive-noise rows into blocking errors and warnings.

        Noise is a property of the measurement, not of the change under test. An
        author cannot steady an operator their MR never touches, so outside the
        scope the run is answering for, an unstable row is reported and not
        blocking. Regression and parity checks stay blocking everywhere: those
        do say something about the change.
        """

        errors: List[ValidationError] = []
        warnings: List[ValidationError] = []
        for _, row in df.iterrows():
            noise = row.get(GPU_NOISE_TEXT, 0.0)
            if not self.quality.noise_exceeds_limit(noise):
                continue
            lang = row.get("Language", "unknown")
            config = f"{self._build_config_str(row)} ({lang})"
            error = ValidationError(
                "high_noise",
                config,
                {"stddev": noise, "threshold": self.max_noise_pct},
            )
            operator = str(row.get("Benchmark", "")).casefold()
            if self.noise_scope is not None and operator not in self.noise_scope:
                warnings.append(error)
            else:
                errors.append(error)
        return errors, warnings

    def _check_config_parity(self, df: pd.DataFrame) -> List[ValidationError]:
        """Check that each C++ config has a matching Python config."""
        errors = []
        config_cols = get_config_cols(df)
        if not config_cols:
            return errors

        for _, group in df.groupby(config_cols, dropna=False):
            cpp_rows = group[group["Language"] == "cpp"]
            py_rows = group[group["Language"] == "python"]
            row = cpp_rows.iloc[0] if len(cpp_rows) > 0 else py_rows.iloc[0]
            config = self._build_config_str(row)

            if len(cpp_rows) == 0:
                errors.append(ValidationError("missing_cpp", config))
            elif len(py_rows) == 0:
                errors.append(ValidationError("missing_python", config))
        return errors

    def _check_perf_parity(self, df: pd.DataFrame) -> List[ValidationError]:
        """Check for performance differences between C++ and Python."""
        errors = []
        config_cols = get_config_cols(df)
        if not config_cols:
            return errors

        for _, group in df.groupby(config_cols, dropna=False):
            cpp_rows = group[group["Language"] == "cpp"]
            py_rows = group[group["Language"] == "python"]
            if len(cpp_rows) == 0 or len(py_rows) == 0:
                continue

            cpp_time = cpp_rows.iloc[0].get(GPU_TIME_TEXT, 0)
            py_time = py_rows.iloc[0].get(GPU_TIME_TEXT, 0)
            if cpp_time == 0:
                continue

            ratio = py_time / cpp_time
            diff_pct = abs(ratio - 1.0) * 100
            diff_us = py_time - cpp_time
            if self.quality.parity_exceeds_limit(diff_pct, diff_us):
                config = self._build_config_str(cpp_rows.iloc[0])
                errors.append(
                    ValidationError(
                        "perf_diff",
                        config,
                        {
                            "cpp_time": cpp_time,
                            "python_time": py_time,
                            "ratio": ratio,
                            "diff_pct": diff_pct,
                            "diff_us": diff_us,
                            "threshold_pct": self.max_perf_diff_pct,
                            "threshold_us": self.max_perf_diff_us,
                        },
                    )
                )
        return errors

    def print_noise_warnings(self, result: ValidationResult):
        """Report advisory noise rows in the row form print_errors uses."""
        if not result.noise_warnings:
            return
        threshold = result.noise_warnings[0].details["threshold"]
        log_warning(
            f"High noise (>{threshold}%) outside the changed-operator scope, "
            f"not blocking:"
        )
        for warn in result.noise_warnings:
            print(f"  - {warn.config}: {warn.details['stddev']:.2f}%")

    def print_errors(self, result: ValidationResult):
        """Print validation errors in a clear format."""
        print(f"{Colors.RED}{Colors.BOLD}{'=' * 60}{Colors.RESET}")
        print(f"{Colors.RED}{Colors.BOLD}  VALIDATION ERRORS{Colors.RESET}")
        print(f"{Colors.RED}{Colors.BOLD}{'=' * 60}{Colors.RESET}\n")

        if result.config_errors:
            print(f"{Colors.RED}{Colors.BOLD}Configuration Mismatches:{Colors.RESET}")
            self._print_configuration_mismatches(result.config_errors)
            print()

        if result.noise_errors:
            threshold = result.noise_errors[0].details["threshold"]
            print(
                f"{Colors.RED}{Colors.BOLD}High Noise/StdDev (>{threshold}%):{Colors.RESET}"
            )
            for err in result.noise_errors:
                print(f"  - {err.config}: {err.details['stddev']:.2f}%")
            print()

        if result.perf_errors:
            d0 = result.perf_errors[0].details
            tpct = d0["threshold_pct"]
            tus = d0["threshold_us"]
            print(
                f"{Colors.RED}{Colors.BOLD}Performance Differences "
                f"(>{tpct:.1f}% relative or >{tus:.0f}us absolute):{Colors.RESET}"
            )
            for err in result.perf_errors:
                d = err.details
                direction = "faster" if d["ratio"] < 1.0 else "slower"
                print(
                    f"  - {err.config}: Python {d['ratio']:.3f}x {direction} "
                    f"({d['diff_pct']:.1f}% / {d['diff_us']:+.0f}us)"
                )
            print()

        print(f"{Colors.RED}Total errors: {result.total_errors}{Colors.RESET}")

    def _print_configuration_mismatches(self, errors):
        for err in errors:
            if err.error_type == "missing_cpp":
                print(f"  - {err.config}: Missing C++ benchmark")
            elif err.error_type == "missing_python":
                print(f"  - {err.config}: Missing Python benchmark")


# =============================================================================
# DISPLAY FORMATTERS
# =============================================================================


def _parity_time(time_us):
    return "N/A" if time_us is None or pd.isna(time_us) else f"{time_us:,.1f}"


def _parity_noise(noise, time):
    if noise is None or time is None or pd.isna(noise) or pd.isna(time):
        return "N/A"
    return f"±{noise:.2f}% (±{time * noise / 100:.0f}µs)"


def _parity_overhead(pct, us):
    if pct is None or pd.isna(pct):
        return "N/A"
    return f"{pct:+.1f}% ({us:+.0f}µs)"


def _parity_bandwidth(bw):
    if bw is None or pd.isna(bw):
        return "N/A"
    return f"{bw:.1%}"


def _parity_language_metrics(rows):
    if len(rows) == 0:
        return None, None, None
    row = rows.iloc[0]
    return row.get(GPU_TIME_TEXT), row.get(GPU_NOISE_TEXT), row.get("BWUtil")


def _parity_summary_row(cpp_rows, py_rows, config_cols):
    ref_row = cpp_rows.iloc[0] if len(cpp_rows) > 0 else py_rows.iloc[0]
    cpp_time, cpp_noise, cpp_bwutil = _parity_language_metrics(cpp_rows)
    py_time, py_noise, py_bwutil = _parity_language_metrics(py_rows)

    # Use pre-computed values from ResultsProcessor
    overhead_pct = ref_row.get(PY_OVERHEAD_PERCENT_TEXT)
    overhead_us = ref_row.get(PY_OVERHEAD_TIME_TEXT)
    status = ref_row.get("Status", "PASS")
    is_pass = status == "PASS"

    return [
        format_axis_value(column, ref_row.get(column)) for column in config_cols
    ] + [
        _parity_time(cpp_time),
        _parity_time(py_time),
        _parity_overhead(overhead_pct, 0 if pd.isna(overhead_us) else overhead_us),
        _parity_noise(cpp_noise, cpp_time),
        _parity_noise(py_noise, py_time),
        _parity_bandwidth(cpp_bwutil),
        _parity_bandwidth(py_bwutil),
        (
            f"{Colors.GREEN}PASS{Colors.RESET}"
            if is_pass
            else f"{Colors.RED}FAIL{Colors.RESET}"
        ),
    ]


def print_parity_summary_table(df: pd.DataFrame):
    """Print a summary table comparing C++ and Python performance.

    Uses pre-computed columns from ResultsProcessor (Status, Py overhead, etc.).
    Shows N/A for missing language data when running single-language mode.
    """
    config_cols = get_config_cols(df)
    if not config_cols:
        return

    table_rows = []
    for _, group in df.groupby(config_cols, dropna=False):
        cpp_rows = group[group["Language"] == "cpp"]
        py_rows = group[group["Language"] == "python"]
        if len(cpp_rows) == 0 and len(py_rows) == 0:
            continue

        table_rows.append(_parity_summary_row(cpp_rows, py_rows, config_cols))

    if table_rows:
        headers = [format_axis_name(c) for c in config_cols] + [
            "C++ (µs)",
            "Py (µs)",
            "Py overhead",
            "C++ Noise",
            "Py Noise",
            "C++ BWUtil",
            "Py BWUtil",
            "Status",
        ]
        print_table(table_rows, headers)
        print()


# =============================================================================
# BENCHMARK RUNNERS
# =============================================================================


def get_output_filename(benchmark_name: str, language: str) -> str:
    """Generate a unique internal nvbench scratch filename."""
    clean_name = benchmark_name.replace(".py", "").replace("bench_", "")
    return f"out_{clean_name}_{language}.nvbench"


@dataclass
class BenchmarkSummary:
    """Track benchmark execution statistics."""

    language: str
    total: int = 0
    successful: int = 0
    failed: int = 0


def _valid_collected_gpu_identity(df_filtered, config_key):
    if _clock_lock_required_mhz is not None:
        measured_names = {
            str(name).strip()
            for name in df_filtered[DEVICE_NAME_COLUMN].dropna().unique()
            if str(name).strip()
        }
        if not measured_names:
            log_error(f"{config_key} did not report a device name")
            return False
        if measured_names != {_clock_policy_gpu_name}:
            log_error(
                f"{config_key} ran on {sorted(measured_names)}, but clock "
                f"control targeted {_clock_policy_gpu_name!r}"
            )
            return False
    return True


def _coerce_benchmark_integer_axes(entry, df_filtered):
    int_axes = set(INT_COLUMNS).union(entry.get("int64_axes", {}))
    int_axes.difference_update(
        entry.get("string_axes", {}), entry.get("float64_axes", {})
    )
    for axis in int_axes:
        if axis in df_filtered.columns:
            df_filtered[axis] = pd.to_numeric(
                df_filtered[axis], errors="coerce"
            ).astype("Int64")


def _legacy_benchmark_axis_defaults(benchmark_name, entry, df_filtered):
    if (
        benchmark_name == "tvresize"
        and "outDataType" not in entry.get("string_axes", {})
        and "outDataType" in df_filtered.columns
        and df_filtered["outDataType"].isin(["same"]).all()
    ):
        df_filtered = df_filtered.drop(columns=["outDataType"])
    if benchmark_name == "invert" and "inputRange" not in entry.get("string_axes", {}):
        df_filtered = df_filtered.drop(columns=["inputRange"], errors="ignore")
    if benchmark_name == "convertto":
        for axis, default in (("storage", "Native"), ("execution", "Sync")):
            if (
                axis not in entry.get("string_axes", {})
                and axis in df_filtered.columns
                and df_filtered[axis].isin([default]).all()
            ):
                df_filtered = df_filtered.drop(columns=[axis])
    if benchmark_name == "normalize":
        implicit_axes = [
            axis
            for axis in ("paramKind", "scaleMode", "storage")
            if axis not in entry.get("string_axes", {})
        ]
        df_filtered = df_filtered.drop(columns=implicit_axes, errors="ignore")
        for axis, default in (("globalMode", "affine"), ("execution", "Sync")):
            if (
                axis not in entry.get("string_axes", {})
                and axis in df_filtered.columns
                and df_filtered[axis].isin([default]).all()
            ):
                df_filtered = df_filtered.drop(columns=[axis])
    if benchmark_name == "pillowresize":
        implicit_axes = [
            axis
            for axis in ("mode", "box", "reducingGap", "storage", "sizeVariation")
            if axis not in entry.get("string_axes", {})
        ]
        df_filtered = df_filtered.drop(columns=implicit_axes, errors="ignore")
    if benchmark_name == "histogrameq" and "method" not in entry.get("string_axes", {}):
        df_filtered = df_filtered.drop(columns=["method"], errors="ignore")
    if (
        benchmark_name == "clahe"
        and "colorMode" not in entry.get("string_axes", {})
        and entry.get("dtypes") == ["uint8"]
        and "InOutDataType" in df_filtered.columns
        and df_filtered["InOutDataType"].isin(["uint8", "U8"]).all()
        and "colorMode" in df_filtered.columns
        and df_filtered["colorMode"].isin(["LUMA"]).all()
    ):
        df_filtered = df_filtered.drop(columns=["colorMode"])
    return df_filtered


class BenchmarkRunner(ABC):
    """Base class for benchmark runners."""

    def __init__(
        self,
        bench_prefix: str,
        bench_folder: str,
        operators: Optional[List[str]],
        language: str,
        keep_outputs: bool = False,
        max_noise_pct: float = DEFAULT_BENCHMARK_QUALITY.max_noise_pct,
        config_file: Optional[str] = None,
        tiers: Optional[set] = None,
        config_keys: Optional[List[str]] = None,
        warmup_cap: Optional[int] = None,
        workload_sku: Optional[str] = None,
    ):
        self.bench_prefix = bench_prefix
        self.bench_folder = bench_folder
        self.operators = operators or []
        self.language = language
        self.keep_outputs = keep_outputs
        self.max_noise_pct = max_noise_pct
        self.config_file = config_file
        self.tiers = tiers  # None = no tier filter
        self.config_keys = config_keys
        self.warmup_cap = warmup_cap
        self.workload_sku = workload_sku
        from config.workload_axes import sku_map_for_config

        self.sku_map_path = sku_map_for_config(config_file)
        self.operator_manifest = {}
        self.results: List[pd.DataFrame] = []
        self.output_files: List[str] = []
        self.summary = BenchmarkSummary(language)

    def _load_config(self, need_axis_args: bool = False):
        """Load benchmark configuration from JSON file.

        Args:
            need_axis_args: If True, also load generate_axis_args (C++ only).
        """
        try:
            sys.path.insert(0, str(Path(__file__).parent / "config"))
            from load_config import (
                load_bench_config,
                load_bench_manifest,
                get_operator_from_benchmark_name,
                get_configs_for_benchmark,
            )

            self.get_operator_from_benchmark_name = get_operator_from_benchmark_name
            self.get_configs_for_benchmark = get_configs_for_benchmark
            self.operator_manifest = load_bench_manifest(self.config_file)

            if need_axis_args:
                from load_config import generate_axis_args

                self.generate_axis_args = generate_axis_args
                cfg_path = self.config_file or "bench/config/bench_params.json"
                log_info(f"Loaded benchmark configuration from {cfg_path}")

            return load_bench_config(self.config_file)
        except Exception as e:
            log_error(f"Failed to load benchmark config: {e}")
            sys.exit(2)

    def discover_benchmarks(self) -> List[tuple]:
        """Map configured operators to config keys and benchmark files."""
        if self.config_keys is not None:
            return self._discover_selected_config_keys()

        selected_operators = self.operators or list(self.operator_manifest)
        pairs = []
        missing_tier = []
        for operator in selected_operators:
            keys = self.get_configs_for_benchmark(
                operator, self.config, tiers=self.tiers
            )
            if keys:
                path = self._benchmark_path_for_operator(operator)
                pairs.extend((k, path) for k in keys)
            elif self.operators:
                missing_tier.append(operator)

        if missing_tier:
            tiers = ",".join(sorted(self.tiers)) if self.tiers else "all"
            log_error(
                f"No config entries for operator(s) {missing_tier} in tier(s) {tiers}"
            )
            sys.exit(1)

        return pairs

    def _discover_selected_config_keys(self) -> List[tuple]:
        """Map exact config keys to benchmark files for this language."""
        pairs = []
        errors = []
        for config_key in self.config_keys:
            entry = self.config.get(config_key)
            if not isinstance(entry, dict):
                errors.append(f"Unknown config key: {config_key}")
                continue
            benchmark = entry.get("benchmark")
            if not benchmark:
                errors.append(
                    f"Config key {config_key!r} is missing required 'benchmark' field"
                )
                continue

            try:
                path = self._benchmark_path_for_operator(benchmark)
            except KeyError:
                errors.append(
                    f"Config key {config_key!r} targets benchmark {benchmark!r}, "
                    "which is not listed in bench_params.json"
                )
                continue
            pairs.append((config_key, path))

        if errors:
            for error in errors:
                log_error(error)
            sys.exit(2)

        return pairs

    def _benchmark_path_for_operator(self, operator: str) -> str:
        """Return the configured benchmark file path for this runner language."""
        spec = self.operator_manifest.get(operator)
        if spec is None:
            raise KeyError(operator)

        benchmark_file = spec.get(self.language)
        if not benchmark_file:
            log_error(
                f"Operator {operator!r} has no {self.language} benchmark in "
                "bench_params.json"
            )
            sys.exit(1)

        benchmark_path = os.path.join(self.bench_folder, benchmark_file)
        if not os.path.isfile(benchmark_path):
            log_error(
                f"Configured {self.language} benchmark for operator {operator!r} "
                f"does not exist: {benchmark_path}"
            )
            sys.exit(1)

        return benchmark_path

    @abstractmethod
    def build_command(
        self,
        benchmark_path: str,
        extra_args: List[str],
        output_file: str,
        config_key: Optional[str] = None,
    ) -> List[str]:
        """Build command to execute benchmark."""
        pass

    def benchmark_env(self) -> Optional[dict]:
        """Environment for benchmark subprocesses."""
        env = os.environ.copy()
        if self.warmup_cap is None:
            env.pop(WARMUP_CAP_ENV, None)
        else:
            env[WARMUP_CAP_ENV] = str(self.warmup_cap)
        if _clock_lock_required_mhz is None:
            env.pop("CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ", None)
        else:
            env["CVCUDA_BENCH_EXPECT_SM_CLOCK_MHZ"] = str(_clock_lock_required_mhz)
        return env

    def run_benchmark(
        self,
        benchmark_path: str,
        extra_args: List[str],
        config_key: Optional[str] = None,
    ) -> tuple:
        """Run a single benchmark and return (output_filename, all_pass)."""
        benchmark_name = config_key if config_key else os.path.basename(benchmark_path)
        output_file = get_output_filename(benchmark_name, self.language)
        output_path = os.path.join(self.bench_folder, output_file)
        cmd_list = self.build_command(
            benchmark_path, extra_args, output_path, config_key=config_key
        )
        if VERBOSE:
            log_info(f'Running: "{" ".join(cmd_list)}"')

        try:
            max_attempts = (
                _CLOCK_VERIFY_MAX_ATTEMPTS
                if _clock_lock_required_mhz is not None
                else 1
            )
            for attempt in range(1, max_attempts + 1):
                beg = time.time()
                result = self._run_benchmark_attempt(
                    cmd_list,
                    benchmark_path,
                    config_key,
                    benchmark_name,
                    output_file,
                    output_path,
                    attempt,
                    max_attempts,
                    beg,
                )
                if result is not None:
                    return result

        except subprocess.TimeoutExpired:
            if not QUIET:
                print(f"{Colors.RED}TIMEOUT{Colors.RESET} ({time.time() - beg:.2f}s)")
            return None, False
        except Exception as e:
            from _internal.raw_capture import CaptureError

            if isinstance(e, CaptureError):
                raise
            if not QUIET:
                print(
                    f"{Colors.RED}ERROR{Colors.RESET}: {e} ({time.time() - beg:.2f}s)"
                )
            return None, False

    def _run_benchmark_attempt(
        self,
        cmd_list,
        benchmark_path,
        config_key,
        benchmark_name,
        output_file,
        output_path,
        attempt,
        max_attempts,
        beg,
    ):
        global _clock_lock_device_verified
        from _internal.raw_capture import (
            captured_run,
            record_clock,
            validate_native_output,
        )

        result, raw_folder = captured_run(
            cmd_list,
            output_path,
            getattr(self, "raw_output_dir", None),
            {
                "language": self.language,
                "config_key": config_key,
                "benchmark": benchmark_path,
                "clock_attempt": attempt,
                "clock_expected_mhz": _clock_lock_required_mhz,
                "phase": "measurement",
            },
            shell=False,
            check=False,
            capture_output=True,
            text=True,
            timeout=300,
            env=self.benchmark_env(),
        )
        elapsed = time.time() - beg
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        outcome, clock_detail = _classify_clock_outcome(
            result.returncode,
            stdout,
            stderr,
            verification_required=_clock_lock_required_mhz is not None,
        )
        record_clock(raw_folder, outcome, clock_detail)
        if raw_folder is not None and result.returncode == 0:
            validate_native_output(raw_folder)
        if outcome in (_CLOCK_OUTCOME_SUCCESS, _CLOCK_OUTCOME_VERIFIED):
            noise_pass = self._check_noise_from_scratch(output_path)
            if outcome == _CLOCK_OUTCOME_VERIFIED:
                _clock_lock_device_verified = True
            return output_file, noise_pass
        if outcome == _CLOCK_OUTCOME_MISSING_ACK and self._scratch_reports_all_skipped(
            output_path
        ):
            return output_file, False
        if os.path.exists(output_path):
            os.remove(output_path)
        return self._handle_benchmark_failure(
            outcome,
            clock_detail,
            benchmark_name,
            attempt,
            max_attempts,
            result,
            stderr,
            elapsed,
        )

    @staticmethod
    def _retry_clock_mismatch(benchmark_name, attempt, max_attempts, clock_detail):
        log_warning(
            f"{benchmark_name} clock attempt {attempt}/{max_attempts} "
            f"failed: {clock_detail}"
        )
        if attempt == max_attempts:
            node = os.environ.get("K8S_NODE_NAME", "").strip()
            node_detail = f" on node {node}" if node else ""
            log_error(
                f"{benchmark_name} did not stabilize at "
                f"{_clock_lock_required_mhz} MHz{node_detail}"
            )
            raise SystemExit(_CLOCK_INELIGIBLE_EXIT_CODE)
        reapply_status = _reapply_required_sm_clock()
        if reapply_status != _CLOCK_LOCK_OK:
            log_error(
                f"Could not reapply {_clock_lock_required_mhz} MHz "
                "after a clock verification failure"
            )
            exit_code = (
                _CLOCK_INELIGIBLE_EXIT_CODE
                if reapply_status in (_CLOCK_LOCK_NO_TARGET, _CLOCK_LOCK_RESET_FAILED)
                else 1
            )
            raise SystemExit(exit_code)

    def _handle_benchmark_failure(
        self,
        outcome,
        clock_detail,
        benchmark_name,
        attempt,
        max_attempts,
        result,
        stderr,
        elapsed,
    ):
        if outcome == _CLOCK_OUTCOME_MISSING_ACK:
            log_error(f"{benchmark_name} did not report device clock verification")
            raise SystemExit(1)
        if outcome == _CLOCK_OUTCOME_MISMATCH:
            self._retry_clock_mismatch(
                benchmark_name, attempt, max_attempts, clock_detail
            )
            return None
        if outcome == _CLOCK_OUTCOME_DEVICE_ERROR:
            log_error(f"{benchmark_name}: {clock_detail}")
            raise SystemExit(_CLOCK_INELIGIBLE_EXIT_CODE)
        if outcome == _CLOCK_OUTCOME_PROBE_ERROR:
            log_error(f"{benchmark_name}: {clock_detail}")
            raise SystemExit(1)
        if not QUIET:
            print(
                f"{Colors.RED}{ERROR}{Colors.RESET} "
                f"(exit code {result.returncode}, {elapsed:.2f}s)"
            )
            if stderr:
                print(stderr)
        return None, False

    @staticmethod
    def _load_scratch_rows(scratch_path: str) -> Optional[pd.DataFrame]:
        """Load scratch rows, or None when the file is unusable."""
        try:
            if not os.path.exists(scratch_path):
                return None
            return pd.read_csv(scratch_path)
        except Exception as exc:
            log_warning(
                f"Could not parse benchmark scratch output {scratch_path}: {exc}"
            )
            return None

    @classmethod
    def _scratch_reports_all_skipped(cls, scratch_path: str) -> bool:
        """Return whether a valid scratch file contains no timed rows."""
        rows = cls._load_scratch_rows(scratch_path)
        return (
            rows is not None
            and not rows.empty
            and "Skipped" in rows.columns
            and rows["Skipped"].eq("Yes").all()
        )

    def _check_noise_from_scratch(self, scratch_path: str) -> bool:
        """Check if all noise values in internal nvbench output are within threshold."""
        rows = self._load_scratch_rows(scratch_path)
        if rows is None or "Skipped" not in rows.columns:
            return False
        rows = rows[rows["Skipped"] == "No"]
        if rows.empty:
            return False
        if NOISE_TEXT in rows.columns:  # GPU noise in nvbench scratch output.
            try:
                return not any(
                    exceeds_limit(float(noise) * 100.0, self.max_noise_pct)
                    for noise in rows[NOISE_TEXT].dropna()
                )
            except (TypeError, ValueError):
                return False
        return True

    def collect_results(self, output_file: str, config_key: str) -> bool:
        """Collect results from an internal nvbench scratch output file."""
        filepath = os.path.join(self.bench_folder, output_file)

        if not os.path.exists(filepath) or os.path.getsize(filepath) == 0:
            VERBOSE and log_warning(
                f"Skipping '{output_file}': does not exist or is empty"
            )
            return False

        entry = self.config.get(config_key, {}) if self.config else {}
        try:
            df = pd.read_csv(
                filepath, dtype=dict.fromkeys(entry.get("string_axes", {}), str)
            )
        except Exception as e:
            VERBOSE and log_warning(f"Error reading '{output_file}': {e}")
            return False

        benchmark_name = entry.get(
            "benchmark", self.get_operator_from_benchmark_name(config_key)
        )
        if "Benchmark" not in df.columns:
            df.insert(0, "Benchmark", benchmark_name)
        else:
            df["Benchmark"] = benchmark_name

        if not REQUIRED_SCRATCH_COLS.issubset(df.columns):
            missing = REQUIRED_SCRATCH_COLS - set(df.columns)
            log_error(f"{config_key} is missing required columns: {sorted(missing)}")
            return False

        df_filtered = df[df["Skipped"] == "No"].copy()
        df_filtered = _legacy_benchmark_axis_defaults(
            benchmark_name, entry, df_filtered
        )
        _coerce_benchmark_integer_axes(entry, df_filtered)
        if len(df_filtered) == 0:
            VERBOSE and log_warning(f"No valid results found in {config_key}")
            return False

        df_filtered.insert(0, "Language", self.language)
        df_filtered.insert(0, CONFIG_KEY_COLUMN, config_key)
        # Stamp the config entry's tier so combined-tier outputs (and any
        # downstream filtering / per-tier baseline compare) can disambiguate
        # rows by tier.
        df_filtered["tier"] = entry.get("tier")
        df_filtered = self._transform_scratch_columns(df_filtered)
        if not _valid_collected_gpu_identity(df_filtered, config_key):
            return False

        has_noise_failures = False
        if GPU_NOISE_TEXT in df_filtered.columns:
            has_noise_failures = any(
                exceeds_limit(float(noise), self.max_noise_pct)
                for noise in df_filtered[GPU_NOISE_TEXT].dropna()
            )

        self.results.append(df_filtered)
        self.output_files.append(filepath)
        return not has_noise_failures

    def _transform_scratch_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform nvbench scratch columns to standardized format."""
        # Time: seconds → microseconds
        for col in ["GPU Time (sec)", "CPU Time (sec)"]:
            if col in df.columns:
                new_col = col.replace("(sec)", "(µs)")
                df[new_col] = df[col] * 1_000_000
                df.drop(columns=[col], inplace=True)

        # Noise: fractions → percentages
        rename_map = {"Noise": CPU_NOISE_TEXT, NOISE_TEXT: GPU_NOISE_TEXT}
        for old_col, new_col in rename_map.items():
            if old_col in df.columns:
                df[new_col] = df[old_col] * 100
                df.drop(columns=[old_col], inplace=True)

        # Stamp the GPU power cap (W) so baselines can split per configuration.
        # nvbench's Device Name alone is ambiguous: e.g. H100 PCIe boxes ship at
        # both 350W and 310W TDP and perform ~26% apart on identical kernels.
        df[POWER_CAP_W_TEXT] = query_power_cap_w()

        # H100 PCIe variants expose different supported clock bins. Recording
        # the configured, device-verified target keeps the routing axis explicit
        # and prevents measurements from a different bin entering its baseline.
        df[LOCKED_SM_CLOCK_MHZ_TEXT] = query_locked_sm_clock_mhz()

        # Stamp the vBIOS version.  Even within a single (SKU, Power Cap,
        # Locked SM Clock) bucket, H100 PCIe silicon revisions perform
        # measurably differently on bandwidth/atomics-bound ops (observed
        # 12% spread on histogrameq between two pools both locked to
        # 1095 MHz).  Routing by vBIOS isolates each revision into its own
        # baseline.
        df[VBIOS_VERSION_TEXT] = query_vbios_version()

        # Note: dtype normalization is done in ResultsProcessor._normalize_dtypes()
        return df


class CppBenchmarkRunner(BenchmarkRunner):
    """Runner for C++ benchmarks."""

    def __init__(
        self,
        bench_folder: str,
        operators: Optional[List[str]],
        keep_outputs: bool = False,
        max_noise_pct: float = DEFAULT_BENCHMARK_QUALITY.max_noise_pct,
        config_file: Optional[str] = None,
        tiers: Optional[set] = None,
        config_keys: Optional[List[str]] = None,
        warmup_cap: Optional[int] = None,
        workload_sku: Optional[str] = None,
    ):
        super().__init__(
            "bench_",
            bench_folder,
            operators,
            "cpp",
            keep_outputs,
            max_noise_pct,
            config_file=config_file,
            tiers=tiers,
            config_keys=config_keys,
            warmup_cap=warmup_cap,
            workload_sku=workload_sku,
        )
        self.config = self._load_config(need_axis_args=True)

    def build_command(
        self,
        benchmark_path: str,
        extra_args: List[str],
        output_file: str,
        config_key: Optional[str] = None,
    ) -> List[str]:
        """Build command for C++ benchmark with --axis arguments from config."""
        if config_key is None:
            config_key = self.get_operator_from_benchmark_name(
                os.path.basename(benchmark_path)
            )
        axis_args = self.generate_axis_args(
            config_key,
            self.config,
            sku=self.workload_sku,
            sku_map_path=getattr(self, "sku_map_path", None),
        )
        return [benchmark_path] + axis_args + extra_args + ["--csv", output_file]


class PythonBenchmarkRunner(BenchmarkRunner):
    """Runner for Python benchmarks."""

    def __init__(
        self,
        bench_folder: str,
        operators: Optional[List[str]],
        keep_outputs: bool = False,
        max_noise_pct: float = DEFAULT_BENCHMARK_QUALITY.max_noise_pct,
        config_file: Optional[str] = None,
        tiers: Optional[set] = None,
        config_keys: Optional[List[str]] = None,
        warmup_cap: Optional[int] = None,
        workload_sku: Optional[str] = None,
    ):
        super().__init__(
            "bench_",
            bench_folder,
            operators,
            "python",
            keep_outputs,
            max_noise_pct,
            config_file=config_file,
            tiers=tiers,
            config_keys=config_keys,
            warmup_cap=warmup_cap,
            workload_sku=workload_sku,
        )
        self.config = self._load_config(need_axis_args=False)
        self._verify_cuda_available()

    def _python_package_path(self) -> Optional[Path]:
        """Return the build-tree Python package path when available.

        Source-tree runs against build-rel/bin should exercise the freshly
        built cvcuda extension instead of an older user-site install. Installed
        benchmark layouts do not have this sibling directory, so they keep the
        ambient Python environment.
        """
        candidate = Path(self.bench_folder).resolve().parent / "python3"
        if (candidate / "cvcuda" / "__init__.py").exists():
            return candidate
        return None

    def _benchmark_path_for_operator(self, operator: str) -> str:
        """Resolve configured scripts from either build or source-tree layouts."""
        spec = self.operator_manifest.get(operator)
        if spec and spec.get("python"):
            source_path = Path(self.bench_folder) / "python" / "ops" / spec["python"]
            if source_path.is_file():
                return str(source_path)
        return super()._benchmark_path_for_operator(operator)

    def benchmark_env(self) -> Optional[dict]:
        env = super().benchmark_env()
        python_paths = []
        package_path = self._python_package_path()
        if package_path is not None:
            python_paths.append(str(package_path))
        source_python = Path(self.bench_folder) / "python"
        if source_python.is_dir():
            python_paths.append(str(source_python))
        bench_path = Path(self.bench_folder).resolve()
        if (bench_path / "python_bench_utils.py").is_file():
            python_paths.append(str(bench_path))
        if existing := env.get("PYTHONPATH"):
            python_paths.append(existing)
        if python_paths:
            env["PYTHONPATH"] = os.pathsep.join(python_paths)
        return env

    def _verify_cuda_available(self):
        """Verify CUDA is accessible from Python before running benchmarks."""
        try:
            # Run a quick import check in a subprocess.  We add the bench directory
            # to sys.path so that python_bench_utils can be imported — it applies
            # the cuda.pathfinder patch (for cuda-pathfinder >= 1.4) before importing
            # cvcuda, ensuring the patch is active when cuda.bench is loaded.
            # Note: we only check cvcuda and cuda.bench (pynvbench), not cuda.cuda
            # which requires the cuda-python package.
            bench_dir = str(Path(self.bench_folder) / "python")
            check_script = f"""\
import sys
sys.path.insert(0, {bench_dir!r})
print(f'Python: {{sys.executable}}')
try:
    import python_bench_utils  # applies cuda.pathfinder patch; imports cvcuda
    import cvcuda
    print(f'cvcuda: {{cvcuda.__file__}}')
except ImportError as e:
    print(f'cvcuda import error: {{e}}')
    sys.exit(1)
try:
    import cuda.bench
    print(f'cuda.bench (pynvbench): OK')
except ImportError as e:
    print(f'cuda.bench import error: {{e}}')
    sys.exit(1)
"""
            result = subprocess.run(
                [sys.executable, "-c", check_script],
                capture_output=True,
                text=True,
                timeout=30,
                env=self.benchmark_env(),
            )
            if result.returncode != 0:
                log_warning("Python environment check failed:")
                for line in result.stdout.strip().split("\n"):
                    print(f"  {line}")
                if result.stderr:
                    print(f"  stderr: {result.stderr.strip()}")
            else:
                # Always show this info to help debug CI issues
                log_info("Python benchmark environment:")
                for line in result.stdout.strip().split("\n"):
                    print(f"  {line}")
        except Exception as e:
            log_warning(f"Python environment check failed: {e}")

    def build_command(
        self,
        benchmark_path: str,
        extra_args: List[str],
        output_file: str,
        config_key: Optional[str] = None,
    ) -> List[str]:
        """Build command for Python benchmark with --config-key for aliasing."""
        cmd = [sys.executable, benchmark_path, "--csv", output_file]
        if config_key:
            cmd.extend(["--config-key", config_key])
        config_file = self.config_file or str(
            Path(__file__).resolve().parent / "config" / "bench_params.json"
        )
        cmd.extend(["--config-file", config_file])
        if self.workload_sku is not None:
            cmd.extend(["--workload-sku", self.workload_sku])
        cmd.extend(extra_args)
        return cmd


# =============================================================================
# PAIRED BENCHMARK DISCOVERY
# =============================================================================


def discover_operator_pairs(
    cpp_runner: Optional[BenchmarkRunner],
    python_runner: Optional[BenchmarkRunner],
    config_keys: Optional[List[str]] = None,
) -> List[tuple]:
    """Discover all operators and their C++/Python benchmark paths.

    Returns list of (config_key, cpp_path_or_None, python_path_or_None).
    """
    cpp_map = dict(cpp_runner.discover_benchmarks()) if cpp_runner else {}
    python_map = dict(python_runner.discover_benchmarks()) if python_runner else {}
    if config_keys is not None:
        all_keys = [key for key in config_keys if key in cpp_map or key in python_map]
    elif (cpp_runner and cpp_runner.operators) or (
        python_runner and python_runner.operators
    ):
        all_keys = []
        seen = set()
        for key in list(cpp_map) + list(python_map):
            if key not in seen:
                all_keys.append(key)
                seen.add(key)
    else:
        all_keys = sorted(set(cpp_map.keys()) | set(python_map.keys()))
    return [(key, cpp_map.get(key), python_map.get(key)) for key in all_keys]


# =============================================================================
# CLI ENTRY POINT
# =============================================================================


def _format_unknown_operator_error(unknown: List[str], available: List[str]) -> str:
    details = []
    for operator_name in unknown:
        suggestions = difflib.get_close_matches(operator_name, available, n=3)
        suffix = f" (did you mean {', '.join(suggestions)}?)" if suggestions else ""
        details.append(f"{operator_name}{suffix}")
    return (
        f"--operator: unknown operator(s): {', '.join(details)}. "
        "Use --list-operators to see valid names."
    )


def _resolve_operator_selector(raw: str, manifest, option_name: str) -> List[str]:
    """Tokenize and manifest-check one operator selector.

    Every selector that names operators answers to this, so --operator,
    --benchmarks and --noise-scope accept exactly one syntax and report an
    unknown name the same way. A name the manifest does not know matches no
    benchmark row, which for --noise-scope would leave the gate advisory for
    every operator while the run reported green.
    """

    config_dir = str(Path(__file__).parent / "config")
    if config_dir not in sys.path:
        sys.path.insert(0, config_dir)
    from load_config import parse_operator_arg

    def _renamed(message: str) -> str:
        return message.replace("--operator", option_name)

    try:
        names = parse_operator_arg(raw)
    except ValueError as exc:
        raise ValueError(_renamed(str(exc))) from exc
    unknown = [name for name in names if name not in manifest]
    if unknown:
        raise ValueError(
            _renamed(_format_unknown_operator_error(unknown, list(manifest)))
        )
    return names


def parse_noise_scope(raw: Optional[str], manifest) -> Optional[set]:
    """Operators whose noise blocks the run; None keeps every operator blocking."""

    if raw is None:
        return None
    return set(_resolve_operator_selector(raw, manifest, "--noise-scope"))


def _resolve_benchmark_config_keys(args, parse_config_key_arg, load_bench_config):
    args.config_keys = None
    if args.config_key:
        try:
            args.config_keys = parse_config_key_arg(args.config_key)
            config = load_bench_config(args.config_file)
        except ValueError as e:
            log_error(str(e))
            sys.exit(2)
        except Exception as e:
            log_error(f"Failed to load benchmark config: {e}")
            sys.exit(2)

        unknown = [key for key in args.config_keys if key not in config]
        if unknown:
            log_error(
                f"--config-key: unknown key(s) {unknown}; "
                "run with a key present in bench/config/bench_params.json"
            )
            sys.exit(2)

        missing_benchmark = [
            key
            for key in args.config_keys
            if not isinstance(config.get(key), dict) or "benchmark" not in config[key]
        ]
        if missing_benchmark:
            log_error(
                "--config-key: key(s) missing required benchmark field "
                f"{missing_benchmark}"
            )
            sys.exit(2)


def _set_benchmark_output_path(args):
    if args.output is None:
        if args.config_file:
            stem = Path(args.config_file).stem  # e.g. "bench_params_smoke"
            suffix = stem.replace("bench_params", "").lstrip("_")
            if suffix:
                args.output = os.path.join(
                    args.bench_folder, f"bench_output_{suffix}.csv"
                )
            else:
                args.output = os.path.join(args.bench_folder, "bench_output.csv")
        else:
            args.output = os.path.join(args.bench_folder, "bench_output.csv")


def _resolve_benchmark_operator_selectors(
    args, operator_arg, manifest, parse_noise_scope, parse_tier_arg
):
    args.operators = None
    args.tiers = None
    if operator_arg and not args.config_key:
        option_name = "--benchmarks" if args.benchmarks else "--operator"
        try:
            args.operators = _resolve_operator_selector(
                operator_arg, manifest, option_name
            )
        except ValueError as e:
            log_error(str(e))
            sys.exit(2)

    # Resolved with the other selectors, before any benchmark work: a typo in
    # --noise-scope must cost an argument error, not a full bench sweep.
    try:
        args.noise_scope = parse_noise_scope(args.noise_scope, manifest)
    except ValueError as e:
        log_error(str(e))
        sys.exit(2)

    if args.config_key:
        return

    try:
        args.tiers = parse_tier_arg(args.tier)
    except ValueError as e:
        log_error(str(e))
        sys.exit(2)


def _set_nvbench_arguments(args):
    user_extra = list(args.bench_args or [])
    nvbench_prefix: List[str] = []
    if (
        args.bench_min_time
        and args.bench_min_time > 0
        and "--min-time" not in user_extra
    ):
        nvbench_prefix += ["--min-time", str(args.bench_min_time)]
    if (
        args.bench_max_noise
        and args.bench_max_noise > 0
        and "--max-noise" not in user_extra
    ):
        nvbench_prefix += ["--max-noise", str(args.bench_max_noise)]
    args.bench_args = nvbench_prefix + user_extra


def parse_args():
    """Parse command line arguments for unified benchmark runner."""
    parser = argparse.ArgumentParser(
        description="Run selected CV-CUDA C++ and Python benchmarks and write one result.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  run_bench.py --lang python --operator resize
  run_bench.py --output bench_output.json
  run_bench.py . -- --axis shape=1x1080x1920

Output:
  CSV by default; use a .json path for the baseline tools. GPU diagnostic
  files are written beside the result.

Exit status:
  0  A result was written and final validation passed or was skipped.
  1  The run could not complete (including required clock enforcement), output
     failed, or validation failed.
  2  Arguments or benchmark configuration could not be parsed.
  3  The node cannot satisfy or hold its baseline-backed clock profile; exclude
     it and retry elsewhere.
""",
    )
    parser.add_argument(
        "--lang",
        choices=["cpp", "python", "both"],
        default="both",
        help="Language to run: cpp, python, or both (default: both)",
    )
    parser.add_argument(
        "--operator",
        "--operators",
        dest="operator",
        type=str,
        default=None,
        help=(
            "Run exact operator name(s), comma-separated or quoted "
            "space-separated. Names must be listed in "
            "bench/config/bench_params.json. Example: --operator resize,gaussian"
        ),
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=None,
        help=(
            "Deprecated alias for --operator. Matching is exact against "
            "operator names; substring matching is no longer supported."
        ),
    )
    parser.add_argument(
        "--list-operators",
        action="store_true",
        default=False,
        help="List operator names available in the benchmark manifest and exit.",
    )
    parser.add_argument(
        "--keep-outputs",
        action="store_true",
        default=False,
        help="Keep individual benchmark output CSV files (for debugging)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Show verbose output including full command lines",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        default=False,
        help="Suppress per-benchmark output, show only summary",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        default=False,
        help="Disable colored output (useful for CI/logging)",
    )
    parser.add_argument(
        "--max-noise-pct",
        type=float,
        default=DEFAULT_BENCHMARK_QUALITY.max_noise_pct,
        help="Maximum allowed noise/stddev percentage (default: %(default)s)",
    )
    parser.add_argument(
        "--noise-scope",
        default=None,
        metavar="OP[,OP...]",
        help=(
            "Operators whose noise blocks the run. Rows outside the list are "
            "still measured, reported and compared against baselines; only "
            "their noise gate is advisory. Omit to block on every operator."
        ),
    )
    parser.add_argument(
        "--max-perf-diff-pct",
        type=float,
        default=DEFAULT_BENCHMARK_QUALITY.max_perf_diff_pct,
        help=(
            "Maximum allowed performance difference between C++ and Python "
            "(default: %(default)s)"
        ),
    )
    parser.add_argument(
        "--max-perf-diff-us",
        type=float,
        default=DEFAULT_BENCHMARK_QUALITY.max_perf_diff_us,
        help=(
            "Maximum absolute C++/Python timing difference in microseconds "
            "(default: %(default)s)."
        ),
    )
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        default=False,
        help=(
            "Do not fail the final run on noise or C++/Python parity checks. "
            "Result rows still include validation statuses."
        ),
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=0,
        help="Max retries per operator if validation fails (default: 0)",
    )
    parser.add_argument(
        "--raw-output-dir",
        default=None,
        help="Retain native CSV, JSONBIN samples, and metadata for every subprocess attempt",
    )
    parser.add_argument(
        "--bench-min-time",
        type=float,
        default=0.25,
        help="nvbench --min-time per-config measurement floor in seconds "
        "(default: 0.25; nvbench's own default is 0.5). Lower = faster runs; "
        "stays well below the --max-noise-pct gate. Pass 0 to use nvbench's default.",
    )
    parser.add_argument(
        "--bench-max-noise",
        type=float,
        default=1.0,
        help="nvbench --max-noise stopping criterion in percent rel-stddev "
        "(default: 1.0; nvbench's own default is 0.5). Higher = faster runs; "
        "must stay below the configured --max-noise-pct gate. "
        "Pass 0 to use nvbench's default.",
    )
    parser.add_argument(
        "--warmup-cap",
        type=parse_warmup_cap,
        default=None,
        help=(
            "Cap configured warmup iterations for every C++ and Python "
            "benchmark. Pass 0 to disable warmup; omit to preserve each "
            "operator's configured count."
        ),
    )
    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help=(
            "Output file path. .csv writes the legacy combined CSV, .json writes "
            "the baseline JSON payload. Default: bench_output.csv in bench_folder, "
            "or bench_output_<stem>.csv when --config-file is set."
        ),
    )
    parser.add_argument(
        "--cuda-major",
        type=int,
        choices=SUPPORTED_CUDA_MAJORS,
        default=None,
        help=(
            "CUDA major used to select the JSON performance baseline; required "
            "for JSON output and non-local run contexts."
        ),
    )
    parser.add_argument(
        "--informative",
        action="store_true",
        default=False,
        help=(
            "Record a completed run even when the GPU is not in sku_map.json. "
            "The JSON artifact uses an unmapped_* key and the process exits 0. "
            "This is a measurement, not a baseline gate."
        ),
    )
    parser.add_argument(
        "--run-context",
        type=str,
        choices=["local", "mr", "nightly-dev", "nightly", "main"],
        default="local",
        help=(
            "Provenance and clock policy. Non-local contexts require --cuda-major; "
            "a mapped GPU must request and device-verify its configured SM clock. "
            "Unknown GPU models retain best-effort clock control. Drift analysis "
            "consumes 'nightly' runs and informative 'main' push runs "
            "(default: local)."
        ),
    )
    parser.add_argument(
        "--git-ref",
        type=str,
        default=None,
        help=(
            "Branch this run was built from, recorded in the JSON artifact. CI "
            "passes it explicitly because a pinned-SHA checkout leaves no branch "
            "for the environment to report."
        ),
    )
    parser.add_argument(
        "--baseline-sku",
        default=None,
        help=(
            "Explicit baseline SKU stem for devices without nvidia-smi routing "
            "metadata (for example Jetson)."
        ),
    )
    parser.add_argument(
        "--tier",
        type=str,
        default="basic",
        help="Tiers: basic, advanced, or basic,advanced (default: basic).",
    )
    parser.add_argument(
        "--config-file",
        type=str,
        default=None,
        help=(
            "Path to a bench_params.json config file. Defaults to "
            "bench/config/bench_params.json. Power-user escape hatch — most "
            "users want --tier or --config-key instead."
        ),
    )
    parser.add_argument(
        "--config-key",
        type=str,
        default=None,
        help=(
            "Run exact config key(s), comma-separated. This selection bypasses "
            "--tier and --operator."
        ),
    )
    parser.add_argument(
        "bench_folder",
        nargs="?",
        default=None,
        metavar="BENCH_FOLDER",
        help=(
            "Directory containing benchmark executables and scripts (default: "
            "this script's directory). Supply it before forwarded arguments."
        ),
    )
    parser.add_argument(
        "bench_args",
        nargs=argparse.REMAINDER,
        metavar="BENCH_ARG",
        help=(
            "Arguments forwarded to each benchmark. Put BENCH_FOLDER and -- "
            "before them."
        ),
    )

    args = parser.parse_args()

    if args.bench_folder is None:
        args.bench_folder = str(Path(__file__).parent)

    if not args.config_key and args.operator and args.benchmarks:
        log_error("Use only one of --operator or --benchmarks")
        sys.exit(2)

    operator_arg = args.operator or args.benchmarks

    # Parse selectors and config metadata; fail fast on typos.
    sys.path.insert(0, str(Path(__file__).parent / "config"))
    from load_config import (
        load_bench_config,
        load_bench_manifest,
        parse_config_key_arg,
        parse_tier_arg,
    )

    try:
        manifest = load_bench_manifest(args.config_file)
    except Exception as e:
        log_error(f"Failed to load benchmark manifest: {e}")
        sys.exit(2)

    if args.list_operators:
        for operator_name in manifest:
            print(operator_name)
        sys.exit(0)

    _resolve_benchmark_operator_selectors(
        args, operator_arg, manifest, parse_noise_scope, parse_tier_arg
    )

    _resolve_benchmark_config_keys(args, parse_config_key_arg, load_bench_config)

    # Set default output path if not specified.
    #   --tier basic       -> bench_output.csv              (legacy default)
    # An explicit --config-file overrides this with stem-based naming, for
    # power users running ad-hoc custom configs.
    _set_benchmark_output_path(args)

    if args.run_context != "local" and args.cuda_major is None:
        parser.error("--cuda-major is required for non-local runs")
    if Path(args.output).suffix.lower() == ".json" and args.cuda_major is None:
        parser.error("--cuda-major is required for JSON output")

    # Apply global settings
    global VERBOSE, QUIET
    VERBOSE = args.verbose
    QUIET = args.quiet
    if args.no_color:
        Colors.disable()

    # Inject nvbench stopping-criterion overrides into extra args, unless the
    # user already passed the same flag explicitly. This trims per-config
    # measurement time on the all-operator run while keeping noise well below
    # the --max-noise-pct gate.
    _set_nvbench_arguments(args)

    return args


def _print_banner(title: str):
    """Print a colored section banner."""
    print(f"\n{Colors.CYAN}{'=' * 60}{Colors.RESET}")
    print(f"{Colors.CYAN}{title:<60}{Colors.RESET}")
    print(f"{Colors.CYAN}{'=' * 60}{Colors.RESET}\n")


def _query_gpu_name() -> Optional[str]:
    """Return the first usable nvidia-smi GPU name, or None."""
    out = _nvidia_smi("--query-gpu=name", FORMAT_CSV_NOHEADER_TEXT, "-i", "0")
    return out.strip().splitlines()[0] if out and out.strip() else None


def _parse_jetson_metadata(release: str, power: str, clocks: str) -> dict:
    """Read board identity and active policy from the existing Jetson tools."""
    release_matches = re.findall(
        r"^# R(\d+) \(release\), REVISION: (\d+\.\d+),", release, re.MULTILINE
    )
    board = re.findall(r"^SOC family:(\S+)\s+Machine:(.+)$", clocks, re.MULTILINE)
    modes = re.findall(r"^NV Power Mode:\s*(\S+)\s*$", power, re.MULTILINE)
    clock_modes = re.findall(r"^NV Power Mode:\s*(\S+)\s*$", clocks, re.MULTILINE)
    gpu = re.findall(
        r"^GPU MinFreq=(\d+) MaxFreq=(\d+) CurrentFreq=(\d+)\s*$",
        clocks,
        re.MULTILINE,
    )
    if (
        len(release_matches) != 1
        or len(board) != 1
        or len(modes) != 1
        or not clock_modes
        or set(clock_modes) != set(modes)
        or len(gpu) != 1
    ):
        raise _ClockIneligibleError("missing or conflicting Jetson platform identity")
    minimum, maximum, current = map(int, gpu[0])
    if not (minimum > 0 and minimum == maximum == current):
        raise _ClockIneligibleError("Jetson GPU clock is not locked")
    return {
        "soc_family": board[0][0],
        "machine": board[0][1].strip(),
        "l4t_release": ".".join(release_matches[0]),
        "power_mode": modes[0],
        "gpu_min_clock_hz": minimum,
        "gpu_max_clock_hz": maximum,
        "gpu_current_clock_hz": current,
    }


def _query_jetson_metadata() -> dict:
    release_path = Path("/etc/nv_tegra_release")
    if not release_path.exists():
        return {}
    try:
        release = release_path.read_text()
        outputs = []
        for command in (
            ["nvpmodel", "-q"],
            ["jetson_clocks", "--show"],
        ):
            for prefix in ([], ["sudo", "-n"]):
                try:
                    result = subprocess.run(
                        prefix + command,
                        capture_output=True,
                        text=True,
                        timeout=10,
                        check=True,
                    )
                except (OSError, subprocess.SubprocessError):
                    if prefix:
                        raise
                else:
                    outputs.append(result.stdout)
                    break
    except (OSError, subprocess.SubprocessError) as exc:
        raise _ClockIneligibleError(
            "could not observe Jetson platform identity"
        ) from exc
    return _parse_jetson_metadata(release, *outputs)


def _require_gpu_name() -> str:
    """Return the GPU identity or reject a strict run before benchmarking."""
    gpu_name = _query_gpu_name()
    if gpu_name is None:
        raise _ClockIneligibleError("could not determine GPU identity")
    return gpu_name


def _baseline_config_paths(config_file: Optional[str]) -> Tuple[List[Path], Path]:
    sys.path.insert(0, str(Path(__file__).parent / "config"))
    from load_config import load_bench_manifest
    from workload_axes import sku_map_for_config

    if config_file is None:
        base_dir = DEFAULT_CONFIG_DIR
    else:
        config_path = Path(config_file).resolve()
        base_dir = config_path if config_path.is_dir() else config_path.parent

    manifest = load_bench_manifest(config_file)
    paths: List[Path] = []
    seen = set()
    for spec in manifest.values():
        raw_path = Path(spec["config"])
        if raw_path.is_absolute():
            path = raw_path
        elif raw_path.exists():
            path = raw_path.resolve()
        else:
            path = (base_dir / raw_path).resolve()
        if path not in seen:
            seen.add(path)
            paths.append(path)

    return paths, sku_map_for_config(config_file)


def _resolve_required_sm_clock(
    sku_map_path: Path,
    *,
    gpu_name: str,
    power_cap_w: Optional[int],
    cuda_major: Optional[int],
) -> Optional[int]:
    sku_map = load_sku_map(sku_map_path, strict=True)
    if gpu_name not in sku_map_gpu_names(sku_map):
        return None
    if power_cap_w is None:
        raise _ClockIneligibleError(
            f"could not determine power cap for mapped GPU {gpu_name}"
        )
    return required_clock_for_profile(
        sku_map,
        gpu_name=gpu_name,
        power_cap_w=power_cap_w,
        cuda_major=cuda_major,
    )


def _unique_column_value(df: pd.DataFrame, column: str):
    """Return the single value of a run-constant column, else None."""
    if column not in df.columns:
        return None
    values = {value for value in df[column].tolist() if pd.notna(value)}
    if len(values) != 1:
        return None
    value = values.pop()
    return value.item() if hasattr(value, "item") else value


def _git_revision() -> Optional[str]:
    # The CI runner pins the checkout to an explicit SHA, so prefer the parameter
    # it passes over asking git, which can disagree after a retry.
    for env_var in ("COMMIT_SHA", "GIT_COMMIT", "CI_COMMIT_SHA"):
        value = os.environ.get(env_var, "").strip()
        if value:
            return value
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.abspath(__file__)),
            capture_output=True,
            text=True,
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _run_metadata(args, df_combined: pd.DataFrame) -> dict:
    """Collect the provenance that makes an artifact keyable as a time series."""
    driver_version = _nvidia_smi(
        "--query-gpu=driver_version", FORMAT_CSV_NOHEADER_TEXT, "-i", "0", timeout=5.0
    )
    # Prefer what CI told us. The nightly job checks out a pinned SHA, so the
    # environment reports no branch and these vars are usually absent; the
    # drift analysis keys its series on this field.
    git_ref = (getattr(args, "git_ref", None) or "").strip()
    if not git_ref:
        for env_var in ("GIT_BRANCH", "CI_COMMIT_REF_NAME", "BRANCH_NAME"):
            git_ref = os.environ.get(env_var, "").strip()
            if git_ref:
                break
    return {
        "git_sha": _git_revision(),
        "git_ref": git_ref or None,
        # Read directly, never defaulted: if this flag is ever renamed the
        # artifact must fail loudly rather than quietly claim "not nightly",
        # which would silently drop every nightly run from the analysis.
        "run_context": args.run_context,
        "is_nightly": args.run_context == "nightly",
        # True when the device is not a baseline SKU and the run is recorded
        # anyway. Those artifacts are measurements, not a pass/fail gate.
        "informative": bool(getattr(args, "informative", False)),
        "timestamp_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "cuda_major": args.cuda_major,
        "tier": args.tier,
        "gpu_name": _unique_column_value(df_combined, DEVICE_NAME_TEXT),
        "power_cap_w": _unique_column_value(df_combined, POWER_CAP_W_TEXT),
        "locked_sm_clock_mhz": _unique_column_value(
            df_combined, LOCKED_SM_CLOCK_MHZ_TEXT
        ),
        # An accepted -lgc request is insufficient: baseline-backed child
        # processes prove the active bin from device code before timing.
        "sm_clock_device_verified": _clock_lock_device_verified,
        "vbios_version": _unique_column_value(df_combined, VBIOS_VERSION_TEXT),
        "driver_version": (driver_version or "").strip() or None,
        "k8s_node_name": os.environ.get("K8S_NODE_NAME", "").strip() or None,
        **getattr(args, "measured_platform_metadata", {}),
    }


def _write_output_json(args, df_combined: pd.DataFrame) -> None:
    config_paths, sku_map_path = _baseline_config_paths(args.config_file)
    index = load_config_index(paths=config_paths, sku_map_path=sku_map_path)
    baseline_sku = getattr(args, "baseline_sku", None)
    if baseline_sku is None and getattr(args, "measured_platform_metadata", {}):
        baseline_sku = args.measured_workload_sku
    payload = baseline_payload_from_dataframe(
        df_combined,
        index=index,
        cuda_major=args.cuda_major,
        sku_map_path=sku_map_path,
        source=Path(args.output),
        baseline_sku=baseline_sku,
        allow_unmapped_sku=bool(getattr(args, "informative", False)),
    )
    if getattr(args, "informative", False):
        unmapped = sorted(
            {
                sku
                for case in payload.values()
                for sku in case
                if str(sku).startswith("unmapped_")
            }
        )
        if unmapped:
            log_info(
                "Informative run: device is not in sku_map.json; "
                f"recorded as {', '.join(unmapped)}"
            )
    document = build_baseline_document(
        payload, run_metadata=_run_metadata(args, df_combined)
    )
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, indent=4) + "\n")
    log_success(f"Results written to {out_path}")


def _write_output_csv(args, df_combined: pd.DataFrame) -> None:
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ResultsProcessor(
        args.max_noise_pct, args.max_perf_diff_pct, args.max_perf_diff_us
    ).finalize_for_output(df_combined.copy()).to_csv(out_path, index=False)
    log_success(f"Results written to {out_path}")


def _write_output(args, df_combined: pd.DataFrame) -> None:
    suffix = Path(args.output).suffix.lower()
    if suffix == ".json":
        _write_output_json(args, df_combined)
    else:
        _write_output_csv(args, df_combined)


def _run_one_benchmark(runner, path, config_key, args):
    """Run a single benchmark and update runner stats. Returns df or None."""
    runner.raw_output_dir = getattr(args, "raw_output_dir", None)
    output_file, noise_pass = runner.run_benchmark(path, args.bench_args, config_key)
    runner.summary.total += 1
    if output_file:
        results_before = len(runner.results)
        collect_pass = runner.collect_results(output_file, config_key)
        # Always return df if results were collected, regardless of noise
        if len(runner.results) > results_before:
            runner.summary.successful += 1 if (noise_pass and collect_pass) else 0
            runner.summary.failed += 0 if (noise_pass and collect_pass) else 1
            return runner.results[-1]
    runner.summary.failed += 1
    return None


def _benchmark_validation_passed(
    df_op: pd.DataFrame, processor: ResultsProcessor, check_parity: bool
) -> bool:
    """Check scoped validation and require valid GPU timing in every row."""
    if df_op is None or len(df_op) == 0:
        return False
    gpu_times = df_op[GPU_TIME_TEXT]
    if gpu_times.isna().any() or (gpu_times <= 0).any():
        return False
    return not processor.validate(df_op, check_parity=check_parity).has_errors


def _benchmark_failure_description(row):
    status = row["Status"]
    # Extract the reason from "FAIL (reason)" format
    if "(" in status and ")" in status:
        _, _, after = status.partition("(")
        reason, _, _ = after.rpartition(")")
    else:
        reason = "unknown"
    # Build a descriptive message
    config_parts = []
    if "InOutDataType" in row and pd.notna(row["InOutDataType"]):
        config_parts.append(str(row["InOutDataType"]))
    if "shape" in row and pd.notna(row["shape"]):
        config_parts.append(str(row["shape"]))
    config_str = ", ".join(config_parts) if config_parts else ""
    return f"{config_str}: {reason}" if config_str else reason


def _benchmark_failure_reasons(df_op: pd.DataFrame) -> List[str]:
    """Extract failure reasons from Status column for failed rows."""
    if df_op is None or "Status" not in df_op.columns:
        return []
    failed = df_op[df_op["Status"].str.contains("FAIL", na=False)]
    reasons = []
    for _, row in failed.drop_duplicates(subset=["Status"]).iterrows():
        reasons.append(_benchmark_failure_description(row))
    return reasons


def _measure_benchmark_pair(
    args, cpp_runner, python_runner, config_key, cpp_path, py_path
):
    op_start = time.time()

    # Save state before running (for potential rollback on retry)
    cpp_results_before = len(cpp_runner.results) if cpp_runner else 0
    py_results_before = len(python_runner.results) if python_runner else 0

    cpp_df = (
        _run_one_benchmark(cpp_runner, cpp_path, config_key, args)
        if cpp_runner and cpp_path
        else None
    )
    py_df = (
        _run_one_benchmark(python_runner, py_path, config_key, args)
        if python_runner and py_path
        else None
    )
    op_elapsed = time.time() - op_start
    return cpp_df, py_df, op_elapsed, cpp_results_before, py_results_before


def _rollback_benchmark_pair(
    cpp_runner, python_runner, cpp_results_before, py_results_before, df_op
):
    # Print failure reasons before retrying
    if not QUIET:
        reasons = _benchmark_failure_reasons(df_op)
        for reason in reasons:
            print(f"{Colors.RED}    ✗ {reason}{Colors.RESET}")
    # Rollback: remove results added in this attempt for retry
    if cpp_runner and len(cpp_runner.results) > cpp_results_before:
        cpp_runner.results.pop()
    if python_runner and len(python_runner.results) > py_results_before:
        python_runner.results.pop()


def _announce_benchmark_retry(attempt, args, config_key):
    if not QUIET:
        print(
            f"{Colors.YELLOW}  Retry {attempt - 1}/{args.max_retries} "
            f"for {config_key}{Colors.RESET}"
        )


def _retry_benchmark_pair(
    args, cpp_runner, python_runner, processor, config_key, cpp_path, py_path
):
    total_retries = 0
    max_attempts = args.max_retries + 1
    best_df_op = None
    validation_passed = False

    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            total_retries += 1
            _announce_benchmark_retry(attempt, args, config_key)

        cpp_df, py_df, op_elapsed, cpp_results_before, py_results_before = (
            _measure_benchmark_pair(
                args, cpp_runner, python_runner, config_key, cpp_path, py_path
            )
        )

        # Process results for this operator
        dfs = [df for df in [cpp_df, py_df] if df is not None]
        if dfs:
            has_both = cpp_df is not None and py_df is not None
            df_op = processor.process(dfs, compute_parity=has_both)

            validation_passed = _benchmark_validation_passed(
                df_op, processor, check_parity=has_both
            )

            if validation_passed or attempt == max_attempts:
                # Keep these results (passed or last attempt)
                best_df_op = df_op
                break
            else:
                _rollback_benchmark_pair(
                    cpp_runner,
                    python_runner,
                    cpp_results_before,
                    py_results_before,
                    df_op,
                )
        else:
            # No results collected, can't retry
            break
    return best_df_op, attempt, op_elapsed, total_retries


def _run_benchmark_pair(
    args, cpp_runner, python_runner, processor, pair, idx, pair_count
):
    config_key, cpp_path, py_path = pair
    if not QUIET:
        print(f"\n{Colors.BOLD}[{idx}/{pair_count}] {config_key}{Colors.RESET}")

    best_df_op, attempt, op_elapsed, total_retries = _retry_benchmark_pair(
        args, cpp_runner, python_runner, processor, config_key, cpp_path, py_path
    )

    if best_df_op is not None and not QUIET:
        print_parity_summary_table(best_df_op)

    if not QUIET:
        retry_info = f" (after {attempt - 1} retries)" if attempt > 1 else ""
        print(
            f"{Colors.GRAY}  Completed in {op_elapsed:.2f}s{retry_info}{Colors.RESET}"
        )
    return total_retries


def _validate_workload_selection(config, selected_keys, requested_sku, measured_sku):
    if not requested_sku or requested_sku == measured_sku:
        return
    if any("sku_shapes" in config.get(key, {}) for key in selected_keys):
        if not measured_sku:
            raise BaselineError(
                f"explicit baseline SKU {requested_sku!r} requires a resolved "
                "measured SKU for a per-SKU workload"
            )
        raise BaselineError(
            f"explicit baseline SKU {requested_sku!r} differs from measured mapped "
            f"SKU {measured_sku!r} for a per-SKU workload"
        )


def _run_paired_benchmarks(args) -> tuple:
    """Run C++/Python benchmark pairs per operator with immediate parity check."""
    # Create runners
    cpp_runner = (
        CppBenchmarkRunner(
            bench_folder=args.bench_folder,
            operators=args.operators,
            keep_outputs=args.keep_outputs,
            max_noise_pct=args.max_noise_pct,
            config_file=args.config_file,
            tiers=args.tiers,
            config_keys=args.config_keys,
            warmup_cap=args.warmup_cap,
            workload_sku=getattr(args, "workload_sku", None),
        )
        if args.lang in ["cpp", "both"]
        else None
    )

    python_runner = (
        PythonBenchmarkRunner(
            bench_folder=args.bench_folder,
            operators=args.operators,
            keep_outputs=args.keep_outputs,
            max_noise_pct=args.max_noise_pct,
            config_file=args.config_file,
            tiers=args.tiers,
            config_keys=args.config_keys,
            warmup_cap=args.warmup_cap,
            workload_sku=getattr(args, "workload_sku", None),
        )
        if args.lang in ["python", "both"]
        else None
    )

    pairs = discover_operator_pairs(cpp_runner, python_runner, args.config_keys)
    if not pairs:
        log_error("No benchmarks found to run")
        sys.exit(1)

    for runner in (cpp_runner, python_runner):
        if runner is not None:
            _validate_workload_selection(
                getattr(runner, "config", {}),
                [key for key, _, _ in pairs],
                getattr(args, "baseline_sku", None),
                getattr(args, "measured_workload_sku", None),
            )

    _print_banner("=== Running Benchmarks ===")
    log_info(f"GPU: {_clock_policy_gpu_name or _query_gpu_name() or 'Unknown GPU'}")
    log_info(f"Found {len(pairs)} benchmarks")
    if args.warmup_cap is not None:
        log_info(f"Warmup iterations capped at {args.warmup_cap}")

    processor = ResultsProcessor(
        args.max_noise_pct, args.max_perf_diff_pct, args.max_perf_diff_us
    )

    # Collect all operator results in memory, then write one JSON artifact.
    total_retries = 0

    # Run each operator pair with retry logic
    for idx, (config_key, cpp_path, py_path) in enumerate(pairs, 1):
        total_retries += _run_benchmark_pair(
            args,
            cpp_runner,
            python_runner,
            processor,
            (config_key, cpp_path, py_path),
            idx,
            len(pairs),
        )

    if total_retries > 0:
        log_info(f"Total retries across all operators: {total_retries}")

    return cpp_runner, python_runner


def _process_and_validate(args, cpp_runner, python_runner) -> tuple:
    """Process results and run validation checks."""
    all_results = []
    if cpp_runner and cpp_runner.results:
        all_results.extend(cpp_runner.results)
    if python_runner and python_runner.results:
        all_results.extend(python_runner.results)

    if not all_results:
        log_warning("No benchmark results were successfully processed.")
        sys.exit(1)

    compute_parity = args.lang == "both" and cpp_runner and python_runner
    processor = ResultsProcessor(
        args.max_noise_pct,
        args.max_perf_diff_pct,
        args.max_perf_diff_us,
        noise_scope=args.noise_scope,
    )
    df_combined = processor.process(all_results, compute_parity=compute_parity)

    validation_failed = False
    if not args.skip_validation:
        result = processor.validate(df_combined, check_parity=compute_parity)
        processor.print_noise_warnings(result)
        if result.has_errors:
            validation_failed = True
            processor.print_errors(result)
        else:
            log_success(
                f"All validations passed (noise <{args.max_noise_pct}%, "
                f"perf diff <{args.max_perf_diff_pct}% AND <{args.max_perf_diff_us:.0f}us)"
            )

    return df_combined, validation_failed


def _summary_configuration_counts(df_combined):
    num_operators = (
        df_combined["Benchmark"].nunique() if "Benchmark" in df_combined.columns else 0
    )
    config_cols = get_config_cols(df_combined)
    num_configs = (
        len(df_combined.groupby(config_cols, dropna=False))
        if config_cols
        else len(df_combined)
    )

    failed_configs = 0
    if "Status" in df_combined.columns and config_cols:
        for _, group in df_combined.groupby(config_cols, dropna=False):
            if group["Status"].str.contains("FAIL").any():
                failed_configs += 1
    return num_operators, num_configs, failed_configs


def _append_noise_statistics(stats, rows, label):
    if len(rows) == 0:
        return
    noise_pct = rows[GPU_NOISE_TEXT].mean()
    noise_us = (
        rows[GPU_NOISE_TIME_TEXT].mean()
        if GPU_NOISE_TIME_TEXT in rows.columns
        else None
    )
    if noise_us is not None:
        stats.append(f"{label} noise: ±{noise_pct:.2f}% (±{noise_us:.1f}µs)")
    else:
        stats.append(f"{label} noise: ±{noise_pct:.2f}%")


def _append_overhead_statistics(stats, dataframe):
    if PY_OVERHEAD_PERCENT_TEXT not in dataframe.columns:
        return
    overhead_pct = dataframe[PY_OVERHEAD_PERCENT_TEXT].dropna()
    overhead_us = (
        dataframe[PY_OVERHEAD_TIME_TEXT].dropna()
        if PY_OVERHEAD_TIME_TEXT in dataframe.columns
        else None
    )
    if len(overhead_pct) == 0:
        return
    mean_overhead_pct = overhead_pct.mean()
    if overhead_us is not None and len(overhead_us) > 0:
        mean_overhead_us = overhead_us.mean()
        stats.append(
            f"Py overhead: +{mean_overhead_pct:.1f}% (+{mean_overhead_us:.0f}µs)"
        )
    else:
        stats.append(f"Py overhead: +{mean_overhead_pct:.1f}%")


def _summary_performance_statistics(dataframe):
    stats = []
    if "Language" in dataframe.columns and GPU_NOISE_TEXT in dataframe.columns:
        _append_noise_statistics(
            stats, dataframe[dataframe["Language"] == "cpp"], "C++"
        )
        _append_noise_statistics(
            stats, dataframe[dataframe["Language"] == "python"], "Py"
        )
        _append_overhead_statistics(stats, dataframe)
    return stats


def _print_final_summary(args, df_combined):
    """Print final summary statistics."""
    print(f"\n{Colors.BOLD}--- Summary ---{Colors.RESET}")
    num_operators, num_configs, failed_configs = _summary_configuration_counts(
        df_combined
    )

    passed = num_configs - failed_configs
    print(
        f"  Operators: {num_operators}, Configurations: {num_configs} "
        f"({passed} passed, {failed_configs} failed)"
    )
    print(f"  Output: {args.output}")

    stats = _summary_performance_statistics(df_combined)
    if stats:
        print(f"  {', '.join(stats)}")

    print(f"{Colors.GRAY}  View full results: cat {args.output}{Colors.RESET}")
    print(f"\n{Colors.BOLD}--- Benchmarking Complete ---{Colors.RESET}")


def _remove_benchmark_scratch_outputs(args, all_output_files):
    if not args.keep_outputs:
        for file_path in all_output_files:
            try:
                os.path.exists(file_path) and os.remove(file_path)
            except Exception:
                pass
        all_output_files and log_info(
            f"Cleaned up {len(all_output_files)} individual output file(s)"
        )


def main():
    global _clock_policy_gpu_name
    args = parse_args()

    # Lock SM clock + start clock sampler before any kernels run.  Cleanup
    # registered via atexit so we always reset the lock and flush the log.
    try:
        required_mhz = None
        profile_power_cap = None
        jetson = _query_jetson_metadata() if args.cuda_major is not None else {}
        args.measured_platform_metadata = {"jetson": jetson} if jetson else {}
        measured_platform_sku = None
        if jetson:
            _, sku_map_path = _baseline_config_paths(args.config_file)
            measured_platform_sku = resolve_sku_from_metadata(
                {"jetson": jetson, "cuda_major": args.cuda_major},
                {},
                sku_map_path=sku_map_path,
            )
            if measured_platform_sku is None and not getattr(
                args, "informative", False
            ):
                raise _ClockIneligibleError(
                    "observed Jetson platform has no matching SKU"
                )
            requested_sku = getattr(args, "baseline_sku", None)
            if requested_sku is not None and requested_sku != measured_platform_sku:
                raise BaselineError(
                    f"explicit baseline SKU {requested_sku!r} differs from "
                    f"measured Jetson SKU {measured_platform_sku!r}"
                )
        if args.run_context != "local" and not jetson:
            _, sku_map_path = _baseline_config_paths(args.config_file)
            _clock_policy_gpu_name = _require_gpu_name()
            profile_power_cap = query_power_cap_w()
            required_mhz = _resolve_required_sm_clock(
                sku_map_path,
                gpu_name=_clock_policy_gpu_name,
                power_cap_w=profile_power_cap,
                cuda_major=args.cuda_major,
            )
        else:
            _clock_policy_gpu_name = None
        out_dir = Path(args.output).parent
        out_dir.mkdir(parents=True, exist_ok=True)
        if jetson:
            # Jetson clocks are verified through its on-board tools above;
            # nvidia-smi clock requests do not control this integrated GPU.
            _write_gpu_fingerprint(str(out_dir))
        else:
            init_clock_control(
                out_dir=str(out_dir),
                required_mhz=required_mhz,
            )
    except (MissingClockProfileError, _ClockIneligibleError) as exc:
        log_error(str(exc))
        sys.exit(_CLOCK_INELIGIBLE_EXIT_CODE)
    except (BaselineError, _ClockRequestError, OSError) as exc:
        log_error(str(exc))
        sys.exit(1)

    args.workload_sku = getattr(args, "baseline_sku", None)
    args.measured_workload_sku = measured_platform_sku
    workload_gpu_name = _clock_policy_gpu_name
    workload_clock = required_mhz
    if args.run_context == "local" and not jetson:
        _, sku_map_path = _baseline_config_paths(args.config_file)
        workload_gpu_name = _query_gpu_name()
    if workload_gpu_name is not None and not jetson:
        sku_map = load_sku_map(sku_map_path, strict=True)
        if args.run_context == "local" and workload_gpu_name in sku_map_gpu_names(
            sku_map
        ):
            # Match the metadata stamped on rows after local clock initialization.
            profile_power_cap = query_power_cap_w()
            workload_clock = query_locked_sm_clock_mhz()
        args.measured_workload_sku = resolve_sku_from_metadata(
            {
                "gpu_name": workload_gpu_name,
                "power_cap_w": profile_power_cap,
                "locked_sm_clock_mhz": workload_clock,
                "cuda_major": args.cuda_major,
            },
            sku_map,
        )
    if args.workload_sku is None:
        args.workload_sku = args.measured_workload_sku or "default"
    cpp_runner, python_runner = _run_paired_benchmarks(args)
    df_combined, validation_failed = _process_and_validate(
        args, cpp_runner, python_runner
    )

    output_failed = False
    try:
        _write_output(args, df_combined)
    except BaselineError as exc:
        output_failed = True
        log_error(f"Failed to write benchmark output: {exc}")

    # Cleanup internal nvbench scratch files unless requested for debugging.
    all_output_files = (cpp_runner.output_files if cpp_runner else []) + (
        python_runner.output_files if python_runner else []
    )
    _remove_benchmark_scratch_outputs(args, all_output_files)

    _print_final_summary(args, df_combined)
    if validation_failed:
        log_error("Benchmarking completed with validation errors")
    if output_failed:
        log_error("Benchmark output was not written")
    # A finished informative run is a measurement. Noise, parity, and an
    # unmapped SKU stay in the log and the JSON; they do not fail the process.
    if getattr(args, "informative", False):
        sys.exit(0)
    sys.exit(1 if validation_failed or output_failed else 0)


if __name__ == "__main__":
    main()
