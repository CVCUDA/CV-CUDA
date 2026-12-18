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

"""Shared helpers for JSON-backed benchmark baselines.

The benchmark config files are human-authored; the nested ``baselines`` blocks
are machine-owned. This module centralizes the rules that turn benchmark result
rows into stable case keys and validate the JSON baseline payloads so compare,
update, and validation all agree on row identity.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, replace as dataclass_replace
from itertools import product
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

if TYPE_CHECKING:
    import pandas as pd

from config.workload_axes import DEFAULT_WORKLOAD_SKU, resolve_workload, workload_skus

from .quality import (
    BASELINE_REFRESH_INCOMPLETE_FIELD,
    BenchmarkQualityCriteria,
    DEFAULT_BENCHMARK_QUALITY,
)

BENCH_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_DIR = BENCH_DIR / "config"
DEFAULT_OPERATORS_DIR = DEFAULT_CONFIG_DIR / "operators"
DEFAULT_SKU_MAP_PATH = DEFAULT_CONFIG_DIR / "sku_map.json"
DEFAULT_MAX_BASELINE_REGRESSION_PCT = 10.0
# Measurements from a GPU that is not a baseline target. Drift can chart the
# stem. Committed baseline files still reject it: it is not in sku_map.json.
UNMAPPED_SKU_PREFIX = "unmapped_"
SUPPORTED_CUDA_MAJORS = (12, 13)
SkuKey = Tuple[str, Optional[int], int, int]

CONFIG_KEY_COLUMN = "config_key"
DEVICE_NAME_COLUMN = "Device Name"
POWER_CAP_COLUMN = "Power Cap (W)"
LOCKED_CLOCK_COLUMN = "Locked SM Clock (MHz)"
VBIOS_COLUMN = "vBIOS Version"

LANGUAGES = frozenset({"cpp", "python"})
# Mirrors config.load_config.VALID_TIERS. Declared here too so a SKU policy can
# restrict which tiers it owes baselines for without importing the config loader.
TIERS = frozenset({"basic", "advanced"})

GPU_TIME_COLUMN = "GPU Time (µs)"
GPU_NOISE_US_COLUMN = "GPU Noise (µs)"
BWUTIL_COLUMN = "BWUtil"

RUN_REQUIRED_COLUMNS = frozenset(
    {
        CONFIG_KEY_COLUMN,
        "Benchmark",
        "Language",
        GPU_TIME_COLUMN,
        GPU_NOISE_US_COLUMN,
        BWUTIL_COLUMN,
        DEVICE_NAME_COLUMN,
        POWER_CAP_COLUMN,
        LOCKED_CLOCK_COLUMN,
    }
)

RUN_METADATA_COLUMNS = frozenset(
    {
        CONFIG_KEY_COLUMN,
        "Benchmark",
        "Language",
        "tier",
        GPU_TIME_COLUMN,
        "GPU Noise (%)",
        GPU_NOISE_US_COLUMN,
        "CPU Time (µs)",
        "CPU Noise (%)",
        "CPU Noise (µs)",
        "GlobalMem BW (bytes/sec)",
        BWUTIL_COLUMN,
        "Py overhead (%)",
        "Py overhead (µs)",
        "Status",
        DEVICE_NAME_COLUMN,
        POWER_CAP_COLUMN,
        LOCKED_CLOCK_COLUMN,
        VBIOS_COLUMN,
        "Device",
        "Skipped",
        "Samples",
        "Samples.1",
        "Batch GPU (sec)",
    }
)

METRIC_FIELDS_BY_LANGUAGE = {
    "cpp": ("gpu_time_us_cpp", "gpu_noise_us_cpp", "gpu_bwutil_cpp"),
    "python": ("gpu_time_us_python", "gpu_noise_us_python", "gpu_bwutil_python"),
}

BASELINE_METRIC_FIELDS = (
    "n_runs",
    "gpu_time_us_cpp",
    "gpu_time_us_python",
    "gpu_noise_us_cpp",
    "gpu_noise_us_python",
    "gpu_bwutil_cpp",
    "gpu_bwutil_python",
)
GPU_GAP_STDDEV_FIELD = "gpu_gap_stddev_us"

# Artifacts may either be a bare ``{case_key: {sku: metrics}}`` mapping (the
# original shape, still present in every previously uploaded artifact) or an
# enveloped document that carries run provenance alongside that same mapping.
# The nested mapping is byte-identical in both shapes so committed baselines and
# every consumer of them stay unchanged.
PAYLOAD_SCHEMA_FIELD = "schema_version"
PAYLOAD_BASELINES_FIELD = "baselines"
PAYLOAD_METADATA_FIELD = "run_metadata"
PAYLOAD_SCHEMA_VERSION = 1

DTYPE_MAP = {
    "U8": "uint8",
    "U16": "uint16",
    "U32": "uint32",
    "U64": "uint64",
    "I8": "int8",
    "I16": "int16",
    "I32": "int32",
    "I64": "int64",
    "F32": "float32",
    "F64": "float64",
}

_CASE_KEY_RE = re.compile(r"^([^\[\]]+)((?:\[[^\[\]=]+=[^\[\]]+\])*)$")
_CASE_AXIS_RE = re.compile(r"\[([^\[\]=]+)=([^\[\]]+)\]")


class BaselineError(RuntimeError):
    """Raised when baseline/config/run data violates the hard schema."""


class MissingClockProfileError(BaselineError):
    """Raised when a mapped GPU has no clock for its power/CUDA profile."""


class MissingClockConfigurationError(BaselineError):
    """A mapped GPU/power profile omits the requested CUDA major.

    This is intentionally outside ``MissingClockProfileError`` so callers
    classify it as a pool-wide configuration error rather than retrying nodes.
    """


@dataclass(frozen=True)
class AxisSpec:
    name: str
    kind: str
    values: Tuple[Any, ...]


@dataclass
class OperatorConfigFile:
    path: Path
    benchmark: str
    configs: Dict[str, Dict[str, Any]]
    raw: Dict[str, Any]
    new_shape: bool


@dataclass(frozen=True)
class ConfigRef:
    key: str
    benchmark: str
    path: Path
    entry: Dict[str, Any]
    sku_map_path: Optional[Path] = None

    @property
    def tier(self) -> Optional[str]:
        tier = self.entry.get("tier")
        return str(tier) if tier is not None else None

    @property
    def operator(self) -> str:
        return self.benchmark

    @property
    def case_axis_specs(self) -> Tuple[AxisSpec, ...]:
        return case_axis_specs(self.entry, sku_map_path=self.sku_map_path)


@dataclass
class ConfigIndex:
    refs_by_key: Dict[str, ConfigRef]
    refs_by_operator: Dict[str, List[ConfigRef]]
    docs_by_path: Dict[Path, OperatorConfigFile]
    sku_map_path: Optional[Path] = None

    def require(self, config_key: str) -> ConfigRef:
        ref = self.refs_by_key.get(config_key)
        if ref is None:
            raise BaselineError(
                f"config_key {config_key!r} does not exist in exactly one operator JSON"
            )
        return ref


@dataclass(frozen=True)
class RunMeasurement:
    config_key: str
    benchmark: str
    language: str
    case_key: str
    sku: str
    gpu_time_us: float
    gpu_noise_us: float
    gpu_bwutil: float
    source: Path
    row_number: int
    tier: Optional[str] = None


@dataclass(frozen=True)
class LanguageMetric:
    gpu_time_us: float
    gpu_noise_us: float
    gpu_bwutil: float


@dataclass(frozen=True)
class BaselineUpdate:
    config_key: str
    benchmark: str
    case_key: str
    sku: str
    n_runs: int
    language_metrics: Dict[str, LanguageMetric]
    # Unbiased sample standard deviation across paired artifact-level
    # (Python GPU time - C++ GPU time) gaps. It is absent when fewer than two
    # paired artifacts are available or the input aggregation lost pairing.
    gpu_gap_stddev_us: Optional[float] = None


@dataclass(frozen=True)
class SkuBaselinePolicy:
    languages: frozenset[str] = LANGUAGES
    n_runs: Optional[int] = None
    required: bool = True
    # The absolute parity limit is sized for the reference GPUs. A SKU whose kernels
    # run an order of magnitude slower reaches it on a binding overhead that the
    # relative limit reads as healthy, so it may raise the absolute one for itself.
    max_perf_diff_us: Optional[float] = None
    # A SKU that only ever measures some tiers owes baselines for those alone.
    # Jetson runs basic only, so requiring advanced rows there would demand data no
    # pipeline will ever produce.
    tiers: frozenset[str] = TIERS


def _gpu_gap_stats(
    update: BaselineUpdate,
) -> Optional[Tuple[int, float, float]]:
    """Return (count, mean, M2) when artifact-level gap dispersion is known."""
    cpp = update.language_metrics.get("cpp")
    python = update.language_metrics.get("python")
    if cpp is None or python is None:
        return None

    gap_mean = python.gpu_time_us - cpp.gpu_time_us
    if update.n_runs == 1:
        # A raw benchmark artifact is one valid paired gap observation, but one
        # observation cannot independently expose a sample standard deviation.
        return 1, gap_mean, 0.0
    if update.gpu_gap_stddev_us is None:
        return None
    return (
        update.n_runs,
        gap_mean,
        update.gpu_gap_stddev_us**2 * (update.n_runs - 1),
    )


def _pooled_gpu_gap_stddev(updates: Sequence[BaselineUpdate]) -> Optional[float]:
    """Pool paired-gap sample variances without assuming language independence."""
    count = 0
    mean = 0.0
    m2 = 0.0
    for update in updates:
        stats = _gpu_gap_stats(update)
        if stats is None:
            return None
        item_count, item_mean, item_m2 = stats
        combined_count = count + item_count
        if count:
            delta = item_mean - mean
            m2 += item_m2 + delta * delta * count * item_count / combined_count
            mean += delta * item_count / combined_count
        else:
            mean = item_mean
            m2 = item_m2
        count = combined_count

    if count < 2:
        return None
    return math.sqrt(max(m2, 0.0) / (count - 1))


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        # Keep case-key expansion and JSON validation stdlib-only for lightweight
        # lifecycle checks. Dataframe import/update paths load pandas on demand.
        import pandas as pd

        missing = pd.isna(value)
    except (ImportError, TypeError, ValueError):
        missing = False
    if isinstance(missing, bool) and missing:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    return False


def _finite_float(value: Any, *, label: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError) as exc:
        raise BaselineError(f"{label} must be numeric, got {value!r}") from exc
    if not math.isfinite(out):
        raise BaselineError(f"{label} must be finite, got {value!r}")
    return out


def _canonical_int(value: Any) -> str:
    raw = str(value).strip()
    try:
        number = float(raw)
    except ValueError as exc:
        raise BaselineError(f"expected integer axis value, got {value!r}") from exc
    if not math.isfinite(number) or not number.is_integer():
        raise BaselineError(f"expected integer axis value, got {value!r}")
    return str(int(number))


def _canonical_float(value: Any) -> str:
    raw = str(value).strip()
    try:
        number = float(raw)
    except ValueError as exc:
        raise BaselineError(
            f"expected floating-point axis value, got {value!r}"
        ) from exc
    if not math.isfinite(number):
        raise BaselineError(f"expected finite floating-point axis value, got {value!r}")
    return str(number)


def _declared_value_strings(spec: AxisSpec) -> List[str]:
    out: List[str] = []
    for value in spec.values:
        if spec.kind == "int64":
            out.append(_canonical_int(value))
        elif spec.kind == "float64":
            out.append(_canonical_float(value))
        elif spec.kind == "dtype":
            out.append(DTYPE_MAP.get(str(value).strip(), str(value).strip()))
        else:
            out.append(str(value).strip())
    return out


def canonical_axis_value(spec: AxisSpec, value: Any) -> str:
    if _is_missing(value):
        raise BaselineError(f"missing value for axis {spec.name!r}")

    if spec.kind == "int64":
        candidate = _canonical_int(value)
    elif spec.kind == "float64":
        candidate = _canonical_float(value)
    elif spec.kind == "dtype":
        candidate = DTYPE_MAP.get(str(value).strip(), str(value).strip())
    else:
        candidate = str(value).strip()

    declared = _declared_value_strings(spec)
    if candidate not in declared:
        raise BaselineError(
            f"axis {spec.name!r} value {candidate!r} is not declared "
            f"(allowed: {declared})"
        )
    return candidate


def case_axis_specs(
    entry: Dict[str, Any], *, sku: Optional[str] = None, sku_map_path=None
) -> Tuple[AxisSpec, ...]:
    try:
        entry = resolve_workload(
            entry,
            DEFAULT_WORKLOAD_SKU if is_unmapped_sku(str(sku)) else sku,
            sku_map_path=sku_map_path,
        )
    except ValueError as exc:
        raise BaselineError(str(exc)) from exc
    specs: List[AxisSpec] = [
        AxisSpec("InOutDataType", "dtype", tuple(entry.get("dtypes", [])))
    ]
    for group_name, kind in (
        ("string_axes", "string"),
        ("int64_axes", "int64"),
        ("float64_axes", "float64"),
    ):
        axes = entry.get(group_name, {})
        if not isinstance(axes, dict):
            raise BaselineError(f"{group_name} must be a dictionary")
        for axis_name, values in axes.items():
            if not isinstance(values, list):
                raise BaselineError(f"axis {axis_name!r} values must be a list")
            specs.append(AxisSpec(axis_name, kind, tuple(values)))
    return tuple(specs)


def case_key_from_axis_values(
    config_key: str, axis_values: Sequence[Tuple[str, str]]
) -> str:
    return str(config_key) + "".join(
        f"[{axis_name}={axis_value}]" for axis_name, axis_value in axis_values
    )


def expected_case_keys_for_entry(
    config_key: str,
    entry: Dict[str, Any],
    *,
    sku: Optional[str] = None,
    sku_map_path=None,
) -> List[str]:
    specs = case_axis_specs(entry, sku=sku, sku_map_path=sku_map_path)
    return [
        case_key_from_axis_values(
            config_key,
            [(spec.name, value) for spec, value in zip(specs, values)],
        )
        for values in product(*(_declared_value_strings(spec) for spec in specs))
    ]


def declared_case_keys_for_entry(
    config_key: str, entry: Dict[str, Any], *, sku_map_path=None
) -> List[str]:
    """Union for coverage accounting only; measurements must select their SKU."""
    try:
        skus = workload_skus(entry, sku_map_path=sku_map_path)
    except ValueError as exc:
        raise BaselineError(str(exc)) from exc
    return list(
        dict.fromkeys(
            case
            for sku in (None, *skus)
            for case in expected_case_keys_for_entry(
                config_key, entry, sku=sku, sku_map_path=sku_map_path
            )
        )
    )


def _planar_pairing_groups(configs, sku=None, *, sku_map_path=None):
    native_layouts = {"NCHW", "CHW"}
    fake_layouts = {"NCHW_FAKE", "CHW_FAKE"}
    groups: Dict[Tuple[str, Tuple[Tuple[str, str], ...]], Dict[str, List[str]]] = {}

    for config_key in sorted(configs):
        entry = configs[config_key]
        if not isinstance(entry, Mapping):
            raise BaselineError(f"config {config_key!r} must be an object")
        tier = str(entry.get("tier", ""))
        for case_key in expected_case_keys_for_entry(
            config_key, dict(entry), sku=sku, sku_map_path=sku_map_path
        ):
            _, axes = parse_case_key(case_key)
            axis_map = dict(axes)
            layout = axis_map.get("layout")
            if layout not in native_layouts | fake_layouts:
                continue
            signature = (
                tier,
                tuple(
                    sorted((name, value) for name, value in axes if name != "layout")
                ),
            )
            kind = "fake" if layout in fake_layouts else "native"
            groups.setdefault(signature, {"fake": [], "native": []})[kind].append(
                case_key
            )
    return groups


def _validate_declared_case_key(case_key, ref):
    if not workload_skus(ref.entry, sku_map_path=ref.sku_map_path):
        validate_case_key_for_config(case_key, ref)
    else:
        parse_case_key(case_key)
        if case_key not in declared_case_keys_for_entry(
            ref.key, ref.entry, sku_map_path=ref.sku_map_path
        ):
            raise BaselineError("case is not in any declared workload surface")


def _fake_planar_pairing_issues(configs, sku=None, *, sku_map_path=None):
    """Return deterministic violations of the FakePlanar comparison contract.

    Every FakePlanar case is an advanced-tier, Tensor-only reference row.  Its
    signature must have exactly one same-tier native-planar case after removing
    only the layout axis.  Native-only signatures are allowed because a benchmark
    may select a representative subset for layout-conversion comparisons.
    """

    groups = _planar_pairing_groups(configs, sku, sku_map_path=sku_map_path)

    issues = []
    for (tier, identity), cases in sorted(groups.items(), key=lambda item: item[0]):
        fake_cases = sorted(cases["fake"])
        if not fake_cases:
            continue
        native_cases = sorted(cases["native"])
        reasons = []
        if tier != "advanced":
            reasons.append(f"tier is {tier or '<missing>'}, expected advanced")
        if dict(identity).get("inputKind") != "Tensor":
            reasons.append("inputKind is not Tensor")
        if len(fake_cases) != 1:
            reasons.append(
                f"signature expands to {len(fake_cases)} FakePlanar cases, expected exactly 1"
            )
        if len(native_cases) != 1:
            reasons.append(
                f"found {len(native_cases)} same-tier native NCHW/CHW matches, expected exactly 1"
            )
        if reasons:
            issues.append(f"{', '.join(fake_cases)}: {'; '.join(reasons)}")
    return tuple(issues)


def fake_planar_pairing_issues(configs, *, sku_map_path=None):
    """Preserve exact native/FakePlanar pairing for each declared workload SKU."""
    issues = list(_fake_planar_pairing_issues(configs, sku_map_path=sku_map_path))
    try:
        skus = {
            sku
            for entry in configs.values()
            for sku in workload_skus(entry, sku_map_path=sku_map_path)
        }
    except ValueError as exc:
        raise BaselineError(str(exc)) from exc
    for sku in sorted(skus):
        issues.extend(
            f"{sku}: {issue}"
            for issue in _fake_planar_pairing_issues(
                configs, sku, sku_map_path=sku_map_path
            )
        )
    return tuple(issues)


def parse_case_key(case_key: str) -> Tuple[str, Tuple[Tuple[str, str], ...]]:
    match = _CASE_KEY_RE.fullmatch(case_key)
    if not match:
        raise BaselineError(
            f"invalid case key syntax {case_key!r}; expected "
            "'<config_key>[axis=value]...'"
        )
    config_key, axis_blob = match.groups()
    axes = tuple(_CASE_AXIS_RE.findall(axis_blob))
    if not axes or "".join(f"[{name}={value}]" for name, value in axes) != axis_blob:
        raise BaselineError(f"invalid axis syntax in case key {case_key!r}")
    return config_key, axes


def validate_case_key_for_config(
    case_key: str, ref: ConfigRef, *, sku: Optional[str] = None
) -> Tuple[Tuple[str, str], ...]:
    parsed_config_key, axes = parse_case_key(case_key)
    if parsed_config_key != ref.key:
        raise BaselineError(
            f"case key config {parsed_config_key!r} does not match nested "
            f"config {ref.key!r}"
        )

    specs = case_axis_specs(ref.entry, sku=sku, sku_map_path=ref.sku_map_path)
    expected_names = tuple(spec.name for spec in specs)
    actual_names = tuple(name for name, _ in axes)
    if actual_names != expected_names:
        raise BaselineError(
            f"case key {case_key!r} has axes {list(actual_names)}, expected "
            f"{list(expected_names)}"
        )

    canonical_axes: List[Tuple[str, str]] = []
    for spec, (_, raw_value) in zip(specs, axes):
        canonical = canonical_axis_value(spec, raw_value)
        if canonical != raw_value:
            raise BaselineError(
                f"case key {case_key!r} uses non-canonical value {raw_value!r} "
                f"for axis {spec.name!r}; expected {canonical!r}"
            )
        canonical_axes.append((spec.name, canonical))
    return tuple(canonical_axes)


def _read_json(path: Path) -> Dict[str, Any]:
    with open(path, "r") as f:
        raw = json.load(f)
    if not isinstance(raw, dict):
        raise BaselineError(f"{path}: JSON root must be an object")
    return raw


def _entry_without_benchmark(entry: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in entry.items() if k != "benchmark"}


def _split_nested_operator_payload(path, raw):
    benchmark = raw.get("benchmark")
    configs = raw.get("configs")
    if not isinstance(benchmark, str) or not benchmark:
        raise BaselineError(f"{path}: top-level 'benchmark' must be a string")
    if not isinstance(configs, dict):
        raise BaselineError(f"{path}: top-level 'configs' must be an object")
    for key, entry in configs.items():
        if not isinstance(key, str) or not key:
            raise BaselineError(f"{path}: config keys must be non-empty strings")
        if not isinstance(entry, dict):
            raise BaselineError(f"{path}: config {key!r} must be an object")
    return OperatorConfigFile(path, benchmark, configs, raw, True)


def split_operator_payload(path: Path, raw: Dict[str, Any]) -> OperatorConfigFile:
    if "configs" in raw or "benchmark" in raw:
        return _split_nested_operator_payload(path, raw)

    benchmark_values = {
        entry.get("benchmark")
        for entry in raw.values()
        if isinstance(entry, dict) and isinstance(entry.get("benchmark"), str)
    }
    if len(benchmark_values) != 1:
        raise BaselineError(
            f"{path}: old-shape operator config must contain exactly one "
            f"benchmark value, found {sorted(benchmark_values)!r}"
        )
    configs = {}
    for key, entry in raw.items():
        if not isinstance(key, str) or not key:
            raise BaselineError(f"{path}: config keys must be non-empty strings")
        if not isinstance(entry, dict):
            raise BaselineError(f"{path}: config {key!r} must be an object")
        configs[key] = _entry_without_benchmark(entry)
    return OperatorConfigFile(path, next(iter(benchmark_values)), configs, raw, False)


def split_operator_document(path: Path) -> OperatorConfigFile:
    return split_operator_payload(path, _read_json(path))


def operator_config_paths(operators_dir: Path = DEFAULT_OPERATORS_DIR) -> List[Path]:
    return sorted(Path(operators_dir).glob("*.json"))


def load_config_index(
    operators_dir: Path = DEFAULT_OPERATORS_DIR,
    paths: Optional[Sequence[Path]] = None,
    *,
    sku_map_path: Optional[Path] = None,
) -> ConfigIndex:
    docs: Dict[Path, OperatorConfigFile] = {}
    refs_by_key: Dict[str, ConfigRef] = {}
    refs_by_operator: Dict[str, List[ConfigRef]] = {}
    duplicates: Dict[str, List[Path]] = {}

    selected_paths = [
        Path(p)
        for p in (paths if paths is not None else operator_config_paths(operators_dir))
    ]
    for path in selected_paths:
        doc = split_operator_document(path)
        docs[path] = doc
        for config_key, entry in doc.configs.items():
            try:
                workload_skus(entry, sku_map_path=sku_map_path)
            except ValueError as exc:
                raise BaselineError(f"{path}: {config_key}: {exc}") from exc
            if config_key in refs_by_key:
                duplicates.setdefault(
                    config_key, [refs_by_key[config_key].path]
                ).append(path)
                continue
            ref = ConfigRef(config_key, doc.benchmark, path, entry, sku_map_path)
            refs_by_key[config_key] = ref
            refs_by_operator.setdefault(doc.benchmark, []).append(ref)

    if duplicates:
        details = ", ".join(
            f"{key}: {[str(p) for p in paths]}" for key, paths in duplicates.items()
        )
        raise BaselineError(f"duplicate config key(s): {details}")

    return ConfigIndex(refs_by_key, refs_by_operator, docs, sku_map_path)


def operator_document_to_new_shape(doc: OperatorConfigFile) -> Dict[str, Any]:
    if doc.new_shape:
        return doc.raw

    configs: Dict[str, Dict[str, Any]] = {}
    for key, entry in doc.configs.items():
        configs[key] = _entry_without_benchmark(entry)
    return {"benchmark": doc.benchmark, "configs": configs}


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=4) + "\n")


def row_axis_values(
    row: pd.Series, ref: ConfigRef, *, sku: Optional[str] = None
) -> Tuple[Tuple[str, str], ...]:
    expected_specs = case_axis_specs(ref.entry, sku=sku, sku_map_path=ref.sku_map_path)
    expected_names = {spec.name for spec in expected_specs}

    extra_axes = [
        column
        for column in row.index
        if column not in RUN_METADATA_COLUMNS
        and not column.startswith("Unnamed:")
        and column not in expected_names
        and not _is_missing(row[column])
    ]
    if extra_axes:
        raise BaselineError(
            f"unknown non-metadata axis column(s) for config {ref.key!r}: "
            f"{extra_axes}"
        )

    axis_values: List[Tuple[str, str]] = []
    for spec in expected_specs:
        if spec.name not in row.index or _is_missing(row[spec.name]):
            if len(spec.values) != 1:
                raise BaselineError(
                    f"row for config {ref.key!r} is missing axis column "
                    f"{spec.name!r}"
                )
            raw_value = spec.values[0]
        else:
            raw_value = row[spec.name]
        axis_values.append((spec.name, canonical_axis_value(spec, raw_value)))
    return tuple(axis_values)


def case_key_from_row(
    row: pd.Series, ref: ConfigRef, *, sku: Optional[str] = None
) -> str:
    return case_key_from_axis_values(ref.key, row_axis_values(row, ref, sku=sku))


def sku_key_from_metadata(
    metadata: Mapping[str, Any],
    *,
    allow_any_power: bool = False,
) -> Optional[SkuKey]:
    """Normalize device metadata into the key used by ``sku_map.json``."""
    try:
        return (
            str(metadata["gpu_name"]).strip(),
            (
                None
                if allow_any_power and metadata["power_cap_w"] is None
                else int(round(float(metadata["power_cap_w"])))
            ),
            int(round(float(metadata["locked_sm_clock_mhz"]))),
            int(metadata["cuda_major"]),
        )
    except (KeyError, TypeError, ValueError):
        return None


def resolve_sku_from_metadata(
    metadata: Mapping[str, Any],
    sku_map: Mapping[SkuKey, str],
    *,
    sku_map_path: Optional[Path] = DEFAULT_SKU_MAP_PATH,
) -> Optional[str]:
    """Route measured metadata, including explicitly power-independent profiles."""
    if "jetson" in metadata:
        platform = metadata["jetson"]
        if not isinstance(platform, dict) or not platform:
            return None
        raw = _load_sku_map_document(sku_map_path, strict=True)
        matches = {
            entry["stem"]
            for entry in raw.get("entries", [])
            if entry.get("routing") == "explicit"
            and entry.get("measured_platform") == platform
            and entry.get("cuda_major") == metadata.get("cuda_major")
        }
        return next(iter(matches)) if len(matches) == 1 else None
    key = sku_key_from_metadata(metadata)
    if key is None:
        return None
    name, _power, clock, cuda_major = key
    return sku_map.get(key) or sku_map.get((name, None, clock, cuda_major))


def _load_sku_map_document(
    sku_map_path: Optional[Path], *, strict: bool
) -> Mapping[str, Any]:
    if not sku_map_path or not Path(sku_map_path).is_file():
        if strict:
            raise BaselineError(f"sku_map.json not found at {sku_map_path}")
        return {}
    try:
        raw = json.loads(Path(sku_map_path).read_text())
    except (OSError, json.JSONDecodeError) as exc:
        if strict:
            raise BaselineError(
                f"could not parse sku_map.json at {sku_map_path}"
            ) from exc
        return {}
    if not isinstance(raw, dict):
        if strict:
            raise BaselineError("sku_map.json root must be an object")
        return {}
    return raw


def _sku_map_identity(idx, entry, strict):
    if entry.get("routing") == "explicit":
        return
    key = sku_key_from_metadata(entry, allow_any_power=True)
    if key is None:
        if strict:
            raise BaselineError(f"invalid sku_map.json entry #{idx}: {entry!r}")
        return
    if key[3] not in SUPPORTED_CUDA_MAJORS:
        if strict:
            raise BaselineError(
                f"unsupported CUDA major {key[3]} in sku_map.json entry #{idx}"
            )
        return
    try:
        stem = str(entry["stem"])
    except (KeyError, TypeError, ValueError) as exc:
        if strict:
            raise BaselineError(
                f"invalid sku_map.json entry #{idx}: {entry!r}"
            ) from exc
        return
    return key, stem


def _add_sku_mapping(idx, entry, strict, out, ambiguous_keys, profile_clocks):
    identity = _sku_map_identity(idx, entry, strict)
    if identity is None:
        return
    key, stem = identity
    if key in ambiguous_keys:
        return
    if strict and any(
        name == key[0]
        and cuda == key[3]
        and power != key[1]
        and (power is None or key[1] is None)
        for name, power, _clock, cuda in out
    ):
        raise BaselineError(f"overlapping power profiles for {key[0]} / CUDA {key[3]}")
    profile = (key[0], key[1], key[3])
    previous_clock = profile_clocks.get(profile)
    if strict and previous_clock is not None and previous_clock != key[2]:
        raise BaselineError(
            "multiple SM clock targets match hardware profile "
            f"{profile[0]} @ {profile[1]}W / CUDA {profile[2]}: "
            f"{sorted({previous_clock, key[2]}, reverse=True)}"
        )
    profile_clocks[profile] = key[2]
    if key in out and out[key] != stem:
        message = (
            "multiple SKU stems match hardware "
            f"{key[0]} @ {key[1]}W / {key[2]}MHz / CUDA {key[3]}: "
            f"{sorted({out[key], stem})}"
        )
        if strict:
            raise BaselineError(message)
        del out[key]
        ambiguous_keys.add(key)
        return
    out[key] = stem


def load_sku_map(
    sku_map_path: Optional[Path] = DEFAULT_SKU_MAP_PATH, *, strict: bool = False
) -> Dict[SkuKey, str]:
    raw = _load_sku_map_document(sku_map_path, strict=strict)

    out: Dict[SkuKey, str] = {}
    ambiguous_keys: Set[SkuKey] = set()
    profile_clocks: Dict[Tuple[str, Optional[int], int], int] = {}
    for idx, entry in enumerate(raw.get("entries", [])):
        _add_sku_mapping(idx, entry, strict, out, ambiguous_keys, profile_clocks)
    return out


def sku_map_gpu_names(
    sku_map: Mapping[SkuKey, str],
) -> Set[str]:
    """Return the GPU models represented by a loaded SKU map."""
    return {name for name, _power, _clock, _cuda in sku_map}


def profiles_for_gpu(
    sku_map: Mapping[SkuKey, str], gpu_name: str
) -> List[Tuple[Optional[int], int, int]]:
    """Return the sorted ``(power, clock, CUDA)`` profiles for one GPU."""
    return sorted(
        {
            (power, clock, cuda)
            for name, power, clock, cuda in sku_map
            if name == gpu_name
        },
        key=lambda profile: (
            profile[0] if profile[0] is not None else -1,
            *profile[1:],
        ),
    )


def validate_sku_map_cuda_coverage(
    sku_map: Mapping[SkuKey, str],
) -> None:
    """Require every mapped GPU/power profile for each supported CUDA major."""
    required_cuda_majors = set(SUPPORTED_CUDA_MAJORS)
    cuda_by_profile: Dict[Tuple[str, Optional[int]], Set[int]] = {}
    for gpu_name, power_cap_w, _clock, cuda_major in sku_map:
        cuda_by_profile.setdefault((gpu_name, power_cap_w), set()).add(cuda_major)
    incomplete = {
        profile: sorted(required_cuda_majors - cuda_majors)
        for profile, cuda_majors in cuda_by_profile.items()
        if not required_cuda_majors.issubset(cuda_majors)
    }
    if incomplete:
        raise BaselineError(f"SKU profiles missing CUDA major coverage: {incomplete}")


def required_clock_for_profile(
    sku_map: Mapping[SkuKey, str],
    *,
    gpu_name: str,
    power_cap_w: Optional[int],
    cuda_major: Optional[int],
) -> int:
    """Resolve the one configured clock for a mapped GPU profile."""
    targets = {
        clock
        for power, clock, cuda in profiles_for_gpu(sku_map, gpu_name)
        if (power is None or power == power_cap_w) and cuda == cuda_major
    }
    if not targets:
        available_cuda = sorted(
            {
                cuda
                for power, _clock, cuda in profiles_for_gpu(sku_map, gpu_name)
                if power is None or power == power_cap_w
            }
        )
        if available_cuda:
            raise MissingClockConfigurationError(
                f"no SM clock target is configured for {gpu_name} @ {power_cap_w}W "
                f"/ CUDA {cuda_major}; configured CUDA majors: {available_cuda}"
            )
        raise MissingClockProfileError(
            f"no baseline-backed SM clock target matches {gpu_name} @ "
            f"{power_cap_w}W / CUDA {cuda_major}"
        )
    return next(iter(targets))


def _sku_policy_values(entry):
    stem = str(entry["stem"])
    baseline = entry.get("baseline", {})
    if not isinstance(baseline, dict):
        raise TypeError("baseline must be an object")
    languages = frozenset(baseline.get("languages", LANGUAGES))
    if not languages or (languages <= LANGUAGES) is False:
        raise ValueError(f"invalid languages {sorted(languages)}")
    n_runs = baseline.get("n_runs")
    if n_runs is not None and (
        isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs <= 0
    ):
        raise ValueError(f"invalid n_runs {n_runs!r}")
    required = baseline.get("required", True)
    if not isinstance(required, bool):
        raise TypeError("required must be boolean")
    tiers = frozenset(baseline.get("tiers", TIERS))
    if not tiers or (tiers <= TIERS) is False:
        raise ValueError(f"invalid tiers {sorted(tiers)}")
    max_perf_diff_us = baseline.get("max_perf_diff_us")
    if max_perf_diff_us is not None and (
        isinstance(max_perf_diff_us, bool)
        or not isinstance(max_perf_diff_us, (int, float))
        or max_perf_diff_us <= 0
    ):
        raise ValueError(f"invalid max_perf_diff_us {max_perf_diff_us!r}")
    return stem, languages, n_runs, required, tiers, max_perf_diff_us


def _add_sku_policy(idx, entry, strict, out):
    try:
        stem, languages, n_runs, required, tiers, max_perf_diff_us = _sku_policy_values(
            entry
        )
    except (KeyError, TypeError, ValueError) as exc:
        if strict:
            raise BaselineError(
                f"invalid sku_map.json baseline policy entry #{idx}: {entry!r}"
            ) from exc
        return
    policy = SkuBaselinePolicy(
        languages=languages,
        n_runs=n_runs,
        required=required,
        tiers=tiers,
        max_perf_diff_us=max_perf_diff_us,
    )
    if stem in out and out[stem] != policy:
        if strict:
            raise BaselineError(f"conflicting sku_map.json policies for stem {stem!r}")
        return
    out[stem] = policy


def load_sku_policies(
    sku_map_path: Optional[Path] = DEFAULT_SKU_MAP_PATH, *, strict: bool = False
) -> Dict[str, SkuBaselinePolicy]:
    raw = _load_sku_map_document(sku_map_path, strict=strict)

    out: Dict[str, SkuBaselinePolicy] = {}
    for idx, entry in enumerate(raw.get("entries", [])):
        _add_sku_policy(idx, entry, strict, out)
    return out


def explicit_routing_stems(
    sku_map_path: Optional[Path] = DEFAULT_SKU_MAP_PATH, *, strict: bool = False
) -> Set[str]:
    """Stems selected by BASELINE_SKU rather than discovered by nvidia-smi.

    Launch selection is explicit; measured_platform profiles independently
    establish the physical identity when the board exposes those observations.
    """
    raw = _load_sku_map_document(sku_map_path, strict=strict)
    out: Set[str] = set()
    for entry in raw.get("entries", []):
        if entry.get("routing") != "explicit":
            continue
        try:
            out.add(str(entry["stem"]))
        except (KeyError, TypeError, ValueError):
            if strict:
                raise BaselineError(f"invalid explicit sku_map.json entry: {entry!r}")
    return out


def sku_stems(
    sku_map_path: Optional[Path] = DEFAULT_SKU_MAP_PATH, *, strict: bool = False
) -> Set[str]:
    return set(load_sku_policies(sku_map_path, strict=strict))


def unmapped_sku_stem(name: str, cap: int, clock: int, cuda_major: int) -> str:
    """Stable artifact key for a device sku_map.json does not route."""
    raw = f"{UNMAPPED_SKU_PREFIX}{name}_{cap}W_{clock}MHz_CUDA{cuda_major}"
    stem = re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_")
    if not stem.startswith(UNMAPPED_SKU_PREFIX) or stem == UNMAPPED_SKU_PREFIX:
        raise BaselineError(f"could not name an unmapped SKU for {name!r}")
    return stem


def is_unmapped_sku(sku: str) -> bool:
    return sku.startswith(UNMAPPED_SKU_PREFIX) and sku != UNMAPPED_SKU_PREFIX


def resolve_sku_for_row(
    row: pd.Series, sku_map: Dict[SkuKey, str], cuda_major: int
) -> str:
    missing = [
        column
        for column in (DEVICE_NAME_COLUMN, POWER_CAP_COLUMN, LOCKED_CLOCK_COLUMN)
        if column not in row.index or _is_missing(row[column])
    ]
    if missing:
        raise BaselineError(f"missing SKU routing column(s): {missing}")
    name = str(row[DEVICE_NAME_COLUMN]).strip()
    cap = int(round(_finite_float(row[POWER_CAP_COLUMN], label=POWER_CAP_COLUMN)))
    clock = int(
        round(_finite_float(row[LOCKED_CLOCK_COLUMN], label=LOCKED_CLOCK_COLUMN))
    )
    sku = resolve_sku_from_metadata(
        {
            "gpu_name": name,
            "power_cap_w": cap,
            "locked_sm_clock_mhz": clock,
            "cuda_major": cuda_major,
        },
        sku_map,
    )
    if not sku:
        raise BaselineError(
            f"({name!r}, {cap!r}, {clock!r}, CUDA {cuda_major}) is not in sku_map.json"
        )
    return sku


def _row_label(path: Path, row_number: int) -> str:
    return f"{path}:{row_number}"


def measurement_from_row(
    row: pd.Series,
    *,
    source: Path,
    row_number: int,
    index: ConfigIndex,
    sku_map: Dict[SkuKey, str],
    cuda_major: int,
    baseline_sku: Optional[str] = None,
    allow_unmapped_sku: bool = False,
) -> RunMeasurement:
    config_key = str(row[CONFIG_KEY_COLUMN]).strip()
    ref = index.require(config_key)

    benchmark = str(row["Benchmark"]).strip()
    if benchmark != ref.benchmark:
        raise BaselineError(
            f"Benchmark {benchmark!r} does not match config {config_key!r}'s "
            f"operator {ref.benchmark!r}"
        )

    language = str(row["Language"]).strip()
    if language not in LANGUAGES:
        raise BaselineError(
            f"Language must be one of {sorted(LANGUAGES)}, got {language!r}"
        )

    if baseline_sku:
        sku = baseline_sku
    else:
        try:
            sku = resolve_sku_for_row(row, sku_map, cuda_major)
        except BaselineError as exc:
            if not (allow_unmapped_sku and "is not in sku_map.json" in str(exc)):
                raise
            name = str(row[DEVICE_NAME_COLUMN]).strip()
            cap = int(
                round(_finite_float(row[POWER_CAP_COLUMN], label=POWER_CAP_COLUMN))
            )
            clock = int(
                round(
                    _finite_float(row[LOCKED_CLOCK_COLUMN], label=LOCKED_CLOCK_COLUMN)
                )
            )
            sku = unmapped_sku_stem(name, cap, clock, cuda_major)
    gpu_time_us = _finite_float(row[GPU_TIME_COLUMN], label=GPU_TIME_COLUMN)
    gpu_noise_us = _finite_float(row[GPU_NOISE_US_COLUMN], label=GPU_NOISE_US_COLUMN)
    gpu_bwutil = _finite_float(row[BWUTIL_COLUMN], label=BWUTIL_COLUMN)
    if gpu_time_us <= 0:
        raise BaselineError(f"{GPU_TIME_COLUMN} must be > 0, got {gpu_time_us}")
    if gpu_noise_us < 0:
        raise BaselineError(f"{GPU_NOISE_US_COLUMN} must be >= 0, got {gpu_noise_us}")
    if gpu_bwutil < 0:
        raise BaselineError(f"{BWUTIL_COLUMN} must be >= 0, got {gpu_bwutil}")

    case_key = case_key_from_row(row, ref, sku=sku)
    return RunMeasurement(
        config_key=config_key,
        benchmark=benchmark,
        language=language,
        case_key=case_key,
        sku=sku,
        gpu_time_us=gpu_time_us,
        gpu_noise_us=gpu_noise_us,
        gpu_bwutil=gpu_bwutil,
        source=source,
        row_number=row_number,
        tier=ref.tier,
    )


def aggregate_measurements(
    measurements: Sequence[RunMeasurement],
) -> Dict[Tuple[str, str, str], BaselineUpdate]:
    grouped: Dict[Tuple[str, str, str, str], List[RunMeasurement]] = {}
    for measurement in measurements:
        grouped.setdefault(
            (
                measurement.config_key,
                measurement.case_key,
                measurement.sku,
                measurement.language,
            ),
            [],
        ).append(measurement)

    by_case: Dict[
        Tuple[str, str, str], Dict[str, Tuple[int, float, float, float, str]]
    ] = {}
    benchmark_by_case: Dict[Tuple[str, str, str], str] = {}
    errors: List[str] = []

    for (config_key, case_key, sku, language), rows in grouped.items():
        n = len(rows)
        avg_time = sum(row.gpu_time_us for row in rows) / n
        avg_noise = sum(row.gpu_noise_us for row in rows) / n
        avg_bwutil = sum(row.gpu_bwutil for row in rows) / n
        case = (config_key, case_key, sku)
        benchmark_by_case[case] = rows[0].benchmark
        by_case.setdefault(case, {})[language] = (
            n,
            avg_time,
            avg_noise,
            avg_bwutil,
            language,
        )

    updates: Dict[Tuple[str, str, str], BaselineUpdate] = {}
    for case, per_language in by_case.items():
        counts = {payload[0] for payload in per_language.values()}
        if len(counts) != 1:
            counts_by_language = {lang: data[0] for lang, data in per_language.items()}
            errors.append(
                f"{case}: repeated-run counts differ by language: "
                f"{counts_by_language}"
            )
            continue
        n_runs = counts.pop()
        updates[case] = BaselineUpdate(
            config_key=case[0],
            benchmark=benchmark_by_case[case],
            case_key=case[1],
            sku=case[2],
            n_runs=n_runs,
            language_metrics={
                lang: LanguageMetric(
                    gpu_time_us=payload[1],
                    gpu_noise_us=payload[2],
                    gpu_bwutil=payload[3],
                )
                for lang, payload in per_language.items()
            },
        )

    if errors:
        raise BaselineError("invalid repeated-run groups:\n  " + "\n  ".join(errors))
    return updates


def merge_baseline_updates(
    updates: Iterable[BaselineUpdate],
) -> Dict[Tuple[str, str, str], BaselineUpdate]:
    grouped: Dict[Tuple[str, str, str], List[BaselineUpdate]] = {}
    for update in updates:
        grouped.setdefault((update.config_key, update.case_key, update.sku), []).append(
            update
        )

    merged: Dict[Tuple[str, str, str], BaselineUpdate] = {}
    errors: List[str] = []
    for key, items in grouped.items():
        benchmarks = {item.benchmark for item in items}
        if len(benchmarks) != 1:
            errors.append(f"{key}: conflicting benchmark names {sorted(benchmarks)}")
            continue

        per_language: Dict[str, Tuple[int, float, float, float]] = {}
        for item in items:
            for language, metric in item.language_metrics.items():
                n_prev, time_prev, noise_prev, bwutil_prev = per_language.get(
                    language, (0, 0.0, 0.0, 0.0)
                )
                per_language[language] = (
                    n_prev + item.n_runs,
                    time_prev + metric.gpu_time_us * item.n_runs,
                    noise_prev + metric.gpu_noise_us * item.n_runs,
                    bwutil_prev + metric.gpu_bwutil * item.n_runs,
                )

        counts = {payload[0] for payload in per_language.values()}
        if len(counts) != 1:
            counts_by_language = {lang: data[0] for lang, data in per_language.items()}
            errors.append(
                f"{key}: repeated-run counts differ by language: "
                f"{counts_by_language}"
            )
            continue
        n_runs = counts.pop()
        merged[key] = BaselineUpdate(
            config_key=key[0],
            benchmark=next(iter(benchmarks)),
            case_key=key[1],
            sku=key[2],
            n_runs=n_runs,
            language_metrics={
                language: LanguageMetric(
                    gpu_time_us=time_sum / n_runs,
                    gpu_noise_us=noise_sum / n_runs,
                    gpu_bwutil=bwutil_sum / n_runs,
                )
                for language, (
                    _count,
                    time_sum,
                    noise_sum,
                    bwutil_sum,
                ) in per_language.items()
            },
            gpu_gap_stddev_us=_pooled_gpu_gap_stddev(items),
        )

    if errors:
        raise BaselineError("invalid baseline update groups:\n  " + "\n  ".join(errors))
    return merged


def measurements_from_dataframe(
    df: pd.DataFrame,
    *,
    index: ConfigIndex,
    cuda_major: int,
    sku_map_path: Path = DEFAULT_SKU_MAP_PATH,
    source: Path = Path("<dataframe>"),
    baseline_sku: Optional[str] = None,
    allow_unmapped_sku: bool = False,
) -> List[RunMeasurement]:
    sku_map = load_sku_map(sku_map_path, strict=True)
    errors: List[str] = []
    if baseline_sku:
        policies = load_sku_policies(sku_map_path, strict=True)
        if baseline_sku not in policies:
            errors.append(
                f"{source}: explicit baseline SKU {baseline_sku!r} is not in sku_map.json"
            )
    try:
        required_columns = RUN_REQUIRED_COLUMNS
        if baseline_sku:
            required_columns -= {
                DEVICE_NAME_COLUMN,
                POWER_CAP_COLUMN,
                LOCKED_CLOCK_COLUMN,
            }
        missing = sorted(required_columns - set(df.columns))
        if missing:
            raise BaselineError(f"{source}: missing required column(s): {missing}")
    except Exception as exc:
        errors.append(f"{source}: {exc}")

    measurements: List[RunMeasurement] = []
    if not errors:
        for row_idx, row in df.iterrows():
            row_number = int(row_idx) + 2
            try:
                measurements.append(
                    measurement_from_row(
                        row,
                        source=source,
                        row_number=row_number,
                        index=index,
                        sku_map=sku_map,
                        cuda_major=cuda_major,
                        baseline_sku=baseline_sku,
                        allow_unmapped_sku=allow_unmapped_sku,
                    )
                )
            except Exception as exc:
                errors.append(f"{_row_label(source, row_number)}: {exc}")

    if errors:
        raise BaselineError("invalid benchmark row(s):\n  " + "\n  ".join(errors))
    return measurements


def baseline_payload_from_updates(
    updates: Iterable[BaselineUpdate],
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    payload: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for update in sorted(
        updates,
        key=lambda item: (item.config_key, item.case_key, item.sku),
    ):
        case_payload = payload.setdefault(update.case_key, {})
        metrics: Dict[str, Any] = {"n_runs": update.n_runs}
        for language in sorted(update.language_metrics):
            time_field, noise_field, bwutil_field = METRIC_FIELDS_BY_LANGUAGE[language]
            metric = update.language_metrics[language]
            metrics[time_field] = metric.gpu_time_us
            metrics[noise_field] = metric.gpu_noise_us
            metrics[bwutil_field] = metric.gpu_bwutil
        if update.gpu_gap_stddev_us is not None:
            metrics[GPU_GAP_STDDEV_FIELD] = update.gpu_gap_stddev_us
        case_payload[update.sku] = _ordered_metric_object(metrics)
    return payload


def baseline_payload_from_dataframe(
    df: pd.DataFrame,
    *,
    index: ConfigIndex,
    cuda_major: int,
    sku_map_path: Path = DEFAULT_SKU_MAP_PATH,
    source: Path = Path("<dataframe>"),
    baseline_sku: Optional[str] = None,
    allow_unmapped_sku: bool = False,
) -> Dict[str, Dict[str, Dict[str, Any]]]:
    measurements = measurements_from_dataframe(
        df,
        index=index,
        cuda_major=cuda_major,
        sku_map_path=sku_map_path,
        source=source,
        baseline_sku=baseline_sku,
        allow_unmapped_sku=allow_unmapped_sku,
    )
    return baseline_payload_from_updates(aggregate_measurements(measurements).values())


def _positive_int(value: Any, *, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise BaselineError(f"{label} must be a positive integer, got {value!r}")
    return value


def split_baseline_payload(
    payload: Any,
    *,
    source: Path = Path("<baseline-json>"),
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Return ``(case-key mapping, run metadata)`` for either payload shape."""
    if not isinstance(payload, dict):
        raise BaselineError(f"{source}: baseline JSON root must be an object")
    if PAYLOAD_SCHEMA_FIELD not in payload:
        return payload, {}

    version = payload[PAYLOAD_SCHEMA_FIELD]
    if version != PAYLOAD_SCHEMA_VERSION:
        raise BaselineError(
            f"{source}: unsupported {PAYLOAD_SCHEMA_FIELD} {version!r}; "
            f"this tool understands {PAYLOAD_SCHEMA_VERSION}"
        )
    baselines = payload.get(PAYLOAD_BASELINES_FIELD)
    if not isinstance(baselines, dict):
        raise BaselineError(
            f"{source}: enveloped payload must carry an object "
            f"{PAYLOAD_BASELINES_FIELD!r}"
        )
    metadata = payload.get(PAYLOAD_METADATA_FIELD, {})
    if not isinstance(metadata, dict):
        raise BaselineError(
            f"{source}: {PAYLOAD_METADATA_FIELD!r} must be an object when present"
        )
    return baselines, metadata


def build_baseline_document(
    baselines: Dict[str, Any],
    *,
    run_metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Wrap a case-key mapping in the provenance envelope.

    A bare mapping identifies nothing about the run that produced it, so a
    series of artifacts cannot be keyed or trusted. The envelope carries that
    provenance without disturbing the nested mapping.
    """
    return {
        PAYLOAD_SCHEMA_FIELD: PAYLOAD_SCHEMA_VERSION,
        PAYLOAD_METADATA_FIELD: dict(run_metadata or {}),
        PAYLOAD_BASELINES_FIELD: baselines,
    }


@dataclass(frozen=True)
class BenchmarkArtifact:
    """One benchmark JSON, read and split exactly once."""

    path: Path
    baselines: Dict[str, Any]
    run_metadata: Dict[str, Any]


def collect_artifact_jsons(paths: Sequence[Path]) -> List[Path]:
    """Resolve files and non-empty directories into unique JSON artifacts."""
    jsons: List[Path] = []
    for path in paths:
        if not path.exists():
            raise BaselineError(f"--from path does not exist: {path}")
        if path.is_file():
            if path.suffix.lower() != ".json":
                raise BaselineError(f"--from file is not a .json file: {path}")
            jsons.append(path)
            continue
        found = sorted(path.glob("*.json"))
        if not found:
            raise BaselineError(f"--from directory has no *.json files: {path}")
        jsons.extend(found)
    if not jsons:
        raise BaselineError("no input files collected from --from arguments")

    seen: Set[Path] = set()
    unique: List[Path] = []
    for path in jsons:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(path)
    return unique


def normalize_operator_names(raw: Optional[Sequence[str]]) -> Optional[Set[str]]:
    """Normalize repeatable and comma-separated operator CLI values."""
    if not raw:
        return None
    operators = {
        token.strip() for item in raw for token in str(item).split(",") if token.strip()
    }
    return operators or None


def committed_baseline_metrics(
    entry: Mapping[str, Any], case_key: str, sku: str
) -> Mapping[str, Any]:
    """Return a committed case/SKU metric object, or an empty mapping."""
    baselines = entry.get("baselines", {})
    case_payload = baselines.get(case_key, {}) if isinstance(baselines, dict) else {}
    metrics = case_payload.get(sku, {}) if isinstance(case_payload, dict) else {}
    return metrics if isinstance(metrics, dict) else {}


def committed_baseline_time_us(
    entry: Mapping[str, Any], case_key: str, sku: str, language: str
) -> Optional[float]:
    """Return one committed language timing when present."""
    time_field, _, _ = METRIC_FIELDS_BY_LANGUAGE[language]
    value = committed_baseline_metrics(entry, case_key, sku).get(time_field)
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool)
        else None
    )


def load_artifacts(paths: Sequence[Path]) -> List[BenchmarkArtifact]:
    """Read and split each artifact once.

    Provenance and measurements live in the same file, so reading it twice to
    get them separately doubles the I/O and JSON decode of payloads that hold
    thousands of case keys.
    """
    artifacts: List[BenchmarkArtifact] = []
    errors: List[str] = []
    for path in paths:
        try:
            raw = json.loads(Path(path).read_text())
            baselines, run_metadata = split_baseline_payload(raw, source=Path(path))
            artifacts.append(
                BenchmarkArtifact(
                    path=Path(path),
                    baselines=baselines,
                    run_metadata=run_metadata,
                )
            )
        except Exception as exc:
            errors.append(f"{path}: {exc}")
    if errors:
        raise BaselineError(
            "unreadable benchmark artifact(s):\n  " + "\n  ".join(errors)
        )
    return artifacts


def _payload_language_metrics(metric_payload, sku):
    language_metrics: Dict[str, LanguageMetric] = {}
    for (
        language,
        (time_field, noise_field, bwutil_field),
    ) in METRIC_FIELDS_BY_LANGUAGE.items():
        has_time = time_field in metric_payload
        has_noise = noise_field in metric_payload
        has_bwutil = bwutil_field in metric_payload
        if len({has_time, has_noise, has_bwutil}) != 1:
            raise BaselineError(
                f"{sku}: fields {time_field!r}, {noise_field!r}, "
                f"and {bwutil_field!r} "
                "must be provided together"
            )
        if not has_time:
            continue
        time_us = _finite_float(
            metric_payload[time_field], label=f"{sku}: {time_field}"
        )
        noise_us = _finite_float(
            metric_payload[noise_field], label=f"{sku}: {noise_field}"
        )
        bwutil = _finite_float(
            metric_payload[bwutil_field], label=f"{sku}: {bwutil_field}"
        )
        if time_us <= 0:
            raise BaselineError(f"{sku}: {time_field} must be > 0, got {time_us}")
        if noise_us < 0:
            raise BaselineError(f"{sku}: {noise_field} must be >= 0, got {noise_us}")
        if bwutil < 0:
            raise BaselineError(f"{sku}: {bwutil_field} must be >= 0, got {bwutil}")
        language_metrics[language] = LanguageMetric(
            gpu_time_us=time_us,
            gpu_noise_us=noise_us,
            gpu_bwutil=bwutil,
        )

    if not language_metrics:
        raise BaselineError(
            f"{sku}: expected at least one complete language metric pair"
        )
    return language_metrics


def _payload_gap_dispersion(metric_payload, sku, n_runs, language_metrics):
    gpu_gap_stddev_us = None
    if GPU_GAP_STDDEV_FIELD in metric_payload:
        gpu_gap_stddev_us = _finite_float(
            metric_payload[GPU_GAP_STDDEV_FIELD],
            label=f"{sku}: {GPU_GAP_STDDEV_FIELD}",
        )
        if gpu_gap_stddev_us < 0:
            raise BaselineError(
                f"{sku}: {GPU_GAP_STDDEV_FIELD} must be >= 0, "
                f"got {gpu_gap_stddev_us}"
            )
        if n_runs < 2:
            raise BaselineError(f"{sku}: {GPU_GAP_STDDEV_FIELD} requires n_runs >= 2")
        missing_gap_languages = sorted(LANGUAGES - set(language_metrics))
        if missing_gap_languages:
            raise BaselineError(
                f"{sku}: {GPU_GAP_STDDEV_FIELD} requires paired "
                f"C++/Python metrics; missing {missing_gap_languages}"
            )
    return gpu_gap_stddev_us


def _collect_payload_case_updates(
    case_key, case_payload, index, sku_stem_set, source, validated_case_keys, output
):
    updates, errors = output
    try:
        config_key, _ = parse_case_key(case_key)
        ref = index.require(config_key)
        if not case_payload:
            _validate_declared_case_key(case_key, ref)
        if not isinstance(case_payload, dict):
            raise BaselineError("SKU map must be an object")

        for sku, metric_payload in case_payload.items():
            identity = (case_key, sku)
            if validated_case_keys is None or identity not in validated_case_keys:
                validate_case_key_for_config(case_key, ref, sku=sku)
                if validated_case_keys is not None:
                    validated_case_keys.add(identity)
            # unmapped_* is an informative measurement, not a baseline SKU.
            # Committed files are checked separately and still reject it.
            if sku not in sku_stem_set and not is_unmapped_sku(str(sku)):
                raise BaselineError(f"unknown SKU {sku!r}")
            if not isinstance(metric_payload, dict):
                raise BaselineError(f"{sku}: metrics must be an object")

            n_runs = _positive_int(metric_payload.get("n_runs"), label=f"{sku}: n_runs")
            language_metrics = _payload_language_metrics(metric_payload, sku)

            gpu_gap_stddev_us = _payload_gap_dispersion(
                metric_payload, sku, n_runs, language_metrics
            )

            updates.append(
                BaselineUpdate(
                    config_key=config_key,
                    benchmark=ref.benchmark,
                    case_key=case_key,
                    sku=sku,
                    n_runs=n_runs,
                    language_metrics=language_metrics,
                    gpu_gap_stddev_us=gpu_gap_stddev_us,
                )
            )
    except Exception as exc:
        errors.append(f"{source}: {case_key}: {exc}")


def baseline_updates_from_payload(
    payload: Dict[str, Any],
    *,
    index: ConfigIndex,
    sku_stem_set: Set[str],
    source: Path = Path("<baseline-json>"),
    validated_case_keys: Optional[Set[Tuple[str, str]]] = None,
    errors_out: Optional[List[str]] = None,
) -> List[BaselineUpdate]:
    """Turn one payload into updates.

    ``validated_case_keys`` lets a caller reading a wave of artifacts share the
    case/SKU validation across them. Every artifact in a wave carries the same
    couple of thousand case keys, and validating a key against its config is
    pure, so repeating it per artifact is the dominant cost of loading a wave.

    ``errors_out`` collects per-row problems instead of raising. Importing a
    baseline must reject a row the current config does not declare, but reading
    a window of past artifacts must not: a config's declared axis values change
    over time, so history legitimately contains rows that no longer exist.
    """
    payload, _ = split_baseline_payload(payload, source=source)

    updates: List[BaselineUpdate] = []
    errors: List[str] = []
    for case_key, case_payload in payload.items():
        _collect_payload_case_updates(
            case_key,
            case_payload,
            index,
            sku_stem_set,
            source,
            validated_case_keys,
            (updates, errors),
        )

    if errors:
        if errors_out is None:
            raise BaselineError("invalid baseline JSON:\n  " + "\n  ".join(errors))
        errors_out.extend(errors)
    return updates


def _updates_from_artifacts(
    artifacts: Sequence[BenchmarkArtifact],
    *,
    index: ConfigIndex,
    sku_map_path: Path,
    errors_out: Optional[List[str]] = None,
) -> List[BaselineUpdate]:
    stems = sku_stems(sku_map_path, strict=True)
    updates: List[BaselineUpdate] = []
    errors: List[str] = []
    # Scoped to this call, so a caller that reloads a different config tree
    # never sees another tree's validation results.
    validated_case_keys: Set[Tuple[str, str]] = set()
    for artifact in artifacts:
        try:
            updates.extend(
                baseline_updates_from_payload(
                    artifact.baselines,
                    index=index,
                    sku_stem_set=stems,
                    source=artifact.path,
                    validated_case_keys=validated_case_keys,
                    errors_out=errors_out,
                )
            )
        except Exception as exc:
            errors.append(f"{artifact.path}: {exc}")

    if errors:
        if errors_out is None:
            raise BaselineError(
                "invalid baseline JSON input(s):\n  " + "\n  ".join(errors)
            )
        errors_out.extend(errors)
    return updates


def baseline_updates_from_jsons(
    paths: Sequence[Path],
    *,
    index: ConfigIndex,
    sku_map_path: Path = DEFAULT_SKU_MAP_PATH,
) -> Dict[Tuple[str, str, str], BaselineUpdate]:
    return baseline_updates_from_artifacts(
        load_artifacts(paths), index=index, sku_map_path=sku_map_path
    )


def baseline_updates_from_artifacts(
    artifacts: Sequence[BenchmarkArtifact],
    *,
    index: ConfigIndex,
    sku_map_path: Path = DEFAULT_SKU_MAP_PATH,
) -> Dict[Tuple[str, str, str], BaselineUpdate]:
    """Merge already-loaded artifact observations into baseline updates."""
    return merge_baseline_updates(
        _updates_from_artifacts(artifacts, index=index, sku_map_path=sku_map_path)
    )


def baseline_update_samples_from_artifacts(
    artifacts: Sequence[BenchmarkArtifact],
    *,
    index: ConfigIndex,
    sku_map_path: Path = DEFAULT_SKU_MAP_PATH,
    errors_out: Optional[List[str]] = None,
) -> Dict[Tuple[str, str, str], List[BaselineUpdate]]:
    """Group per-artifact updates by row without collapsing them into a mean.

    Drift analysis needs the individual observations: a shift is only credible
    when the artifacts agree on it, which a merged mean cannot express.

    Pass ``errors_out`` to skip rows the current config no longer declares
    rather than failing; a window of past artifacts always contains some.
    """
    grouped: Dict[Tuple[str, str, str], List[BaselineUpdate]] = {}
    for update in _updates_from_artifacts(
        artifacts, index=index, sku_map_path=sku_map_path, errors_out=errors_out
    ):
        grouped.setdefault((update.config_key, update.case_key, update.sku), []).append(
            update
        )
    return grouped


def _ordered_metric_object(metrics: Dict[str, Any]) -> Dict[str, Any]:
    ordered = {
        field: metrics[field] for field in BASELINE_METRIC_FIELDS if field in metrics
    }
    if GPU_GAP_STDDEV_FIELD in metrics:
        ordered[GPU_GAP_STDDEV_FIELD] = metrics[GPU_GAP_STDDEV_FIELD]
    for key, value in metrics.items():
        if key not in ordered:
            ordered[key] = value
    return ordered


def apply_updates_to_document(
    doc: OperatorConfigFile,
    updates: Iterable[BaselineUpdate],
) -> Dict[str, Any]:
    raw = operator_document_to_new_shape(doc)
    configs = raw["configs"]

    for update in updates:
        entry = configs[update.config_key]
        baselines = entry.setdefault("baselines", {})
        if not isinstance(baselines, dict):
            raise BaselineError(
                f"{doc.path}: config {update.config_key!r} has non-object baselines"
            )
        case_payload = baselines.setdefault(update.case_key, {})
        if not isinstance(case_payload, dict):
            raise BaselineError(
                f"{doc.path}: case {update.case_key!r} has non-object SKU map"
            )
        metric_payload = dict(case_payload.get(update.sku, {}))
        metric_payload["n_runs"] = update.n_runs
        for language in LANGUAGES - set(update.language_metrics):
            for field in METRIC_FIELDS_BY_LANGUAGE[language]:
                metric_payload.pop(field, None)
        for language, metric in update.language_metrics.items():
            time_field, noise_field, bwutil_field = METRIC_FIELDS_BY_LANGUAGE[language]
            metric_payload[time_field] = metric.gpu_time_us
            metric_payload[noise_field] = metric.gpu_noise_us
            metric_payload[bwutil_field] = metric.gpu_bwutil
        if update.gpu_gap_stddev_us is None:
            # Never retain dispersion from an older baseline when the new
            # source did not preserve artifact-level C++/Python pairing.
            metric_payload.pop(GPU_GAP_STDDEV_FIELD, None)
        else:
            metric_payload[GPU_GAP_STDDEV_FIELD] = update.gpu_gap_stddev_us
        case_payload[update.sku] = _ordered_metric_object(metric_payload)

    return raw


def validate_baseline_update_quality(
    update: BaselineUpdate,
    *,
    policy: Optional[SkuBaselinePolicy] = None,
    criteria: BenchmarkQualityCriteria = DEFAULT_BENCHMARK_QUALITY,
) -> List[str]:
    errors: List[str] = []
    policy = policy or SkuBaselinePolicy()
    missing_languages = sorted(policy.languages - set(update.language_metrics))
    if missing_languages:
        errors.append(
            f"{update.case_key}: {update.sku}: missing language metric(s) "
            f"{missing_languages}"
        )
        return errors
    extra_languages = sorted(set(update.language_metrics) - policy.languages)
    if extra_languages:
        errors.append(
            f"{update.case_key}: {update.sku}: unexpected language metric(s) "
            f"{extra_languages}"
        )
        return errors
    if policy.n_runs is not None and update.n_runs != policy.n_runs:
        errors.append(
            f"{update.case_key}: {update.sku}: n_runs must be {policy.n_runs}, "
            f"got {update.n_runs}"
        )

    for language in sorted(update.language_metrics):
        metric = update.language_metrics[language]
        if metric.gpu_time_us <= 0:
            errors.append(
                f"{update.case_key}: {update.sku}: {language} GPU time must be > 0, "
                f"got {metric.gpu_time_us}"
            )
            continue
        noise_pct = criteria.noise_pct(metric.gpu_time_us, metric.gpu_noise_us)
        if criteria.noise_exceeds_limit(noise_pct):
            errors.append(
                f"{update.case_key}: {update.sku}: {language} noise "
                f"{noise_pct:.2f}% exceeds {criteria.max_noise_pct:.2f}% "
                f"({metric.gpu_noise_us:.6g}us / {metric.gpu_time_us:.6g}us)"
            )

    cpp = update.language_metrics.get("cpp")
    python = update.language_metrics.get("python")
    if cpp is None or python is None or cpp.gpu_time_us <= 0:
        return errors

    if policy.max_perf_diff_us is not None:
        criteria = dataclass_replace(criteria, max_perf_diff_us=policy.max_perf_diff_us)
    diff_pct, diff_us = criteria.parity_deltas(cpp.gpu_time_us, python.gpu_time_us)
    if criteria.relative_parity_exceeds_limit(diff_pct):
        errors.append(
            f"{update.case_key}: {update.sku}: C++/Python parity {diff_pct:+.2f}% "
            f"exceeds {criteria.max_perf_diff_pct:.2f}% "
            f"(cpp={cpp.gpu_time_us:.6g}us, python={python.gpu_time_us:.6g}us)"
        )
    if criteria.absolute_parity_exceeds_limit(diff_us):
        errors.append(
            f"{update.case_key}: {update.sku}: C++/Python parity {diff_us:+.2f}us "
            f"exceeds {criteria.max_perf_diff_us:.2f}us "
            f"(cpp={cpp.gpu_time_us:.6g}us, python={python.gpu_time_us:.6g}us)"
        )
    return errors


def validate_baseline_updates_quality(
    updates: Iterable[BaselineUpdate],
    *,
    policies: Optional[Mapping[str, SkuBaselinePolicy]] = None,
    criteria: BenchmarkQualityCriteria = DEFAULT_BENCHMARK_QUALITY,
) -> List[str]:
    errors: List[str] = []
    for update in updates:
        policy = policies.get(update.sku) if policies is not None else None
        errors.extend(
            validate_baseline_update_quality(update, policy=policy, criteria=criteria)
        )
    return errors


def _stored_gap_dispersion_errors(
    prefix, case_key, sku, metric_payload, policy, n_runs
):
    metric_errors = []
    gpu_gap_stddev_us = None
    if GPU_GAP_STDDEV_FIELD in metric_payload:
        if policy.languages != LANGUAGES:
            metric_errors.append(
                f"{prefix}: {case_key}: {sku}: "
                f"{GPU_GAP_STDDEV_FIELD} requires paired C++/Python metrics"
            )
        value = metric_payload[GPU_GAP_STDDEV_FIELD]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            metric_errors.append(
                f"{prefix}: {case_key}: {sku}: "
                f"{GPU_GAP_STDDEV_FIELD} must be numeric, got {value!r}"
            )
        elif not math.isfinite(float(value)) or float(value) < 0:
            metric_errors.append(
                f"{prefix}: {case_key}: {sku}: "
                f"{GPU_GAP_STDDEV_FIELD} must be finite and >= 0, "
                f"got {value!r}"
            )
        elif isinstance(n_runs, int) and not isinstance(n_runs, bool):
            if n_runs < 2:
                metric_errors.append(
                    f"{prefix}: {case_key}: {sku}: "
                    f"{GPU_GAP_STDDEV_FIELD} requires n_runs >= 2"
                )
            else:
                gpu_gap_stddev_us = float(value)
    return metric_errors, gpu_gap_stddev_us


def _stored_metric_number_errors(
    prefix, case_key, sku, metric_payload, policy, required_fields
):
    metric_errors: List[str] = []
    n_runs = metric_payload["n_runs"]
    if isinstance(n_runs, bool) or not isinstance(n_runs, int) or n_runs <= 0:
        metric_errors.append(
            f"{prefix}: {case_key}: {sku}: "
            f"n_runs must be a positive integer, got {n_runs!r}"
        )
    for field_name in required_fields[1:]:
        value = metric_payload[field_name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            metric_errors.append(
                f"{prefix}: {case_key}: {sku}: "
                f"{field_name} must be numeric, got {value!r}"
            )
            continue
        if not math.isfinite(float(value)) or float(value) < 0:
            metric_errors.append(
                f"{prefix}: {case_key}: {sku}: "
                f"{field_name} must be finite and >= 0, got {value!r}"
            )
    gap_errors, gpu_gap_stddev_us = _stored_gap_dispersion_errors(
        prefix, case_key, sku, metric_payload, policy, n_runs
    )
    metric_errors.extend(gap_errors)
    return metric_errors, n_runs, gpu_gap_stddev_us


def _stored_sku_metric_errors(
    prefix, config_identity, case_key, sku, metric_payload, policies, criteria
):
    errors = []
    config_key, benchmark = config_identity
    if not isinstance(metric_payload, dict):
        errors.append(f"{prefix}: {case_key}: {sku}: " "metrics must be an object")
        return errors
    policy = policies.get(sku, SkuBaselinePolicy())
    required_fields = ["n_runs"] + [
        field
        for language in sorted(policy.languages)
        for field in METRIC_FIELDS_BY_LANGUAGE[language]
    ]
    unexpected_fields = sorted(
        set(metric_payload) - set(required_fields) - {GPU_GAP_STDDEV_FIELD}
    )
    if unexpected_fields:
        errors.append(
            f"{prefix}: {case_key}: {sku}: "
            f"unexpected metric field(s) {unexpected_fields}"
        )
        return errors
    missing = [field for field in required_fields if field not in metric_payload]
    if missing:
        errors.append(f"{prefix}: {case_key}: {sku}: missing metric field(s) {missing}")
        return errors
    metric_errors, n_runs, gpu_gap_stddev_us = _stored_metric_number_errors(
        prefix, case_key, sku, metric_payload, policy, required_fields
    )
    if metric_errors:
        errors.extend(metric_errors)
        return errors
    language_metrics: Dict[str, LanguageMetric] = {}
    for language in sorted(policy.languages):
        fields = METRIC_FIELDS_BY_LANGUAGE[language]
        time_field, noise_field, bwutil_field = fields
        language_metrics[language] = LanguageMetric(
            gpu_time_us=float(metric_payload[time_field]),
            gpu_noise_us=float(metric_payload[noise_field]),
            gpu_bwutil=float(metric_payload[bwutil_field]),
        )
    update = BaselineUpdate(
        config_key=config_key,
        benchmark=benchmark,
        case_key=case_key,
        sku=sku,
        n_runs=n_runs,
        language_metrics=language_metrics,
        gpu_gap_stddev_us=gpu_gap_stddev_us,
    )
    for quality_error in validate_baseline_update_quality(
        update, policy=policy, criteria=criteria
    ):
        errors.append(f"{prefix}: {quality_error}")
    return errors


def _stored_expected_case_error(
    prefix, ref, entry, baselines, case_key, requirements, prepare_first_seed
):
    errors = []
    if prepare_first_seed:
        try:
            _validate_declared_case_key(case_key, ref)
        except BaselineError as exc:
            errors.append(f"{prefix}: {case_key}: {exc}")
            return errors
    case_payload = baselines.get(case_key)
    if case_payload is None:
        if not prepare_first_seed or case_key in baselines:
            errors.append(f"{prefix}: missing baseline case {case_key}")
        return errors
    if isinstance(case_payload, dict):
        required_skus = requirements.get(case_key, set())
        missing_skus = sorted(required_skus - set(case_payload))
        if missing_skus:
            errors.append(
                f"{prefix}: {case_key}: missing SKU baseline(s) {missing_skus}"
            )
    return errors


def _stored_expected_case_errors(
    prefix, ref, entry, baselines, expected_case_keys, requirements, prepare_first_seed
):
    errors = []
    for case_key in expected_case_keys:
        errors.extend(
            _stored_expected_case_error(
                prefix,
                ref,
                entry,
                baselines,
                case_key,
                requirements,
                prepare_first_seed,
            )
        )
    return errors


def _stored_case_errors(
    prefix, config_identity, case_key, case_payload, sku_stem_set, policies, criteria
):
    errors = []
    config_key, ref = config_identity
    try:
        _validate_declared_case_key(case_key, ref)
    except BaselineError as exc:
        errors.append(f"{prefix}: {case_key}: {exc}")
        return errors
    if not isinstance(case_payload, dict):
        errors.append(f"{prefix}: {case_key}: SKU map must be an object")
        return errors
    for sku, metric_payload in case_payload.items():
        try:
            validate_case_key_for_config(case_key, ref, sku=sku)
        except BaselineError as exc:
            errors.append(f"{prefix}: {case_key}: {sku}: {exc}")
            continue
        if sku not in sku_stem_set:
            errors.append(f"{prefix}: {case_key}: unknown SKU {sku!r}")
        errors.extend(
            _stored_sku_metric_errors(
                f"{prefix}",
                (config_key, ref.benchmark),
                case_key,
                sku,
                metric_payload,
                policies,
                criteria,
            )
        )
    return errors


def _stored_config_entry(prefix, config_key, entry, index, prepare_first_seed, errors):
    ref = index.refs_by_key.get(config_key)
    if ref is None:
        errors.append(f"{prefix}: config {config_key!r} is not indexed")
        return
    baselines = entry.get("baselines", {})
    if baselines is None and not prepare_first_seed:
        baselines = {}
    if not isinstance(baselines, dict):
        errors.append(f"{prefix}: {config_key}: baselines must be an object")
        return
    try:
        expected_case_keys = declared_case_keys_for_entry(
            config_key, entry, sku_map_path=ref.sku_map_path
        )
    except BaselineError as exc:
        errors.append(f"{prefix}: {config_key}: {exc}")
        return
    return ref, baselines, expected_case_keys


def validate_baselines_in_document(
    doc: OperatorConfigFile,
    index: ConfigIndex,
    sku_stem_set: Set[str],
    *,
    sku_policies: Optional[Mapping[str, SkuBaselinePolicy]] = None,
    config_key_filter: Optional[Set[str]] = None,
    criteria: BenchmarkQualityCriteria = DEFAULT_BENCHMARK_QUALITY,
    prepare_first_seed: bool = False,
    prepare_config_keys: Optional[Set[str]] = None,
) -> List[str]:
    errors: List[str] = []
    if (
        BASELINE_REFRESH_INCOMPLETE_FIELD in doc.raw
        and doc.raw[BASELINE_REFRESH_INCOMPLETE_FIELD] is not True
    ):
        errors.append(
            f"{doc.path}: {BASELINE_REFRESH_INCOMPLETE_FIELD} must be the JSON "
            "literal true when present"
        )
    policies = {
        stem: (sku_policies or {}).get(stem, SkuBaselinePolicy())
        for stem in sku_stem_set
    }
    required_by_tier: Dict[str, Set[str]] = {
        tier: {
            stem
            for stem, policy in policies.items()
            if policy.required and tier in policy.tiers
        }
        for tier in TIERS
    }
    # A config with no declared tier owes every required SKU; only an explicit tier
    # narrows the set, so a malformed entry cannot silently drop coverage.
    all_required = {stem for stem, policy in policies.items() if policy.required}
    for config_key, entry in doc.configs.items():
        if config_key_filter is not None and config_key not in config_key_filter:
            continue
        prepare = prepare_first_seed or config_key in (prepare_config_keys or set())
        validated = _stored_config_entry(
            str(doc.path), config_key, entry, index, prepare, errors
        )
        if validated is None:
            continue
        ref, baselines, expected_case_keys = validated
        requirements = {}
        required_skus = required_by_tier.get(entry.get("tier"), all_required)
        for sku in required_skus:
            for case_key in expected_case_keys_for_entry(
                config_key, entry, sku=sku, sku_map_path=ref.sku_map_path
            ):
                requirements.setdefault(case_key, set()).add(sku)
        if workload_skus(entry, sku_map_path=ref.sku_map_path):
            expected_case_keys = sorted(requirements)
        errors.extend(
            _stored_expected_case_errors(
                f"{doc.path}: {config_key}",
                ref,
                entry,
                baselines,
                expected_case_keys,
                requirements,
                prepare,
            )
        )
        for case_key, case_payload in baselines.items():
            errors.extend(
                _stored_case_errors(
                    f"{doc.path}: {config_key}",
                    (config_key, ref),
                    case_key,
                    case_payload,
                    sku_stem_set,
                    policies,
                    criteria,
                )
            )
    return errors
