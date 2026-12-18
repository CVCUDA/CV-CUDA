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

"""Unit tests for validate_baselines.py and shared JSON validation."""

from __future__ import annotations

import copy
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from _internal import validate_baselines
from _internal.baselines import (
    case_key_from_axis_values,
    load_config_index,
    load_sku_policies,
    split_operator_payload,
    sku_stems,
    validate_baselines_in_document,
)
from _internal.quality import DEFAULT_BENCHMARK_QUALITY


def test_internal_command_help_is_self_contained(tmp_path):
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)

    result = subprocess.run(
        [sys.executable, validate_baselines.__file__, "--help"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "OPERATOR_JSON" in result.stdout
    assert "Examples:" in result.stdout
    assert "Exit status:" in result.stdout


def test_repo_root_after_internal_move():
    assert validate_baselines._repo_root() == Path(__file__).resolve().parents[2]


def _write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=4) + "\n")


def _case(config_key="resize_basic", *, dtype="uint8", shape="1x2x3"):
    return case_key_from_axis_values(
        config_key,
        [
            ("InOutDataType", dtype),
            ("shape", shape),
            ("inputKind", "Tensor"),
        ],
    )


def _payload():
    case = _case()
    return {
        "benchmark": "resize",
        "configs": {
            "resize_basic": {
                "tier": "basic",
                "dtypes": ["uint8"],
                "string_axes": {
                    "shape": ["1x2x3"],
                    "inputKind": ["Tensor"],
                },
                "baselines": {
                    case: {
                        "TESTSKU": {
                            "n_runs": 2,
                            "gpu_time_us_cpp": 100.0,
                            "gpu_time_us_python": 110.0,
                            "gpu_noise_us_cpp": 1.0,
                            "gpu_noise_us_python": 2.0,
                            "gpu_bwutil_cpp": 0.42,
                            "gpu_bwutil_python": 0.41,
                        }
                    }
                },
            }
        },
    }


def _write_tree(tmp_path, payload, *, baseline_policy=None):
    config_dir = tmp_path / "config"
    _write_json(config_dir / "operators" / "resize.json", payload)
    _write_json(
        config_dir / "sku_map.json",
        {
            "entries": [
                {
                    "gpu_name": "NVIDIA Test GPU",
                    "power_cap_w": 350,
                    "locked_sm_clock_mhz": 1095,
                    "cuda_major": 13,
                    "stem": "TESTSKU",
                    **({"baseline": baseline_policy} if baseline_policy else {}),
                },
                {
                    "gpu_name": "NVIDIA Test GPU",
                    "power_cap_w": 350,
                    "locked_sm_clock_mhz": 1095,
                    "cuda_major": 12,
                    "stem": "TESTSKU",
                    **({"baseline": baseline_policy} if baseline_policy else {}),
                },
            ]
        },
    )
    index = load_config_index(config_dir / "operators")
    doc = index.docs_by_path[config_dir / "operators" / "resize.json"]
    stems = sku_stems(config_dir / "sku_map.json", strict=True)
    policies = load_sku_policies(config_dir / "sku_map.json", strict=True)
    return validate_baselines_in_document(doc, index, stems, sku_policies=policies)


def test_partial_refresh_marker_must_be_true(tmp_path):
    payload = _payload()
    payload["baseline_refresh_incomplete"] = "true"

    assert any(
        "baseline_refresh_incomplete must be the JSON literal true" in error
        for error in _write_tree(tmp_path, payload)
    )


def _write_config_dir(tmp_path, payload):
    config_dir = tmp_path / "config"
    _write_json(config_dir / "operators" / "resize.json", payload)
    _write_json(
        config_dir / "sku_map.json",
        {
            "entries": [
                {
                    "gpu_name": "NVIDIA Test GPU",
                    "power_cap_w": 350,
                    "locked_sm_clock_mhz": 1095,
                    "cuda_major": 13,
                    "stem": "TESTSKU",
                },
                {
                    "gpu_name": "NVIDIA Test GPU",
                    "power_cap_w": 350,
                    "locked_sm_clock_mhz": 1095,
                    "cuda_major": 12,
                    "stem": "TESTSKU",
                },
            ]
        },
    )
    return config_dir


def _config_dir_with_ref_baseline(
    tmp_path, monkeypatch, *, cpp_time_us, python_time_us
):
    base_payload = _payload()
    current_payload = copy.deepcopy(base_payload)
    metrics = current_payload["configs"]["resize_basic"]["baselines"][_case()][
        "TESTSKU"
    ]
    metrics["gpu_time_us_cpp"] = cpp_time_us
    metrics["gpu_time_us_python"] = python_time_us
    config_dir = _write_config_dir(tmp_path, current_payload)
    base_doc = split_operator_payload(
        config_dir / "operators" / "resize.json", base_payload
    )

    monkeypatch.setattr(validate_baselines, "verify_git_ref", lambda ref: None)
    monkeypatch.setattr(
        validate_baselines,
        "operator_doc_at_ref",
        lambda ref, path: base_doc,
    )
    return config_dir


def test_valid_operator_json_passes(tmp_path):
    assert _write_tree(tmp_path, _payload()) == []


def test_main_rejects_multiple_clock_targets_for_one_profile(tmp_path, capsys):
    config_dir = _write_config_dir(tmp_path, _payload())
    sku_map_path = config_dir / "sku_map.json"
    sku_map = json.loads(sku_map_path.read_text())
    second = dict(sku_map["entries"][0])
    second["locked_sm_clock_mhz"] = 1005
    sku_map["entries"].append(second)
    _write_json(sku_map_path, sku_map)

    assert validate_baselines.main(["--config-dir", str(config_dir)]) == 2
    assert "multiple SM clock targets" in capsys.readouterr().err


def test_main_rejects_missing_cuda_major_for_gpu_power_profile(tmp_path, capsys):
    config_dir = _write_config_dir(tmp_path, _payload())
    sku_map_path = config_dir / "sku_map.json"
    sku_map = json.loads(sku_map_path.read_text())
    sku_map["entries"] = [
        entry for entry in sku_map["entries"] if entry["cuda_major"] == 13
    ]
    _write_json(sku_map_path, sku_map)

    assert validate_baselines.main(["--config-dir", str(config_dir)]) == 2
    assert "missing CUDA major coverage" in capsys.readouterr().err


def test_explicit_routing_stems_are_reported(tmp_path):
    """Explicit-routing SKUs are absent from the hardware-routed map by design.

    Consumers that need the full SKU set -- the stability report among them -- have
    to ask for these separately, or a Jetson wave reads as an unknown SKU.
    """
    from _internal.baselines import explicit_routing_stems, load_sku_map

    path = tmp_path / "sku_map.json"
    _write_json(
        path,
        {
            "entries": [
                {
                    "gpu_name": "NVIDIA Test GPU",
                    "power_cap_w": 350,
                    "locked_sm_clock_mhz": 1095,
                    "cuda_major": 13,
                    "stem": "TESTSKU",
                },
                {"routing": "explicit", "cuda_major": 12, "stem": "EXPLICITSKU"},
            ]
        },
    )

    assert explicit_routing_stems(path, strict=True) == {"EXPLICITSKU"}
    assert "EXPLICITSKU" not in set(load_sku_map(path, strict=True).values())


def test_tier_restricted_sku_is_not_required_outside_its_tiers(tmp_path):
    """A SKU that only measures some tiers owes baselines for those alone.

    Jetson runs the basic tier only, so requiring advanced rows there would demand
    data no pipeline will ever produce and the gate could never go green.
    """
    payload = _payload()
    payload["configs"]["resize_basic"]["tier"] = "advanced"
    payload["configs"]["resize_basic"]["baselines"][_case()].pop("TESTSKU")

    assert (
        _write_tree(tmp_path, payload, baseline_policy={"tiers": ["basic"]}) == []
    ), "an advanced config must not require a basic-only SKU"

    assert any(
        "missing SKU baseline" in error
        for error in _write_tree(
            tmp_path, payload, baseline_policy={"tiers": ["advanced"]}
        )
    ), "the SKU is still required for the tiers it does measure"


def test_python_only_sku_policy_passes_and_enforces_five_runs(tmp_path):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["n_runs"] = 5
    for field in ("gpu_time_us_cpp", "gpu_noise_us_cpp", "gpu_bwutil_cpp"):
        metrics.pop(field)
    policy = {"languages": ["python"], "n_runs": 5}

    assert _write_tree(tmp_path, payload, baseline_policy=policy) == []

    metrics["n_runs"] = 4
    errors = _write_tree(tmp_path, payload, baseline_policy=policy)
    assert any("n_runs must be 5" in error for error in errors)


def test_sku_policy_can_raise_the_absolute_parity_limit(tmp_path):
    # The 100us absolute default is sized for the reference GPUs. On hardware an
    # order of magnitude slower a healthy sub-1% binding overhead exceeds it while
    # the relative check reads fine, so a SKU may raise the absolute limit for
    # itself. The relative limit is deliberately not weakened.
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["gpu_time_us_cpp"] = 20000.0
    metrics["gpu_time_us_python"] = 20150.0

    errors = _write_tree(tmp_path, payload)
    assert any("exceeds 100.00us" in error for error in errors)

    policy = {"languages": ["cpp", "python"], "max_perf_diff_us": 1500}
    assert _write_tree(tmp_path, payload, baseline_policy=policy) == []

    # Still bounded: a diff past the raised limit is reported against it.
    metrics["gpu_time_us_python"] = 22000.0
    errors = _write_tree(tmp_path, payload, baseline_policy=policy)
    assert any("exceeds 1500.00us" in error for error in errors)


def test_python_only_sku_policy_rejects_cpp_metrics(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]["n_runs"] = 5
    errors = _write_tree(
        tmp_path,
        payload,
        baseline_policy={"languages": ["python"], "n_runs": 5},
    )
    assert any("unexpected metric field" in error for error in errors)


@pytest.mark.parametrize(
    "extra_field", ["gpu_time_us_pythno", "gpu_time_us", "metadata"]
)
@pytest.mark.parametrize("languages", [["cpp", "python"], ["python"]])
def test_committed_baselines_reject_unknown_metric_keys(
    tmp_path, extra_field, languages
):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    if "cpp" not in languages:
        for field in ("gpu_time_us_cpp", "gpu_noise_us_cpp", "gpu_bwutil_cpp"):
            del metrics[field]
    metrics[extra_field] = 1.0

    errors = _write_tree(tmp_path, payload, baseline_policy={"languages": languages})

    assert any(
        "unexpected metric field" in error and extra_field in error for error in errors
    )


def test_valid_optional_paired_gap_stddev_passes(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_gap_stddev_us"
    ] = 3.0
    assert _write_tree(tmp_path, payload) == []


def test_wrong_config_key_in_case_key_fails(tmp_path):
    payload = _payload()
    case_payload = payload["configs"]["resize_basic"]["baselines"].pop(_case())
    payload["configs"]["resize_basic"]["baselines"][_case("other_basic")] = case_payload
    errors = _write_tree(tmp_path, payload)
    assert any("does not match nested config" in error for error in errors)


def test_out_of_order_axis_fails(tmp_path):
    payload = _payload()
    case_payload = payload["configs"]["resize_basic"]["baselines"].pop(_case())
    bad_case = "resize_basic[shape=1x2x3][InOutDataType=uint8][inputKind=Tensor]"
    payload["configs"]["resize_basic"]["baselines"][bad_case] = case_payload
    errors = _write_tree(tmp_path, payload)
    assert any("has axes" in error for error in errors)


def test_invalid_axis_value_fails(tmp_path):
    payload = _payload()
    case_payload = payload["configs"]["resize_basic"]["baselines"].pop(_case())
    payload["configs"]["resize_basic"]["baselines"][_case(shape="9x9x9")] = case_payload
    errors = _write_tree(tmp_path, payload)
    assert any("is not declared" in error for error in errors)


def test_missing_declared_case_key_fails(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["string_axes"]["inputKind"] = [
        "Tensor",
        "VarShape",
    ]

    errors = _write_tree(tmp_path, payload)

    assert any(
        "missing baseline case" in error and "VarShape" in error for error in errors
    )


def test_unknown_sku_fails(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["baselines"][_case()]["UNKNOWN"] = payload[
        "configs"
    ]["resize_basic"]["baselines"][_case()].pop("TESTSKU")
    errors = _write_tree(tmp_path, payload)
    assert any("unknown SKU" in error for error in errors)


def test_missing_metric_field_fails(tmp_path):
    payload = _payload()
    del payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_time_us_python"
    ]
    errors = _write_tree(tmp_path, payload)
    assert any("missing metric field" in error for error in errors)


def test_missing_bwutil_metric_field_fails(tmp_path):
    payload = _payload()
    del payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_bwutil_python"
    ]
    errors = _write_tree(tmp_path, payload)
    assert any("missing metric field" in error for error in errors)


def test_invalid_n_runs_fails(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]["n_runs"] = 0
    errors = _write_tree(tmp_path, payload)
    assert any("n_runs" in error for error in errors)


def test_non_numeric_metric_fails(tmp_path):
    payload = copy.deepcopy(_payload())
    payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_noise_us_cpp"
    ] = "nope"
    errors = _write_tree(tmp_path, payload)
    assert any("must be numeric" in error for error in errors)


def test_non_numeric_optional_paired_gap_stddev_fails(tmp_path):
    payload = _payload()
    payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_gap_stddev_us"
    ] = "nope"
    errors = _write_tree(tmp_path, payload)
    assert any("gpu_gap_stddev_us must be numeric" in error for error in errors)


def test_optional_paired_gap_stddev_requires_repeated_runs(tmp_path):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["n_runs"] = 1
    metrics["gpu_gap_stddev_us"] = 0.0
    errors = _write_tree(tmp_path, payload)
    assert any("gpu_gap_stddev_us requires n_runs >= 2" in error for error in errors)


def test_noise_above_quality_threshold_fails(tmp_path):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["gpu_noise_us_cpp"] = (
        metrics["gpu_time_us_cpp"]
        * (DEFAULT_BENCHMARK_QUALITY.max_noise_pct + 1.0)
        / 100.0
    )

    errors = _write_tree(tmp_path, payload)

    assert any("cpp noise" in error and "exceeds" in error for error in errors)


def test_relative_parity_above_quality_threshold_fails(tmp_path):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["gpu_time_us_python"] = metrics["gpu_time_us_cpp"] * (
        1.0 + (DEFAULT_BENCHMARK_QUALITY.max_perf_diff_pct + 1.0) / 100.0
    )

    errors = _write_tree(tmp_path, payload)

    assert any("C++/Python parity" in error and "%" in error for error in errors)


def test_absolute_parity_above_quality_threshold_fails(tmp_path):
    payload = _payload()
    metrics = payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"]
    metrics["gpu_time_us_cpp"] = DEFAULT_BENCHMARK_QUALITY.max_perf_diff_us * 100.0
    metrics["gpu_time_us_python"] = (
        metrics["gpu_time_us_cpp"] + DEFAULT_BENCHMARK_QUALITY.max_perf_diff_us + 1.0
    )

    errors = _write_tree(tmp_path, payload)

    assert any("C++/Python parity" in error and "us" in error for error in errors)


def test_main_rejects_same_key_baseline_regression_against_ref(
    tmp_path, monkeypatch, capsys
):
    config_dir = _config_dir_with_ref_baseline(
        tmp_path,
        monkeypatch,
        cpp_time_us=120.0,
        python_time_us=125.0,
    )

    rc = validate_baselines.main(
        [
            "--config-dir",
            str(config_dir),
            "--reject-regressions-from",
            "origin/main",
        ]
    )

    assert rc == 1
    captured = capsys.readouterr()
    assert "same-key baseline regressed +20.00%" in captured.err
    assert "origin/main" in captured.err


def test_main_allows_reviewed_same_key_baseline_regression_against_ref(
    tmp_path, monkeypatch, capsys
):
    config_dir = _config_dir_with_ref_baseline(
        tmp_path,
        monkeypatch,
        cpp_time_us=120.0,
        python_time_us=125.0,
    )

    assert (
        validate_baselines.main(
            [
                "--config-dir",
                str(config_dir),
                "--reject-regressions-from",
                "origin/main",
                "--allow-regressions",
            ]
        )
        == 0
    )
    assert (
        "reviewed same-key baseline regressions are allowed" in capsys.readouterr().err
    )


def test_allow_regressions_requires_comparison_ref(tmp_path, capsys):
    config_dir = _write_config_dir(tmp_path, _payload())

    assert (
        validate_baselines.main(
            ["--config-dir", str(config_dir), "--allow-regressions"]
        )
        == 2
    )
    assert (
        "--allow-regressions requires --reject-regressions-from"
        in capsys.readouterr().err
    )


def test_allow_regressions_rejects_invalid_comparison_ref(
    tmp_path, monkeypatch, capsys
):
    config_dir = _write_config_dir(tmp_path, _payload())

    def reject_ref(ref):
        raise validate_baselines.BaselineError(
            f"baseline regression ref does not exist: {ref}"
        )

    monkeypatch.setattr(validate_baselines, "verify_git_ref", reject_ref)

    assert (
        validate_baselines.main(
            [
                "--config-dir",
                str(config_dir),
                "--reject-regressions-from",
                "missing-ref",
                "--allow-regressions",
            ]
        )
        == 2
    )
    assert (
        "baseline regression ref does not exist: missing-ref" in capsys.readouterr().err
    )


def test_allow_regressions_does_not_bypass_baseline_validation(tmp_path):
    payload = _payload()
    del payload["configs"]["resize_basic"]["baselines"][_case()]["TESTSKU"][
        "gpu_noise_us_cpp"
    ]
    config_dir = _write_config_dir(tmp_path, payload)

    assert (
        validate_baselines.main(
            [
                "--config-dir",
                str(config_dir),
                "--reject-regressions-from",
                "origin/main",
                "--allow-regressions",
            ]
        )
        == 1
    )


def test_main_accepts_same_key_baseline_change_within_ref_threshold(
    tmp_path, monkeypatch
):
    config_dir = _config_dir_with_ref_baseline(
        tmp_path,
        monkeypatch,
        cpp_time_us=105.0,
        python_time_us=115.0,
    )

    assert (
        validate_baselines.main(
            [
                "--config-dir",
                str(config_dir),
                "--reject-regressions-from",
                "origin/main",
            ]
        )
        == 0
    )


@pytest.mark.parametrize(
    ("cpp_time_us", "python_time_us", "expected"),
    [
        (101.0, 111.1, 0),
        (101.01, 111.111, 1),
        (80.0, 88.0, 0),
    ],
)
def test_one_percent_checkin_threshold(
    tmp_path, monkeypatch, cpp_time_us, python_time_us, expected
):
    config_dir = _config_dir_with_ref_baseline(
        tmp_path,
        monkeypatch,
        cpp_time_us=cpp_time_us,
        python_time_us=python_time_us,
    )

    assert (
        validate_baselines.main(
            [
                "--config-dir",
                str(config_dir),
                "--reject-regressions-from",
                "origin/main",
                "--max-regression-pct",
                "1",
            ]
        )
        == expected
    )


def test_git_ref_commands_trust_only_the_repository_root(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout=json.dumps(_payload()),
            stderr="",
        )

    monkeypatch.setattr(validate_baselines.subprocess, "run", fake_run)

    validate_baselines.verify_git_ref("origin/main")
    validate_baselines.operator_doc_at_ref(
        "origin/main",
        validate_baselines._repo_root()
        / "bench"
        / "config"
        / "operators"
        / "resize.json",
    )

    safe_directory = f"safe.directory={validate_baselines._repo_root()}"
    assert len(calls) == 2
    assert all(command[:3] == ["git", "-c", safe_directory] for command, _ in calls)
    assert all(kwargs["cwd"] == validate_baselines._repo_root() for _, kwargs in calls)
    assert all(
        kwargs["timeout"] == validate_baselines.GIT_COMMAND_TIMEOUT_SECONDS
        for _, kwargs in calls
    )


@pytest.mark.parametrize("operation", ["verify", "show"])
def test_git_ref_commands_report_timeouts(monkeypatch, operation):
    def fake_run(command, **kwargs):
        raise subprocess.TimeoutExpired(
            cmd=command,
            timeout=kwargs["timeout"],
        )

    monkeypatch.setattr(validate_baselines.subprocess, "run", fake_run)

    with pytest.raises(validate_baselines.BaselineError, match="timed out"):
        if operation == "verify":
            validate_baselines.verify_git_ref("origin/main")
        else:
            validate_baselines.operator_doc_at_ref(
                "origin/main",
                validate_baselines._repo_root()
                / "bench"
                / "config"
                / "operators"
                / "resize.json",
            )
