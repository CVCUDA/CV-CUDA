# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CPU contract checks for physical per-SKU workload selection."""

import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

import compare_to_baseline
import compare_wheels
import run_bench
from _internal.baseline_stability import expected_rows
from _internal.baselines import (
    BaselineError,
    SkuBaselinePolicy,
    baseline_updates_from_payload,
    case_key_from_row,
    expected_case_keys_for_entry,
    load_config_index,
    measurements_from_dataframe,
    validate_baselines_in_document,
)
from config.load_config import ConfigLoader, generate_axis_args, load_operator_config
from config.workload_axes import resolve_workload, workload_skus

ROOT = Path(__file__).resolve().parents[2]
CLOUD = "H100_PCIe_350W_1005MHz"
ORIN = "Jetson_Orin_R36_2_MAXN_CUDA12"
KEY = "resize_basic"


def _entry():
    return {
        "tier": "basic",
        "dtypes": ["uint8"],
        "string_axes": {
            "shape": ["4x100x200"],
            "layout": ["NHWC", "NCHW"],
            "inputKind": ["Tensor"],
        },
        "sku_shapes": {ORIN: ["2x50x100"]},
    }


def _index(tmp_path, entry=None, *, sku_map_path=None):
    path = tmp_path / "operators" / "resize.json"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"benchmark": "resize", "configs": {KEY: entry or _entry()}})
    )
    options = {"sku_map_path": sku_map_path} if sku_map_path else {}
    return load_config_index(path.parent, **options), path


def _metric():
    # Synthetic CPU fixtures only; never imported into the repository bank.
    return {
        "n_runs": 2,
        "gpu_time_us_cpp": 1200,
        "gpu_time_us_python": 1200,
        "gpu_noise_us_cpp": 1,
        "gpu_noise_us_python": 1,
        "gpu_bwutil_cpp": 0.5,
        "gpu_bwutil_python": 0.5,
        "gpu_gap_stddev_us": 0,
    }


def _row(shape="4x100x200", **overrides):
    row = {
        "Benchmark": "resize",
        "config_key": KEY,
        "Language": "python",
        "InOutDataType": "uint8",
        "shape": shape,
        "layout": "NHWC",
        "inputKind": "Tensor",
        "Device Name": "Unmapped RTX",
        "Power Cap (W)": 250,
        "Locked SM Clock (MHz)": 1005,
        "GPU Time (µs)": 1200,
        "GPU Noise (%)": 0.1,
        "GPU Noise (µs)": 1,
        "BWUtil": 0.5,
        "Status": "PASS",
        "vBIOS Version": "test",
    }
    row.update(overrides)
    return pd.Series(row)


@pytest.mark.parametrize(
    "sku,shape", [(ORIN, "2x50x100"), (CLOUD, "4x100x200"), ("default", "4x100x200")]
)
@pytest.mark.parametrize("custom_map", [False, True])
def test_cpp_python_subprocess_and_case_identity_agree(
    tmp_path, sku, shape, custom_map
):
    entry = _entry()
    sku_map_path = None
    if custom_map:
        sku_map_path = tmp_path / "sku_map.json"
        sku_map = json.loads((ROOT / "bench/config/sku_map.json").read_text())
        for item in sku_map["entries"]:
            if item["stem"] == ORIN:
                item["stem"] = "Custom_Orin"
        sku_map_path.write_text(json.dumps(sku_map))
        entry["sku_shapes"] = {"Custom_Orin": entry["sku_shapes"][ORIN]}
        if sku == ORIN:
            sku = "Custom_Orin"
        custom_config = tmp_path / "custom.json"
        custom_config.write_text(json.dumps({KEY: entry}))
        assert ConfigLoader(str(custom_config)).get_operator_config(
            KEY, sku=sku
        ).string_axes["shape"] == [shape]
    index, path = _index(tmp_path, entry, sku_map_path=sku_map_path)
    entry = index.require(KEY).entry
    cpp = object.__new__(run_bench.CppBenchmarkRunner)
    cpp.config = {KEY: entry}
    cpp.workload_sku = sku
    cpp.sku_map_path = sku_map_path
    cpp.generate_axis_args = generate_axis_args
    cpp_command = cpp.build_command("bench_resize", [], "out.csv", KEY)
    py = object.__new__(run_bench.PythonBenchmarkRunner)
    py.config_file = str(custom_config if custom_map else path)
    py.workload_sku = sku
    py_command = py.build_command(
        "bench_resize.py", ["--min-time", "1"], "out.csv", KEY
    )
    config, nvbench_args = load_operator_config("resize", py_command[2:])
    assert config.string_axes["shape"] == [shape]
    assert f"shape={shape}" in cpp_command
    assert "--workload-sku" not in nvbench_args
    assert "--config-key" not in nvbench_args
    assert "--config-file" not in nvbench_args
    assert nvbench_args == ["--csv", "out.csv", "--min-time", "1"]
    case = case_key_from_row(_row(shape), index.require(KEY), sku=sku)
    assert f"[shape={shape}]" in case
    assert case in expected_case_keys_for_entry(
        KEY, entry, sku=sku, sku_map_path=sku_map_path
    )
    if custom_map:
        assert run_bench._baseline_config_paths(str(custom_config))[1] == sku_map_path
        policy = {"Custom_Orin": SkuBaselinePolicy(required=True)}
        assert len(expected_rows(index, {"Custom_Orin"}, policies=policy)) == 4
        payload = {case: {sku: _metric()}}
        assert (
            len(baseline_updates_from_payload(payload, index=index, sku_stem_set={sku}))
            == 1
        )
        doc = next(iter(index.docs_by_path.values()))
        doc.configs[KEY]["baselines"] = {
            case: {"Custom_Orin": _metric()}
            for case in expected_case_keys_for_entry(
                KEY, entry, sku="Custom_Orin", sku_map_path=sku_map_path
            )
        }
        assert (
            validate_baselines_in_document(
                doc, index, {"Custom_Orin"}, sku_policies=policy
            )
            == []
        )


def test_execution_requires_context_but_unmodified_entry_is_unchanged(tmp_path):
    index, path = _index(tmp_path)
    with pytest.raises(ValueError, match="explicit workload SKU"):
        generate_axis_args(KEY, {KEY: _entry()})
    with pytest.raises(ValueError, match="explicit workload SKU"):
        load_operator_config(
            "resize", ["--config-file", str(path), "--config-key", KEY]
        )
    entry = _entry()
    del entry["sku_shapes"]
    assert resolve_workload(entry) is entry
    assert generate_axis_args(KEY, {KEY: entry}) == generate_axis_args(
        KEY, {KEY: entry}, sku=ORIN
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {},
        {"unknown": ["2x50x100"]},
        {ORIN: {"shape": ["2x50x100"], "dtypes": ["float32"]}},
        {ORIN: []},
        {ORIN: ["2x50x100", "2x50x100"]},
        {ORIN: ["0x50x100"]},
        {ORIN: ["02x50x100"]},
        {ORIN: ["2x5٠x100"]},
        {1: ["2x50x100"]},
        {ORIN: ["2x50"]},
    ],
)
def test_invalid_override_rejected(overrides):
    entry = _entry()
    entry["sku_shapes"] = overrides
    with pytest.raises(ValueError):
        resolve_workload(entry, ORIN)


def test_unknown_override_rejected_while_indexing(tmp_path):
    entry = _entry()
    entry["sku_shapes"] = {"unknown": ["2x50x100"]}
    with pytest.raises(BaselineError, match="unknown SKU"):
        _index(tmp_path, entry)


def test_selected_override_rejects_mapped_sku_mismatch_before_execution(monkeypatch):
    args = SimpleNamespace(
        lang="cpp",
        bench_folder="unused",
        operators=None,
        keep_outputs=False,
        max_noise_pct=1,
        config_file=None,
        tiers={"basic"},
        config_keys=[KEY],
        warmup_cap=None,
        workload_sku=ORIN,
        baseline_sku=ORIN,
        measured_workload_sku=CLOUD,
    )
    monkeypatch.setattr(
        run_bench,
        "CppBenchmarkRunner",
        lambda **kwargs: SimpleNamespace(config={KEY: _entry()}),
    )
    monkeypatch.setattr(
        run_bench,
        "discover_operator_pairs",
        lambda *args: [(KEY, "bench_resize", None)],
    )
    monkeypatch.setattr(
        run_bench,
        "_run_benchmark_pair",
        lambda *args: pytest.fail("mismatched workload must not execute"),
    )
    with pytest.raises(BaselineError, match="differs from measured mapped SKU"):
        run_bench._run_paired_benchmarks(args)
    # An explicit override of metric routing retains its previous behavior for
    # operators whose physical workloads do not vary by SKU.
    entry = _entry()
    del entry["sku_shapes"]
    run_bench._validate_workload_selection({KEY: entry}, [KEY], ORIN, CLOUD)
    run_bench._validate_workload_selection({KEY: _entry()}, ["other"], ORIN, CLOUD)


def test_optional_sku_override_does_not_create_required_cross_product(tmp_path):
    entry = _entry()
    entry["tier"] = "advanced"
    entry["baselines"] = {
        case: {CLOUD: _metric()}
        for case in expected_case_keys_for_entry(KEY, entry, sku=CLOUD)
    }
    index, _ = _index(tmp_path, entry)
    policies = {
        CLOUD: SkuBaselinePolicy(),
        ORIN: SkuBaselinePolicy(tiers=frozenset({"basic"})),
    }
    doc = next(iter(index.docs_by_path.values()))
    assert (
        validate_baselines_in_document(doc, index, {CLOUD, ORIN}, sku_policies=policies)
        == []
    )


@pytest.mark.parametrize("context,expected", [("local", "default"), ("mr", CLOUD)])
def test_main_propagates_honest_workload_context(
    monkeypatch, tmp_path, context, expected
):
    args = SimpleNamespace(
        config_file=None,
        cuda_major=13,
        run_context=context,
        output=str(tmp_path / "out.json"),
        baseline_sku=None,
    )
    monkeypatch.setattr(run_bench, "parse_args", lambda: args)
    monkeypatch.setattr(run_bench, "_query_gpu_name", lambda: "NVIDIA H100 PCIe")
    monkeypatch.setattr(run_bench, "query_power_cap_w", lambda: 350)
    monkeypatch.setattr(run_bench, "init_clock_control", lambda **kwargs: None)

    class ReachedRunners(Exception):
        pass

    def runners(selected):
        assert selected.workload_sku == expected
        assert selected.baseline_sku is None
        raise ReachedRunners

    monkeypatch.setattr(run_bench, "_run_paired_benchmarks", runners)
    with pytest.raises(ReachedRunners):
        run_bench.main()


def test_duplicate_shapes_and_unknown_execution_sku_rejected():
    entry = _entry()
    entry["string_axes"]["shape"] *= 2
    entry["sku_shapes"][ORIN] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        workload_skus(entry)
    with pytest.raises(ValueError, match="unknown workload SKU"):
        resolve_workload(_entry(), "Unmapped RTX")


@pytest.mark.parametrize("order", [(CLOUD, ORIN), (ORIN, CLOUD)])
def test_wrong_sku_validation_cache_is_not_shared_across_skus(tmp_path, order):
    index, _ = _index(tmp_path)
    cache = set()
    case = expected_case_keys_for_entry(KEY, _entry(), sku=CLOUD)[0]
    for sku in order:
        payload = {case: {sku: _metric()}}
        if sku == CLOUD:
            assert (
                len(
                    baseline_updates_from_payload(
                        payload,
                        index=index,
                        sku_stem_set={CLOUD, ORIN},
                        validated_case_keys=cache,
                    )
                )
                == 1
            )
        else:
            with pytest.raises(BaselineError, match="shape"):
                baseline_updates_from_payload(
                    payload,
                    index=index,
                    sku_stem_set={CLOUD, ORIN},
                    validated_case_keys=cache,
                )


def test_empty_invalid_case_cannot_skip_validation(tmp_path):
    index, _ = _index(tmp_path)
    bad = expected_case_keys_for_entry(KEY, _entry())[0].replace(
        "4x100x200", "999x999x999"
    )
    with pytest.raises(BaselineError, match="declared workload surface"):
        baseline_updates_from_payload(
            {bad: {}}, index=index, sku_stem_set={CLOUD, ORIN}
        )
    doc = next(iter(index.docs_by_path.values()))
    doc.configs[KEY]["baselines"] = {bad: {}}
    errors = validate_baselines_in_document(doc, index, {CLOUD, ORIN})
    assert any("declared workload surface" in e for e in errors)
    assert any("missing baseline case" in e for e in errors)


def test_expected_rows_and_baseline_requirements_are_per_sku(tmp_path):
    index, _ = _index(tmp_path)
    rows = expected_rows(index, {CLOUD, ORIN})
    assert len(rows) == 8  # two layouts, two SKUs, two languages
    assert all(
        ("shape=2x50x100" if sku == ORIN else "shape=4x100x200") in case
        for _, case, sku, _ in rows
    )
    entry = index.require(KEY).entry
    entry["baselines"] = {}
    for sku in (CLOUD, ORIN):
        for case in expected_case_keys_for_entry(KEY, entry, sku=sku):
            entry["baselines"].setdefault(case, {})[sku] = _metric()
    doc = next(iter(index.docs_by_path.values()))
    assert validate_baselines_in_document(doc, index, {CLOUD, ORIN}) == []
    case = expected_case_keys_for_entry(KEY, entry, sku=CLOUD)[0]
    entry["baselines"][case][ORIN] = _metric()
    assert any(
        "shape" in e for e in validate_baselines_in_document(doc, index, {CLOUD, ORIN})
    )
    with pytest.raises(BaselineError, match="shape"):
        compare_to_baseline._sku_config_baseline_rows(index.require(KEY), ORIN, {})


def test_unmapped_local_measurements_remain_informative(tmp_path):
    index, _ = _index(tmp_path)
    rows = measurements_from_dataframe(
        pd.DataFrame([_row()]), index=index, cuda_major=13, allow_unmapped_sku=True
    )
    assert rows[0].sku.startswith("unmapped_Unmapped_RTX_")
    assert "[shape=4x100x200]" in rows[0].case_key
    with pytest.raises(BaselineError, match="shape"):
        measurements_from_dataframe(
            pd.DataFrame([_row("2x50x100")]),
            index=index,
            cuda_major=13,
            allow_unmapped_sku=True,
        )


def test_wheel_and_sol_selection_use_physical_sku(tmp_path):
    index, _ = _index(tmp_path)
    with pytest.raises(ValueError, match="explicit workload SKU"):
        compare_wheels.expected_case_operators(index, {KEY})
    expected = set(expected_case_keys_for_entry(KEY, _entry(), sku=ORIN))
    assert compare_wheels.expected_case_keys(index, {KEY}, sku=ORIN) == expected
    spec = importlib.util.spec_from_file_location(
        "sol_sku_contract", ROOT / "ci/sol/sol_common.py"
    )
    sol = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = sol
    spec.loader.exec_module(sol)
    config = {KEY: dict(_entry(), benchmark="resize")}
    manifest = {"resize": {"cpp": "bench_resize"}}
    with pytest.raises(ValueError, match="explicit workload SKU"):
        list(sol.iter_cells(config, manifest, operators=["resize"]))
    cells = list(sol.iter_cells(config, manifest, operators=["resize"], sku=ORIN))
    assert {c.case_key for c in cells} == expected
    assert all("shape=2x50x100" in c.axis_args for c in cells)
    csv = tmp_path / "run.csv"
    pd.DataFrame([_row("2x50x100")]).to_csv(csv, index=False)
    assert (
        compare_wheels.load_measurements(csv, index, sku=ORIN).case_key.iloc[0]
        in expected
    )
    with pytest.raises(compare_wheels.WheelComparisonError, match="shape"):
        compare_wheels.load_measurements(csv, index, sku=CLOUD)
