# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Resolve physical workload sizes without changing operator coverage."""

import json
import re
from pathlib import Path

DEFAULT_WORKLOAD_SKU = "default"


def sku_map_for_config(config_path=None):
    """Use the selected config directory's SKU map, including operator files."""
    if config_path is not None:
        config_path = Path(config_path).resolve()
        base_dir = config_path if config_path.is_dir() else config_path.parent
        directories = (
            (base_dir, base_dir.parent) if base_dir.name == "operators" else (base_dir,)
        )
        for directory in directories:
            selected = directory / "sku_map.json"
            if selected.is_file():
                return selected
    return Path(__file__).parent / "sku_map.json"


def _known_skus(sku_map_path=None):
    path = Path(sku_map_path) if sku_map_path is not None else sku_map_for_config()
    return {item["stem"] for item in json.loads(path.read_text())["entries"]}


def workload_skus(entry, *, sku_map_path=None):
    """Validate shape-only overrides and return their declared SKU stems."""
    if "sku_shapes" not in entry:
        return ()
    overrides = entry["sku_shapes"]
    if not isinstance(overrides, dict) or not overrides:
        raise ValueError("sku_shapes must be a non-empty object of SKU to shape lists")
    if any(not isinstance(sku, str) for sku in overrides):
        raise ValueError("sku_shapes SKU keys must be strings")
    unknown = set(overrides) - _known_skus(sku_map_path)
    if unknown:
        raise ValueError(f"sku_shapes contains unknown SKU(s): {sorted(unknown)}")
    axes = entry.get("string_axes", {})
    shapes = axes.get("shape") if isinstance(axes, dict) else None
    if not isinstance(shapes, list) or not shapes:
        raise ValueError("sku_shapes requires an existing non-empty string_axes.shape")
    for sku, values in [("default", shapes), *overrides.items()]:
        if not isinstance(values, list) or len(values) != len(shapes):
            raise ValueError(
                f"sku_shapes {sku}: shape cardinality must remain {len(shapes)}"
            )
        if any(
            not isinstance(shape, str)
            or re.fullmatch(r"[1-9][0-9]*x[1-9][0-9]*x[1-9][0-9]*", shape) is None
            for shape in values
        ):
            raise ValueError(
                f"sku_shapes {sku}: expected positive canonical NxHxW shapes"
            )
        if len(set(values)) != len(values):
            raise ValueError(f"sku_shapes {sku}: duplicate shapes change case coverage")
    return tuple(sorted(overrides))


def resolve_workload(entry, sku=None, *, require_sku=False, sku_map_path=None):
    """Return one SKU's real axes; unmodified entries retain their exact behavior.

    Execution requires explicit context when sizes differ. Static callers may
    request the default surface with None, or enumerate workload_skus separately.
    The override field is consumed so narrowing an already resolved entry cannot
    accidentally reintroduce a different device's shapes.
    """
    skus = workload_skus(entry, sku_map_path=sku_map_path)
    if not skus:
        return entry
    if require_sku and not sku:
        raise ValueError(
            "this workload has sku_shapes; an explicit workload SKU is required"
        )
    if sku is not None:
        if sku != DEFAULT_WORKLOAD_SKU and sku not in _known_skus(sku_map_path):
            raise ValueError(f"unknown workload SKU {sku!r}")
    resolved = {key: value for key, value in entry.items() if key != "sku_shapes"}
    if sku in entry["sku_shapes"]:
        resolved["string_axes"] = dict(
            entry["string_axes"], shape=entry["sku_shapes"][sku]
        )
    return resolved
