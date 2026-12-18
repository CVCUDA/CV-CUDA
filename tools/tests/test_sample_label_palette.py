# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[2]
GOLDEN_RGB = bytes.fromhex(
    "ac0a7f25f4c1a85c9d338bc4aad87e60c6761aa9e9a369fe"
    "a369feac0a7f338bc4ac0a7f60c67625f4c125f4c11aa9e9"
)
GOLDEN_KEYS = "abcce4cb81b752427a8e180d930bbea1cd4d053af4fa2c207f18a0a8718d8312"


def _load_color_labels(uploads):
    path = ROOT / "samples/operators/label.py"
    function = next(
        node
        for node in ast.parse(path.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name == "color_labels_nhwc"
    )
    namespace = {
        "np": np,
        "download_tensor": lambda labels: labels,
        "upload_tensor": lambda host, tensor: uploads.append((host.copy(), tensor)),
        "cvcuda": SimpleNamespace(
            Tensor=lambda shape, *, dtype, layout: SimpleNamespace(
                shape=shape, dtype=dtype, layout=layout
            )
        ),
    }
    code = compile(ast.Module(body=[function], type_ignores=[]), str(path), "exec")
    exec(code, namespace)
    return namespace["color_labels_nhwc"]


@pytest.fixture
def random_state():
    original = np.random.get_state()
    np.random.set_state((*original[:3], 1, 1.25))
    try:
        yield np.random.get_state()
    finally:
        np.random.set_state(original)


@pytest.mark.parametrize(
    "labels",
    [
        np.array(
            [
                [0, 1, 2, 255, 65535, 65536, 2**31, 2**32 - 1],
                [2**32 - 1, 0, 255, 0, 65536, 1, 1, 2**31],
            ],
            dtype=np.uint32,
        ).reshape(2, 2, 4, 1),
        np.empty((0, 2, 3, 1), dtype=np.uint32),
        np.empty((1, 0, 3, 1), dtype=np.uint32),
        np.empty((2, 3, 0, 1), dtype=np.uint32),
    ],
    ids=["boundary-and-repeated-labels", "empty-batch", "empty-height", "empty-width"],
)
def test_color_labels_preserves_legacy_palette_and_global_state(labels, random_state):
    expected = np.zeros((*labels.shape[:3], 3), dtype=np.uint8)
    if labels.size:
        expected.reshape(-1)[:] = np.frombuffer(GOLDEN_RGB, dtype=np.uint8)
    uploads = []
    tensor = _load_color_labels(uploads)(labels)
    actual_state = np.random.get_state()

    assert len(uploads) == 1
    colors, uploaded_tensor = uploads[0]
    assert uploaded_tensor is tensor
    assert tensor.shape == expected.shape
    assert tensor.dtype == np.uint8
    assert tensor.layout == "NHWC"
    assert colors.flags.c_contiguous
    np.testing.assert_array_equal(colors, expected)
    assert actual_state[0] == random_state[0] == "MT19937"
    if labels.size:
        keys = actual_state[1].astype("<u4", copy=False).tobytes()
        assert hashlib.sha256(keys).hexdigest() == GOLDEN_KEYS
        assert actual_state[2:] == (1, 0, 0.0)
    else:
        np.testing.assert_array_equal(actual_state[1], random_state[1])
        assert actual_state[2:] == random_state[2:]
