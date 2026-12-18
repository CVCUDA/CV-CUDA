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

"""Shared vocabulary and rendering for the per-operator gate reports.

``optimize_op.py``, ``refactor_op.py`` and ``review_op.py`` share the status names,
icon table and finding renderer here. ``make_op.py`` retains its own renderer.
"""

from __future__ import annotations

PASS, GAP, NA, MANUAL, REC = "PASS", "GAP", "N-A", "MANUAL", "RECOMMENDATION"

STATUS_ICON = {PASS: "✅", GAP: "❌", NA: "➖", MANUAL: "🔍", REC: "💡"}


def render_finding(finding, fix_statuses=(GAP,)):
    """One finding as report lines: a headline plus optional evidence/fix/ref detail.

    ``fix_statuses`` selects which statuses show their remediation. The gates disagree
    on purpose — refactor_op offers a fix for recommendations and manual checks too,
    where the others only do so for a GAP.
    """
    lines = [
        f"- {STATUS_ICON.get(finding.status, '?')} **{finding.status}** "
        f"`{finding.id}` — {finding.summary}"
    ]
    if finding.evidence:
        lines.append(f"    - evidence: {finding.evidence}")
    if finding.status in fix_statuses and finding.fix:
        lines.append(f"    - fix: {finding.fix}")
    if finding.guideline:
        lines.append(f"    - ref: {finding.guideline}")
    return lines
