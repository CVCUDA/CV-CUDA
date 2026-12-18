---
name: model-sol
description: Model a CUDA kernel's optimization headroom using minimum traffic, measured per-GPU access-pattern ceilings, and limiter evidence. Use when a SOL or BWUtil target seems unreachable, declared benchmark bytes disagree with DRAM traffic, or an algorithmic-optimality claim needs justification.
---

[//]: # "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"

# Model SOL

Follow [the procedure](../../reference/optimize-op-sol.md) within the existing
optimization loop; this is a diagnostic step, not a separate readiness gate.
Return the traffic ledger, measured ceiling and target, named limiter,
alternative comparison, and verification gaps. Do not run GPU work without
an authorized execution environment.
