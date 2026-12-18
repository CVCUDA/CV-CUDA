[//]: # "SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved."
[//]: # "SPDX-License-Identifier: Apache-2.0"

# Model optimization headroom

Use this procedure when [profiling](optimize-op-profiling.md) suggests a memory
ceiling, or a SOL target disagrees with elapsed time. It supplies evidence for
steps 3–4 of [the optimization workflow](../../../guidance/OPTIMIZATION_GUIDELINES.md),
not a replacement for its correctness and full benchmark gates. SOL is Nsight
Compute's Speed Of Light estimate; a high percentage alone is not a proof of
algorithmic optimality.

## 1. Build a traffic ledger

Pin the source SHA, GPU/SKU, toolkit, benchmark axes, kernel, grid, and launch
count. Check that NCU selected the timed hot kernel rather than initialization.
For a multi-kernel operator, account for every timed stage and temporary buffer.

Record three different byte counts, in bytes per invocation:

- **Minimum useful traffic (`B_min`)**: input bytes that must be consumed plus
  output bytes that must be produced. For a pure rearrangement, this is one
  read of each needed input byte and one write of each output byte. Expansion,
  overlapping samples, padding, and multiple outputs need their actual semantic
  counts; input allocation size alone is not the bound.
- **Declared traffic (`B_decl`)**: what the benchmark reports through
  `add_global_memory_reads/writes`. Inspect the benchmark implementation; this
  is bookkeeping, not a hardware counter.
- **Measured DRAM traffic (`B_dram`)**: NCU `dram__bytes_read.sum` plus
  `dram__bytes_write.sum` for the selected invocation. Query available metrics
  for the installed NCU/architecture and retain read and write components.

Compare `B_decl / t_bench`, `B_min / t_bench`, and `B_dram / t_ncu` separately.
Use each counter's own duration, never divide replayed NCU bytes by an unrelated
benchmark time. Report GB/s as decimal bytes/s consistently. NCU replay/cache
control can change traffic and duration; record collection settings and do not
interpret a replay mismatch as a benchmark speedup.

`B_dram / B_min` estimates amplification for a DRAM-resident case: repeated
reads, intermediate writes, or poor sector utilization. It is not automatically
an exact re-read count. Cache hits, sector granularity, compression, replay, and
unused input regions can invalidate a simple comparison. Use a working set
larger than effective cache for DRAM-ceiling claims, and inspect sectors/request
and L1/L2 traffic when the ledger does not reconcile.

A kernel can have low nvbench `BWUtil` and high actual DRAM utilization at the
same time: declared bytes may omit re-reads. Report both; do not chase the
remaining declared percentage as though it were idle hardware. Under a
matched DRAM workload, ideal useful throughput is at most
`C_pattern * B_min / B_dram` if the current amplification remains unchanged.
Reducing amplification changes that bound and requires a new profile.

## 2. Measure the practical ceiling

Measure a simple probe on **each GPU/SKU**, adjacent to the kernel measurement.
Do not reuse another GPU's percentage or bake a campaign result into a target.
Choose the closest achievable access pattern:

| Kernel traffic | Probe | Bytes counted per element |
|---|---|---|
| One read, one write | Device-to-device copy and a coalesced vector copy | `2 * sizeof(element)` |
| One read, N writes | Load once, store to N distinct output buffers | `(1 + N) * sizeof(element)` |
| Strided/gathered accesses | Match stride, element width, and read/write mix | Actual transferred bytes; document sector overhead |

Device memcpy is a useful calibration, not a universal ceiling for CUDA kernels.
Calibrate each GPU independently: a read-once/write-twice probe matched plain
copy on one GPU but fell well below it on another. A profiled kernel also
exceeded that probe's rate on the first GPU. Thus `C_pattern` is an empirical
plateau for that implementation and access pattern, **not a hard upper bound**;
a rate above it calls for a better-matched probe, not a claim of impossible
bandwidth. Use NCU bytes with the same NCU launch's duration, never nvbench time.
Use aligned buffers larger than cache, disjoint outputs, warmups, CUDA-event
timing, repeated runs, and an error check. Keep initialization/allocation outside
the timed region. Verify output and inspect generated code so the probe actually
performs the intended loads and stores. Sweep blocks per SM and work per thread
(for example, a `uint4` grid-stride copy versus one vector per thread), subject to
memory capacity; retain a stable plateau, not the fastest isolated sample.
Record allocation size, sweep, repetitions, clocks, ECC state when available,
cache settings, and timing spread. Unlocked-clock results are contextual bounds,
not clock-locked baseline replacements.

Call the plateau `C_pattern` in GB/s. Report a target as a stated fraction `p`
of this measured ceiling, justified by measurement stability, not as a universal
90% rule. For matched traffic, target seconds are `B / (p * C_pattern * 1e9)`, where
`B` is the explicit byte model for that hypothesis (`B_min` after traffic
elimination, or current traffic when only codegen changes). Label this an
estimate: irregular accesses or changing cache behavior may need a different
probe. A device-reported `2 * memoryClockRate * 1000 * memoryBusWidth / 8`
(bytes/s, clock in kHz, bus width in bits) is only a nominal DDR reference;
validate the clock convention and do not substitute it for the plateau.

## 3. Name the limiter before changing code

Corroborate the hypothesis with several NCU sections and unprofiled timing:

| Limiter | Evidence to seek | Change to test |
|---|---|---|
| Traffic | DRAM rate near matched ceiling; ledger shows amplification | Reuse input, fuse stages, or avoid temporary traffic |
| Issue | High issue-slot pressure/IPC without one saturated math pipe | Reduce address/control instructions; hoist or amortize invariants |
| Latency | Below ceiling with dependent-memory stalls or too few eligible warps | Increase independent work/concurrency; check occupancy and grid coverage |
| Conversion pipe | Dominant conversion instructions and corresponding pipe pressure | Reduce conversions or change representation without changing rounding |

Memory SOL may reflect L1/L2 or another memory subsystem, not DRAM alone.
Occupancy is supporting evidence, not a target. More work per thread can reduce
issue cost but add registers, spills, or dependencies; a shared-memory transpose
can coalesce writes but add barriers and traffic. Judge the net measured result.

### Compute SOL when traffic is already minimal

If `B_dram` is near `B_min`, time remains far from the matched memory estimate,
and issue-active is above roughly 80%, investigate compute/issue SOL instead of
reporting only percent of memory ceiling. Corroborate with pipe utilization and
stall evidence. Count **executed instructions per output element per channel**
by class (address/control, integer, floating-point, conversion, memory); separate
static inventory from dynamic counts. Derive an analytical floor from the
dominant class's sustainable issue throughput, SM count, and measured clock,
including dependencies and occupancy assumptions. Label it a lower-bound model,
not proof that instructions can all overlap or that the kernel is optimal.

### Cache-capacity scheduling before staging

For multi-pass or multi-level consumers, `B_dram / B_min > 1` and a source working
set larger than L2 suggest cross-block re-reads. Test banded or tiled block
ordering so each source band stays L2-resident across its consumers. One campaign
on 40–50 MB L2 devices reduced traffic from 1.43× to 0.99× `B_min` (measurement
spread around one), while shared-memory staging lost 18–34% or more: staging
inside a block cannot remove cross-block re-reads and can lower residency.
Image-major ordering alone was too coarse once one image exceeded L2. These are
technique leads, not universal results; verify the traffic reduction and timing.

Derive adaptive launch parameters from device attributes and the **resident
working set**, not SM-version lists. Reuse the repository's thread-local
per-device attribute-cache pattern for `cudaDevAttrL2CacheSize`,
`cudaDevAttrMultiProcessorCount`, and `cudaDevAttrMaxThreadsPerMultiProcessor`.
Account for simultaneous resident blocks and their source footprint, not just
a fraction of total L2. Sweep at least small, benchmark, and large problem sizes,
and every affected feature variant. A coarse L2/2 band budget lost 9–17%; a
single-band rule lost 3–4% on small inputs until an eight-band floor was tested.
Those constants are examples, not defaults. A channel-count variant still lost
under adaptation and retained its measured fixed setting. Keep math order fixed
for bit-exact results, and avoid multiplying template instantiations merely to
encode launch tuning.

The [technique leads](optimize-op-profiling.md#technique-leads) collect further
codegen and batching hypotheses with their failure modes.

An **algorithmic-optimality argument** lists plausible alternatives and why they
lose for the scoped cases. Include traffic savings, extra instructions, storage,
synchronization, register pressure, and coverage costs. For example, compare
on-demand sampling with row reuse, pre-resizing into a temporary, a tiled
transpose, and an output-order change (if the public semantics permit it).
Mark untested alternatives as estimates, not disproved candidates. A practical
ceiling can explain why codegen tuning has little headroom while a different
algorithm still has substantial headroom. State the shapes/dtypes/SKUs covered
and what evidence would reopen the conclusion.

## 4. Audit codegen offline; prove semantics separately

Reuse [device-code-proof](device-code-proof.md)'s compiler materialization and
resource inventory instead of inventing another compile path:

```bash
python3 tools/device_code_proof.py <Operator> --base <base-sha> --head <candidate-sha> \
  --arch sm_80 --arch sm_90 --arch sm_120 --stage resources
```

These are example architectures; use the supported campaign matrix. A toolkit
that cannot compile a target is a verification gap, not permission to silently
skip it. Preserve identical flags, includes, and toolchain for before/after
`nvcc -cubin` and `cuobjdump --dump-sass` artifacts. Per kernel and architecture,
compare registers, stack, spill reports, static `LDL`/`STL`, load/store widths,
address arithmetic, and conversion-pipe instruction counts. Opcode spelling
varies by architecture. Static counts do not establish executed counts, runtime
spill traffic, or performance. Different SASS is expected for optimization;
this command's refactor-parity verdict does not approve an optimization.

Diff SASS for **every kernel in the translation unit you did not intend to
change**, not just the new path. Generalizing a shared device helper caused a
reproducible roughly 10% regression in an otherwise untouched kernel; argument-
struct layout changes can also perturb codegen. If reuse changes those kernels,
keep the original helper byte-identical and add a separate helper for the new
path rather than accepting collateral codegen changes without measurement.

Arithmetic shortcuts need an independent equivalence check before timing. For
float-to-integer tricks, define the complete valid input domain, rounding mode,
clamping, intermediate precision/FMA behavior, and handling of negative values,
boundaries, NaNs/infinities where supported. Exhaustively compare bit patterns
when the domain is finite and tractable; otherwise use boundary-directed and
random checks and label the incomplete proof. Emulate actual float32 rounding,
not host double arithmetic. For an FP-pipe replacement of saturating
round-to-nearest float-to-int conversion using clamp plus `1.5 * 2^23`, require
an exhaustive comparison against `cvt.rni.sat` over **all `2^32` float32 input bit
patterns**, including NaNs, infinities, ties, and saturation boundaries, before
accepting the replacement; do not generalize the trick to other ranges or modes.
A host equivalence check and an offline compile do
not replace bit-exact GPU regression tests on the candidate source.


## Evidence to return

One row per representative case/SKU: source SHA and axes, benchmark time,
`B_min`, `B_decl`, NCU read/write bytes and duration, `C_pattern` and spread,
target fraction, named limiter, and accepted/rejected alternatives. Link local
artifacts and list unrun checks. Re-profile each kept candidate and retain the
existing full `basic,advanced` benchmark and correctness acceptance gates.
