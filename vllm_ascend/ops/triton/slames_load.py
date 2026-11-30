# SPDX-License-Identifier: Apache-2.0
"""Graph-replay-safe scalar route histograms, with no route modifications."""

from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["N", "LOCAL", "OFFSET"],
            do_not_specialize_on_alignment=["N", "LOCAL", "OFFSET"])
def _observe(Ids, Phases, Enabled, Counts, N,
             CAPACITY: tl.constexpr, LOCAL, OFFSET,
             EXPERTS: tl.constexpr, B: tl.constexpr):
    x = tl.program_id(0) * B + tl.arange(0, B)
    row = x // 6
    source = OFFSET + row
    valid = (x < N * 6) & (row < LOCAL) & (source < CAPACITY)
    phase = tl.load(Phases + source, valid, other=0)
    collect = valid & (phase == 2) & (tl.load(Enabled) != 0)
    expert = tl.load(Ids + x, x < N * 6, other=-1)
    real = collect & (expert >= 0) & (expert < EXPERTS)
    # Per-step int32 storage: at most LOCAL*6 assignments, never a whole-run sum.
    tl.atomic_add(Counts + tl.maximum(tl.minimum(expert, EXPERTS - 1), 0),
                  1, real, sem="relaxed")
    rows = tl.sum((collect & (x % 6 == 0)).to(tl.int32), 0)
    reserved = tl.sum((collect & (expert == EXPERTS)).to(tl.int32), 0)
    bad = tl.sum((collect & ((expert < 0) | (expert > EXPERTS))).to(tl.int32), 0)
    tl.atomic_add(Counts + EXPERTS, rows, sem="relaxed")
    tl.atomic_add(Counts + EXPERTS + 1, reserved, sem="relaxed")
    tl.atomic_add(Counts + EXPERTS + 2, bad, sem="relaxed")


def observe_route_load(ids, phases, enabled, counts, local, offset, experts):
    n = ids.shape[0]
    if n:
        _observe[(triton.cdiv(n * 6, 256),)](
            ids, phases, enabled, counts, n, phases.numel(), local, offset,
            experts, 256,
        )
