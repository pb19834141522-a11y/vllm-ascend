# SPDX-License-Identifier: Apache-2.0
"""Fused Top-6 cumulative-mass policy with contiguous route IO."""

from vllm.triton_utils import tl, triton

ROWS_PER_BLOCK = 32


@triton.jit
def _compare(a, ai, b, bi):
    exchange = (a > b) | ((a == b) & (ai > bi))
    return (
        tl.where(exchange, b, a),
        tl.where(exchange, bi, ai),
        tl.where(exchange, a, b),
        tl.where(exchange, ai, bi),
    )


@triton.jit(
    do_not_specialize=["N", "LOCAL", "OFFSET", "LAYER"],
    do_not_specialize_on_alignment=["N", "LOCAL", "OFFSET", "LAYER"],
)
def _slames_route(
    Weights,
    Ids,
    Phases,
    Thresholds,
    Means,
    Counters,
    N,
    LOCAL,
    OFFSET,
    PHASE_CAPACITY: tl.constexpr,
    LAYER,
    PHASE: tl.constexpr,
    RESERVED: tl.constexpr,
    FORCE: tl.constexpr,
    REFERENCE: tl.constexpr,
    M: tl.constexpr,
    B: tl.constexpr,
):
    block = tl.program_id(0)
    flat = tl.arange(0, B)
    rows = tl.arange(0, M)
    first = block * M
    # Read/write complete contiguous route tiles. All rank inversion is local;
    # no repeated, strided global loads for each original route slot.
    offsets = first * 6 + flat
    w = tl.load(Weights + offsets, (flat < M * 6) & (offsets < N * 6), other=0)
    ids = tl.load(Ids + offsets, (flat < M * 6) & (offsets < N * 6), other=0)
    a0 = tl.gather(w, rows * 6, 0)
    a1 = tl.gather(w, rows * 6 + 1, 0)
    a2 = tl.gather(w, rows * 6 + 2, 0)
    a3 = tl.gather(w, rows * 6 + 3, 0)
    a4 = tl.gather(w, rows * 6 + 4, 0)
    a5 = tl.gather(w, rows * 6 + 5, 0)
    # Match the native six-column FP32 reduction tree, including two zero pads.
    total = ((a0 + a1) + (a2 + a3)) + (a4 + a5)
    denominator = tl.maximum(total, 1.1754943508222875e-38)
    p0 = tl.div_rn(a0, denominator)
    p1 = tl.div_rn(a1, denominator)
    p2 = tl.div_rn(a2, denominator)
    p3 = tl.div_rn(a3, denominator)
    p4 = tl.div_rn(a4, denominator)
    p5 = tl.div_rn(a5, denominator)
    s0, s1, s2, s3, s4, s5 = (
        tl.full((M,), 0, tl.int32),
        tl.full((M,), 1, tl.int32),
        tl.full((M,), 2, tl.int32),
        tl.full((M,), 3, tl.int32),
        tl.full((M,), 4, tl.int32),
        tl.full((M,), 5, tl.int32),
    )
    # Six odd/even passes, with original-slot tie breakers.
    for _ in tl.static_range(3):
        p0, s0, p1, s1 = _compare(p0, s0, p1, s1)
        p2, s2, p3, s3 = _compare(p2, s2, p3, s3)
        p4, s4, p5, s5 = _compare(p4, s4, p5, s5)
        p1, s1, p2, s2 = _compare(p1, s1, p2, s2)
        p3, s3, p4, s4 = _compare(p3, s3, p4, s4)
    c0 = p0
    c1 = c0 + p1
    c2 = c1 + p2
    c3 = c2 + p3
    c4 = c3 + p4
    c5 = c4 + p5
    tau = tl.load(Thresholds + LAYER)
    mu = tl.load(Means + LAYER)
    q = (
        (c0 <= tau).to(tl.int32)
        + (c1 <= tau).to(tl.int32)
        + (c2 <= tau).to(tl.int32)
        + (c3 <= tau).to(tl.int32)
        + (c4 <= tau).to(tl.int32)
        + (c5 <= tau).to(tl.int32)
    )
    q = tl.where(p5 > mu, tl.minimum(q, 5), q)
    q = tl.where(total > 0, q, 0)
    if FORCE >= 0:
        q = tl.full((M,), FORCE, tl.int32)
    row = first + rows
    source = OFFSET + row
    valid = (row < N) & (row < LOCAL) & (source < PHASE_CAPACITY)
    phase = tl.load(Phases + source, valid, other=0)
    active = phase > 0
    if PHASE != 0:
        active = active & (phase == PHASE)
    q = tl.where(active, q, 0)
    bits = (
        tl.where(q > 0, 1 << s0, 0)
        | tl.where(q > 1, 1 << s1, 0)
        | tl.where(q > 2, 1 << s2, 0)
        | tl.where(q > 3, 1 << s3, 0)
        | tl.where(q > 4, 1 << s4, 0)
        | tl.where(q > 5, 1 << s5, 0)
    )
    original = flat % 6
    local_row = tl.minimum(flat // 6, M - 1)
    drop = (
        (tl.gather(bits.to(tl.float32), local_row, 0).to(tl.int32) >> original) & 1
    ) != 0
    tl.store(
        Weights + offsets, tl.where(drop, 0.0, w), (flat < M * 6) & (offsets < N * 6)
    )
    if not REFERENCE:
        tl.store(
            Ids + offsets,
            tl.where(drop, RESERVED, ids),
            (flat < M * 6) & (offsets < N * 6),
        )
    good0 = (a0 >= 0) & (a0 < float("inf"))
    good1 = (a1 >= 0) & (a1 < float("inf"))
    good2 = (a2 >= 0) & (a2 < float("inf"))
    good3 = (a3 >= 0) & (a3 < float("inf"))
    good4 = (a4 >= 0) & (a4 < float("inf"))
    good5 = (a5 >= 0) & (a5 < float("inf"))
    bad = ~(good0 & good1 & good2 & good3 & good4 & good5)
    pre, dec = phase == 1, phase == 2
    nr_pre = tl.sum(pre.to(tl.int32), 0)
    nr_dec = tl.sum(dec.to(tl.int32), 0)
    nq_pre = tl.sum(tl.where(pre, q, 0), 0)
    nq_dec = tl.sum(tl.where(dec, q, 0), 0)
    nb_pre = tl.sum((pre & bad).to(tl.int32), 0)
    nb_dec = tl.sum((dec & bad).to(tl.int32), 0)
    fields = tl.arange(0, 8)
    delta = tl.where(
        fields == 0,
        nr_pre,
        tl.where(
            fields == 1,
            nq_pre,
            tl.where(
                fields == 2,
                nb_pre,
                tl.where(
                    fields == 3,
                    nr_dec,
                    tl.where(fields == 4, nq_dec, tl.where(fields == 5, nb_dec, 0)),
                ),
            ),
        ),
    ).to(tl.int64)
    # Each program owns one block's counters. Target steps on a rank are
    # serialized, so accumulation has no cross-program atomic contention.
    previous = tl.load(Counters + block * 8 + fields)
    tl.store(Counters + block * 8 + fields, previous + delta)


def fused_slames_route(
    weights,
    ids,
    phases,
    thresholds,
    means,
    counters,
    layer,
    phase,
    local,
    offset,
    force=-1,
    reference=False,
):
    n = weights.shape[0]
    if not n:
        return
    _slames_route[(triton.cdiv(n, ROWS_PER_BLOCK),)](
        weights,
        ids,
        phases,
        thresholds,
        means,
        counters,
        n,
        local,
        offset,
        phases.numel(),
        layer,
        phase,
        384,
        force,
        reference,
        ROWS_PER_BLOCK,
        triton.next_power_of_2(ROWS_PER_BLOCK * 6),
        enable_fp_fusion=False,
    )
