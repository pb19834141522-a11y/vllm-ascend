# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.expert_skipping import TOP6_FAST_PATH_WIDTH
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

TOP6_WIDTH = tl.constexpr(TOP6_FAST_PATH_WIDTH)
ROWS_PER_BLOCK = 32
MAX_TRITON_TOP_K = 16
TRITON_SCORE_DTYPES = (torch.float16, torch.bfloat16, torch.float32)
FP32_TINY = tl.constexpr(torch.finfo(torch.float32).tiny)


@triton.jit
def _compare(a, ai, b, bi):
    swap = (a > b) | ((a == b) & (ai > bi))
    return tl.where(swap, b, a), tl.where(swap, bi, ai), tl.where(swap, a, b), tl.where(swap, ai, bi)


@triton.jit
def _top6_expert_keep_mask(
    weights_ptr,
    active_ptr,
    threshold_ptr,
    mean_ptr,
    keep_ptr,
    num_rows,
    ROWS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    flat = tl.arange(0, BLOCK_SIZE)
    rows = tl.arange(0, ROWS)
    first = tl.program_id(0) * ROWS
    offsets = first * 6 + flat
    valid = (flat < ROWS * 6) & (offsets < num_rows * 6)
    weights = tl.load(weights_ptr + offsets, valid, other=0).to(tl.float32)
    a = tl.gather(weights, rows * 6, 0)
    b = tl.gather(weights, rows * 6 + 1, 0)
    c = tl.gather(weights, rows * 6 + 2, 0)
    d = tl.gather(weights, rows * 6 + 3, 0)
    e = tl.gather(weights, rows * 6 + 4, 0)
    f = tl.gather(weights, rows * 6 + 5, 0)

    # Match the FP32 normalization and stable slot order of the reference.
    total = ((a + b) + (c + d)) + (e + f)
    denominator = tl.maximum(total, FP32_TINY)
    a, b, c = tl.div_rn(a, denominator), tl.div_rn(b, denominator), tl.div_rn(c, denominator)
    d, e, f = tl.div_rn(d, denominator), tl.div_rn(e, denominator), tl.div_rn(f, denominator)
    ai, bi, ci = tl.full((ROWS,), 0, tl.int32), tl.full((ROWS,), 1, tl.int32), tl.full((ROWS,), 2, tl.int32)
    di, ei, fi = tl.full((ROWS,), 3, tl.int32), tl.full((ROWS,), 4, tl.int32), tl.full((ROWS,), 5, tl.int32)
    for _ in tl.static_range(3):
        a, ai, b, bi = _compare(a, ai, b, bi)
        c, ci, d, di = _compare(c, ci, d, di)
        e, ei, f, fi = _compare(e, ei, f, fi)
        b, bi, c, ci = _compare(b, bi, c, ci)
        d, di, e, ei = _compare(d, di, e, ei)

    threshold = tl.load(threshold_ptr)
    mean = tl.load(mean_ptr)
    ab = a + b
    abc = ab + c
    abcd = abc + d
    abcde = abcd + e
    abcdef = abcde + f
    skip = (
        (a <= threshold).to(tl.int32)
        + (ab <= threshold).to(tl.int32)
        + (abc <= threshold).to(tl.int32)
        + (abcd <= threshold).to(tl.int32)
        + (abcde <= threshold).to(tl.int32)
        + (abcdef <= threshold).to(tl.int32)
    )
    skip = tl.where(f > mean, tl.minimum(skip, 5), skip)
    active = tl.load(active_ptr + first + rows, first + rows < num_rows, other=0) != 0
    skip = tl.where(active & (total > 0), skip, 0)

    # Encode the removed original slots per row and unpack them on store.
    dropped = (
        tl.where(skip > 0, 1 << ai, 0)
        | tl.where(skip > 1, 1 << bi, 0)
        | tl.where(skip > 2, 1 << ci, 0)
        | tl.where(skip > 3, 1 << di, 0)
        | tl.where(skip > 4, 1 << ei, 0)
        | tl.where(skip > 5, 1 << fi, 0)
    )
    row_bits = tl.gather(dropped.to(tl.float32), tl.minimum(flat // 6, ROWS - 1), 0).to(tl.int32)
    tl.store(keep_ptr + offsets, ((row_bits >> (flat % 6)) & 1) == 0, valid)


@triton.jit(
    do_not_specialize=["num_rows"],
    do_not_specialize_on_alignment=["num_rows", "active_ptr", "threshold_ptr", "mean_ptr"],
)
def _expert_keep_mask_kernel(
    weights_ptr,
    active_ptr,
    threshold_ptr,
    mean_ptr,
    keep_ptr,
    num_rows,
    K: tl.constexpr,
    ROWS: tl.constexpr,
    BLOCK_K: tl.constexpr,
    LOG_BLOCK_K: tl.constexpr,
):
    if K == TOP6_WIDTH:
        # Keep the calibrated FP32 arithmetic and routing order for Top-6.
        _top6_expert_keep_mask(
            weights_ptr, active_ptr, threshold_ptr, mean_ptr, keep_ptr, num_rows, ROWS, ROWS * BLOCK_K
        )
    else:
        lanes = tl.arange(0, ROWS * BLOCK_K)
        local_rows = lanes // BLOCK_K
        columns = lanes % BLOCK_K
        rows = tl.program_id(0) * ROWS + local_rows
        valid = (rows < num_rows) & (columns < K)
        weights = tl.load(weights_ptr + rows * K + columns, valid, other=0).to(tl.float32)
        # Match the A3 Torch reduction by adding adjacent groups of slots.
        row_total = weights
        for reduce_step in tl.static_range(LOG_BLOCK_K):
            row_total += tl.gather(row_total, lanes ^ (1 << reduce_step), 0)
        scores = tl.div_rn(weights, tl.maximum(row_total, FP32_TINY))
        scores = tl.where(columns < K, scores, float("inf"))
        slots = columns

        # Sort by normalized weight and break ties by the original slot.
        for stage in tl.range(1, LOG_BLOCK_K + 1, loop_unroll_factor=1):
            for merge_step in tl.range(stage - 1, -1, -1, loop_unroll_factor=1):
                merge_stride = 1 << merge_step
                partner = lanes ^ merge_stride
                other_scores = tl.gather(scores, partner, 0)
                other_slots = tl.gather(slots, partner, 0)
                other_first = (other_scores < scores) | ((other_scores == scores) & (other_slots < slots))
                take_first = ((columns & (1 << stage)) == 0) == ((columns & merge_stride) == 0)
                swap = other_first == take_first
                scores = tl.where(swap, other_scores, scores)
                slots = tl.where(swap, other_slots, slots)

        threshold = tl.load(threshold_ptr)
        row_starts = tl.arange(0, ROWS) * BLOCK_K
        # The A3 Torch prefix is serial for fewer than 8 slots and uses a
        # doubling-stride scan for wider rows. At thresholds, order matters.
        if K < 8:
            prefix = tl.full((ROWS,), 0.0, tl.float32)
            drop = tl.full((ROWS,), 0, tl.int32)
            for column in tl.static_range(K):
                prefix += tl.gather(scores, row_starts + column, 0)
                drop += (prefix <= threshold).to(tl.int32)
        else:
            prefix = tl.where(columns < K, scores, 0.0)
            for scan_step in tl.static_range(LOG_BLOCK_K):
                scan_stride = 1 << scan_step
                previous = tl.gather(prefix, lanes - tl.minimum(columns, scan_stride), 0)
                prefix = tl.where(columns >= scan_stride, prefix + previous, prefix)
            selected = (columns < K) & (prefix <= threshold)
            drop = tl.sum(tl.reshape(selected.to(tl.int32), (ROWS, BLOCK_K)), axis=1)

        top1 = tl.gather(scores, row_starts + K - 1, 0)
        drop = tl.where(top1 > tl.load(mean_ptr), tl.minimum(drop, K - 1), drop)
        active = tl.load(active_ptr + rows, rows < num_rows, other=False)
        keep = (columns >= tl.gather(drop, local_rows, 0)) | ~active | (row_total <= 0.0)
        tl.store(keep_ptr + rows * K + slots, keep, valid)


def supports_triton_expert_skipping(top_k: int, dtype: torch.dtype) -> bool:
    return 1 <= top_k <= MAX_TRITON_TOP_K and dtype in TRITON_SCORE_DTYPES


class _ExpertKeepMaskKernel(AscendTritonJitKernel["_ExpertKeepMaskKernel.CompileKey"]):
    kernel = _expert_keep_mask_kernel

    @dataclass(frozen=True)
    class CompileKey:
        top_k: int
        dtype: torch.dtype

    def dispatch(self, top_k: int, dtype: torch.dtype) -> "CompileKey":
        return self.CompileKey(top_k, dtype)

    def get_warmup_keys(self, top_k: int, dtype: torch.dtype) -> list["CompileKey"]:
        return [self.dispatch(top_k, dtype)] if supports_triton_expert_skipping(top_k, dtype) else []

    def warmup_inputs(self, compile_key: "CompileKey") -> dict[str, TritonWarmupTensor | int]:
        top_k = compile_key.top_k
        shape = (ROWS_PER_BLOCK, top_k)
        return dict(
            weights_ptr=TritonWarmupTensor(compile_key.dtype, shape=shape),
            active_ptr=TritonWarmupTensor(torch.bool, shape=(ROWS_PER_BLOCK,)),
            threshold_ptr=TritonWarmupTensor(torch.float32, shape=()),
            mean_ptr=TritonWarmupTensor(torch.float32, shape=()),
            keep_ptr=TritonWarmupTensor(torch.bool, shape=shape),
            num_rows=ROWS_PER_BLOCK,
            K=top_k,
        )

    @kernel_launcher
    def __call__(
        self,
        weights_ptr: torch.Tensor,
        active_ptr: torch.Tensor,
        threshold_ptr: torch.Tensor,
        mean_ptr: torch.Tensor,
        keep_ptr: torch.Tensor,
        num_rows: int,
        K: int,
    ) -> LaunchSpec:
        block_k = triton.next_power_of_2(K)
        return (triton.cdiv(num_rows, ROWS_PER_BLOCK),), {
            "ROWS": ROWS_PER_BLOCK,
            "BLOCK_K": block_k,
            "LOG_BLOCK_K": block_k.bit_length() - 1,
            "enable_fp_fusion": False,
        }


_EXPERT_KEEP_MASK_KERNEL = _ExpertKeepMaskKernel()


def register_expert_skipping_warmup(top_k: int, dtype: torch.dtype) -> None:
    if supports_triton_expert_skipping(top_k, dtype):
        _EXPERT_KEEP_MASK_KERNEL.register_warmup(top_k, dtype)


def triton_expert_keep_mask(
    weights: torch.Tensor,
    active_rows: torch.Tensor,
    threshold: torch.Tensor,
    top1_mean: torch.Tensor,
) -> torch.Tensor:
    """Return a new bool mask for a supported width of contiguous NPU scores."""
    keep = torch.empty_like(weights, dtype=torch.bool)
    num_rows = weights.shape[0]
    if num_rows:
        _EXPERT_KEEP_MASK_KERNEL(
            weights,
            active_rows,
            threshold,
            top1_mean,
            keep,
            num_rows,
            weights.shape[1],
        )
    return keep
