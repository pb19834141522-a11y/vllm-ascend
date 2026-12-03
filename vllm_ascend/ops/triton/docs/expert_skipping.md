# Expert skipping route mask

## Description

For each active token, normalize its Top-K routing scores in FP32 and sort them
in ascending order, using the original slot index to break ties. Remove the
prefix whose cumulative mass is at most the layer threshold. Keep the final slot
if its normalized score exceeds the layer's mean Top-1 score. Inactive and
zero-mass rows keep every slot. The mask uses original slot order.

The last dimension of the routing scores determines `K`. On Atlas A3, the
Triton kernel specializes for each supported width (`1 <= K <= 16`).
The Top-6 specialization preserves the calibrated FP32 arithmetic.
The wrapper uses Torch for layouts and widths outside the Triton domain.

## Parameters

| Parameter | Role | Shape and dtype |
| --- | --- | --- |
| `weights` | Input routing scores | `[N, K]`, FP32, FP16, or BF16 |
| `active_rows` | Input token mask | `[N]`, bool |
| `threshold` | Input cumulative-mass threshold | scalar, FP32 |
| `top1_mean` | Input reference Top-1 score | scalar, FP32 |
| return value | Output slot mask | `[N, K]`, bool |

## Constraints

Triton requires contiguous routing scores and an active-row mask on the same
NPU. Routing scores are finite and nonnegative. Both FP32 scalars are in
`[0, 1]`. The mask is returned in the original expert-slot order.

When expert skipping is enabled, the model runner registers the configured
routing width and reachable score dtypes with the startup JIT warmup registry.
The same wrapper launches the kernel at runtime; the row count does not
specialize the kernel.

## Origin and Differences

The [expert skipping paper](https://openreview.net/forum?id=GFsNe4TKc1) describes
cumulative routing mass and conditional Top-1 protection. This implementation
uses per-layer thresholds for text decode and returns per-slot keep decisions
to the dispatch backend.

## Test Cases

Compare the mask exactly with `expert_keep_mask_reference`.

```bash
pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_expert_skipping.py
```
