# Expert skipping route mask

## Description

For each active token, normalize its Top-K routing scores in FP32 and sort them
in ascending order, using the original slot index to break ties. Remove up to
`K - 1` slots from the prefix whose cumulative mass is at most the layer
threshold. The highest-weight selected expert always keeps its original ID
and weight. Inactive and zero-mass rows keep every slot.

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
| return value | Output slot mask | `[N, K]`, bool |

## Constraints

Triton requires contiguous routing scores and an active-row mask on the same
NPU. Routing scores and the FP32 mass threshold are finite and nonnegative.
The mask is returned in the original expert-slot order.

The threshold file maps each routed layer ID to a single mass threshold,
such as `{"3": 0.25, "4": 1.01}` for a model with routed layers 3 and 4.
The model provides the expert count and Top-K width.

When expert skipping is enabled, the routed experts register the configured
routing width and score dtypes with the startup JIT warmup registry.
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
