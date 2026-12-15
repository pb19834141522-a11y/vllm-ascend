# Prepacked INT4 weights for DispatchFFNCombineW4A8

The A3 fused operator accepts an optional `prepacked_w4a8=True` argument.
It uses CATLASS nZ for both expert matrices so that MTE1 can load B into
L0B without transposing INT4 tiles during inference. The default remains
the original zN path. Rebuild the custom operator package and the PyTorch
extension from the same revision before enabling the option.

## Packing at load time

Start with dense CPU INT32 tensors. Each word contains eight signed INT4
values along the last dimension, starting with the low nibble. For hidden
size H and intermediate size I the shapes are as follows.

| Matrix | Original | Prepacked |
| --- | --- | --- |
| Gate and up | [E, H, 2I / 8] | [E, 2I, H / 8] |
| Down | [E, I, H / 8] | [E, H, I / 8] |

Use positive multiples of 256 for H and I. A list of individual experts
uses the same shapes without the leading E. The helper rearranges nibbles
without requantizing. A transpose of INT32 words alone changes the matrix.
Keep biases and scales in their original output-channel order.
The helper casts INT8 bytes to NZ and then returns an INT32 view on the
NPU. Casting INT32 directly gives a different inner block size on A3.

```python
import torch
import torch_npu

from vllm_ascend.ops.fused_moe.w4a8_prepack import prepack_w4a8_weight

torch_npu.npu.config.allow_internal_format = True
w1 = prepack_w4a8_weight(w1_cpu)
w2 = prepack_w4a8_weight(w2_cpu)

# Reuse these tensors on each invocation. Supply the usual inputs, scales,
# biases, process group and output buffers in op_kwargs.
torch.ops._C_ascend.dispatch_ffn_combine(
    weight1=[w1], weight2=[w2], prepacked_w4a8=True, **op_kwargs
)
```

This option applies only to direct calls of the fused W4A8 operator.
Other backends and the standard model loader continue to expect the original
weights. A caller that switches backends must manage the layouts separately.
Benchmark both layouts with the intended routing distribution. Less MTE1
activity may have little effect on latency when other stages dominate.

## Validation

On an A3 host with two available logical devices, run the paired test with
the newly built extension and operator package.

```bash
pytest -q tests/e2e/nightly/single_node/ops/multicard_ops_a3/test_dispatch_ffn_combine_w4a8.py
```

The test compares outputs and per-expert counts for stacked weights and
lists. It exercises both sides of the 64-token boundary and a partial
last K tile in the down projection.
