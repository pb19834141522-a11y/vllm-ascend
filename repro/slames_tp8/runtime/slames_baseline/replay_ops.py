"""Opt-in graph-safe copies of one real fused-MoE input and output."""
import torch


@torch.library.custom_op('slames::snapshot_moe_input', mutates_args=('cache_x','cache_ids','cache_probs','cache_mask','meta'))
def snapshot_input(x:torch.Tensor,ids:torch.Tensor,probs:torch.Tensor,mask:torch.Tensor,gate:torch.Tensor,
                   cache_x:torch.Tensor,cache_ids:torch.Tensor,cache_probs:torch.Tensor,
                   cache_mask:torch.Tensor,meta:torch.Tensor)->None:
    n,h=x.shape
    if (x.dtype!=cache_x.dtype or ids.dtype!=torch.int32 or ids.shape!=(n,6) or probs.shape!=(n,6)
            or mask.shape!=(n,) or mask.dtype!=torch.bool or n>cache_x.shape[0] or cache_x.shape[1]!=h):
        raise ValueError('Unsupported fused-MoE snapshot shape or dtype')
    if x.device.type=='npu':
        from vllm_ascend.ops.triton.slames_replay import copy_input
        copy_input(x,ids,probs,mask,gate,cache_x,cache_ids,cache_probs,cache_mask,meta)
    elif gate.item():
        cache_x[:n].copy_(x);cache_ids[:n].copy_(ids);cache_probs[:n].copy_(probs);cache_mask[:n].copy_(mask)
        meta[0]=n;meta[1]+=1


@snapshot_input.register_fake
def _input_fake(x,ids,probs,mask,gate,cache_x,cache_ids,cache_probs,cache_mask,meta):return None


@torch.library.custom_op('slames::snapshot_moe_output',mutates_args=('cache_out','cache_counts','meta'))
def snapshot_output(out:torch.Tensor,counts:torch.Tensor,gate:torch.Tensor,cache_out:torch.Tensor,
                    cache_counts:torch.Tensor,meta:torch.Tensor)->None:
    if out.dtype!=cache_out.dtype or counts.shape!=(48,) or out.shape[0]>cache_out.shape[0]:
        raise ValueError('Unsupported fused-MoE output snapshot')
    if out.device.type=='npu':
        from vllm_ascend.ops.triton.slames_replay import copy_output
        copy_output(out,counts,gate,cache_out,cache_counts,meta)
    elif gate.item():
        cache_out[:out.shape[0]].copy_(out);cache_counts.copy_(counts);meta[2]+=1


@snapshot_output.register_fake
def _output_fake(out,counts,gate,cache_out,cache_counts,meta):return None
