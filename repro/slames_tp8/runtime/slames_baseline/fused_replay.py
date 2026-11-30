"""Real graph input capture only; replay and relocation run after service exit."""
import json
from pathlib import Path
import re

import torch

from .replay_ops import snapshot_input,snapshot_output
from .replay_layouts import FIELDS,pack_weight


class ReplayCapture:
    def __init__(self,runner,rank,config):
        if set(config)-{'enabled','output_dir','layer','min_step'} or config.get('enabled') is not True:
            raise ValueError('Invalid slames_replay_config')
        self.runner,self.rank=runner,rank
        self.directory=Path(config['output_dir']).resolve()
        if not self.directory.is_relative_to(Path('/home/p00948912')):raise ValueError('Replay path must be user-owned')
        self.layer=config.get('layer',13);self.min_step=config.get('min_step',30)
        if type(self.layer)!=int or self.layer not in range(40) or type(self.min_step)!=int or self.min_step<1:
            raise ValueError('Invalid replay layer or minimum step')
        self.rows=(runner.max_num_tokens+7)//8
        hidden=runner.vllm_config.model_config.hf_text_config.hidden_size
        dtype=runner.vllm_config.model_config.dtype
        self.gate=torch.zeros(1,dtype=torch.int32,device=runner.device)
        self.x=torch.empty((self.rows,hidden),dtype=dtype,device=runner.device)
        self.ids=torch.empty((self.rows,6),dtype=torch.int32,device=runner.device)
        self.probs=torch.empty((self.rows,6),dtype=torch.float32,device=runner.device)
        self.mask=torch.empty(self.rows,dtype=torch.bool,device=runner.device)
        self.out=torch.empty_like(self.x)
        self.counts=torch.empty(48,dtype=torch.int32,device=runner.device)
        self.meta=torch.zeros(3,dtype=torch.int32,device=runner.device)
        self.module=None;self.armed=False;self.ready=False;self.pending=False;self.description=None

    def register(self,layer,module,mapping):
        if layer!=self.layer:return
        expected=[e-self.rank*48 if self.rank*48<=e<(self.rank+1)*48 else -1 for e in range(384)]
        if mapping!=expected:raise ValueError('Replay capture currently requires original contiguous ownership')
        scheme=module.quant_method
        for _ in range(3):
            if hasattr(scheme,'use_expert_weight_list'):break
            scheme=getattr(scheme,'quant_method',None)
            if scheme is None:break
        if not hasattr(scheme,'use_expert_weight_list'):raise ValueError('Replay requires W4A8 weight adapter')
        self.module=module;self.scheme=scheme;module._slames_fused_replay=self

    def begin(self):
        self.gate.zero_();self.pending=False

    def prepare(self,metadata):
        if not self.armed or self.ready or metadata['step']<self.min_step:return
        if metadata['requests']!=self.requests or metadata['target_tokens']!=8*self.requests:return
        if any(c<p for c,p in zip(metadata['computed_tokens'],metadata['prompt_lengths'])):return
        self.description=dict(metadata);self.pending=True;self.gate.fill_(1)

    def end(self,failed):
        self.gate.zero_()
        if self.pending:
            if failed:raise RuntimeError('Captured target execution failed; discard replay case')
            self.ready=True
        self.pending=False

    def snapshot_input(self,inputs):
        if inputs.routing.mc2_mask is None:raise ValueError('Replay requires native TP8 MC2 mask')
        snapshot_input(inputs.hidden_states,inputs.topk_ids,inputs.topk_weights,inputs.routing.mc2_mask,self.gate,
                       self.x,self.ids,self.probs,self.mask,self.meta)

    def snapshot_output(self,out,counts):snapshot_output(out,counts,self.gate,self.out,self.counts,self.meta)

    def control(self,action,label=None,requests=None):
        if action=='arm':
            if self.armed or self.module is None:raise RuntimeError('Replay already armed or layer not registered')
            if not isinstance(label,str) or not re.fullmatch(r'[A-Za-z0-9_.-]+',label):raise ValueError('Unsafe replay label')
            if requests not in (32,64,128):raise ValueError('Unsupported request count')
            self.label,self.requests=label,requests;self.meta.zero_();self.ready=False;self.description=None;self.armed=True
            return dict(rank=self.rank,armed=True,label=label,layer=self.layer)
        if action!='save':raise ValueError('Unknown replay action')
        if not self.armed or not self.ready:raise RuntimeError('No full decode snapshot captured')
        self.gate.zero_()
        if self.runner.device.type=='npu':torch.npu.synchronize(self.runner.device)
        rows,inputs,outputs=self.meta.cpu().tolist()
        if inputs!=1 or outputs!=1 or rows<self.requests:raise ValueError('Replay snapshot was missing or overwritten')
        directory=self.directory/self.label;directory.mkdir(parents=True,exist_ok=True)
        weight_path=self.directory/'weights'/f'layer{self.layer}.tp{self.rank:02d}.pt'
        if not weight_path.exists():
            weight_path.parent.mkdir(parents=True,exist_ok=True)
            layer=self.module;listed=self.scheme.use_expert_weight_list
            if listed:
                native=dict(w1=[w.view(torch.int32) for w in layer.w13_weight_list],
                            w2=[w.view(torch.int32) for w in layer.w2_weight_list],
                            w1_scale=layer.w13_weight_scale_list,w2_scale=layer.w2_weight_scale_list,
                            w1_scale_bias=layer.w13_scale_bias_list,w2_scale_bias=layer.w2_scale_bias_list)
            else:
                native=dict(w1=[layer.w13_weight],w2=[layer.w2_weight],w1_scale=[layer.w13_weight_scale],
                            w2_scale=[layer.w2_weight_scale],w1_scale_bias=[layer.w13_scale_bias],w2_scale_bias=[layer.w2_scale_bias])
            if self.runner.device.type=='npu':
                import torch_npu
                get_format=torch_npu.get_npu_format
            else:get_format=lambda t:-1
            weights={field:pack_weight(native[field],get_format) for field in FIELDS}
            with weight_path.open('xb') as stream:torch.save(dict(rank=self.rank,layer=self.layer,weights=weights),stream)
        payload=dict(version=1,rank=self.rank,layer=self.layer,metadata=self.description,weight_path=str(weight_path),
                     x=self.x[:rows].cpu(),ids=self.ids[:rows].cpu(),probs=self.probs[:rows].cpu(),
                     mask=self.mask[:rows].cpu(),expected_out=self.out[:rows].cpu(),received_counts=self.counts.cpu(),
                     max_output_size=self.runner.ascend_config.mega_moe_max_tokens,
                     swiglu_limit=float(self.module.moe_config.swiglu_limit or 0))
        path=directory/f'tp{self.rank:02d}.pt'
        with path.open('xb') as stream:torch.save(payload,stream)
        self.armed=False;self.ready=False
        return dict(rank=self.rank,path=str(path),weight_path=str(weight_path),rows=rows,layer=self.layer,complete=True)


def create_replay_capture(runner,rank):
    config=(getattr(getattr(runner,'vllm_config',None),'additional_config',None) or {}).get('slames_replay_config',{})
    return ReplayCapture(runner,rank,config) if config.get('enabled') else None
