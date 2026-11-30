"""CPU layout planning: every logical expert remains exactly once, 48 per rank."""
import torch

FIELDS=('w1','w2','w1_scale','w2_scale','w1_scale_bias','w2_scale_bias')


def validate_layout(layout,experts=384,ranks=8):
    if len(layout)!=ranks or any(len(row)!=experts//ranks for row in layout):
        raise ValueError('Every rank must retain the same physical expert capacity')
    if sorted(e for row in layout for e in row)!=list(range(experts)):
        raise ValueError('Layout must be an exact expert permutation')


def inverse_layout(layout):
    validate_layout(layout)
    inverse=[0]*385
    for rank,row in enumerate(layout):
        for slot,expert in enumerate(row):inverse[expert]=rank*48+slot
    inverse[384]=384
    return inverse


def remap_routes(ids,layout):
    if ids.dtype!=torch.int32 or torch.any((ids<0)|(ids>384)):
        raise ValueError('Expected physical expert IDs 0..383 or reserved ID384')
    inverse=torch.tensor(inverse_layout(layout),dtype=torch.int32,device=ids.device)
    return inverse[ids.long()]


def predicted_work(histogram,layout):
    validate_layout(layout)
    n=[sum(histogram[e] for e in row) for row in layout]
    a=[sum(histogram[e]>0 for e in row) for row in layout]
    return dict(assignments=n,active_experts=a,
                rho_assignments=max(n)/(sum(n)/8) if sum(n) else None,
                rho_active_experts=max(a)/(sum(a)/8) if sum(a) else None)


def build_layouts(histogram,hot_ranks=(0,4)):
    if len(histogram)!=384 or any(type(v)!=int or v<0 for v in histogram):
        raise ValueError('Expected 384 nonnegative integer expert loads')
    hot=sorted(range(384),key=lambda e:(-histogram[e],e))
    mean_load=max(sum(histogram)/8,1);mean_active=max(sum(v>0 for v in histogram)/8,1)
    def fill(initial):
        layout=[list(row) for row in initial];used={e for row in layout for e in row}
        loads=[sum(histogram[e] for e in row) for row in layout]
        active=[sum(histogram[e]>0 for e in row) for row in layout]
        for expert in hot:
            if expert in used:continue
            candidates=[r for r in range(8) if len(layout[r])<48]
            rank=min(candidates,key=lambda r:(
                max((loads[r]+histogram[expert])/mean_load,(active[r]+int(histogram[expert]>0))/mean_active),
                loads[r],active[r],len(layout[r]),r))
            layout[rank].append(expert);loads[rank]+=histogram[expert];active[rank]+=int(histogram[expert]>0)
        layout=[sorted(row) for row in layout];validate_layout(layout);return layout
    result=dict(identity=[list(range(r*48,(r+1)*48)) for r in range(8)],balanced=fill([[] for _ in range(8)]))
    for rank in hot_ranks:
        if rank not in range(8):raise ValueError('Invalid hot rank')
        for amount in (24,48):
            chosen=hot[:amount]
            cold=[e for e in reversed(hot) if e not in set(chosen)][:48-amount]
            initial=[[] for _ in range(8)];initial[rank]=chosen+cold
            result[f'hot{amount}_rank{rank}']=fill(initial)
    return result


def pack_weight(value,get_format):
    values=list(value) if isinstance(value,(tuple,list)) else [value]
    formats=[int(get_format(t)) for t in values]
    packed_int4_nz=all(fmt==29 and t.dtype==torch.int32 for fmt,t in zip(formats,values))
    def canonical_cpu(t):
        # W4A8 creates NZ while still int8, then exposes an int32 packed view.
        # TransData on the int32 view interprets the NZ blocking incorrectly.
        # Restore the original int8 view for ND conversion before D2H.
        if t.device.type=='npu' and packed_int4_nz:
            import torch_npu
            return torch_npu.npu_format_cast(t.detach().view(torch.int8),2).cpu().view(torch.int32).clone()
        return t.detach().cpu().clone()
    if len(values)==1 and values[0].shape[0]==48:
        kind='stacked';data=canonical_cpu(values[0])
    elif len(values)==48 and len({tuple(t.shape) for t in values})==1:
        kind='expert_list';data=torch.stack([canonical_cpu(t) for t in values])
    else:raise ValueError('Unsupported native W4A8 expert weight list')
    return dict(kind=kind,is_list=isinstance(value,(tuple,list)),data=data,formats=formats,packed_int4_nz=packed_int4_nz)


def assemble_cpu_weights(sources,logical_experts):
    """Select/reorder weight AND scale/bias fields together; no quantization."""
    if len(sources)!=8 or len(logical_experts)!=48:raise ValueError('Incomplete expert weight sources')
    result={}
    for field in FIELDS:
        template=sources[0][field]
        if any((s[field]['kind'],s[field]['is_list'],tuple(s[field]['data'].shape[1:]),s[field]['data'].dtype,s[field].get('packed_int4_nz',False))
               !=(template['kind'],template['is_list'],tuple(template['data'].shape[1:]),template['data'].dtype,template.get('packed_int4_nz',False)) for s in sources):
            raise ValueError('Rank weight layouts differ')
        tensors=[sources[e//48][field]['data'][e%48] for e in logical_experts]
        formats=[sources[e//48][field]['formats'][0 if template['kind']=='stacked' else e%48] for e in logical_experts]
        if template['kind']=='stacked' and len(set(formats))!=1:raise ValueError('Cannot stack mixed native formats')
        result[field]=dict(kind=template['kind'],is_list=template['is_list'],data=torch.stack(tensors),formats=formats,
                           packed_int4_nz=template.get('packed_int4_nz',False))
    return result


def restore_native_tensor(data,fmt,packed_int4_nz,device):
    """Recreate the exact int8-NZ -> int32-view convention used by W4A8."""
    import torch_npu
    if packed_int4_nz:
        if fmt!=29 or data.dtype!=torch.int32:raise ValueError('Invalid packed W4A8 NZ metadata')
        return torch_npu.npu_format_cast(data.contiguous().view(torch.int8).to(device),29).view(torch.int32).contiguous()
    tensor=data.to(device)
    return torch_npu.npu_format_cast(tensor,fmt) if torch_npu.get_npu_format(tensor)!=fmt else tensor
