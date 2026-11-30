"""A runtime device gate selects one real graph replay, without host sync."""
from vllm.triton_utils import triton,tl


@triton.jit(do_not_specialize=['N'],do_not_specialize_on_alignment=['N'])
def _input(X,I,P,M,G,CX,CI,CP,CM,Meta,N,H:tl.constexpr,XS0:tl.constexpr,XS1:tl.constexpr,
           IS0:tl.constexpr,IS1:tl.constexpr,PS0:tl.constexpr,PS1:tl.constexpr,B:tl.constexpr):
    if tl.load(G)!=0:
        j=tl.program_id(0)*B+tl.arange(0,B)
        x=tl.load(X+(j//H)*XS0+(j%H)*XS1,j<N*H,other=0)
        tl.store(CX+j,x,j<N*H)
        ids=tl.load(I+(j//6)*IS0+(j%6)*IS1,j<N*6,other=0)
        probs=tl.load(P+(j//6)*PS0+(j%6)*PS1,j<N*6,other=0)
        tl.store(CI+j,ids,j<N*6);tl.store(CP+j,probs,j<N*6)
        mask=tl.load(M+j,j<N,other=0);tl.store(CM+j,mask,j<N)
        if tl.program_id(0)==0:
            tl.store(Meta,N);tl.atomic_add(Meta+1,1)


@triton.jit(do_not_specialize=['N'],do_not_specialize_on_alignment=['N'])
def _output(X,C,G,CX,CC,Meta,N,H:tl.constexpr,S0:tl.constexpr,S1:tl.constexpr,B:tl.constexpr):
    if tl.load(G)!=0:
        j=tl.program_id(0)*B+tl.arange(0,B)
        x=tl.load(X+(j//H)*S0+(j%H)*S1,j<N*H,other=0);tl.store(CX+j,x,j<N*H)
        counts=tl.load(C+j,j<48,other=0);tl.store(CC+j,counts,j<48)
        if tl.program_id(0)==0:tl.atomic_add(Meta+2,1)


def copy_input(x,ids,probs,mask,gate,cx,ci,cp,cm,meta):
    n,h=x.shape
    _input[(triton.cdiv(n*h,1024),)](x,ids,probs,mask,gate,cx,ci,cp,cm,meta,n,h,
         *x.stride(),*ids.stride(),*probs.stride(),1024)


def copy_output(out,counts,gate,cache,cache_counts,meta):
    n,h=out.shape
    _output[(triton.cdiv(n*h,1024),)](out,counts,gate,cache,cache_counts,meta,n,h,*out.stride(),1024)
