"""Operator microbenchmark of PR 28504 at 2512985. No attention core or model dispatch."""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path
import torch
import torch_npu
import triton
from cache_ref import (mxfp_packet_size_bytes, mxfp_paged_cache_views, mxfp_k_scale_slot_index,
                       scatter_mxfp_pa_nz_kv_cache, scatter_mxfp_k_scale_cache)
from triton_utils import init_device_properties_triton, get_vectorcore_num
from split_qkv_rmsnorm_mrope import triton_split_qkv_rmsnorm_mrope
from split_qkv_rmsnorm_mrope_mxfp8 import triton_split_qkv_rmsnorm_mrope_mxfp8, triton_qfa_sigmoid_mul

def make_case(n, hq, hk, fragmented, pr27022=False):
    gen = torch.Generator().manual_seed(28504)
    torch.manual_seed(28504)
    dev, dt = 'npu', torch.bfloat16
    attn = torch.randn(n, hq, 256, device=dev, dtype=dt)
    gate = torch.randn(n, hq*256, device=dev, dtype=dt)
    out = torch.empty_like(attn)
    gate_out = lambda: triton_qfa_sigmoid_mul(attn,gate,out)
    ref_out = torch.empty_like(attn)
    gate_ref = lambda: torch.mul(attn,gate.view_as(attn).sigmoid(),out=ref_out)
    x = torch.randn(n,(hq+hk)*512,device=dev,dtype=dt)
    qw = torch.randn(256,device=dev,dtype=dt)
    kw = torch.randn_like(qw)
    pos = torch.randint(0,131072,(3,n) if fragmented else (n,),device=dev,dtype=torch.int64)
    table = torch.randn(131072,64,device=dev,dtype=dt)
    inv = torch.linspace(.5,2,256*hk,device=dev,dtype=dt)
    pages=(n+511)//512+1
    pitch=mxfp_packet_size_bytes(hk,512,256,256)+(256 if fragmented else 0)
    if pr27022:
        from spec27022 import TEST, slots27022
        pages = max(4, (1023 + n + 511) // 512)
        pitch = mxfp_packet_size_bytes(hk,512,256,256) + 256
    def packet():
        raw=torch.full((pages*pitch,),13,dtype=torch.int8,device=dev)
        return raw, mxfp_paged_cache_views(raw,pages,hk,256,256,512,page_stride_bytes=pitch)
    raw, views=packet()
    refraw, refviews=packet()
    sl=torch.randperm(n,generator=gen)+7 if fragmented else torch.arange(n)+128
    slots=((pages-1-sl//512)*512+sl%512).int().to(dev)
    if pr27022:
        slots = slots27022(n, torch).to("npu")
    live = n - int(pr27022 and n in TEST and n > 1)
    idx=mxfp_k_scale_slot_index(slots[:live],512)
    qbuf=torch.empty((n,hq,256),dtype=torch.float8_e4m3fn,device=dev)
    qsbuf=torch.empty((n,hq,4,2),dtype=torch.uint8,device=dev)
    gbuf=torch.empty((n,hq*256),dtype=dt,device=dev)
    def prep():
        result=triton_split_qkv_rmsnorm_mrope_mxfp8(x,qw,kw,pos,table,inv,slots,views,
                        hq=hq,hk=hk,eps=1e-6,sections=[11,11,10],out=(qbuf,qsbuf,gbuf))
        assert result is not None
        return result
    def prep_ref():
        q,k,v,g=triton_split_qkv_rmsnorm_mrope(x,qw,kw,table,hq,hk,256,1e-6,[11,11,10],True,64,has_gate=True,positions=pos)
        q8,qs=torch_npu.npu_dynamic_mx_quant(q.view(n,hq,256),dst_type=torch.float8_e4m3fn)
        k8,ks=torch_npu.npu_dynamic_mx_quant(k.view(n,hk,256),dst_type=torch.float8_e4m3fn)
        v8=torch_npu.npu_quantize(v,inv,None,torch.float8_e4m3fn,-1,False)
        scatter_mxfp_pa_nz_kv_cache(k8,v8.view(n,hk,256),refviews[0],refviews[2],slots)
        scatter_mxfp_k_scale_cache(ks[:live].view(torch.uint8),refviews[1],idx)
        return q8,qs,g
    def check_prep():
        raw.fill_(13)
        refraw.fill_(13)
        for buf in (qbuf,qsbuf,gbuf):
            buf.view(torch.uint8).fill_(17)
        reference=prep_ref()
        actual=prep()
        for name,a,z in zip(('Q','Q scale','gate','KV packet'),(*actual,raw),(*reference,refraw),strict=True):
            if not torch.equal(a.view(torch.uint8),z.view(torch.uint8)):
                raise AssertionError(name+' differs')
    def check_gate():
        gate_ref()
        gate_out()
        torch.testing.assert_close(out,ref_out,rtol=.008,atol=1e-5)
    return {'prep':(prep_ref,prep,check_prep),'gate':(gate_ref,gate_out,check_gate)}
