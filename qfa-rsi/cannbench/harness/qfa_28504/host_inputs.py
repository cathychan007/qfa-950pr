import torch
from cache_ref import mxfp_packet_size_bytes, mxfp_paged_cache_views
from triton_utils import init_device_properties_triton
import previous
import split_qkv_rmsnorm_mrope_mxfp8 as tuned

def make_case(n, hq, hk, fragmented, pr27022=False):
    gen = torch.Generator().manual_seed(28504)
    dt = torch.bfloat16
    def rand(*shape):
        return torch.randn(*shape, dtype=dt, generator=gen)
    attn = rand(n,hq,256)
    gate = rand(n,hq*256)
    gate_ref = attn * gate.view_as(attn).sigmoid()
    a, g = attn.to('npu'), gate.to('npu')
    out = torch.empty_like(a)
    x = rand(n,(hq+hk)*512).to('npu')
    qw, kw = rand(256).to('npu'), rand(256).to('npu')
    pos = torch.randint(0, 131072, (3,n) if fragmented else (n,), generator=gen).to('npu')
    table = rand(131072,64).to('npu')
    inv = torch.linspace(.5,2,256*hk,dtype=dt).to('npu')
    pages = (n+511)//512+1
    pitch = mxfp_packet_size_bytes(hk,512,256,256)+(256 if fragmented else 0)
    if pr27022:
        from spec27022 import TEST, slots27022
        pages = max(4, (1023 + n + 511) // 512)
        pitch = mxfp_packet_size_bytes(hk,512,256,256) + 256
    seed = torch.full((pages*pitch,),13,dtype=torch.int8)
    raw = seed.to('npu')
    cache = mxfp_paged_cache_views(raw,pages,hk,256,256,512,page_stride_bytes=pitch)
    sl = torch.randperm(n,generator=gen)+7 if fragmented else torch.arange(n)+128
    slots = ((pages-1-sl//512)*512+sl%512).int().to('npu')
    if pr27022:
        slots = slots27022(n, torch).to("npu")
    buffers = (torch.empty((n,hq,256),dtype=torch.float8_e4m3fn,device='npu'),
               torch.empty((n,hq,4,2),dtype=torch.uint8,device='npu'),
               torch.empty((n,hq*256),dtype=dt,device='npu'))
    def run_prep():
        return triton_split_qkv_rmsnorm_mrope_mxfp8(x,qw,kw,pos,table,inv,slots,cache,
                    hq=hq,hk=hk,eps=1e-6,sections=[11,11,10],out=buffers)
    def run_gate():
        return triton_qfa_sigmoid_mul(a,g,out)
    def check_gate():
        result = run_gate()
        torch.npu.synchronize()
        torch.testing.assert_close(result.cpu(),gate_ref,rtol=.008,atol=1e-5)
    gold = []
    def check_prep():
        raw.copy_(seed)
        for buf in buffers:
            buf.view(torch.uint8).copy_(torch.full(buf.view(torch.uint8).shape,13 if not gold else 17,dtype=torch.uint8))
        result = run_prep()
        torch.npu.synchronize()
        values = [t.view(torch.uint8).cpu() for t in (*result,raw)]
        if not gold:
            gold.extend(values)
        else:
            for label, expected, actual in zip(('q','scale','gate','packet'),gold,values,strict=True):
                assert torch.equal(expected,actual),label
            gold.clear()
    return {'gate':(None,run_gate,check_gate),'prep':(None,run_prep,check_prep)}
