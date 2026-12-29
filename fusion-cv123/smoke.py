"""On-device smoke check against the original and published CANN pipelines."""
import torch
import torch_npu
from cann_ops_transformer.ops import quant_flash_attn, quant_flash_attn_metadata
from cannbench.harness.qfa_28504.triton_utils import init_device_properties_triton
from original import triton_qfa_sigmoid_mul as original_gate
from standalone import triton_qfa_sigmoid_mul as published_gate
from prefill import implementation, plan_prefill


def baseline(args, prefix, op):
    q, qs, (k, ks, v, vs), table, _, g, out = args
    n, h, d = q.shape
    opts = dict(cu_seqlens_q=torch.tensor([0, n], device=q.device, dtype=torch.int32),
                seqused_kv=torch.tensor([n+prefix], device=q.device, dtype=torch.int32),
                max_seqlen_q=n, max_seqlen_kv=-1, mask_mode=3, win_left=-1, win_right=-1,
                layout_q="TND", layout_q_descale="TND", layout_kv="PA_NZ", layout_out="TND")
    meta = quant_flash_attn_metadata(h, k.shape[1], d, 1, **opts)
    mask = torch.ones((2048, 2048), dtype=torch.int8).triu(1).to(q.device)
    scales = [x.view(torch.float8_e8m0fnu) for x in (qs, ks, vs)]

    def launch():
        result = quant_flash_attn(q, k, v, *scales, 1, block_table=table, p_scale=None,
                                  sinks=None, attn_mask=mask, metadata=meta, softmax_scale=0.0625,
                                  return_softmax_lse=False, **opts)
        x = result[0] if isinstance(result, tuple) else result
        return op(x.view(n,h,d), g, out)

    return launch


def from_prep(n=1024):
    """Synthetic BF16 projection, real Gate-R3 prefill and reversed cache pages."""
    from standalone import triton_split_qkv_rmsnorm_mrope_mxfp8 as prep
    torch.manual_seed(28504)
    h, hk = 8, 1
    def bf(*shape):
        return torch.randn(*shape,dtype=torch.bfloat16).npu()
    pages = n//512
    pitch = hk*(512*256 + 512*8)
    def pair(v):
        raw = torch.zeros((pages,pitch),device="npu",dtype=torch.uint8)
        kv = raw[:,:hk*512*256].view(pages,hk,8,512,32).view(torch.float8_e4m3fn)
        scale = raw[:,hk*512*256:].view((pages,hk,16,8,16,2) if v else (pages,hk,32,4,16,2))
        if v:
            scale.fill_(127)
        return kv,scale
    cache = (*pair(False),*pair(True))
    ids = torch.arange(n,dtype=torch.int32)
    table = torch.arange(pages-1,-1,-1,dtype=torch.int32).view(1,-1)
    slots = (table[0,ids//512]*512+ids%512).contiguous().npu()
    angles = ids.float()[:,None]*torch.exp(-torch.arange(32).float()/4)
    trig = torch.cat([angles.cos(),angles.sin()],dim=1).bfloat16().npu()
    inputs = (bf(n,2*(h+hk)*256), bf(256), bf(256), ids.npu(), trig,
                torch.ones(hk*256,device="npu"), slots, cache)
    kwargs = dict(hq=h, hk=hk, eps=1e-6, sections=(11,11,10))
    args = prep(*inputs, **kwargs)
    assert args is not None
    q,qs,g=args
    from original import triton_split_qkv_rmsnorm_mrope_mxfp8 as oldprep
    oldcache=(*pair(False),*pair(True))
    oldin=(*inputs[:-1], oldcache)
    orig=oldprep(*oldin,**kwargs)
    assert orig is not None
    for i,j in zip((*args,*cache),(*orig,*oldcache)):
        assert torch.equal(i.view(torch.uint8),j.view(torch.uint8))
    orig_args=(orig[0],orig[1],oldcache,table.npu(),None,orig[2],torch.empty_like(orig[2]).view(n,h,256))
    return orig_args,dict(prep_orig=lambda: oldprep(*oldin, **kwargs, out=orig),
                prep_tla=lambda: prep(*inputs, **kwargs, out=args)), (q,qs,cache,table.npu(),torch.full((128,4),127,dtype=torch.uint8,device="npu"),
            g,torch.empty_like(g).view(n,h,256))


def main():
    assert __debug__ and torch.npu.device_count() == 1 and '950' in torch.npu.get_device_name(0)
    init_device_properties_triton()
    n = 32768
    orig, prep, args = from_prep(n)
    q, qs, cache, table, _, gate, _ = args
    first = baseline(orig, 0, original_gate)
    published = baseline(args, 0, published_gate)
    prep["prep_orig"]()
    ref = first().cpu()
    prep["prep_tla"]()
    assert torch.equal(published().cpu(), ref)
    assert implementation(n, 8, 1, 0) == 'cv123'
    launch = plan_prefill(q, qs, cache, table, gate, padded_tokens=n + 3)
    out = launch().cpu()
    assert out.shape == (n + 3, 2048) and not out[n:].count_nonzero()
    error = float((out[:n].reshape_as(ref).float() - ref.float()).norm() / ref.float().norm())
    assert error < 0.002, error
    prep["prep_tla"]()
    assert torch.equal(launch().cpu(), out)
    print("PASS cv123, CANN relative L2", error)


if __name__ == "__main__":
    main()
