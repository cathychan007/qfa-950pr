import sys
import importlib.util

import torch
import torch_npu

import bench
import split_qkv_rmsnorm_mrope_mxfp8 as tuned


def main():
    spec = importlib.util.spec_from_file_location("pr28504", sys.argv[1])
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    bench.init_device_properties_triton()
    torch.manual_seed(28504)
    for n, heads in [(1, 1), (31, 1), (33, 1), (8193, 3)]:
        attention = torch.randn(n, heads, 256, device="npu", dtype=torch.bfloat16)
        gate = torch.randn(n, heads * 256, device="npu", dtype=torch.bfloat16)
        out = tuned.apply_qfa_output_gate(attention, gate, padded_tokens=n + 3)
        torch.testing.assert_close(out[:n], attention.flatten(1) * gate.sigmoid(), rtol=.008, atol=1e-5)
        assert (out[n:] == 0).all()
        print("PASS gate tail", n, heads)
    n, hq, hk = 1027, 8, 2
    shape = (n, (hq + hk) * 512)
    x = torch.randn(shape, device="npu", dtype=torch.bfloat16)
    x[::7] = 0
    qw = torch.randn(256, device=x.device, dtype=x.dtype)
    kw = torch.randn_like(qw)
    table = torch.randn(128, 64, device=x.device, dtype=x.dtype)
    positions = torch.randint(-4, 141, (3, n + 29), device=x.device, dtype=torch.int64)[:, :n]
    inv = torch.linspace(.5, 2, hk * 256, device=x.device, dtype=torch.float32)
    pages = 4
    pitch = bench.mxfp_packet_size_bytes(hk, 512, 256, 256) + 256
    slots = torch.randperm(n, dtype=torch.int64, device=x.device)
    slots[0] = -1
    slots[55] = pages * 512
    slots[-1] = (1 << 35) + 123
    def run(module, offset):
        raw = torch.full((pages * pitch + offset,), 13, device=x.device, dtype=torch.int8)
        cache = bench.mxfp_paged_cache_views(raw[offset:], pages, hk, 256, 256, 512, page_stride_bytes=pitch)
        outs = module.triton_split_qkv_rmsnorm_mrope_mxfp8(
            x, qw, kw, positions, table, inv, slots, cache, hq=hq, hk=hk, eps=1.e-6, sections=[9, 11, 12]
        )
        return (*outs, raw)
    for offset in (0, 1):
        for name, a, b in zip(("Q", "scale", "gate", "packet"), run(tuned, offset), run(original, offset), strict=True):
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), name
            print("PASS mixed tail", offset, name)


if __name__ == "__main__":
    main()
