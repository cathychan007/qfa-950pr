"""Boundary, padding and repeatability checks for the BF16 QFA gate."""
import json
from pathlib import Path

import torch
import torch_npu
import original as previous
import optimized
import bounded as candidate
from triton_utils import init_device_properties_triton, get_vectorcore_num


def main():
    assert torch.npu.device_count() == 1
    cores = get_vectorcore_num()
    sizes = {1, 2, 7, 8, 16, 31, 32, 33, 136, 272}
    for n in (cores, 2 * cores, 4 * cores, 32 * cores, 64 * cores, 128 * cores, 65536, 131072):
        sizes.update([n - 1, n, n + 1])
    cases = [(s, 1) for s in sorted(sizes)] + [(7, 8), (17, 16), (8193, 3), (12800, 8), (32,8), (64,8), (128,8), (128,16), (192,16), (256,16), (783,8),(784,8),(785,8),(768,8), (769,8), (895,8), (896,8), (897,8)]
    gen = torch.Generator().manual_seed(28504)
    results = []
    for n, h in cases:
        x = torch.randn(n, h, 256, generator=gen, dtype=torch.bfloat16)
        g = torch.randn(n, h * 256, generator=gen, dtype=torch.bfloat16)
        g[0, :9] = torch.tensor([-64., -24., -10., -1., 0., 1., 10., 24., 64.])
        expected = x * g.view_as(x).sigmoid()
        a, b = x.to("npu"), g.to("npu")
        buf = torch.full((n + 3, h, 256), 19, dtype=x.dtype, device="npu")
        ref = torch.empty_like(a)
        previous.triton_qfa_sigmoid_mul(a, b, ref)
        old = torch.empty_like(a)
        optimized.triton_qfa_sigmoid_mul(a, b, old)
        result = candidate.triton_qfa_sigmoid_mul(a, b, buf)
        assert result.data_ptr() == buf.data_ptr()
        actual = result.cpu()
        assert torch.equal(actual[:n],old.cpu())
        assert (actual[n:] == 19).all(), "padded rows changed"
        torch.testing.assert_close(actual[:n], expected, rtol=0.008, atol=1e-5)
        torch.testing.assert_close(actual[:n], ref.cpu(), rtol=0.008, atol=1e-5)
        if n < 300:
            padded = candidate.apply_qfa_output_gate(a, b, padded_tokens=n+3).cpu()
            assert (padded[n:] == 0).all()
            assert torch.equal(padded[:n], actual[:n].flatten(1))
        results.append(dict(n=n, h=h, mismatches_vs_triton=int((actual[:n] != ref.cpu()).sum())))
        print("PASS gate-check", n, h, flush=True)
    Path("gate_checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
