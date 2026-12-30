"""950PR regression. Compare short calls against the unmodified, padded PR kernel."""
import importlib
import sys
import tempfile
from pathlib import Path

import torch
import torch_npu  # noqa: F401

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "qfa-rsi/cannbench/harness/qfa_28504"))
from cache_ref import mxfp_packet_size_bytes, mxfp_paged_cache_views
from triton_utils import init_device_properties_triton


def load_operator(path, name, directory):
    # Adapt imports only, so this regression can run without a vLLM installation.
    src = path.read_text(encoding="utf8")
    src = src.replace("from vllm.triton_utils import tl, triton", "import triton\nimport triton.language as tl")
    src = src.replace("from vllm.triton_utils import tl", "import triton.language as tl")
    src = src.replace("from vllm_ascend.ops.triton.triton_utils import", "from triton_utils import")
    (Path(directory) / (name + ".py")).write_text(src, encoding="utf8")
    return importlib.import_module(name).triton_split_qkv_rmsnorm_mrope_mxfp8


def check_layout(candidate, reference, hq, hk, multi):
    pages = 4
    pitch = mxfp_packet_size_bytes(hk, 512, 256, 256) + (1 if multi else 256)
    gen = torch.Generator().manual_seed(28504)
    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=gen).npu()

    x = rand(1024, (hq + hk) * 512)
    qw, kw, table = rand(256), rand(256), rand(2048, 64)
    inv = torch.linspace(.5, 2, hk * 256, dtype=torch.bfloat16 if multi else torch.float32).npu()
    pos = torch.randint(2048, (3, 1024) if multi else (1024,), generator=gen, dtype=torch.int32).npu()
    kwargs = dict(hq=hq, hk=hk, eps=1e-6, sections=(11, 11, 10))
    def packet():
        raw = torch.full((pages * pitch,), 13, dtype=torch.int8, device="npu")
        return raw, mxfp_paged_cache_views(raw, pages, hk, 256, 256, 512, page_stride_bytes=pitch)

    for n in (0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 511, 512, 513, 1023, 1024):
        slots = torch.full((1024,), -1, dtype=torch.int32)
        slots[:n] = torch.arange(n) + 511
        if multi and n > 2:
            slots[n-2:n] = torch.tensor([-1, pages * 512])
        slots = slots.npu()
        raw, cache = packet()
        buffers = (torch.empty((n + 2, hq, 256), dtype=torch.float8_e4m3fn, device="npu"),
                   torch.empty((n + 2, hq, 4, 2), dtype=torch.uint8, device="npu"),
                   torch.empty((n + 2, hq * 256), dtype=torch.bfloat16, device="npu"))
        for buf in buffers:
            buf.view(torch.uint8).fill_(59)
        args = (x[:n], qw, kw, pos[..., :n], table, inv, slots[:n], cache)
        got = candidate(*args, **kwargs, out=buffers)
        if not n:
            assert got is None and torch.all(raw.cpu() == 13)
            assert all(torch.all(b.view(torch.uint8).cpu() == 59) for b in buffers)
            continue
        ref_raw, ref_cache = packet()
        gold = reference(x, qw, kw, pos, table, inv, slots, ref_cache, **kwargs)
        assert got is not None and gold is not None
        for name, y, b, expected in zip(("q", "scale", "gate"), got, buffers, gold, strict=True):
            assert y.shape == expected[:n].shape and y.data_ptr() == b.data_ptr(), (n, name)
            assert torch.equal(y.view(torch.uint8).cpu(), expected[:n].view(torch.uint8).cpu()), (n, name)
            assert torch.all(b[n:].view(torch.uint8).cpu() == 59), (n, name, "tail")
        assert torch.equal(raw.cpu(), ref_raw.cpu()), (n, "KV packet")
        if n == 1:
            allocated = candidate(*args, **kwargs)
            assert allocated is not None
            for a, b in zip(allocated, got, strict=True):
                assert torch.equal(a.view(torch.uint8).cpu(), b.view(torch.uint8).cpu())
        print("PASS", hq, hk, multi, n, flush=True)


if __name__ == "__main__":
    assert __debug__
    init_device_properties_triton()
    with tempfile.TemporaryDirectory() as tmp:
        sys.path.insert(0, tmp)
        op = load_operator(ROOT / "vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py",
                           "short_candidate", tmp)
        ref = load_operator(ROOT / "qfa-rsi/experiments/operators/qfa_28504/original.py", "padded_original", tmp)
        for heads in ((8, 1, False), (4, 1, False), (16, 1, False), (8, 2, True), (8, 1, True)):
            check_layout(op, ref, *heads)
    print("PASS all short prefill")
