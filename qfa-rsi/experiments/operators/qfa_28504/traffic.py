"""Traffic control for Gate only. BF16 multiply has no sigmoid and is not a Gate implementation."""
from vllm.triton_utils import tl
import triton.language.extra.tla as tla
from triton.language.extra.tla import simd
from triton.language.extra.tla.sync import PIPE
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

@tla.jit
def _tla_qfa_sigmoid_mul_traffic_kernel(X, G, OUT, size, BLOCK: tl.constexpr, CORES: tl.constexpr):
    # Two banks overlap the next GM reads with this tile's vector work and the previous write.
    xb = tla.alloc((2, BLOCK), tl.bfloat16)
    gb = tla.alloc((2, BLOCK), tl.bfloat16)
    ob = tla.alloc((2, BLOCK), tl.bfloat16)
    with tla.scope.vector():
        for slot in tl.static_range(2):
            tla.sync.set_flag(PIPE.V, PIPE.MTE2, slot)
            tla.sync.set_flag(PIPE.MTE3, PIPE.V, slot)
        pid = tla.program_id(0)
        for tile in tla.range(pid, tla.cdiv(size, BLOCK), CORES):
            bank = (tile // CORES) % 2
            start = tile * BLOCK
            live = tla.minimum(size - start, BLOCK)
            tla.sync.wait_flag(PIPE.V, PIPE.MTE2, bank)
            tla.load_gm_to_ub(tla.view(X + start, (1, live)), tla.subview(xb, (bank, 0), (1, live)))
            tla.load_gm_to_ub(tla.view(G + start, (1, live)), tla.subview(gb, (bank, 0), (1, live)))
            tla.sync.set_flag(PIPE.MTE2, PIPE.V, 0)
            tla.sync.wait_flag(PIPE.MTE3, PIPE.V, bank)
            tla.sync.wait_flag(PIPE.MTE2, PIPE.V, 0)
            with tla.scope.simd():
                for i in tla.range(live // 256):
                    for j in tl.static_range(2):
                        offset = i * 256 + j * 128
                        x = simd.vlds(xb[bank, offset])
                        g = simd.vlds(gb[bank, offset])
                        simd.vsts(ob[bank, offset], simd.vmul(x, g))
            tla.sync.set_flag(PIPE.V, PIPE.MTE2, bank)
            tla.sync.set_flag(PIPE.V, PIPE.MTE3, 0)
            tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
            tla.store_ub_to_gm(tla.subview(ob, (bank, 0), (1, live)), tla.view(OUT + start, (1, live)))
            tla.sync.set_flag(PIPE.MTE3, PIPE.V, bank)
        for slot in tl.static_range(2):
            tla.sync.wait_flag(PIPE.V, PIPE.MTE2, slot)
            tla.sync.wait_flag(PIPE.MTE3, PIPE.V, slot)


def traffic_probe(x, gate, out):
    size = x.numel()
    assert size % 256 == 0 and size == gate.numel() == out.numel()
    block = 16384 if 16 * 1024 * 1024 <= size < 32 * 1024 * 1024 else 8192
    cores = get_vectorcore_num()
    _tla_qfa_sigmoid_mul_traffic_kernel[(cores,)](x, gate, out, size, block, cores)
    return out
