# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 packed prefill on Ascend 950. One launch on each side of QFA."""

from collections.abc import Callable

import torch
from vllm.triton_utils import tl

import triton.language.extra.tla as tla
from triton.language.extra.tla import simd
from triton.language.extra.tla.sync import PIPE

from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num

# Use the existing split path for small prefill batches and decode.
MIN_PREFILL_TOKENS = 1024

# PA_NZ payloads use 32-channel fragments. A K-scale tile holds 16 rows of
# adjacent scale pairs, one scale per fragment. All packet elements are bytes.
_HEAD_DIM = 256
_ROTARY_DIM = 64
_PAGE_ROWS = 512
_MX_GROUP = 32
_SCALE_ROWS = 16
_GROUPS = _HEAD_DIM // _MX_GROUP
_SCALE_PAIRS = _GROUPS // 2
_INT32_LIMIT = 1 << 31

# Local (Q, KV) head counts with verified tiling. This is independent of PP size.
_HEAD_LAYOUTS = frozenset({(4, 1), (8, 1), (8, 2), (16, 1)})


@tla.jit
def _tla_packed_prefill_reverse_kernel(
    projection, q_weight, k_weight, rotary_table, v_reciprocal, slots, positions,
    stride, limit, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, q_out, scale_out, gate_out,
    k_cache, v_cache, k_scale_cache, n, pages, pitch, EPS: tl.constexpr,
    HQ: tl.constexpr, HK: tl.constexpr, D: tl.constexpr, CORES: tl.constexpr,
    Q_HEAD_TILE: tl.constexpr, KV_TILE: tl.constexpr, PACK: tl.constexpr, TEXT_ONLY: tl.constexpr,
):
    ROW_WIDTH: tl.constexpr = (HQ + HK) * 2 * D
    # Q tiles span all heads. KV tiles cover one head and whole 16-row scale tiles.
    HEADS: tl.constexpr = (HQ, 1)
    COUNT: tl.constexpr = (Q_HEAD_TILE, KV_TILE)
    ROWS: tl.constexpr = (Q_HEAD_TILE // HQ, KV_TILE)
    WIDTHS: tl.constexpr = (HQ * 2 * D, D)
    STEP: tl.constexpr = (2 * D, D)
    STREAMS: tl.constexpr = (1, HK)
    BANKS: tl.constexpr = (2, 1)
    with tla.scope.vector():
        for kind in tl.static_range(2):
            weight = tla.alloc((D,), tl.bfloat16)
            tiles = tla.alloc((BANKS[kind] * ROWS[kind], WIDTHS[kind]), tl.bfloat16)
            trig = tla.alloc((ROWS[kind] * 128,), tl.float32)
            sums = tla.alloc((64,), tl.float32)
            norms = tla.alloc((64,), tl.float32)
            peaks = tla.alloc((COUNT[kind] * 8,), tl.float32)
            if kind == 0 or PACK == 1:
                payload = tla.alloc((COUNT[kind] * D,), tl.uint8)
            else:
                payload = tla.alloc((KV_TILE * D // 4,), tl.int32)
            scales = tla.alloc((COUNT[kind] * 8,), tl.uint8)
            if kind == 0:
                tla.load_gm_to_ub(tla.view(q_weight, (D,)), weight)
            else:
                tla.load_gm_to_ub(tla.view(k_weight, (D,)), weight)
                reciprocal = tla.alloc((HK * D,), v_reciprocal.dtype.element_ty)
                values = tla.alloc((KV_TILE, D), tl.bfloat16)
                v_bytes = tla.alloc((KV_TILE * D // PACK,), v_cache.dtype.element_ty)
                tla.load_gm_to_ub(tla.view(v_reciprocal, (HK * D,)), reciprocal)
            # Only reuse a Q tile after both the gate copy and the vector math are done.
            for slot in tl.static_range(BANKS[kind]):
                tla.sync.set_flag(PIPE.V, PIPE.MTE2, slot)
                if kind == 0:
                    tla.sync.set_flag(PIPE.MTE3, PIPE.MTE2, slot)
            if kind == 0:
                tla.sync.set_flag(PIPE.MTE3, PIPE.V, 0)
            # Give the partial KV wave to the cores that finish Q first.
            start = tla.program_id(0) if kind == 0 else CORES - 1 - tla.program_id(0)
            for job in tla.range(start, tla.cdiv(n, ROWS[kind]) * STREAMS[kind], CORES):
                bank = (job // CORES) % BANKS[kind]
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, bank)
                if kind == 0:
                    tla.sync.wait_flag(PIPE.MTE3, PIPE.MTE2, bank)
                inputs = tla.subview(tiles, (bank * ROWS[kind], 0), (ROWS[kind], WIDTHS[kind]))
                first = job // STREAMS[kind] * ROWS[kind]
                kh = job % STREAMS[kind]
                live = tla.minimum(ROWS[kind], n - first)
                base = first * ROW_WIDTH
                if kind == 1:
                    base += (2 * HQ + kh) * D
                    source_v = tla.view(projection + base + HK * D, (live, D), strides=(ROW_WIDTH, 1))
                    tla.load_gm_to_ub(source_v, tla.subview(values, (0, 0), (live, D)))
                src = tla.view(projection + base, (live, WIDTHS[kind]), strides=(ROW_WIDTH, 1))
                tla.load_gm_to_ub(src, tla.subview(inputs, (0, 0), (live, WIDTHS[kind])))
                tla.sync.set_flag(PIPE.MTE2, PIPE.V, bank)
                packed = tla.reshape(inputs, (COUNT[kind], STEP[kind]))
                if kind == 0:
                    tla.sync.set_flag(PIPE.MTE2, PIPE.MTE3, bank)
                    tla.sync.wait_flag(PIPE.MTE2, PIPE.MTE3, bank)
                    gates = tla.subview(packed, (0, D), (live * HQ, D))
                    tla.store_ub_to_gm(gates, tla.view(gate_out + first * HQ * D, (live * HQ, D)))

                    tla.sync.set_flag(PIPE.MTE3, PIPE.MTE2, bank)
                with tla.scope.simt():
                    col = tl.arange(0, ROWS[kind] * 32)
                    r = col >> 5
                    lane = col & 31
                    if TEXT_ONLY:
                        pos = tl.load(positions + first + r, r < live, other=0)
                    else:
                        axis = tl.where((lane % 3 == 1) & (lane < 3 * HEIGHT), 1,
                                        tl.where((lane % 3 == 2) & (lane < 3 * WIDTH), 2, 0))
                        pos = tl.load(positions + first + r + axis.to(tl.int64) * stride, r < live, other=0)
                    pos = tl.minimum(tl.maximum(pos.to(tl.int64), 0), limit.to(tl.int64) - 1)
                    idx = (pos.to(tl.int32) << 6) | lane
                    trig_ptr = tla.simt.to_ptr(trig) + ((r << 7) | lane)
                    cos = tl.load(rotary_table + idx).to(tl.float32)
                    sin = tl.load(rotary_table + idx + 32).to(tl.float32)
                    tl.store(trig_ptr, cos)
                    tl.store(trig_ptr + 32, cos)
                    tl.store(trig_ptr + 64, sin)
                    tl.store(trig_ptr + 96, sin)

                if kind == 0:
                    tla.sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
                tla.sync.wait_flag(PIPE.MTE2, PIPE.V, bank)
                with tla.scope.simd():
                    low = simd.pset(32, simd.PAT.VL32)
                    high = simd.pnot(low)
                    index = simd.vxor(simd.vbitcast(simd.vci(0), "uint32"), simd.vdup(32, tl.uint32))
                    # Make the rounded RMSNorm factors reusable across all heads in this tile.
                    w0 = simd.vextf(simd.vlds(weight[0], dist="UNPK_B16"), tl.float32)
                    w0 = simd.vextf(simd.vcvt(simd.vadds(w0, 1.0), tl.bfloat16), tl.float32)
                    w1 = simd.vextf(simd.vlds(weight[64], dist="UNPK_B16"), tl.float32)
                    w1 = simd.vextf(simd.vcvt(simd.vadds(w1, 1.0), tl.bfloat16), tl.float32)
                    w2 = simd.vextf(simd.vlds(weight[128], dist="UNPK_B16"), tl.float32)
                    w2 = simd.vextf(simd.vcvt(simd.vadds(w2, 1.0), tl.bfloat16), tl.float32)
                    w3 = simd.vextf(simd.vlds(weight[192], dist="UNPK_B16"), tl.float32)
                    w3 = simd.vextf(simd.vcvt(simd.vadds(w3, 1.0), tl.bfloat16), tl.float32)
                    for i in tla.range(live * HEADS[kind]):
                        # Pair adjacent 64-channel sums before the horizontal reduction.
                        a = simd.vextf(simd.vlds(packed[i, 0], dist="UNPK_B16"), tl.float32)
                        b = simd.vextf(simd.vlds(packed[i, 64], dist="UNPK_B16"), tl.float32)
                        c = simd.vextf(simd.vlds(packed[i, 128], dist="UNPK_B16"), tl.float32)
                        fourth = simd.vextf(simd.vlds(packed[i, 192], dist="UNPK_B16"), tl.float32)
                        ab = simd.vadd(simd.vmul(a, a), simd.vmul(b, b))
                        cd = simd.vadd(simd.vmul(c, c), simd.vmul(fourth, fourth))
                        ss = simd.vcadd(simd.vadd(ab, cd))
                        simd.vsts(sums[i], ss, dist="ONEPT_B32")
                    simd.membar("VST_VLD")
                    # Compute up to 64 independent RMS factors with one vector division.
                    variance = simd.vadds(simd.vmuls(simd.vlds(sums[0]), 1.0 / D), EPS)
                    factors = simd.vdiv(simd.vdup(1.0, tl.float32), simd.vsqrt(variance))
                    simd.vsts(norms[0], factors)
                    simd.membar("VST_VLD")
                    for i in tla.range(live * HEADS[kind]):
                        # Read only the live RMS factors. Unused lanes never reach a store to GM.
                        a = simd.vextf(simd.vlds(packed[i, 0], dist="UNPK_B16"), tl.float32)
                        b = simd.vextf(simd.vlds(packed[i, 64], dist="UNPK_B16"), tl.float32)
                        c = simd.vextf(simd.vlds(packed[i, 128], dist="UNPK_B16"), tl.float32)
                        fourth = simd.vextf(simd.vlds(packed[i, 192], dist="UNPK_B16"), tl.float32)
                        inv = simd.vlds(norms[i], dist="BRC_B32")
                        for chunk in tl.static_range(D // 64):
                            x = a if chunk == 0 else b if chunk == 1 else c if chunk == 2 else fourth
                            factor = w0 if chunk == 0 else w1 if chunk == 1 else w2 if chunk == 2 else w3
                            y = simd.vmul(simd.vmul(x, inv), factor)
                            if chunk == 0:
                                pair = simd.vselr(y, index)
                                signed = simd.vsel(low, simd.vmuls(pair, -1.0), pair)
                                offset = (i // HEADS[kind]) * 128
                                left = simd.vmul(signed, simd.vlds(trig[offset + 64]))
                                right = simd.vmul(y, simd.vlds(trig[offset]))
                                y = simd.vadd(left, right)
                            rounded = simd.vextf(simd.vcvt(y, tl.bfloat16), tl.float32)
                            # Two independent MX groups in a single 64-lane FP32 register.
                            mag = simd.vabs(rounded)
                            lo = simd.vcmax(mag, mask=low)
                            hi = simd.vcmax(mag, mask=high)
                            simd.vsts(peaks[i * 8 + chunk * 2], lo, dist="ONEPT_B32")
                            simd.vsts(peaks[i * 8 + chunk * 2 + 1], hi, dist="ONEPT_B32")
                            maximum = simd.vsel(low, simd.vdupv(lo), simd.vdupv(hi))
                            # Subtract the FP32 exponent field directly, clamping the inverse at 2**126.
                            biased = simd.vand(simd.vbitcast(maximum, "uint32"), simd.vdup(0x7f800000, tl.uint32))
                            adjusted_exp = simd.vmax(biased, simd.vdup(9 << 23, tl.uint32))
                            inv_bits = simd.vsub(simd.vdup(262 << 23, tl.uint32), adjusted_exp)
                            multiplier = simd.vbitcast(inv_bits, "float32")
                            scaled = simd.vmul(rounded, multiplier)
                            fp8 = simd.vcvt(simd.vmins(simd.vmaxs(scaled, -448.0), 448.0), tl.float8e4nv)
                            if kind == 0 or PACK == 1:
                                simd.vsts(payload[i * D + chunk * 64], simd.vbitcast(fp8, "uint32"), dist="PK4_B32")
                            else:
                                k_packed = simd.vpack(simd.vpack(simd.vbitcast(fp8, "uint32")))
                                simd.vsts(payload[i * 64 + chunk * 16], simd.vbitcast(k_packed, "int32"),
                                          mask=simd.pset(32, simd.PAT.VL16))
                            if kind == 1:
                                vx = simd.vextf(simd.vlds(values[i, chunk * 64], dist="UNPK_B16"), tl.float32)
                                if v_reciprocal.dtype.element_ty == tl.float32:
                                    coeff = simd.vlds(reciprocal[kh * D + chunk * 64])
                                else:
                                    scale_v = simd.vlds(reciprocal[kh * D + chunk * 64], dist="UNPK_B16")
                                    coeff = simd.vextf(scale_v, tl.float32)
                                value = simd.vmins(simd.vmaxs(simd.vmul(vx, coeff), -448.0), 448.0)
                                v8 = simd.vbitcast(simd.vcvt(value, tl.float8e4nv), "uint32")
                                if PACK == 4:
                                    v_packed = simd.vpack(simd.vpack(v8))
                                    simd.vsts(v_bytes[i * 64 + chunk * 16], simd.vbitcast(v_packed, "int32"),
                                              mask=simd.pset(32, simd.PAT.VL16))
                                else:
                                    simd.vsts(v_bytes[i * D + chunk * 64], v8, dist="PK4_B32")
                    simd.membar("VST_VLD")
                    for p in tl.static_range(COUNT[kind] // 8):
                        peak = simd.vbitcast(simd.vlds(peaks[p * 64]), "int32")
                        exponent = simd.vmaxs(simd.vadds(simd.vshrs(peak, 23), -8), 1)
                        exp = simd.vsel(simd.vcmps(peak, 0, op=simd.CMP.EQ), simd.vdup(0, tl.int32), exponent)
                        simd.vsts(scales[p * 64], exp, dist="PK4_B32")

                if kind == 0:
                    tla.sync.set_flag(PIPE.V, PIPE.MTE2, bank)
                    tla.sync.set_flag(PIPE.V, PIPE.MTE3, 0)
                    tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
                    length = live * HQ
                    tla.store_ub_to_gm(tla.subview(payload, (0,), (length * D,)),
                                       tla.view(q_out + first * HQ * D, (length * D,)))
                    tla.store_ub_to_gm(tla.subview(scales, (0,), (length * 8,)),
                                       tla.view(scale_out + first * HQ * 8, (length * 8,)))
                    tla.sync.set_flag(PIPE.MTE3, PIPE.V, 0)
                else:
                    # Scatter PA_NZ fragments and scale pairs only for live, in-range slots.
                    with tla.scope.simt():
                        d = tl.arange(0, KV_TILE * D // PACK)
                        r = d // (D // PACK)
                        slot = tl.load(slots + first + r, r < live, other=-1).to(tl.int64)
                        valid = (slot >= 0) & (slot < pages.to(tl.int64) * 512)
                        safe = tl.where(valid, slot, 0)
                        page = (safe >> 9) * (pitch // PACK)
                        addr = page + kh.to(tl.int64) * (512 * D // PACK) + (safe & 511) * (32 // PACK)
                        # Group bits 5..7 select one of eight 512-row fragments per head.
                        addr += ((d & (224 // PACK)) << 9) | (d % (32 // PACK))
                        tl.store(k_cache + addr, tl.load(tla.simt.to_ptr(payload) + d), valid)
                        tl.store(v_cache + addr, tl.load(tla.simt.to_ptr(v_bytes) + d), valid)
                        g = tl.arange(0, KV_TILE * 8)
                        slot_g = tl.load(slots + first + g // 8, g // 8 < live, other=-1).to(tl.int64)
                        valid_g = (slot_g >= 0) & (slot_g < pages.to(tl.int64) * 512)
                        safe_g = tl.where(valid_g, slot_g, 0)
                        row = safe_g % 512
                        offset = (safe_g // 512) * pitch + kh.to(tl.int64) * 4096
                        offset += (row // 16) * 128 + (row % 16) * 2 + (((g & 6) << 4) | (g & 1))
                        tl.store(k_scale_cache + offset, tl.load(tla.simt.to_ptr(scales) + g), valid_g)
                    tla.sync.set_flag(PIPE.V, PIPE.MTE2, bank)
            for slot in tl.static_range(BANKS[kind]):
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, slot)
                if kind == 0:
                    tla.sync.wait_flag(PIPE.MTE3, PIPE.MTE2, slot)
            if kind == 0:
                tla.sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
                tla.sync.barrier(PIPE.ALL)


@tla.jit
def _gate_direct_kernel(X, G, OUT, BLOCK: tl.constexpr):
    # The launcher selects an exact whole number of tiles, one per active core.
    xb = tla.alloc((BLOCK,), tl.bfloat16)
    gb = tla.alloc((BLOCK,), tl.bfloat16)
    ob = tla.alloc((BLOCK,), tl.bfloat16)
    with tla.scope.vector():
        start = tla.program_id(0) * BLOCK
        tla.load_gm_to_ub(tla.view(X + start, (BLOCK,)), xb)
        tla.load_gm_to_ub(tla.view(G + start, (BLOCK,)), gb)
        tla.sync.set_flag(PIPE.MTE2, PIPE.V, 0)
        tla.sync.wait_flag(PIPE.MTE2, PIPE.V, 0)
        with tla.scope.simd():
            one = simd.vdup(1.0, tl.float32)
            zero = simd.vdup(0.0, tl.float32)
            for j in tl.static_range(BLOCK // 64):
                offset = j * 64
                x = simd.vlds(xb[offset], dist="UNPK_B16")
                g = simd.vextf(simd.vlds(gb[offset], dist="UNPK_B16"), tl.float32)
                sig = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g), 1.0))
                weight = simd.vcvt(sig, tl.bfloat16)
                out = simd.vmul(x, weight)
                simd.vsts(ob[offset], simd.vbitcast(out, "uint32"), dist="PK_B32")
        tla.sync.set_flag(PIPE.V, PIPE.MTE3, 0)
        tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
        tla.store_ub_to_gm(ob, tla.view(OUT + start, (BLOCK,)))


@tla.jit
def _gate_pair_kernel(X, G, OUT, tiles, BLOCK: tl.constexpr, CORES: tl.constexpr, SINGLE: tl.constexpr):
    # One tile per core needs no bank reuse signals.
    BANKS: tl.constexpr = 1 if SINGLE else 2
    xb = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    gb = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    ob = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    with tla.scope.vector():
        if not SINGLE:
            for slot in tl.static_range(2):
                tla.sync.set_flag(PIPE.V, PIPE.MTE2, slot)
                tla.sync.set_flag(PIPE.MTE3, PIPE.V, slot)
        pid = tla.program_id(0)
        for tile in tla.range(pid, tiles, CORES):
            bank = (tile // CORES) % BANKS
            start = tile * BLOCK
            if not SINGLE:
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, bank)
            tla.load_gm_to_ub(tla.view(X + start, (1, BLOCK)), tla.subview(xb, (bank, 0), (1, BLOCK)))
            tla.load_gm_to_ub(tla.view(G + start, (1, BLOCK)), tla.subview(gb, (bank, 0), (1, BLOCK)))
            tla.sync.set_flag(PIPE.MTE2, PIPE.V, 0)
            if not SINGLE:
                tla.sync.wait_flag(PIPE.MTE3, PIPE.V, bank)
            tla.sync.wait_flag(PIPE.MTE2, PIPE.V, 0)
            with tla.scope.simd():
                one = simd.vdup(1.0, tl.float32)
                zero = simd.vdup(0.0, tl.float32)
                # The input head dimension and BLOCK are multiples of 256, including the tail.
                for i in tla.range(BLOCK // 256):
                    for j in tl.static_range(2):
                        offset = i * 256 + j * 128
                        g0 = simd.vextf(simd.vlds(gb[bank, offset], dist="UNPK_B16"), tl.float32)
                        g1 = simd.vextf(simd.vlds(gb[bank, offset + 64], dist="UNPK_B16"), tl.float32)
                        s0 = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g0), 1.0))
                        s1 = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g1), 1.0))
                        w, unused = simd.vdintlv(simd.vcvt(s0, tl.bfloat16), simd.vcvt(s1, tl.bfloat16))
                        x = simd.vlds(xb[bank, offset])
                        simd.vsts(ob[bank, offset], simd.vmul(x, w))
            if not SINGLE:
                tla.sync.set_flag(PIPE.V, PIPE.MTE2, bank)
            tla.sync.set_flag(PIPE.V, PIPE.MTE3, 0)
            tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
            tla.store_ub_to_gm(tla.subview(ob, (bank, 0), (1, BLOCK)), tla.view(OUT + start, (1, BLOCK)))
            if not SINGLE:
                tla.sync.set_flag(PIPE.MTE3, PIPE.V, bank)
        if not SINGLE:
            for slot in tl.static_range(2):
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, slot)
                tla.sync.wait_flag(PIPE.MTE3, PIPE.V, slot)


@tla.jit
def _tla_qfa_sigmoid_mul_optimized_kernel(X, G, OUT, size, BLOCK: tl.constexpr, CORES: tl.constexpr, SINGLE: tl.constexpr):
    # One tile per core needs no bank reuse signals.
    BANKS: tl.constexpr = 1 if SINGLE else 2
    xb = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    gb = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    ob = tla.alloc((BANKS, BLOCK), tl.bfloat16)
    with tla.scope.vector():
        if not SINGLE:
            for slot in tl.static_range(2):
                tla.sync.set_flag(PIPE.V, PIPE.MTE2, slot)
                tla.sync.set_flag(PIPE.MTE3, PIPE.V, slot)
        pid = tla.program_id(0)
        for tile in tla.range(pid, tla.cdiv(size, BLOCK), CORES):
            bank = (tile // CORES) % BANKS
            start = tile * BLOCK
            live = tla.minimum(size - start, BLOCK)
            if not SINGLE:
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, bank)
            tla.load_gm_to_ub(tla.view(X + start, (1, live)), tla.subview(xb, (bank, 0), (1, live)))
            tla.load_gm_to_ub(tla.view(G + start, (1, live)), tla.subview(gb, (bank, 0), (1, live)))
            tla.sync.set_flag(PIPE.MTE2, PIPE.V, 0)
            if not SINGLE:
                tla.sync.wait_flag(PIPE.MTE3, PIPE.V, bank)
            tla.sync.wait_flag(PIPE.MTE2, PIPE.V, 0)
            with tla.scope.simd():
                one = simd.vdup(1.0, tl.float32)
                zero = simd.vdup(0.0, tl.float32)
                # The input head dimension and BLOCK are multiples of 256, including the tail.
                for i in tla.range(live // 256):
                    for j in tl.static_range(4):
                        offset = i * 256 + j * 64
                        x = simd.vlds(xb[bank, offset], dist="UNPK_B16")
                        g = simd.vextf(simd.vlds(gb[bank, offset], dist="UNPK_B16"), tl.float32)
                        sig = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g), 1.0))
                        weight = simd.vcvt(sig, tl.bfloat16)
                        out = simd.vmul(x, weight)
                        simd.vsts(ob[bank, offset], simd.vbitcast(out, "uint32"), dist="PK_B32")
            if not SINGLE:
                tla.sync.set_flag(PIPE.V, PIPE.MTE2, bank)
            tla.sync.set_flag(PIPE.V, PIPE.MTE3, 0)
            tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 0)
            tla.store_ub_to_gm(tla.subview(ob, (bank, 0), (1, live)), tla.view(OUT + start, (1, live)))
            if not SINGLE:
                tla.sync.set_flag(PIPE.MTE3, PIPE.V, bank)
        if not SINGLE:
            for slot in tl.static_range(2):
                tla.sync.wait_flag(PIPE.V, PIPE.MTE2, slot)
                tla.sync.wait_flag(PIPE.MTE3, PIPE.V, slot)


def _valid_packet(cache, hk, device):
    if not isinstance(cache, (tuple, list)) or len(cache) != 4:
        return False
    if not all(isinstance(t, torch.Tensor) and t.device == device for t in cache):
        return False
    kc, ks, vc, vs = cache
    pages = kc.shape[0] if kc.ndim else 0
    payload_bytes = _PAGE_ROWS * _HEAD_DIM
    scale_bytes = _PAGE_ROWS * _GROUPS
    v_scale_shape = (pages, hk, _HEAD_DIM // _SCALE_ROWS, _PAGE_ROWS // (2 * _MX_GROUP), _SCALE_ROWS, 2)
    return (
        0 < pages * _PAGE_ROWS < _INT32_LIMIT
        and kc.shape == vc.shape == (pages, hk, _GROUPS, _PAGE_ROWS, _MX_GROUP)
        and ks.shape == (pages, hk, _PAGE_ROWS // _SCALE_ROWS, _SCALE_PAIRS, _SCALE_ROWS, 2)
        and vs.shape == v_scale_shape
        and vs.dtype == torch.uint8
        and vs.stride(0) == kc.stride(0)
        and kc.dtype == vc.dtype == torch.float8_e4m3fn
        and ks.dtype == torch.uint8
        and kc.stride() == vc.stride()
        and kc.stride(0) == ks.stride(0) >= hk * payload_bytes
        and kc.stride()[1:] == (payload_bytes, _PAGE_ROWS * _MX_GROUP, _MX_GROUP, 1)
        and ks.stride()[1:] == (scale_bytes, _SCALE_ROWS * _GROUPS, _SCALE_ROWS * 2, 2, 1)
    )


def _prepare_outputs(out, n, hq, device, inputs):
    """Allocate or validate the same three layouts before any cache write."""
    specs = (
        ((hq, _HEAD_DIM), torch.float8_e4m3fn),
        ((hq, _SCALE_PAIRS, 2), torch.uint8),
        ((hq * _HEAD_DIM,), torch.bfloat16),
    )
    if out is None:
        return tuple(torch.empty((n, *tail), device=device, dtype=dtype) for tail, dtype in specs)
    if not isinstance(out, tuple) or len(out) != len(specs):
        return None

    # Shared storage could race the reads or stores of another vector core.
    storage = {t.untyped_storage().data_ptr() for t in inputs}
    for buf, (tail, dtype) in zip(out, specs, strict=True):
        if (
            not isinstance(buf, torch.Tensor)
            or buf.device != device
            or buf.dtype != dtype
            or buf.shape[1:] != tail
            or buf.shape[0] < n
            or not buf.is_contiguous()
        ):
            return None
        ptr = buf.untyped_storage().data_ptr()
        if ptr in storage:
            return None
        storage.add(ptr)
    return tuple(buf if buf.shape[0] == n else buf[:n] for buf in out)


def triton_split_qkv_rmsnorm_mrope_mxfp8(
    x,
    qw,
    kw,
    positions,
    table,
    inv,
    slots,
    cache,
    *,
    hq,
    hk,
    eps,
    sections,
    out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Prepare TND Q, scale bytes and gate and write owned KV slots.

    Optional caller-owned buffers may have extra rows. Only the live prefix is
    returned and written. Unsupported layouts decline before any mutation.
    """
    launch = plan_mxfp8_prefill(
        x, qw, kw, positions, table, inv, slots, cache, hq=hq, hk=hk, eps=eps, sections=sections, out=out
    )
    return None if launch is None else launch()


def plan_mxfp8_prefill(
    x, qw, kw, positions, table, inv, slots, cache, *, hq, hk, eps, sections, out=None
) -> Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] | None:
    """Validate before entering a KV transfer boundary. Only the returned call writes cache."""
    if x.ndim != 2 or (hq, hk) not in _HEAD_LAYOUTS:
        return None
    if not _valid_packet(cache, hk, x.device):
        return None
    n = x.shape[0]
    if not (
        n >= MIN_PREFILL_TOKENS
        and x.numel() < _INT32_LIMIT
        and x.shape[1] == (hq + hk) * 2 * _HEAD_DIM
        and qw.shape == kw.shape == (_HEAD_DIM,)
        and table.ndim == 2
        and table.shape[1] == _ROTARY_DIM
        and 0 < table.numel() < _INT32_LIMIT
        and len(sections) == 3
        and min(sections) >= 0
        and sum(sections) == _ROTARY_DIM // 2
        and x.dtype == qw.dtype == kw.dtype == table.dtype == torch.bfloat16
        and positions.shape in ((n,), (3, n))
        and positions.stride(-1) == 1
        and positions.dtype in (torch.int32, torch.int64)
        and slots.shape == (n,)
        and slots.dtype in (torch.int32, torch.int64)
        and inv.shape == (hk * _HEAD_DIM,)
        and inv.dtype in (torch.bfloat16, torch.float16, torch.float32)
        and all(t.is_contiguous() for t in (x, qw, kw, table, inv, slots))
        and all(t.device == x.device for t in (qw, kw, positions, table, inv, slots))
    ):
        return None
    outputs = _prepare_outputs(out, n, hq, x.device, (x, qw, kw, positions, table, inv, slots, *cache))
    if outputs is None:
        return None

    def launch():
        q, qs, gate = outputs
        kc, ks, vc, _ = cache
        # Use one word per four FP8 channels when every page starts on a word boundary.
        packed = (kc.stride(0) | kc.storage_offset() | vc.storage_offset()) % 4 == 0
        cache_dtype = torch.int32 if packed else torch.uint8
        # Keep enough KV tiles to occupy the cores even for short or byte-scattered batches.
        kv_rows = 16
        if packed and n >= 4096:
            kv_rows = 64 if n >= 8192 else 32
        _tla_packed_prefill_reverse_kernel[(get_vectorcore_num(),)](
            projection=x,
            q_weight=qw,
            k_weight=kw,
            rotary_table=table,
            v_reciprocal=inv,
            slots=slots,
            positions=positions,
            stride=positions.stride(0) if positions.ndim == 2 else 0,
            limit=table.shape[0],
            HEIGHT=sections[1],
            WIDTH=sections[2],
            q_out=q.view(torch.uint8),
            scale_out=qs,
            gate_out=gate,
            k_cache=kc.view(cache_dtype),
            v_cache=vc.view(cache_dtype),
            k_scale_cache=ks,
            n=n,
            pages=kc.shape[0],
            pitch=kc.stride(0),
            EPS=eps,
            HQ=hq,
            HK=hk,
            D=_HEAD_DIM,
            CORES=get_vectorcore_num(),
            Q_HEAD_TILE=64,
            KV_TILE=kv_rows,
            PACK=4 if packed else 1,
            TEXT_ONLY=positions.ndim == 1,
            num_warps=8 if kv_rows == 16 else 16,
            enable_fp_fusion=False,
        )
        return outputs

    return launch


def triton_qfa_sigmoid_mul(x, gate, out):
    """Fuse BF16 sigmoid and multiply directly into the live output rows."""
    if not (
        x.ndim == 3
        and x.shape[2] == _HEAD_DIM
        and gate.shape == (x.shape[0], x.shape[1] * _HEAD_DIM)
        and out.ndim == 3
        and out.shape[1:] == x.shape[1:]
        and out.shape[0] >= x.shape[0]
        and x.device == gate.device == out.device
        and x.dtype == gate.dtype == out.dtype == torch.bfloat16
        and x.is_contiguous()
        and gate.is_contiguous()
        and out.is_contiguous()
        and 0 < x.numel() < _INT32_LIMIT
    ):
        raise ValueError("Expected contiguous BF16 TND output and matching flattened gate")
    size = x.numel()
    block = 16384 if 16 * 1024 * 1024 <= size < 32 * 1024 * 1024 else 8192
    cores = get_vectorcore_num()
    if size <= cores * 1024:
        tile = 256 if size <= cores * 256 else 512 if size <= cores * 512 else 1024
        if size % 1024 == 0:
            tile = 1024
        if size % tile == 0:
            _gate_direct_kernel[(size // tile,)](x, gate, out, tile)
            return out
    if size > cores * 8192 and size % block == 0:
        _gate_pair_kernel[(cores,)](x, gate, out, size // block, block, cores, False)
        return out
    single = size <= cores * 8192
    if single:
        per_core = (size + cores - 1) // cores
        block = max(256, 1 << (per_core - 1).bit_length())
    _tla_qfa_sigmoid_mul_optimized_kernel[(cores,)](x, gate, out, size, block, cores, single)
    return out


def apply_qfa_output_gate(attention: torch.Tensor, gate: torch.Tensor, *, padded_tokens: int) -> torch.Tensor:
    """Gate the native TND view into a flat projection input with zeroed padding."""
    out = attention.new_empty((padded_tokens, *attention.shape[1:]))
    # The gate only writes live rows, but projection consumes the padded batch.
    if padded_tokens > attention.shape[0]:
        out[attention.shape[0] :].zero_()
    return triton_qfa_sigmoid_mul(attention, gate, out).flatten(1)
