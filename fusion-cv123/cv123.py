"""Experimental Ascend 950PR MXFP8 paged prefill with inline output gating."""
import torch
import triton.language as tl
import triton.language.extra.tla as tla
from triton.language.extra.tla import simd
from triton.language.extra.tla.sync import MODE, PIPE


@tla.jit
def _paged_gate_cv123(Q, QS, K, KS, V, VS, BT, PAGES, PS, G, OUT, pitch, kpitch, vpitch, prefix, start_page, PAGE_STEP: tl.constexpr, cores: tl.constexpr, M: tl.constexpr,
                HQ: tl.constexpr, HK: tl.constexpr, SCALE: tl.constexpr, GATED: tl.constexpr):
    # The two AIVs split a query tile along the row axis.
    R: tl.constexpr = M // 2
    sub = tla.sub_block_id()
    q = tla.alloc((8, M // 16, 16, 32), tl.uint8, space="l1")
    k = tla.alloc((8, 16, 16, 32), tl.uint8, space="l1")
    vbank = tla.alloc((3 * 8 * 16 * 16 * 32,), tl.uint8, space="l1")
    pbank = tla.alloc((3 * M * 256,), tl.uint8, space="l1")
    qs = tla.alloc((M // 16, 4, 16, 2), tl.uint8, space="l1")
    ks = tla.alloc((16, 4, 16, 2), tl.uint8, space="l1")
    vsbank = tla.alloc((6144,), tl.uint8, space="l1")
    psbank = tla.alloc((3 * M * 8,), tl.uint8, space="l1")
    qk = tla.alloc((16, M // 16, 16, 16), tl.float32, space="l0c")
    pv = tla.alloc((16, M // 16, 16, 16), tl.float32, space="l0c")
    score = tla.alloc((R, 256), tl.float32)
    prob = tla.alloc((8 * R, 32), tl.uint8)
    part = tla.alloc((R, 256), tl.float32)
    state = tla.alloc((R, 256), tl.float32)
    scratch = tla.alloc((64,),tl.float32)
    saved = tla.alloc((192,), tl.float32)
    high = tla.alloc((64,), tl.float32)
    denom = tla.alloc((64,), tl.float32)
    alpha = tla.alloc((192,), tl.float32)
    gate = tla.alloc((R, 256), tl.bfloat16)
    first_peak = tla.alloc((64,), tl.float32)
    scratch2 = tla.alloc((64,), tl.float32)
    ps_bytes = tla.alloc((128,), tl.uint8)
    # Only the first four E8M0 scales per row change between pairs.
    with tla.scope.cube():
        for bank in tl.static_range(3):
            init_ps = tla.reshape(tla.subview(psbank, (bank * M * 8,), (M * 8,)), (M // 16, 4, 16, 2))
            tla.load_gm_to_l1_mx_scale(tla.view(PS, (M, 8)), init_ps)
    with tla.scope.cube():
        # LocalMmadMx waits on both L0 reuse events and returns them after MMAD.
        tla.sync.set_flag(PIPE.M, PIPE.MTE1, 0)
        tla.sync.set_flag(PIPE.M, PIPE.MTE1, 1)
    # For each core the QK and PV queues run across query boundaries.
    # Only the final two iterations of the whole queue are drain steps.
    core = tla.program_id(0)
    base_ptr = tla.load_scalar(tla.view(BT + core, (1,)))
    steps = tla.load_scalar(tla.view(BT + core + 1, (1,))) - base_ptr - 2
    first_task = tla.load_scalar(tla.view(BT + base_ptr, (1,))) % 2048
    for step in tla.range(steps + 2):
        meta = tla.load_scalar(tla.view(BT + base_ptr + step, (1,)))
        task = meta % 2048
        stripe_id = meta // 2048 % 128
        head = task % HQ
        kh = head // (HQ // HK)
        first = task // HQ * M
        offset = first * HQ + head
        if step < steps:
            slot = step % 3
            with tla.scope.cube():
                page = ((start_page + stripe_id // 2 * PAGE_STEP).to(tl.int64) if PAGE_STEP != 0 else tla.load_scalar(tla.view(PAGES + stripe_id // 2, (1,))).to(tl.int64))
                base = page * pitch
                stripe = stripe_id % 2
                index = base + (kh * 8 * 512 + stripe * 256) * 32
                vcur = tla.reshape(tla.subview(vbank, (slot * 65536,), (65536,)), (8,1,16,16,32))
                if step > 0:
                    tla.sync.wait_flag(PIPE.MTE1, PIPE.MTE2, 0)
                if stripe_id == 0:
                    tla.load_gm_to_l1(tla.view(Q + offset * 256, (M, 256), strides=(HQ * 256, 1)), q)
                    tla.load_gm_to_l1_mx_scale(tla.view(QS + offset * 8, (M, 8), strides=(HQ * 8, 1)), qs)
                tla.load_gm_to_l1(tla.view(K + index, (8,256,32), strides=(16384,32,1)),
                                  tla.reshape(k,(8,1,16,16,32)))
                tla.load_gm_to_l1(tla.view(KS + page * kpitch + kh * 4096 + stripe * 2048, (64, 32)),
                                  tla.reshape(ks, (1, 4, 16, 32)))
                tla.sync.set_flag(PIPE.MTE2, PIPE.MTE1, 1)
                if step > 2:
                    tla.sync.wait_flag(PIPE.MTE1, PIPE.MTE2, 1)
                # Each PA_NZ V scale group provides four consecutive 32-byte blocks.
                vs_dma = tla.reshape(tla.subview(vsbank, (slot * 2048,), (2048,)), (16,1,1,4,32))
                tla.load_gm_to_l1(tla.view(VS + page * vpitch + kh * 4096 + stripe * 128,
                                           (16,4,32), strides=(256,32,1)), vs_dma)
                tla.load_gm_to_l1(tla.view(V + index, (8,256,32), strides=(16384,32,1)), vcur)
                # V(i) precedes K(i+1) on MTE2. Its MTE1 consumer waits
                # for that K, except for the last V in the drain.
                if step + 1 == steps:
                    tla.sync.set_flag(PIPE.MTE2, PIPE.MTE1, 2)
                tla.sync.wait_flag(PIPE.MTE2, PIPE.MTE1, 1)
                if step > 0:
                    tla.sync.wait_flag(PIPE.F, PIPE.M, 0)
                tla.cube.mmad_mx(q, k, qs, ks, qk, format_a=tla.MxFormat.E4M3, format_b=tla.MxFormat.E4M3,
                                 transpose_b=True, clear_accum=True)
                if step + 1 < steps:
                    tla.sync.set_flag(PIPE.MTE1, PIPE.MTE2, 0)
                tla.sync.set_flag(PIPE.M, PIPE.F, 0)
                tla.sync.wait_flag(PIPE.M, PIPE.F, 0)
                if step > 0:
                    tla.sync.block_wait_flag(MODE.BLOCK, PIPE.F, 4)
                tla.copy_l0c_to_ub(qk, score, tla.FixpipeL0C2UBParams(
                    dma_mode=tla.FixpipeDMAMode.NZ2ND, dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None))
                tla.sync.block_set_flag(MODE.BLOCK, PIPE.F, 0)
                if step + 1 < steps:
                    tla.sync.set_flag(PIPE.F, PIPE.M, 0)
            with tla.scope.vector():
                if stripe_id == 0:
                    with tla.scope.simd():
                        simd.vsts(high[0], simd.vdup(-1.e30, tl.float32))
                        simd.vsts(denom[0], simd.vdup(0., tl.float32))
                        simd.membar("VST_VLD")
                p = tla.reshape(tla.subview(pbank, (slot * M * 256,), (M * 256,)), (8, M * 32))
                if step > 0:
                    tla.sync.wait_flag(PIPE.MTE3, PIPE.V, 0)
                tla.sync.block_wait_flag(MODE.BLOCK, PIPE.V, 0)
                if (stripe_id + 1) * 256 > prefix + first:
                    # Rows are split on 64-element boundaries. Each AIV has
                    # exactly one partial vector per row. Earlier vectors
                    # are untouched and later vectors are entirely masked.
                    diag = (first % 256) // 64 + sub
                    for block in tl.static_range(4):
                        if diag == block:
                            with tla.scope.simd():
                                neg = simd.vdup(-1.e30, tl.float32)
                                for r in tla.range(R):
                                    mask = simd.vcmps(simd.vci(0), r, op=simd.CMP.GT)
                                    simd.vsts(score[r, block * 64], neg, mask=mask)
                                    for col in tl.static_range(block + 1, 4):
                                        simd.vsts(score[r, col * 64], neg)
                                simd.membar("VST_VLD")
                with tla.scope.simd():
                    for r in tla.range(R):
                        a0 = simd.vlds(score[r, 0])
                        a1 = simd.vlds(score[r, 64])
                        b0 = simd.vlds(score[r, 128])
                        b1 = simd.vlds(score[r, 192])
                        simd.vsts(scratch[r], simd.vcmax(simd.vmax(a0, a1)), dist="ONEPT_B32")
                        simd.vsts(scratch2[r], simd.vcmax(simd.vmax(b0, b1)), dist="ONEPT_B32")
                    simd.membar("VST_VLD")
                    prev = simd.vlds(high[0])
                    top0 = simd.vmuls(simd.vlds(scratch[0]), SCALE)
                    # The second half may be entirely causal padding.
                    top1 = simd.vmaxs(simd.vmuls(simd.vlds(scratch2[0]), SCALE), -1.e8)
                    n0 = simd.vcvt(simd.vmuls(top0, 1.4426950409), tl.int32, round=simd.ROUND.C)
                    n1 = simd.vcvt(simd.vmuls(top1, 1.4426950409), tl.int32, round=simd.ROUND.C)
                    peak0 = simd.vmax(prev, simd.vmuls(simd.vcvt(n0, tl.float32), 0.69314718056))
                    peak1 = simd.vmax(peak0, simd.vmuls(simd.vcvt(n1, tl.float32), 0.69314718056))
                    adj0 = simd.vexpdif(prev, peak0)
                    adj1 = simd.vexpdif(peak0, peak1)
                    simd.vsts(first_peak[0], peak0)
                    simd.vsts(high[0], peak1)
                    simd.vsts(alpha[slot * 64], simd.vmul(adj0, adj1))
                    shift = simd.vmuls(simd.vsub(peak0, peak1), 1.4426950409)
                    biased = simd.vmaxs(simd.vadds(shift, 127.), 0.)
                    byte = simd.vcvt(biased, tl.int32, round=simd.ROUND.R)
                    pair = simd.vmuls(byte, 257)
                    simd.vsts(ps_bytes[0], simd.vbitcast(pair, "uint32"), dist="PK_B32")
                    simd.membar("VST_VLD")
                    low = simd.vcmps(simd.vci(0), 31, op=simd.CMP.LE)
                    upper = simd.vcmps(simd.vci(0), 32, op=simd.CMP.GE)
                    for r in tla.range(R):
                        x0 = simd.vmuls(simd.vlds(score[r, 0]), SCALE)
                        x1 = simd.vmuls(simd.vlds(score[r, 64]), SCALE)
                        x2 = simd.vmuls(simd.vlds(score[r, 128]), SCALE)
                        x3 = simd.vmuls(simd.vlds(score[r, 192]), SCALE)
                        ma = simd.vlds(first_peak[r], dist="BRC_B32")
                        mb = simd.vlds(high[r], dist="BRC_B32")
                        e0 = simd.vexpdif(x0, ma)
                        e1 = simd.vexpdif(x1, ma)
                        e2 = simd.vexpdif(x2, mb)
                        e3 = simd.vexpdif(x3, mb)
                        packed0 = simd.vbitcast(simd.vcvt(e0, tl.float8e4nv), "uint32")
                        simd.vsts(prob[0 * R + r, 0], packed0, dist="PK4_B32", mask=low)
                        simd.vsts(prob[1 * R + r - 1, 0], packed0, dist="PK4_B32", mask=upper)
                        packed1 = simd.vbitcast(simd.vcvt(e1, tl.float8e4nv), "uint32")
                        simd.vsts(prob[2 * R + r, 0], packed1, dist="PK4_B32", mask=low)
                        simd.vsts(prob[3 * R + r - 1, 0], packed1, dist="PK4_B32", mask=upper)
                        packed2 = simd.vbitcast(simd.vcvt(e2, tl.float8e4nv), "uint32")
                        simd.vsts(prob[4 * R + r, 0], packed2, dist="PK4_B32", mask=low)
                        simd.vsts(prob[5 * R + r - 1, 0], packed2, dist="PK4_B32", mask=upper)
                        packed3 = simd.vbitcast(simd.vcvt(e3, tl.float8e4nv), "uint32")
                        simd.vsts(prob[6 * R + r, 0], packed3, dist="PK4_B32", mask=low)
                        simd.vsts(prob[7 * R + r - 1, 0], packed3, dist="PK4_B32", mask=upper)
                        simd.vsts(scratch[r], simd.vcadd(simd.vadd(e0, e1)), dist="ONEPT_B32")
                        simd.vsts(scratch2[r], simd.vcadd(simd.vadd(e2, e3)), dist="ONEPT_B32")
                    simd.membar("VST_VLD")
                    partial = simd.vadd(simd.vmul(adj0, simd.vlds(denom[0])), simd.vlds(scratch[0]))
                    new_sum = simd.vadd(simd.vmul(adj1, partial), simd.vlds(scratch2[0]))
                    simd.vsts(denom[0], new_sum)
                    simd.vsts(saved[slot * 64], new_sum)
                if step + 1 < steps:
                    tla.sync.block_set_flag(MODE.BLOCK, PIPE.V, 4)
                tla.sync.set_flag(PIPE.V, PIPE.MTE3, 4)
                tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 4)
                # Both AIVs have prepared their own row ranges in NZ order.
                tla.copy_ub_to_l1(tla.reshape(prob, (8, R * 32)),
                                  tla.subview(p, (0, sub * R * 32), (8, R * 32)))
                scale_l1 = tla.reshape(tla.subview(psbank, (slot * M * 8,), (M * 8,)), (M // 16, 128))
                scale_ub = tla.reshape(ps_bytes, (4, 32))
                for col in tl.static_range(2):
                    tla.copy_ub_to_l1(scale_ub, tla.subview(scale_l1, (sub * 4, col * 32), (4, 32)))
                if slot == 0:
                    tla.sync.block_set_flag(MODE.BLOCK, PIPE.MTE3, 8)
                elif slot == 1:
                    tla.sync.block_set_flag(MODE.BLOCK, PIPE.MTE3, 9)
                else:
                    tla.sync.block_set_flag(MODE.BLOCK, PIPE.MTE3, 10)
                if step + 1 < steps:
                    tla.sync.set_flag(PIPE.MTE3, PIPE.V, 0)
        if step > 1:
            last = (step - 2) % 3
            with tla.scope.cube():
                prev_p = tla.reshape(tla.subview(pbank, (last*M*256,), (M*256,)), (8, M//16,16,32))
                prev_v = tla.reshape(tla.subview(vbank, (last*65536,), (65536,)), (8, 16,16,32))
                prev_vs = tla.reshape(tla.subview(vsbank, (last*2048,), (2048,)), (16,4,16,2))
                ps = tla.reshape(tla.subview(psbank, (last * M * 8,), (M * 8,)), (M // 16, 4, 16, 2))
                if step == steps + 1:
                    tla.sync.wait_flag(PIPE.MTE2, PIPE.MTE1, 2)
                if last == 0:
                    tla.sync.block_wait_flag(MODE.BLOCK, PIPE.MTE1, 8)
                elif last == 1:
                    tla.sync.block_wait_flag(MODE.BLOCK, PIPE.MTE1, 9)
                else:
                    tla.sync.block_wait_flag(MODE.BLOCK, PIPE.MTE1, 10)
                if step > 2:
                    tla.sync.wait_flag(PIPE.F, PIPE.M, 1)
                tla.cube.mmad_mx(prev_p, prev_v, ps, prev_vs, pv, format_a=tla.MxFormat.E4M3, format_b=tla.MxFormat.E4M3,
                                 clear_accum=True)
                if step + 1 < steps:
                    tla.sync.set_flag(PIPE.MTE1, PIPE.MTE2, 1)
                tla.sync.set_flag(PIPE.M, PIPE.F, 1)
                tla.sync.wait_flag(PIPE.M, PIPE.F, 1)
                # P for the last PV already consumed the final score. Only
                # the PV destination (part) must wait across query tiles.
                if step > 2:
                    tla.sync.block_wait_flag(MODE.BLOCK, PIPE.F, 5)
                tla.copy_l0c_to_ub(pv, part, tla.FixpipeL0C2UBParams(
                    dma_mode=tla.FixpipeDMAMode.NZ2ND, dual_dst_mode=tla.FixpipeDualDstMode.ROW_SPLIT, sub_block_idx=None))
                tla.sync.block_set_flag(MODE.BLOCK, PIPE.F, 2)
                if step < steps + 1:
                    tla.sync.set_flag(PIPE.F, PIPE.M, 1)
            with tla.scope.vector():
                pvcode = meta // 262144
                output_task = pvcode % 2048
                pvflags = pvcode // 2048
                loc = ((output_task // HQ * M + sub * R) * HQ + output_task % HQ) * 256
                if GATED:
                    if pvflags >= 2:
                        if output_task != first_task:
                            tla.sync.wait_flag(PIPE.MTE3, PIPE.MTE2, 1)
                        tla.load_gm_to_ub(tla.view(G + loc, (R, 256), strides=(HQ * 256, 1)), gate)
                        tla.sync.set_flag(PIPE.MTE2, PIPE.V, 0)
                tla.sync.block_wait_flag(MODE.BLOCK, PIPE.V, 2)
                if pvflags >= 2:
                    if pvflags == 3:
                        with tla.scope.simd():
                            for i in tla.range(R * 4):
                                simd.vsts(state[i // 4, i % 4 * 64], simd.vdup(0., tl.float32))
                            simd.membar("VST_VLD")
                    if GATED:
                        tla.sync.wait_flag(PIPE.MTE2, PIPE.V, 0)
                    # Consume the final FP32 update in registers. Preserve both
                    # BF16 boundaries of the standalone gate before multiplying.
                    with tla.scope.simd():
                        for r in tla.range(R):
                            a = simd.vlds(alpha[last * 64 + r], dist="BRC_B32")
                            div = simd.vlds(saved[last * 64 + r], dist="BRC_B32")
                            for j in tl.static_range(4):
                                prev = simd.vmul(simd.vlds(state[r, j * 64]), a)
                                val = simd.vadd(prev, simd.vlds(part[r, j * 64]))
                                y = simd.vcvt(simd.vdiv(val, div), tl.bfloat16)
                                if GATED:
                                    g = simd.vextf(simd.vlds(gate[r, j * 64], dist="UNPK_B16"), tl.float32)
                                    ex = simd.vexpdif(simd.vdup(0., tl.float32), g)
                                    w = simd.vdiv(simd.vdup(1., tl.float32), simd.vadds(ex, 1.))
                                    y = simd.vmul(y, simd.vcvt(w, tl.bfloat16))
                                simd.vsts(gate[r, j * 64], simd.vbitcast(y, "uint32"), dist="PK_B32")
                    if step < steps + 1:
                        tla.sync.block_set_flag(MODE.BLOCK, PIPE.V, 5)
                    tla.sync.set_flag(PIPE.V, PIPE.MTE3, 3)
                    tla.sync.wait_flag(PIPE.V, PIPE.MTE3, 3)
                    tla.store_ub_to_gm(gate, tla.view(OUT + loc, (R, 256), strides=(HQ * 256, 1)))
                    if GATED:
                        if step < steps + 1:
                            tla.sync.set_flag(PIPE.MTE3, PIPE.MTE2, 1)
                    else:
                        tla.sync.barrier(PIPE.ALL)
                else:
                    if pvflags == 1:
                        with tla.scope.simd():
                            for r in tla.range(R):
                                for j in tl.static_range(4):
                                    simd.vsts(state[r, j * 64], simd.vlds(part[r, j * 64]))
                    else:
                        with tla.scope.simd():
                            for pair_row in tla.range(R // 2):
                                for half_row in tl.static_range(2):
                                    r = pair_row * 2 + half_row
                                    a = simd.vlds(alpha[last * 64 + r], dist="BRC_B32")
                                    for j in tl.static_range(4):
                                        prev = simd.vmul(simd.vlds(state[r, j * 64]), a)
                                        simd.vsts(state[r, j * 64], simd.vadd(prev, simd.vlds(part[r, j * 64])))
                    tla.sync.block_set_flag(MODE.BLOCK, PIPE.V, 5)
    with tla.scope.cube():
        tla.sync.wait_flag(PIPE.M, PIPE.MTE1, 0)
        tla.sync.wait_flag(PIPE.M, PIPE.MTE1, 1)
        tla.sync.barrier(PIPE.ALL)


from l0_pipeline import compile_mx
_paged_gate_cv123.compile = compile_mx


def _run(q, qs, cache, table, pages, ps, gate, out, prefix=0, gated=True, start_page=0, page_step=0):
    k, ks, v, vs = cache
    n, h, d = q.shape
    hk = k.shape[1]
    assert d == 256 and n % 32 == 0 and h % hk == 0
    m = 128 if n % 128 == 0 else 32
    cores = 28
    _paged_gate_cv123[(cores,)](q.view(torch.uint8), qs, k.view(torch.uint8), ks, v.view(torch.uint8),
        vs, table, pages, ps, gate, out, k.stride(0), ks.stride(0), vs.stride(0), prefix, start_page, page_step, cores, m, h, hk, 0.0625, gated,
        enable_auto_bind_sub_block=False, enable_preload=False, unit_flag=False, sync_solver=True,
        npuir_extra_options=("--enable-optimized-metaop=true",))
    return out


from functools import lru_cache

@lru_cache(maxsize=64)
def _schedule(n,h,prefix,m):
    # Reserve a fixed number of slots per core, then spread heavy causal
    # tiles across the cores. A final swap pass balances partial waves.
    jobs = n // m * h
    cores = min(jobs,28)
    capacity = [len(range(c,jobs,cores)) for c in range(cores)]
    weight = [((t//h+1)*m+prefix+255)//256 + 1 for t in range(jobs)]
    assigned = [[] for _ in range(cores)]
    cost = [0]*cores
    import heapq
    free = [(0, capacity[c], c) for c in range(cores)]
    heapq.heapify(free)
    for task in reversed(range(jobs)):
        _, limit, core = heapq.heappop(free)
        assigned[core].append(task)
        cost[core] += weight[task]
        if len(assigned[core]) < limit:
            heapq.heappush(free, (cost[core], limit, core))
    for _ in range(4*cores):
        lo = min(range(cores),key=cost.__getitem__)
        hi = max(range(cores),key=cost.__getitem__)
        gap = cost[hi]-cost[lo]
        if gap<=1 or jobs>1024: break
        best = min((abs(gap-2*(weight[t]-weight[u])),i,j) for i,t in enumerate(assigned[hi]) for j,u in enumerate(assigned[lo]))
        if best[0]>=gap: break
        _,i,j = best
        diff = weight[assigned[hi][i]] - weight[assigned[lo][j]]
        cost[hi]-=diff
        cost[lo]+=diff
        assigned[hi][i],assigned[lo][j] = assigned[lo][j],assigned[hi][i]
    for core, tasks in enumerate(assigned):
        tasks.sort(reverse=True)
        assigned[core] = [tasks[i // 2] if i % 2 == 0 else tasks[-1 - i // 2] for i in range(len(tasks))]
    result=[assigned[i%cores][i//cores] for i in range(jobs)]
    assert sorted(result)==list(range(jobs))
    return tuple(result)


@lru_cache(maxsize=16)
def _queue(n):
    """Expand the query schedule into an int32 command stream in one scan."""
    import numpy as np
    tasks = _schedule(n, 8, 0, 128)
    ordered = []
    for core in range(28):
        ordered.extend(tasks[core::28])
        ordered.append(-1)  # two drain slots before the next core
    segments = np.asarray(ordered, dtype=np.int32)
    active = segments >= 0
    task = np.maximum(segments, 0)
    length = np.where(active, task // 16 + 1, 2).astype(np.int32)
    end = np.cumsum(length, dtype=np.int32)
    start = end - length
    data = np.empty(29 + int(end[-1]), dtype=np.int32)
    data[0] = 29
    data[1:29] = end[~active] + 29
    # Between task boundaries the KV stripe increments by one (bit 11).
    # At a boundary reset the stripe, change the QK id immediately and
    # change the delayed PV id (bit 18) two iterations later.
    delta = data[29:]
    delta.fill(1 << 11)
    change = np.diff(task, prepend=np.int32(0))
    delta[0] = change[0]
    delta[start[1:]] = change[1:] - ((length[:-1] - 1) << 11)
    delta[start[:-1] + 2] += change[:-1] << 18
    np.cumsum(delta, dtype=np.int32, out=delta)
    # No QK executes during the two drain slots. Remove the synthetic
    # stripe increment in the second one so its QK fields are both zero.
    delta[end[~active] - 1] -= 1 << 11
    delta[start[active] + 2] |= 1 << 29
    delta[end[active] + 1] |= 1 << 30
    return data


@lru_cache(maxsize=16)
def _resident(n, device, stream):
    # Only immutable, shape-dependent data may be shared. Stream is part
    # of the key to keep allocation and first use on the same NPU stream.
    table = torch.frombuffer(_queue(n), dtype=torch.int32).to(device)
    ps = torch.full((128, 8), 127, device=device, dtype=torch.uint8)
    return table, ps


def clear_plan_cache():
    """Drop the lookup caches. Existing launch closures retain their tensors."""
    _resident.cache_clear()
    _queue.cache_clear()
    _schedule.cache_clear()


def plan_prefill(q, qs, cache, block_table, gate, *, prefix=0, padded_tokens=None):
    """Plan one causal TND request with PA_NZ pages, softmax scale 1/16.

    Validate the page indices once outside the hot path. Keep the block table
    and its storage stable until launch completes. Output storage is reused.
    No graph capture, split-KV, sinks, sliding window or custom masks.
    """
    if q.ndim != 3 or len(cache) != 4 or q.device.type != "npu":
        raise ValueError("Expected a 3D NPU query and four PA_NZ tensors")
    n, h, d = q.shape
    k, ks, v, vs = cache
    if k.ndim != 5 or not isinstance(prefix, int) or prefix < 0:
        raise ValueError("Expected a paged cache and a nonnegative prefix")
    pages, hk = k.shape[:2]
    if (h, hk) not in ((8, 1), (16, 2)) or d != 256 or n <= 0 or n % 32:
        raise ValueError("Expected TP2 or TP1, D=256, and a positive multiple of 32 rows")
    if prefix or n % 256:
        raise ValueError("Paired QK needs full 256-row blocks and zero prefix")
    if n*h*d >= 2**31 or prefix+n+128 >= 2**31 or k.stride(0) != v.stride(0):
        raise ValueError("Unsupported extent or unequal K/V page strides")
    def check(x, shape, dtype, paged=False):
        if x.device != q.device or x.shape != shape or x.dtype != dtype:
            raise ValueError(f"Expected {shape} {dtype} on {q.device}")
        if paged:
            if not pages or not x[0].is_contiguous() or x.stride(0) < x[0].numel():
                raise ValueError("Expected non-overlapping pages with dense inner layout")
        elif not x.is_contiguous():
            raise ValueError("Expected contiguous TND storage")
    check(q, (n,h,d), torch.float8_e4m3fn)
    check(qs, (n,h,4,2), torch.uint8)
    check(gate, (n,h*d), torch.bfloat16)
    for x in (k,v):
        check(x, (pages,hk,8,512,32), torch.float8_e4m3fn, True)
    check(ks, (pages,hk,32,4,16,2), torch.uint8, True)
    check(vs, (pages,hk,16,8,16,2), torch.uint8, True)
    used = (n+prefix+511)//512
    if block_table.ndim != 2 or block_table.size(0) != 1 or block_table.size(1) < used:
        raise ValueError("Block table must cover the complete single request")
    check(block_table, block_table.shape, torch.int32)
    ids = block_table[0, :used].cpu().tolist()
    start_page = ids[0]
    stride = ids[1] - ids[0] if len(ids)>1 else 1
    page_step = stride if stride in (-1,1) and all(page == start_page + i*stride for i,page in enumerate(ids)) else 0
    if any(i < 0 or i >= pages for i in ids):
        raise ValueError("Physical page outside cache")
    if (h, hk) != (8, 1) or n < 2048 or n > 32768 or n % 512:
        raise ValueError("Expected TP2 and 2048..32768 rows in full pages")
    # Page identities belong to this plan only. Affine mappings use the
    # scalar start and increment. Snapshot arbitrary mappings separately.
    table, ps = _resident(n, q.device, torch.npu.current_stream(q.device))
    pages_for_plan = block_table if page_step else block_table[0, :used].clone()
    rows = n if padded_tokens is None else padded_tokens
    if rows < n:
        raise ValueError("Insufficient output rows")
    out = torch.empty((rows,h,d), device=q.device, dtype=torch.bfloat16)
    out[n:].zero_()

    def launch():
        with torch.npu.device(q.device):
            _run(q, qs, cache, table, pages_for_plan, ps, gate, out[:n], prefix, start_page=start_page, page_step=page_step)
        return out.view(rows, h*d)

    return launch
