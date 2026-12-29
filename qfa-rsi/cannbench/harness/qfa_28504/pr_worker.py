"""Standalone PR 27022 decode and paired output-gate measurements."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles

import torch
import torch_npu
from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler

import previous
import split_qkv_rmsnorm_mrope_mxfp8 as tla
from cache_ref import (mxfp_packet_size_bytes, mxfp_paged_cache_views, mxfp_k_scale_slot_index,
                       scatter_mxfp_pa_nz_kv_cache, scatter_mxfp_k_scale_cache)
from spec27022 import slots27022, TEST
from triton_utils import init_device_properties_triton, get_vectorcore_num
from experiments.lib.tla_tuning import measure
from experiments.lib.tla_tuning.qfa_profile import describe


def save(path, data):
    path.write_text(json.dumps(data, indent=2))


def gate(n, hq, hk, fragmented, baseline, traffic=False):
    gen = torch.Generator().manual_seed(27022)
    x = torch.randn(n, hq, 256, dtype=torch.bfloat16, generator=gen)
    g = torch.randn(n, hq * 256, dtype=torch.bfloat16, generator=gen)
    expected = x * g.view_as(x).sigmoid()
    product = x * g.view_as(x) if traffic else None
    x, g = x.to("npu"), g.to("npu")
    out = torch.empty_like(x)

    if baseline == "original":
        gate_kernel = previous.triton_qfa_sigmoid_mul
    else:
        from qwen_c8 import gate_qfa_output
        gate_kernel = gate_qfa_output

    def a():
        gate_kernel(x, g, out)

    def b():
        if traffic:
            tla.traffic_probe(x, g, out)
        else:
            tla.triton_qfa_sigmoid_mul(x, g, out)

    for op in (a, b):
        out.fill_(float("nan"))
        op()
        torch.npu.synchronize()
        if traffic and op is b:
            torch.testing.assert_close(out.cpu(), product, atol=0, rtol=0)
        else:
            torch.testing.assert_close(out.cpu(), expected, atol=0.015625, rtol=0.01)
    return {baseline: a, "tla": b}


def decode(n, hq, hk, fragmented):
    import qwen_c8 as pr
    gen = torch.Generator().manual_seed(27022)
    q, k, v = [torch.randn(n, heads, 256, generator=gen, dtype=torch.bfloat16).to("npu")
               for heads in (hq, hk, hk)]
    q[0, 0, :32].zero_()
    k[0, 0, :32].zero_()
    pitch = mxfp_packet_size_bytes(hk, 512, 256, 256) + 256
    raw = torch.full((4 * pitch,), 13, device="npu", dtype=torch.int8)
    ref = raw.clone()
    cache, expected = [mxfp_paged_cache_views(buf, 4, hk, 256, 256, 512, page_stride_bytes=pitch)
                       for buf in (raw, ref)]
    slots = slots27022(n, torch).to("npu")
    inv = torch.linspace(0.5, 2, hk * 256, dtype=torch.bfloat16, device="npu")
    assert pr.prepare_qfa(q, k, v, inv, slots, cache, False) is None and torch.equal(raw, ref)

    def a():
        return pr.prepare_qfa(q, k, v, inv, slots, cache, True)

    result, scales = a()
    torch.npu.synchronize()
    q8, qs = torch_npu.npu_dynamic_mx_quant(q, dst_type=torch.float8_e4m3fn)
    k8, ks = torch_npu.npu_dynamic_mx_quant(k, dst_type=torch.float8_e4m3fn)
    v8 = torch_npu.npu_quantize(v.flatten(1), inv, None, torch.float8_e4m3fn, -1, False)
    scatter_mxfp_pa_nz_kv_cache(k8, v8.view_as(v), expected[0], expected[2], slots)
    live = n - int(n in TEST and n > 1)
    scatter_mxfp_k_scale_cache(ks[:live].view(torch.uint8), expected[1],
                              mxfp_k_scale_slot_index(slots[:live], 512))
    assert torch.equal(q8.view(torch.uint8), result.view(torch.uint8)), "Q"
    assert torch.equal(qs.view(torch.uint8).view(n, hk, 8, 4, 2).transpose(0, 1).contiguous(), scales), "Q scales"
    assert torch.equal(raw, ref), "KV packet"
    return {"pr27022": a}


def main():
    cfg = json.loads(Path("run.json").read_text())
    if torch.npu.device_count() != 1 or "950" not in torch.npu.get_device_name(0):
        raise RuntimeError("Expected a single visible Ascend 950")
    init_device_properties_triton()
    save(Path("environment.json"), dict(soc=torch.npu.get_device_name(0), cores=get_vectorcore_num(),
                                        torch=torch.__version__, torch_npu=torch_npu.__version__))
    is_gate = cfg["op"] in ("gate27022", "gate", "traffic")
    summary = []
    hashes = set()
    for first in range(0, len(cfg["workloads"]), 6):
        batch = cfg["workloads"][first:first+6]
        folder = Path(f"n{first}-qfa")
        folder.mkdir()
        fixtures = []
        for case in batch:
            print("INPUT", case)
            fixtures.append(gate(*case, cfg["baseline"], cfg["op"] == "traffic") if is_gate else decode(*case))
            print("PASS", case)
        torch.npu.synchronize()
        receipts, restore = measure.record_launches(describe)
        steps = []
        try:
            with profile(activities=[ProfilerActivity.NPU],
                         on_trace_ready=tensorboard_trace_handler(str(folder.resolve()))) as prof:
                for case, actions in zip(batch, fixtures, strict=True):
                    for i in range(cfg["repeat"]):
                        for name in (list(actions) if i % 2 == 0 else list(actions)[::-1]):
                            before = len(receipts)
                            actions[name]()
                            if len(receipts) != before + 1:
                                raise ValueError("Expected one kernel")
                            steps.append([case, name])
                torch.npu.synchronize()
                prof.step()
        finally:
            restore()
            save(folder / "submissions.json", receipts)
            save(folder / "steps.json", steps)
        detail, = folder.rglob("kernel_details.csv")
        with detail.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if len(rows) != len(steps):
            raise ValueError("Unexpected event count")
        data = {}
        for row, (case, name), (digest, kernel, grid) in zip(rows, steps, receipts, strict=True):
            if row["Name"].strip() != kernel or int(row["Device_id"]) != cfg["device"]:
                raise ValueError("Profiler order or device mismatch")
            expected_blocks = grid[0] if kernel == "_gate_direct_kernel" else get_vectorcore_num()
            if name == "tla" and int(row["Block Num"]) != expected_blocks:
                raise ValueError("TLA grid changed")
            hashes.add(digest)
            times = data.setdefault(tuple(case), {}).setdefault(name, [])
            us = float(row["Duration(us)"])
            if not 0 < us < float("inf"):
                raise ValueError("Invalid duration")
            times.append(us)
        for case, plans in data.items():
            entry = dict(case=case)
            for name, times in plans.items():
                assert len(times) == cfg["repeat"]
                entry[name+"_us"] = median(times)
                entry[name+"_p90"] = quantiles(times, n=10, method="inclusive")[8]
            if is_gate:
                entry["speedup"] = entry[cfg["baseline"] + "_us"] / entry["tla_us"]
            summary.append(entry)
            print("TIME", entry)
        save(Path("summary.json"), summary)
    found = {hashlib.sha256(p.read_bytes()).hexdigest() for p in Path("dump").rglob("*.npubin")}
    save(Path("pr_objects.json"), sorted(found))
    if hashes - found:
        raise ValueError("Missing object dumps")


if __name__ == "__main__":
    main()
