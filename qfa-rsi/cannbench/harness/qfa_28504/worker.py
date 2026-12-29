"""Keep the same input fixture alive through verification, warmups and both call orders."""
import json
from pathlib import Path
import hashlib

import torch
import torch_npu
import triton
from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler
from experiments.lib.tla_tuning import measure
from experiments.lib.tla_tuning.qfa_profile import audit, describe
from triton_utils import init_device_properties_triton, get_vectorcore_num
import previous
import split_qkv_rmsnorm_mrope_mxfp8 as candidate


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def main():
    cfg = json.loads(Path("run.json").read_text())
    if torch.npu.device_count() != 1 or "950" not in torch.npu.get_device_name(0):
        raise RuntimeError("Expected a single visible Ascend 950")
    init_device_properties_triton()
    if cfg["native"]:
        import bench
    else:
        import host_inputs as bench
    save(
        Path("environment.json"),
        dict(torch=torch.__version__,
             torch_npu=torch_npu.__version__,
             triton=triton.__version__,
             soc=torch.npu.get_device_name(0),
             cores=get_vectorcore_num()))
    gate = cfg["op"] == "gate"
    api = "triton_qfa_sigmoid_mul" if gate else "triton_split_qkv_rmsnorm_mrope_mxfp8"
    summaries = []
    for case in cfg["workloads"]:
        print("INPUT", case)
        output = Path("n%d-q%d-k%d" % tuple(case[:3]))
        output.mkdir()
        _, launch, check = bench.make_case(*case, pr27022=bool(cfg.get("pr27022")))[cfg["op"]]
        gate_result = None
        for mod in (candidate, previous):
            setattr(bench, api, getattr(mod, api))
            check()
            result = launch()
            torch.npu.synchronize()
            if gate and not cfg["native"]:
                actual = result.view(torch.uint8).cpu()
                if gate_result is not None and not torch.equal(actual, gate_result):
                    raise AssertionError("Gate values differ from the reference")
                gate_result = actual
        print("PASS", case)
        origins = []

        def record(binary, metadata, kernel, args, kwargs):
            name = kernel.__name__
            if name not in vars(mod):
                raise RuntimeError(f"Unexpected kernel {name} for {mod.__name__}")
            origins.append({
                "module": mod.__name__,
                "function": name,
                "source": cfg["sources"][Path(mod.__file__).name]["staged_sha256"],
                "binary": binary
            })
            return describe(binary, metadata, kernel, args, kwargs)

        receipts, restore = measure.record_launches(record)
        try:
            with profile(activities=[ProfilerActivity.NPU],
                         on_trace_ready=tensorboard_trace_handler(str(output.resolve()))) as prof:
                for i in range(cfg["repeat"]):
                    for mod in ((previous, candidate) if i % 2 == 0 else (candidate, previous)):
                        setattr(bench, api, getattr(mod, api))
                        before = len(receipts)
                        launch()
                        if len(receipts) != before + 1:
                            raise RuntimeError("Expected a single JIT launch")
                torch.npu.synchronize()
                prof.step()
        finally:
            restore()
            save(output / "submissions.json", receipts)
            save(output / "origins.json", origins)
        detail, = output.rglob("kernel_details.csv")
        report = audit(detail, receipts, cfg["device"], get_vectorcore_num(), cfg["repeat"], cfg["baseline"])
        save(output / "evidence.json", report)
        report.pop("events")
        summaries.append(dict(case=case, **report))
        save(Path("summary.json"), summaries)
        print("TIME", case, report[cfg["baseline"] + "_us"], report["candidate_us"], report["speedup"],
              report["stability"]["reference_over_candidate_by_order"])
    wanted = {route[0] for row in summaries for route in row["routes"].values()}
    matches = {}
    for path in Path("dump").rglob("*"):
        if path.is_file() and path.suffix in (".npubin", ".o"):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in wanted:
                matches.setdefault(digest, []).append(str(path))
    save(Path("objects.json"), {"matches": matches, "unmatched": sorted(wanted - set(matches))})
    if wanted - set(matches):
        raise RuntimeError("Missing Triton dump for a submitted binary")


if __name__ == "__main__":
    main()
