"""Run QFA as an external RSI task with real NPU launches, not an official scored case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

import spec27022

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OPS = ROOT / "experiments/operators/qfa_28504"
OP = "split_qkv_rmsnorm_mrope_mxfp8.py"
CASES = [(1024, 4, 1, False), (2049, 8, 1, False), (4096, 8, 2, True), (20480, 4, 1, False),
         (20480, 16, 1, False)]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stage(output, candidate, baseline, probe=False):
    output.mkdir(parents=True, exist_ok=False)
    for f in HERE.glob("*.py"):
        if f.name != "run.py":
            shutil.copyfile(f, output / f.name)
    sources = {}
    for src, name in [(OPS / (baseline + ".py"), "previous.py"), (candidate, OP)]:
        code = src.read_text(encoding="utf8")
        code = code.replace("from vllm.triton_utils import tl, triton", "from vllm.triton_utils import tl")
        code = code.replace("from vllm.triton_utils import tl", "import triton\nimport triton.language as tl")
        code = code.replace("from vllm_ascend.ops.triton.triton_utils import", "from triton_utils import")
        if probe:
            code = spec27022.stage_for_probe(code)
        compile(code, name, "exec")
        dst = output / name
        dst.write_text(code, encoding="utf8")
        sources[name] = {"source_sha256": sha(src), "staged_sha256": sha(dst)}
    return sources


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--baseline", choices=["original", "v2", "v3"], default="v3")
    p.add_argument("--op", choices=["prep", "gate", "gate27022", "decode27022"], default="prep")
    p.add_argument("--cases", choices=["small_gate", "gate_panel", "both_suites", "all", "short", "long", "screen", "large", *spec27022.CASES], default="screen")
    p.add_argument("--repeat", type=int, default=32)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--native", action="store_true", help="use independent NPU reference operators")
    p.add_argument("--no-mixed-fusion", action="store_true",
                   help="Disable multiple-consumer fusion for the PR TP2 decode launch only")
    p.add_argument("--gate-check", action="store_true", help="check tails and BF16 Gate against both references")
    p.add_argument("--test", action="store_true", help="run pytest and extra checks instead of profiling")
    p.add_argument("--prepare", action="store_true", help="stage inputs only, no NPU")
    a = p.parse_args()
    if a.device < 0 or not 4 <= a.repeat <= 1024 or a.repeat % 2 or a.timeout < 1:
        p.error("Select one device, a positive timeout, and even repeats between 4 and 1024")
    output = a.output.resolve()
    probe = a.cases in spec27022.CASES
    original_gate = a.op == "gate" and a.baseline == "original" and not a.test and not a.native
    if a.cases == "both_suites" and not original_gate:
        p.error("both_suites requires --op gate --baseline original")
    if original_gate and a.repeat > 128:
        p.error("Batched gate profiling requires at most 128 repeats")
    if probe and a.test:
        p.error("--test uses the original dispatch contract; omit --cases for that suite")
    pr_worker = a.op in ("gate27022", "decode27022")
    if a.no_mixed_fusion and a.op != "decode27022":
        p.error("--no-mixed-fusion is only for decode27022")
    if pr_worker and (not probe or a.repeat > 128 or a.native or a.baseline != "v3"):
        p.error("PR gate/decode requires --cases pr27022, tp1 or tp2, default options and repeat <=128")
    sources = stage(output, a.candidate, a.baseline, probe and a.op == "prep")
    if pr_worker:
        src = OPS / "qwen_c8.py"
        dst = output / "qwen_c8.py"
        code = src.read_text(encoding="utf-8")
        if hashlib.sha256(code.encode()).hexdigest() != "6adaa6638a3281eaa43ab913575a6226454b1ace5edc94828f3dae7cd6828a6d":
            raise ValueError("PR 27022 source hash mismatch")
        code = code.replace("from vllm.triton_utils import tl, triton", "import triton\nimport triton.language as tl")
        if a.no_mixed_fusion:
            launch = "(*args, tile)"
            if code.count(launch) != 1:
                raise ValueError("Missing mixed-kernel launch")
            code = code.replace(launch, "(*args, tile, hfusion_enable_multiple_consumer_fusion=False)")
        dst.write_text(code, encoding="utf-8")
        sources[dst.name] = dict(source_sha256=sha(src), staged_sha256=sha(dst))
    cases = {
        **spec27022.CASES,
        "small_gate": [(n, h, h // 8, False) for h in (8, 16) for n in (1, 7, 17)],
        "gate_panel": [(n, 8, 1, False) for n in (1, 7, 17, 128, 512, 1024, 2048, 4096, 6656, 12800, 16384, 32768)],
        "both_suites": CASES + spec27022.CASES["pr27022"],
        "all": CASES,
        "short": CASES[:2],
        "long": CASES[2:],
        "screen": [CASES[-1], CASES[1]],
        "large": [CASES[-1]]
    }
    manifest = dict(op=a.op, baseline=a.baseline,
                    workloads=cases[a.cases],
                    device=a.device,
                    repeat=a.repeat,
                    cases=a.cases,
                    native=a.native,
                    sources=sources,
                    mode="shared_diagnostic",
                    cache="warm_abba",
                    harness_sha256=sha(ROOT / "experiments/lib/tla_tuning/measure.py"))
    if original_gate:
        import ast
        tree = ast.parse((output / OP).read_text())
        kernels = [fn.name for fn in tree.body if isinstance(fn, ast.FunctionDef)
                   and fn.name.startswith("_tla_qfa_sigmoid_mul_")]
        if len(kernels) == 1:
            manifest.update(gate_kernel=kernels[0])
            manifest.update(direct_tile={
                "wide": 1024, "optimized": 1024, "narrow": 128,
                "halfblock": 512, "doubleblock": 2048,
            }.get(a.candidate.stem))
        if a.candidate.name == "traffic.py":
            manifest.update(op="traffic", diagnostic=True)
    if probe or a.cases == "both_suites":
        manifest.update(pr27022=spec27022.SHA, probe_guards=a.op == "prep")
    if pr_worker:
        manifest.update(baseline="pr27022", native=True, no_mixed_fusion=a.no_mixed_fusion)
        if a.op == "decode27022":
            manifest["workloads"] = [case for case in manifest["workloads"]
                                     if case[0] in spec27022.TEST or case[:2] == (256, 8)]
    (output / "run.json").write_text(json.dumps(manifest, indent=2))
    if a.prepare:
        return
    if sys.flags.optimize:
        raise RuntimeError("Do not disable Python assertions")
    sys.path.insert(0, str(HERE.parent))
    import npu_health_guard as guard
    os.environ.update(ASCEND_RT_VISIBLE_DEVICES=str(a.device),
                      TRITON_CACHE_DIR=str(output / "cache"),
                      TRITON_DUMP_DIR=str(output / "dump"),
                      TRITON_KERNEL_DUMP="1",
                      TORCH_COMPILE_DEBUG_DIR=str(output / "torch-debug"),
                      PYTHONUNBUFFERED="1",
                      PYTHONPATH=os.pathsep.join(
                          filter(None,
                                 [str(output), str(ROOT), os.getenv("PYTHONPATH")])))
    os.chdir(output)
    commands = ([["-m", "pytest", "-vv", "-x", "test_packed.py", "--junitxml=checks.xml"],
                 ["extra.py", "previous.py"]] if a.test else [["pr_worker.py" if (pr_worker or original_gate) else "worker.py"]])
    if a.gate_check:
        if a.baseline != "original" or a.op != "gate" or a.test:
            p.error("--gate-check requires --op gate --baseline original and no --test")
        commands = [["gate_checks.py"]]
    for command in commands:
        rc = guard.run([sys.executable, "-u", *command], a.device, output / "health.txt", a.timeout)
        if rc:
            raise SystemExit(rc)
        if command[0] == "-m":
            from xml.etree import ElementTree
            cases = ElementTree.parse("checks.xml").findall(".//testcase")
            if len(cases) != 38 or any(t.find("skipped") is not None for t in cases):
                raise RuntimeError("Not all 38 checks ran")


if __name__ == "__main__":
    main()
