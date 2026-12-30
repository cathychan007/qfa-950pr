"""Offline validation of the bundled Ascend QFA measurements. Run with plain Python 3.11+."""
import ast
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

root = Path(__file__).resolve().parent
rel = Path("vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py")
ops = Path("qfa-rsi/experiments/operators/qfa_28504")
if not __debug__:
    raise RuntimeError("Use Python without -O")


def unchanged(path):
    nodes = ast.parse(path.read_bytes()).body
    return [ast.dump(n) for n in nodes if "sigmoid_mul" not in getattr(n, "name", "")
            and not getattr(n, "name", "").startswith("_gate_")]


def main():
    for line in (root / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        digest, name = line.split("  ", 1)
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
    # The historical Gate benchmark keeps its original 1024-row dispatcher.
    snapshot = root / "gate-r3" / rel.name
    expected = snapshot.read_bytes().replace(b"MIN_PREFILL_TOKENS = 1024\n", b"MIN_PREFILL_TOKENS = 1\n")
    assert expected != snapshot.read_bytes()
    assert ast.dump(ast.parse((root / rel).read_bytes())) == ast.dump(ast.parse(expected))
    assert (root / "gate-r3/reference/optimized.py").read_bytes() == (root / ops / "optimized.py").read_bytes() == (root / "gate" / rel.name).read_bytes()
    assert unchanged(snapshot) == unchanged(root / ops / "reverse.py")
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "qfa"
        shutil.copytree(root, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        if shutil.which("git"):
            for source, patch in [(work / ops / "original.py", "pr28504-to-final"),
                                  (work / ops / "reverse.py", "reverse-to-gate"),
                                  (snapshot, "short-prefill")]:
                shutil.copyfile(source, work / rel)
                subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--whitespace=error",
                                "patches/" + patch + ".patch"], cwd=work, check=True)
                assert (work / rel).read_bytes() == (root / rel).read_bytes()
            print("All three operator patches verified")
        else:
            print("No Git available. Skipping patch application.")
        py = [sys.executable, "-B"]
        subprocess.run(py + ["-m", "unittest", "experiments.lib.tla_tuning.test_qfa_profile",
                             "experiments.lib.tla_tuning.test_qfa_schedule", "experiments.lib.tla_tuning.test_qfa_pr"],
                       cwd=work / "qfa-rsi", check=True)
        subprocess.run(py + ["gate-r3/summary.py"], cwd=work, check=True)
        subprocess.run(py + ["gate-r3/check.py"], cwd=work, check=True)
        for script in ["prep/replay.py", "gate/replay.py", "counters/analyze.py", "report.py"]:
            subprocess.run(py + [script], cwd=work, check=True)
        for name in ["gate-r3/final.csv", "gate-r3/results.csv", "prep/results.csv", "gate/gate.csv", "gate/results.csv", "counters/medians.csv",
                     "summary.csv", "report.html"]:
            assert (work / name).read_bytes() == (root / name).read_bytes(), name
        print("All tables and the report reproduced successfully.")


if __name__ == "__main__":
    main()
