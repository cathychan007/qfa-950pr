"""Replay a completed QFA run from its profiler exports. No NPU required."""
import argparse
import hashlib
import json
from pathlib import Path

from .qfa_profile import audit


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(run):
    cfg = read(run / "run.json")
    env = read(run / "environment.json")
    if cfg["harness_sha256"] != hashlib.sha256(
            Path(__file__).with_name("measure.py").read_bytes()).hexdigest():
        raise ValueError("Different RSI measure.py")
    objects = read(run / "objects.json")
    if objects["unmatched"]:
        raise ValueError("Missing object dump")
    rows = []
    for case in cfg["workloads"]:
        folder = run / ("n%d-q%d-k%d" % tuple(case[:3]))
        receipts = read(folder / "submissions.json")
        detail, = folder.rglob("kernel_details.csv")
        report = audit(detail, receipts, cfg["device"], env["cores"], cfg["repeat"], cfg.get("baseline", "v3"))
        if json.loads(json.dumps(report)) != read(folder / "evidence.json"):
            raise ValueError(f"Profiler replay disagrees with {folder}")
        if any(not objects["matches"].get(digest) for digest, _, _ in receipts):
            raise ValueError("Binary not listed in the dump index")
        if (folder / "origins.json").exists():
            origins = read(folder / "origins.json")
            for i, (receipt, origin) in enumerate(zip(receipts, origins, strict=True)):
                module = "previous" if i % 4 in (0, 3) else "split_qkv_rmsnorm_mrope_mxfp8"
                if (origin["module"] != module or origin["binary"] != receipt[0]
                        or origin["source"] != cfg["sources"][module + ".py"]["staged_sha256"]):
                    raise ValueError("Unexpected source or launch order")
        report.pop("events")
        rows.append(dict(case=case, **report))
    if json.loads(json.dumps(rows)) != read(run / "summary.json"):
        raise ValueError("Summary mismatch")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        baseline = read(run / "run.json").get("baseline", "v3")
        for row in replay(run):
            print(run.name, row["case"], baseline, row[baseline + "_us"], row["candidate_us"], row["speedup"])
