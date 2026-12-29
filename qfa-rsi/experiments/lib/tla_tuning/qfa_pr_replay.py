"""Validate the PR 27022 gate/decode receipt stream and replay raw profiler CSV."""
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median, quantiles
import sys


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def replay(folder):
    cfg = read(folder / "run.json")
    gate = cfg["op"] in ("gate27022", "gate", "traffic")
    baseline = cfg["baseline"]
    assert gate or cfg["op"] == "decode27022"
    objects = set(read(folder / "pr_objects.json"))
    cores = read(folder / "environment.json")["cores"]
    expected = read(folder / "summary.json")
    cases = cfg["workloads"]
    stats = {}
    for first in range(0, len(cases), 6):
        data = folder / f"n{first}-qfa"
        steps = read(data / "steps.json")
        submissions = read(data / "submissions.json")
        order = []
        for case in cases[first:first+6]:
            for i in range(cfg["repeat"]):
                plans = [baseline, "tla"] if gate else ["pr27022"]
                order.extend([[case, p] for p in (plans if i % 2 == 0 else plans[::-1])])
        assert order == steps
        detail, = data.rglob("kernel_details.csv")
        with detail.open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        ids = {}
        for row, (case, plan), (binary, name, grid) in zip(rows, steps, submissions, strict=True):
            n, hq, hk, _ = case
            if gate:
                kernel = cfg.get("gate_kernel", "_tla_qfa_sigmoid_mul_v2_kernel") if plan == "tla" else "_qfa_sigmoid_mul_kernel"
                count = cores if plan in ("tla", "original") else n * hq // 8
                if plan == "tla" and name == "_gate_direct_kernel":
                    kernel = name
                    size = n * hq * 256
                    block = 256 if size <= cores * 256 else 512 if size <= cores * 512 else 1024
                    tile = cfg.get("direct_tile")
                    if tile in (512, 1024, 2048) and size <= cores * tile and size % tile == 0:
                        block = tile
                    if tile == 128 and size <= cores * tile:
                        block = tile
                    assert size % block == 0 and size <= cores * block
                    count = size // block
            else:
                kernel = "_qfa_prepare_kernel" if hk == 2 else "_qfa_prepare_mixed_kernel"
                count = 4 * n if hk == 2 else n + (n + 3) // 4
            assert name == kernel == row["Name"].strip()
            assert grid == [count, 1, 1] and binary in objects
            assert int(row["Device_id"]) == cfg["device"]
            if plan in ("tla", "original"):
                assert int(row["Block Num"]) == count
            key = (tuple(case), plan)
            assert ids.setdefault(key, (binary, row["Block Num"])) == (binary, row["Block Num"])
            value = float(row["Duration(us)"])
            assert math.isfinite(value) and value > 0
            stats.setdefault(tuple(case), defaultdict(list))[plan].append(value)
    results = []
    for case, row in zip(cases, expected, strict=True):
        assert row["case"] == case
        samples = stats[tuple(case)]
        for plan, vals in samples.items():
            assert len(vals) == cfg["repeat"]
            assert median(vals) == row[plan + "_us"]
            assert quantiles(vals, n=10, method="inclusive")[8] == row[plan + "_p90"]
        if gate:
            assert row["speedup"] == row[baseline + "_us"] / row["tla_us"]
            for i, label in enumerate(("ab", "ba")):
                row[label] = median(a / b for a, b in zip(samples[baseline][i::2], samples["tla"][i::2], strict=True))
        results.append(row)
    return results


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Replay requires assertions")
    for run in sys.argv[1:]:
        print(run, len(replay(Path(run))), "cases verified")
