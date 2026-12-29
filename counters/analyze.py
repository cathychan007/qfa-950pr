"""Recompute paired profiler medians with Python 3.11, without NPU dependencies."""
import csv
from pathlib import Path
from statistics import median
from collections import defaultdict

root = Path(__file__).resolve().parent
data = defaultdict(dict)
for name, metrics in [
    ("PipeUtilization", ["Duration(us)", "aiv_mte2_ratio", "aiv_mte3_ratio", "aiv_vec_ratio", "aiv_scalar_ratio"]),
    ("Memory", ["Duration(us)", "aiv_main_mem_read_bw(GB/s)", "aiv_main_mem_write_bw(GB/s)"]),
]:
    with (root / (name + ".csv")).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 567
    groups = defaultdict(list)
    for r in rows:
        assert int(r["Device_id"]) == 1
        groups[int(r["tokens"]),int(r["heads"]),r["op"]].append(r)
    for key, group in groups.items():
        assert [int(r["iteration"]) for r in group] == list(range(21))
        for metric in metrics:
            # First three calls per implementation include one complete order rotation.
            label = name + "_us" if metric == "Duration(us)" else metric
            data[key][label] = median(float(r[metric]) for r in group[3:])
assert len(data) == 27
with (root / "medians.csv").open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["tokens","heads","op",*next(iter(data.values())).keys()])
    for key, result in data.items():
        w.writerow([*key,*result.values()])
for (n,h,op),r in data.items():
    if op != "gate":
        continue
    probe = data[n,h,"traffic"]
    print(n,h,*[round(r["aiv_"+field+"_ratio"]*100,2) for field in ("mte2","mte3","vec","scalar")],
          *[round(x,4) for key in ["PipeUtilization_us","Memory_us"]
            for x in [r[key],probe[key],100*(1-probe[key]/r[key])]])
