"""Replay the original Triton vs TLA comparisons using only Python 3.11."""
from xml.etree import ElementTree
from statistics import geometric_mean, median
import csv
import hashlib
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

out = Path(__file__).resolve().parent
root = out / "qfa-rsi" if (out / "qfa-rsi").exists() else out.parent / "qfa-rsi"
sys.path.insert(0, str(root))
from experiments.lib.tla_tuning.qfa_replay import replay, read
from experiments.lib.tla_tuning.qfa_pr_replay import replay as replay_gate

if not __debug__:
    raise RuntimeError("Enable assertions for replay")

original = "5285fcd6ed660079314740516283235edf4b1070dbe0f5be9964771d69721941"
current = "20b40e409a3c60bdb894ac8bad370625221e0dcb644a153a7ea51964c72476c5"
ops = root / "experiments/operators/qfa_28504"
for name, digest in (("original", original), ("reverse", current)):
    assert hashlib.sha256((ops / (name + ".py")).read_bytes().replace(b"\r\n", b"\n")).hexdigest() == digest

def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


op = "split_qkv_rmsnorm_mrope_mxfp8.py"
variants = {digest(f): f.stem for f in ops.glob("*.py")}
assert digest(out / op) == digest(ops / "optimized.py")
rows, finals = [], {}
with tempfile.TemporaryDirectory() as temp, ZipFile(out / "evidence.zip") as archive:
    archive.extractall(temp)
    for name in ("p44/gate_checks.json", "p47/checks.xml"):
        assert (Path(temp) / name).is_file()
    for run in sorted(Path(temp).iterdir()):
        if run.name not in {"p31","p32","p34","p35","p38","p39","p40","p41","p42","p44","p46","p47","p48","p49"}:
            continue
        cfg = read(run / "run.json")
        variant = variants[cfg["sources"][op]["source_sha256"]]
        status = (run / "status.txt").read_text()
        health = (run / "health.txt").read_text()
        lines = [s.split(":")[-1].strip() for s in health.splitlines() if "Health Status" in s]
        assert len(lines) >= 2 and set(lines) == {"OK"} and "health query failed" not in health
        if run.name in {"p42","p44","p46","p47"}:
            assert variant == "optimized" and cfg["device"] == 1
        if run.name == "p47":
            checks = ElementTree.parse(run / "checks.xml").findall(".//testcase")
            assert len(checks) == 38 and not any(c.find(tag) is not None for c in checks for tag in ("skipped","error","failure"))
            assert status.count("PASS ") == 12
            print("38 tests and 12 extra checks passed")
            continue
        assert cfg["baseline"] == "original"
        assert cfg["sources"]["previous.py"]["source_sha256"] == original
        if run.name == "p44":
            checks = read(run / "gate_checks.json")
            assert len(checks) == 35 == status.count("PASS gate-check ")
            mismatch = sum(c["mismatches_vs_triton"] for c in checks)
            count = sum(c["n"] * c["h"] * 256 for c in checks)
            print("35 boundary checks passed, unequal values vs Triton:", mismatch, "/", count)
            continue
        assert status.count("PASS ") == len(cfg["workloads"])
        verified = replay_gate(run)
        if run.name in {"p42", "p46"}:
            assert len(verified) == 33 and cfg["repeat"] == 96
            finals[run.name] = verified
        for v in verified:
            n, h, hk, fragmented = v["case"]
            rows.append(dict(run=run.name, device=cfg["device"], variant=variant, op=cfg["op"],
                             tokens=n, hq=h, hk=hk, fragmented=fragmented, repeats=cfg["repeat"],
                             original_us=v["original_us"], candidate_us=v["tla_us"], ratio=v["speedup"],
                             original_p90_us=v["original_p90"], candidate_p90_us=v["tla_p90"],
                             ab=v["ab"], ba=v["ba"]))


def write(name, records):
    with (out / name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


assert len(rows) == 174

write("results.csv", rows)
gate = []
for i, (a, b) in enumerate(zip(finals["p42"], finals["p46"], strict=True)):
    assert a["case"] == b["case"]
    n, h, hk, fragmented = a["case"]
    orig = median([a["original_us"], b["original_us"]])
    cand = median([a["tla_us"], b["tla_us"]])
    gate.append(dict(suite="initial" if i < 5 else "TP2" if h == 8 else "TP1",
                     tokens=n, hq=h, hk=hk, original_us=round(orig,6), optimized_us=round(cand,6),
                     speedup=round(orig / cand,6), run1=round(a["speedup"],6), run2=round(b["speedup"],6),
                     both_2x=min(a["speedup"], b["speedup"]) >= 2))
write("gate.csv",gate)
for name, group in [("combined",gate), ("initial", gate[:5]), ("TP2",gate[5:19]), ("TP1",gate[19:])]:
    print(name, len(group), "geomean", round(geometric_mean(r["speedup"] for r in group),4),
          "both >=2x", sum(r["both_2x"] for r in group))
