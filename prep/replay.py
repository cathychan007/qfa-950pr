"""Replay the original Triton vs TLA comparisons using only Python 3.11."""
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

rows = []
with tempfile.TemporaryDirectory() as temp, ZipFile(out / "evidence.zip") as archive:
    archive.extractall(temp)
    for run in sorted(Path(temp).iterdir()):
        cfg = read(run / "run.json")
        assert cfg["baseline"] == "original" and cfg["repeat"] == 64
        assert cfg["sources"]["previous.py"]["source_sha256"] == original
        assert cfg["sources"]["split_qkv_rmsnorm_mrope_mxfp8.py"]["source_sha256"] == current
        assert (run / "status.txt").read_text().count("PASS ") == len(cfg["workloads"])
        assert "health query failed" not in (run / "health.txt").read_text()
        gate = cfg["op"] == "gate"
        verified = (replay_gate if gate else replay)(run)
        for entry in verified:
            n, hq, hk, fragmented = entry["case"]
            suite = "TP2" if (hq,hk)==(8,1) and n!=2049 else "TP1" if (hq,hk)==(16,2) else "initial"
            assert gate or bool(cfg.get("probe_guards")) == (suite != "initial")
            if gate:
                t, old90, new90 = entry["tla_us"], entry["original_p90"], entry["tla_p90"]
                ab, ba = entry["ab"], entry["ba"]
            else:
                t = entry["candidate_us"]
                old90, new90 = entry["p90_us"]["original"], entry["p90_us"]["candidate"]
                ab, ba = entry["stability"]["reference_over_candidate_by_order"]
            rows.append(dict(run=run.name, device=cfg["device"], suite=suite, op=cfg["op"],
                             tokens=n, q_heads=hq, kv_heads=hk, fragmented=fragmented,
                             test_only=not gate and (hq==16 and hk==2 or n<1024), samples=64,
                             original_us=entry["original_us"], current_us=t, speedup=entry["speedup"],
                             reduction_pct=100*(1-1/entry["speedup"]), original_p90_us=old90,
                             current_p90_us=new90, AB_speedup=ab, BA_speedup=ba))
with (out/"results.csv").open("w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(len(rows), "comparisons verified,", len(rows)*128, "kernel events")
