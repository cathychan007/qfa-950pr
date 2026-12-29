"""Verify routing and reproduce all timing medians offline, without an NPU."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from unittest.mock import patch

import prefill

ROOT = Path(__file__).resolve().parent


def check_dispatch():
    for n, heads, kv_heads, prefix, enabled, expected in (
        (32768, 8, 1, 0, True, "cv123"),
        (32768, 8, 1, 0, False, "cv26"),
        (32768, 8, 1, 1, True, "cv16"),
        (32768, 16, 2, 0, True, "cv16"),
        (32256, 8, 1, 0, True, "cv75"),
        (2048, 8, 1, 0, True, "cv75"),
        (1536, 8, 1, 0, True, "cv37"),
        (1024, 8, 1, 0, True, "cv36"),
        (1056, 8, 1, 0, True, "cv16"),
    ):
        q = SimpleNamespace(shape=(n, heads, 256), ndim=3)
        cache = [SimpleNamespace(shape=(65, kv_heads, 8, 512, 32), ndim=5)] * 4
        assert (ROOT / (expected + ".py")).is_file()
        with patch.object(prefill, "import_module") as load:
            fn = prefill.plan_prefill(q, None, cache, None, None, prefix=prefix,
                                      padded_tokens=n+3, use_l0=enabled)
            load.assert_called_once_with(expected)
            load.return_value.plan_prefill.assert_called_once_with(
                q, None, cache, None, None, prefix=prefix, padded_tokens=n+3)
            assert fn is load.return_value.plan_prefill.return_value


def check_results():
    paths = {"cv64", "cv75", "cv86", "cv89", "cv101", "cv123"}
    required = {(p, k) for k in paths for p in ("joint_us", "us", "request", "reuse")}
    required.update({("joint_us", k) for k in ("orig_chain", "published_chain")})
    runs = ("s0", "s1", "s2", "s3")
    data = defaultdict(lambda: defaultdict(dict))
    with (ROOT / "samples.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            series = data[row["phase"], row["implementation"]][row["run"]]
            i, value = int(row["iteration"]), float(row["us"])
            assert i not in series and math.isfinite(value) and value > 0
            series[i] = value
    assert set(data) == required
    chain = {}
    with (ROOT / "summary.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            key = row["phase"], row["implementation"]
            required.remove(key)
            samples = []
            assert set(data[key]) == set(runs)
            for run in runs:
                series = data[key][run]
                assert set(series) == set(range(96))
                assert abs(median(series.values()) - float(row[run])) < 1e-5
                samples.extend(series.values())
            assert len(samples) == int(row["samples"]) == 384
            assert abs(median(samples) - float(row["pooled_us"])) < 1e-5
            if key[0] == "joint_us":
                chain[key[1]] = median(samples)
    assert not required
    for name in sorted(chain, key=chain.get):
        print(f"{name:16} {chain[name]/1000:.6f} ms")


if __name__ == "__main__":
    assert __debug__
    check_dispatch()
    check_results()
    print("PASS routing and all 26 timing series")
