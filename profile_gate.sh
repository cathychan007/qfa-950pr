#!/usr/bin/env bash
# Recreate the two profiler passes on the measured 950PR configuration.
set -euo pipefail
base="$(cd "$(dirname "$0")" && pwd)"
cd "$base/qfa-rsi"
export ASCEND_RT_VISIBLE_DEVICES=1
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
out="$PWD/experiments/runs/gmte-$(date +%Y%m%d-%H%M%S)"
test ! -e "$out"
python cannbench/harness/qfa_28504/run.py --device 1 --op gate --baseline original --prepare \
    --candidate experiments/operators/qfa_28504/optimized.py --cases both_suites --output "$out"
sed -e 's/from vllm.triton_utils import tl/import triton.language as tl/' \
    -e 's/from vllm_ascend.ops.triton.triton_utils import/from triton_utils import/' \
    experiments/operators/qfa_28504/traffic.py > "$out/traffic.py"
cp "$base/counters/"{measure_gate,analyze}.py "$out/"
guard="$PWD/cannbench/harness/npu_health_guard.py"
cd "$out"
export TRITON_DUMP_DIR="$out/dump" TRITON_CACHE_DIR="$out/cache" TORCH_COMPILE_DEBUG_DIR="$out/debug"
python "$guard" --device 1 --timeout 360 --log health.txt -- python -u measure_gate.py PipeUtilization Memory
python -B analyze.py
printf 'Results in %s\n' "$out"
