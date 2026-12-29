#!/usr/bin/env bash
# Use the initialized CANN + Triton Ascend environment on the measured card.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
h="$root/harness"
export CARD=1 ASCEND_RT_VISIBLE_DEVICES=1
export TRITON_KERNEL_DUMP=1 TRITON_DEBUG=1 TRITON_ALWAYS_COMPILE=1 TORCH_COMPILE_DEBUG=1
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TRITON_PRINT_AUTOTUNING=1
d="$(mktemp -d "$root/retest-XXXXXX")"
echo "Fresh trial in $d"
cd "$d"
python -m zipfile -e "$root/g3r10-input.zip" .
export PYTHONPATH="$d:$h" TRITON_DUMP_DIR="$d/dump" TRITON_CACHE_DIR="$d/cache" TORCH_COMPILE_DEBUG_DIR="$d/debug"
cp "$h/cannbench/harness/qfa_28504/triton_utils.py" .
python - <<'PY'
from pathlib import Path
for f in Path('sources').glob('*.py'):
    src=f.read_text().replace('from vllm.triton_utils import tl, triton','from vllm.triton_utils import tl').replace('from vllm.triton_utils import tl','import triton\nimport triton.language as tl').replace('from vllm_ascend.ops.triton.triton_utils import','from triton_utils import')
    Path(f.name).write_text(src)
PY

python "$h/cannbench/harness/npu_health_guard.py" --device 1 --timeout 900 --log health.txt -- python -u bench.py 96 original,optimized,bounded 1/8,7/8,17/8,29/8,32/8,48/8,64/8,96/8,128/8,192/8,225/8,256/8,384/8,512/8,768/8,784/8,785/8,896/8,897/8,1024/8,2048/8,4096/8,6656/8,12800/8,16384/8,32768/8,1/16,7/16,17/16,128/16,192/16,256/16,384/16,392/16,393/16,448/16,512/16,1024/16,2048/16,4096/16,6656/16,12800/16,16384/16,32768/16
