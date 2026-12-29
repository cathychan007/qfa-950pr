#!/usr/bin/env bash
# Run in an initialized Ascend 950PR environment. The visible device is the physical card.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
ref="$root/../gate-r3"
work="$(mktemp -d)"
device="${DEVICE:-1}"
export ASCEND_RT_VISIBLE_DEVICES="$device"
export PYTHONPATH="$work:$ref/harness:${PYTHONPATH:-}"
cd "$work"
echo "Smoke test logs in $work"
python - "$ref" <<'PY'
from pathlib import Path
import sys
base = Path(sys.argv[1])
for src, dst in [("split_qkv_rmsnorm_mrope_mxfp8.py", "standalone.py"),
                 ("reference/original.py", "original.py")]:
    text = (base/src).read_text(encoding='utf-8')
    text = text.replace('from vllm.triton_utils import tl, triton', 'import triton\nimport triton.language as tl')
    text = text.replace('from vllm.triton_utils import tl', 'import triton.language as tl')
    text = text.replace('from vllm_ascend.ops.triton.triton_utils import',
                        'from cannbench.harness.qfa_28504.triton_utils import')
    Path(dst).write_bytes(text.encode('utf-8'))
PY
python "$ref/harness/cannbench/harness/npu_health_guard.py" --device "$device" --timeout 540 \
    --log health.txt -- python -B -u "$root/smoke.py"
