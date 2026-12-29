# Ascend 950PR · QFA 算子交付包

## 可选的纯 TLA 融合路径

[cv123 · Attention 与 Gate 融合](fusion-cv123/README.md) 提供独立的 [Prefill 入口](fusion-cv123/prefill.py)。在 950PR 单卡模拟 TP2 的 32768 行测试中，384 次设备整链中位数为 **10.455 ms**，上版 TLA 前处理、CANN Attention 和独立 Gate 为 10.582 ms。均值分别为 10.559 和 10.545 ms。详见[复测数据](fusion-cv123/summary.csv)。原有独立接口保持不变。

## 独立 Gate 路径

当前主文件采用 [Gate 第三轮](gate-r3/README.md) 的独立实现，预处理不变。[44 个规格](gate-r3/final.csv) 中有 28 个对应原 TP1/TP2 表，几何平均相对原始 Triton 为 1.321×，相对上一版 TLA 为 1.030×。从 a189ec9 更新可使用 [增量补丁](gate-r3/a189ec9-to-gate-r3.patch)。在 gate-r3 目录执行 `bash retest.sh` 可单独复测。

## 上一版的历史报告

打开 [report.html](report.html) 查看中文报告，支持离线阅读和浏览器打印。[summary.csv](summary.csv) 汇总 33 个规格，单位为 μs。预处理支持的 12 组等权几何平均加速 2.57×，其中 11 组达到 2×。Gate 全部 33 组为 1.28×，只有 TP2 单行在两轮均达到 2×。性能基线为 [vllm-ascend #28504](https://github.com/vllm-project/vllm-ascend/pull/28504) 提交 `251298565f73c69c12602c321c6c26f7153e9592`，计时范围为两个独立内核。没有改动 Attention，也没有合并这两个算子。

## 使用最终代码

[最终源文件](vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py) 内含预处理与 Gate。保留相对项目路径，可复制到匹配提交的 vllm-ascend 工作树，或选择下列一份算子补丁应用。请勿叠加应用。

| 工作树起点 | 选择 |
|---|---|
| #28504 指定提交中的原始 Triton 文件 | [原版到最终版](patches/pr28504-to-final.patch) |
| 已替换成上一轮 reverse.py 的工作树 | [仅更新 Gate](patches/reverse-to-gate.patch) |

在目标仓库根目录先运行 `git apply --check <补丁路径>`，再运行 `git apply <补丁路径>`。最终文件 SHA-256 为 `cdab46e9308a108e7b823f70231af3084218a52600edcae7059305fe53a31f14`。代码需要支持 TLA 的 Triton Ascend。分发条件和原有回退路径均保留。未进行 vLLM 整模型测试。

## 离线验证

在解压目录执行 `python -B verify.py`。使用 Python 3.11 或 3.12，无需 NPU 或第三方 Python 库。脚本校验 SHA256SUMS，并在临时副本中运行 11 项 CPU 测试、重放 profiler 记录、重建表格和报告。安装了 Git 时还会分别应用两份算子补丁并与最终文件逐字节比对。

- `prep/` 保留预处理阶段的 85 组历史记录和复算脚本。仅取 p30 原始组、p28 TP2 和 p26 TP1 的预处理数据。该目录的 p29 是旧 Gate，不用于本报告。识别在线可用行时请筛选 `summary.csv` 的 `prep_scope=supported`。
- `gate/` 包含两轮 Gate 性能结果、实机精度回归记录、候选筛选结果及复算脚本。p42、p46 为最终性能，p44 为边界测试，p47 为回归。p43 告警中断，未计入结果。p32 的 `traffic` 只做乘法。
- `counters/` 为独立硬件计数器测量。只比较同一次采集内的数值。两次 profiler 各记录 567 次调用，按规格和实现去掉前三次后取中位数。
- `qfa-rsi/` 为独立实验所需的 RSI 子集。目录内 `original.py` 是原始 Triton，`reverse.py` 是预处理阶段版本，`optimized.py` 与最终交付源文件一致。历史候选仅供复算和分析。[RSI 补丁](patches/qfa-rsi.patch) 用于将测试任务添加到对应版本的 tla-dataset-opt 工程，不能应用到 vllm-ascend。

## 上卡复测

使用已安装 torch、torch_npu、pytest 和 TLA 版 Triton 的 Ascend 950PR 环境，先初始化 CANN。下方示例在 1 号卡串行运行，各目录需为新路径。复测会受到共享环境和缓存状态影响。代码包不包含驱动、CANN 和编译器安装包。

```bash
set -e
export TRITON_KERNEL_DUMP=1 TRITON_DEBUG=1 TRITON_ALWAYS_COMPILE=1
export TORCH_COMPILE_DEBUG=1 TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 TRITON_PRINT_AUTOTUNING=1
cd qfa-rsi
runner=(bash cannbench/harness/run.sh qfa_28504 --device 1)
op=experiments/operators/qfa_28504/optimized.py
for suite in all tp2 tp1; do
    extra=()
    if [ "$suite" = all ]; then extra=(--native); fi
    "${runner[@]}" --op prep --baseline original --candidate "$op" --repeat 64 --timeout 780 \
        --cases "$suite" "${extra[@]}" --output "experiments/runs/prep-$suite"
done
for run in first second; do
    "${runner[@]}" --op gate --baseline original --candidate "$op" --repeat 96 --timeout 420 \
        --cases both_suites --output "experiments/runs/gate-$run"
done
"${runner[@]}" --op gate --baseline original --candidate "$op" --cases all --gate-check \
    --timeout 420 --output experiments/runs/boundary
"${runner[@]}" --candidate "$op" --baseline v3 --test --timeout 1300 --output experiments/runs/regression
cd ..
bash profile_gate.sh
```

以上历史复测示例使用 a189ec9 的 optimized.py。要还原历史预处理版本，可将预处理命令的候选改为 `reverse.py`。预处理的 tp1、tp2 测试会在临时副本中放开入口检查，禁止用这些临时文件覆盖正式实现。V3 仅供附加回归对照，所有主性能数据均以原始 Triton 为基线。硬件计数器脚本对应 1 号物理卡和 56 个向量核。
