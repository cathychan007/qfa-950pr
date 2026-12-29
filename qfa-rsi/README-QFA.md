# 在 RSI 工程中复测 QFA 融合路径

本文件保留早期预处理和 #27022 对照实验的说明。最新 Gate 交付版本为 `experiments/operators/qfa_28504/optimized.py`，请以 Gate 压缩包顶层 README.md 中的命令、基线和结果为准。Gate 单独复测需用 `--op gate --baseline original --cases both_suites --repeat 96`。诊断脚本 traffic.py 不包含 sigmoid。

面向 Ascend 950PR，输入接口取自 vllm-ascend PR [#28504](https://github.com/vllm-project/vllm-ascend/pull/28504) 的提交 `251298565f73c69c12602c321c6c26f7153e9592`。默认基线是迁移包里的 V3，指定 `--baseline v2` 可直接对测 V2，输出门控沿用 V2。算子在 `experiments/operators/qfa_28504/`，每个候选是可直接比较的完整源文件。

本目录只带运行 QFA 所需的 RSI 文件。已有 `tla-dataset-opt` 完整工程时，在工程根目录对附带的 `qfa-rsi.patch` 先执行 `git apply --check`，再执行 `git apply`。补丁只增添 QFA 文件及 run.sh 的一个入口。不要用本目录覆盖整个工程。环境需提供 Python 3.11、支持 TLA 的 Triton Ascend、PyTorch、torch_npu 和 CANN。回归另需 pytest。

## #27022 补充规格

保留原来的 all、short、long、screen、large 组合。新增 pr27022、tp2、tp1。测试规格见 [spec27022.py](cannbench/harness/qfa_28504/spec27022.py)。预处理在临时副本中放开小于 1024 行及 16/2 的限制。不要将临时副本用于线上分发。

以下命令复现本次的五个有效运行。请使用全新的输出目录。重算 CSV 需要在交付包根目录执行 `python -B replay.py`，读取包内的 evidence.zip。

```bash
op=experiments/operators/qfa_28504
run=(bash cannbench/harness/run.sh qfa_28504 --candidate "$op/reverse.py" --device 1 --repeat 64 --timeout 1050)
"${run[@]}" --cases pr27022 --baseline v3 --output experiments/runs/p19
"${run[@]}" --cases pr27022 --baseline v2 --native --output experiments/runs/p22
"${run[@]}" --cases pr27022 --op gate27022 --output experiments/runs/p21
"${run[@]}" --cases tp1 --op decode27022 --output experiments/runs/p24
"${run[@]}" --cases tp2 --op decode27022 --no-mixed-fusion --output experiments/runs/p25
```

`gate27022` 对比 PR 门控和 TLA 门控。两版都和 BF16 参考值比较。 `decode27022` 单独测 PR 的 prepare_qfa，输出为 N2TGD 的 scale，按原生量化和 scatter 逐字节核验。TP2 额外传入 hfusion_enable_multiple_consumer_fusion=False。原始 PR 源文件与提交 8e056b3eea9c1bf6b943963eed10164c7986b759 的 git blob 42d612bccb468db77bb812423ebb8209f512ff84 一致。仅运行时替换 vLLM 导入和指定的启动选项。单独的两种模式使用 qfa_pr_replay 复核。

## 原有测试的运行方式

在已初始化环境的项目根目录操作。示例只使用物理 1 号卡，每次指定全新的输出目录。可设置 EXPERIMENT_PYTHON 指向当前解释器。

```bash
python -B -m unittest experiments.lib.tla_tuning.test_qfa_profile experiments.lib.tla_tuning.test_qfa_schedule
op=experiments/operators/qfa_28504
bash cannbench/harness/run.sh qfa_28504 --device 1 --op prep \
  --candidate "$op/reverse.py" --cases all --repeat 96 --output experiments/runs/reverse-01
bash cannbench/harness/run.sh qfa_28504 --device 1 --op gate \
  --candidate "$op/gate16k.py" --cases screen --repeat 48 --output experiments/runs/gate-01
python -B -m experiments.lib.tla_tuning.qfa_replay experiments/runs/reverse-01 experiments/runs/gate-01
```

- `--prepare` 只在 CPU 端生成运行目录和源文件清单。候选和基线只替换项目内依赖的导入语句。
- `--test --timeout 1200` 执行整份文件的 38 个独立测试和 12 个附加检查，产出 checks.xml 和终端日志。此模式不采集性能。对候选做正式替换前应单独跑完。
- `--native` 使用独立 NPU 参考路径做校验。默认固定种子，CPU 构造数据，预处理对照所选基线 逐字节核对 Q、Q scale、gate 和整个 KV packet。门控对照 BF16 参考值并与所选基线逐字节比较。
- `--cases screen` 包含 20480/16/1、2049/8/1，依次为 tokens、Q 头数、KV 头数。`all` 另含 1024/4/1、4096/8/2 及 20480/4/1。4096 一组含多轴位置、碎片化 slot 和页间隔。每轮只测指定算子，独立于注意力和模型调度。
- `--repeat` 为每个版本的样本数，须为 4 至 1024 的偶数。先校验和预热，再对相同输入按 AB、BA 交替执行。A 为所选基线，B 为候选。延迟为 kernel_details.csv 中的设备耗时中位数，单位 μs。加速比为 A/B，大于 1 表示候选更快。检查两种调用顺序、P90 和重复实验后再决定是否采用。
- 复用 npu_health_guard 监控运行前、中、后的状态。非正常状态或查询超时即停止。先复核设备，另开目录重跑。失败运行不纳入统计。

压缩包内的 evidence 与 qfa-rsi 是同级目录。在 qfa-rsi 根目录可回放所有已完成的计时结果。

```bash
python -B -m experiments.lib.tla_tuning.qfa_replay $(dirname -a ../evidence/p*/objects.json)
```

## 证据与限制

run.json 记录运行参数及源码指纹。各形状目录中 origins.json 记录调用模块和二进制指纹，submissions.json 记录 JIT 提交，evidence.json 含逐次 profiler 匹配和统计。objects.json 列出可与实际提交二进制哈希匹配的 dump。离线回放检查索引、调用顺序、设备、block 数、耗时和统计值。精简证据包只带索引及原始 CSV，完整二进制保留在运行机。早期 p03 尚未生成 origins.json。

这是外部算子的共享环境热缓存诊断。使用工程的 measure.py 采集和核对，不依赖 kernel_eval，也未注册为 CANNBench 官方冷缓存评分任务。第二轮的预处理候选为 [reverse.py](experiments/operators/qfa_28504/reverse.py)。具体结果和候选选择见 [PATTERNS.md](experiments/operators/qfa_28504/PATTERNS.md)。
