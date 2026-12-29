# Ascend 950PR · MXFP8 Attention 与 Gate 融合

[cv123](cv123.py) 将因果 Attention、归一化和 sigmoid Gate 放在一个 TLA 内核中。预处理仍独立执行。与 cv86 相比，cv123 保留两行展开的 PV 累加，先将概率矩阵从 UB 搬入 L1，再传缩放因子。该目录是独立的实验入口，仓库原有前处理和独立 Gate 接口不变。

## 使用

在已初始化的 950PR 环境中将此目录加入 Python 模块搜索路径，使用 [prefill.plan_prefill](prefill.py)。准备好同一次请求的预处理结果后，下面的调用直接返回乘过 Gate 的输出，无需再次执行 CANN Attention 或独立 Gate。

```python
from prefill import plan_prefill

# q, qs, gate come from triton_split_qkv_rmsnorm_mrope_mxfp8.
launch = plan_prefill(q, qs, (k, ks, v, vs), block_table, gate, prefix=0)
out = launch()
```

cv123 只在单请求、32768 行、8 个 Q 头、1 个 KV 头、头维 256、无历史 KV、启用 L0 适配时分发。缩放系数为 1/16，PA_NZ 每页 512 行。复用计划时保持页映射、输入存储与执行流不变。更换页表或张量存储后重新建计划。每次调用复用输出缓冲区，需要保留旧结果时先复制。

| 输入 | 数据类型 | cv123 形状 |
|---|---|---|
| q / qs | float8_e4m3fn / uint8 | (32768, 8, 256) / (32768, 8, 4, 2) |
| k / v | float8_e4m3fn | (pages, 1, 8, 512, 32) |
| ks / vs | uint8 | (pages, 1, 32, 4, 16, 2) / (pages, 1, 16, 8, 16, 2) |
| block_table | int32 | (1, 至少 64) |
| gate / out | bfloat16 | (32768, 2048)，指定 padded_tokens 时输出尾行补零 |

其余长度沿用此前实验分发。相同头数且无历史 KV 的 1024、1536 行分别走 cv36、cv37，2048 至 32256 行的整页请求走 cv75。其他输入交给通用内核校验。不支持图捕获、滑窗或自定义掩码。[L0 适配](l0_pipeline.py) 只作用于对应内核，依赖特定版本编译器的 IR 结构。传入 `use_l0=False` 可选择不依赖该适配的 cv16 或 cv26。

## 32768 行复测

四轮各 96 次，单卡模拟 TP2，使用固定种子 BF16 输入、真实前处理和逆序 PA_NZ 页。每轮平衡测试位置和相邻顺序。设备整链取同一调用内前处理、Attention 和 Gate 的设备耗时之和，单位 ms。合并列对 384 次直接取中位数。均值单独列出，便于判断耗时分布的影响。

| 实现 | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 4 轮 | 合并中位数 | 均值 |
|---|---:|---:|---:|---:|---:|---:|
| [原始 Triton + CANN](https://github.com/vllm-project/vllm-ascend/pull/28504) | 10.259 | 10.605 | 10.622 | 10.624 | 10.526 | 10.739 |
| [23855a2 · TLA 前处理和 Gate + CANN](https://github.com/cathychan007/qfa-950pr/commit/23855a20890f8bc61f5eefed484176c32eb3bb5e) | 9.983 | 10.693 | 10.676 | 11.069 | 10.582 | 10.545 |
| cv86 | 10.125 | 10.944 | 10.865 | 11.057 | 10.698 | 10.669 |
| cv123 | 9.988 | 10.549 | 10.451 | 10.807 | **10.455** | 10.559 |

cv123 的合并中位数在这组实现中最低，较 23855a2 降低 1.20%，但均值略高。四轮中两轮由 cv101 取得纯 TLA 最低中位数。现有数据支持把 cv123 作为可选实现，不能证明持续领先。结果不含 TP 通信、编译、主机调度或整模型时延。测试中各融合版本与 cv64 的 BF16 输出逐元素一致，cv64 相对原始链路的 L2 误差为 0.001298。

[汇总](summary.csv) 和 [逐次样本](samples.csv) 的耗时单位为微秒。joint_us 是设备整链，us 是独立融合核，request 和 reuse 分别是主机新建和复用计划并等待执行完毕的耗时。各项独立采样。表中其他候选仅用于历史对照。

## 验证

- 从仓库根目录运行 `python -B fusion-cv123/check.py`，使用 Python 3.11+ 标准库检查分发和全部 26 组数据的中位数。
- 在已初始化的 950PR 环境运行 `DEVICE=1 bash fusion-cv123/smoke.sh`，对照两条 CANN 路径检查精度、补零和复用。脚本在临时目录对仓库已有参考实现做导入替换，不修改原件。该检查仅运行 32768 行规格。
- 实测环境使用 Python 3.11、CANN 9.3.0 weekly、Triton Ascend 3.6.0.post20261228.dev0+git353708de、PyTorch、torch_npu、NumPy、cann_ops_transformer 和 Ninja。换编译器后请先复验。
