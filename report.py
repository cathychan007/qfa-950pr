"""Build summary.csv and a standalone Chinese HTML performance report using only Python."""
import csv
from pathlib import Path
from statistics import geometric_mean
from decimal import Decimal, ROUND_HALF_UP

root = Path(__file__).resolve().parent


def read(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return (row["suite"], int(row["tokens"]), int(row.get("q_heads", row.get("hq"))),
            int(row.get("kv_heads", row.get("hk"))))


prep = {key(r): r for r in read("prep/results.csv")
        if r["op"] == "prep" and r["run"] == {"initial": "p30", "TP1": "p26", "TP2": "p28"}[r["suite"]]}
gate = {key(r): r for r in read("gate/gate.csv")}
assert prep.keys() == gate.keys() and len(gate) == 33
counters = {(int(r["tokens"]), int(r["heads"]), r["op"]): r for r in read("counters/medians.csv")}
rows = []
for k, g in gate.items():
    p = prep[k]
    rows.append(dict(suite=k[0], tokens=k[1], q_heads=k[2], kv_heads=k[3],
                     prep_scope="probe" if p["test_only"] == "True" else "supported",
                     prep_run=p["run"], prep_device=p["device"], prep_fragmented=p["fragmented"],
                     prep_triton_us=round(float(p["original_us"]), 6), prep_tla_us=round(float(p["current_us"]), 6),
                     prep_speedup=round(float(p["speedup"]), 6), gate_triton_us=g["original_us"],
                     gate_tla_us=g["optimized_us"], gate_speedup=g["speedup"],
                     gate_run1_speedup=g["run1"], gate_run2_speedup=g["run2"], gate_both_2x=g["both_2x"]))
with (root / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
supported = [k for k in gate if prep[k]["test_only"] == "False"]
assert len(supported) == 12


def gm(data, keys):
    return geometric_mean(float(data[k]["speedup"]) for k in keys)


def fmt(x, places=3):
    return str(Decimal(str(x)).quantize(Decimal("1").scaleb(-places), rounding=ROUND_HALF_UP))


def ratio(v):
    return f'<b class="{"met" if float(v)>=2 else "ratio"}">{fmt(v)}×</b>'


def dot_series():
    # Only include rows supported by both wrappers. One shared horizontal scale.
    result = []
    for k in supported:
        suite, n, h, hk = k
        name = ("原始" if suite == "initial" else suite) + f" · {n:,} <small>{h}/{hk}</small>"
        p, g = float(prep[k]["speedup"]), float(gate[k]["speedup"])
        result.append(f'<div class="line"><span>{name}</span><div class="tracks">'
                      f'<i style="width:{p*25:.4f}%"></i><i style="width:{g*25:.4f}%"></i></div>'
                      f'<b class="teal">{p:.2f}×</b><b class="blue">{g:.2f}×</b></div>')
    return "".join(result)


def counter_table():
    out = []
    for (n, h, name), r in counters.items():
        if name != "gate":
            continue
        probe = counters[n,h,"traffic"]
        a, b = float(r["PipeUtilization_us"]), float(probe["PipeUtilization_us"])
        bars = ""
        for col, color in [("mte2","green"), ("mte3","gold"), ("vec","navy"), ("scalar","gray")]:
            num = 100 * float(r["aiv_" + col + "_ratio"])
            bars += f'<td class="{color}" style="--pct:{num:.3f}%">{fmt(num,1)}%</td>'
        out.append(f'<tr><td>TP{16//h}</td><td>{n:,}</td>{bars}<td>{fmt(a)}</td><td>{fmt(b)}</td></tr>')
    return "".join(out)


def table(group):
    body = []
    for k,g in gate.items():
        suite,n,h,hk=k
        if suite != group:
            continue
        p = prep[k]
        scope = '<em>探测</em>' if p["test_only"] == "True" else '支持'
        body.append(f'<tr><td>{n:,}</td><td>{h}/{hk}</td><td>{scope}</td>'
                    f'<td>{fmt(p["original_us"])}</td><td>{fmt(p["current_us"])}</td><td>{ratio(p["speedup"])}</td>'
                    f'<td>{fmt(g["original_us"])}</td><td>{fmt(g["optimized_us"])}</td><td>{ratio(g["speedup"])}</td></tr>')
    return """<div class="scroll"><table><thead><tr><th rowspan="2">Tokens</th><th rowspan="2">Q/KV</th>
    <th rowspan="2">预处理入口</th><th colspan="3" class="teal">预处理 · μs</th><th colspan="3" class="blue">Gate · μs</th></tr>
    <tr><th>Triton</th><th>TLA</th><th>加速比</th><th>Triton</th><th>TLA</th><th>加速比</th></tr></thead>
    <tbody>"""+"".join(body)+"</tbody></table></div>"


p_hits = sum(float(prep[k]["speedup"]) >= 2 for k in supported)
g_hits = sum(g["both_2x"] == "True" for g in gate.values())
html = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>QFA 预处理与 Gate 性能报告 · Ascend 950PR</title>
<style>
:root{--ink:#162d42;--muted:#53677b;--teal:#007765;--blue:#285eb6;--rule:#d9e3ec}
*{box-sizing:border-box}body{margin:0;font:15px/1.67 'Segoe UI','Microsoft YaHei',sans-serif;color:var(--ink);background:#eef3f6;font-variant-numeric:tabular-nums}
main{max-width:1090px;margin:24px auto;background:white;border-top:5px solid var(--teal);padding:42px 5% 36px}
header{border-bottom:1px solid var(--rule);padding-bottom:20px}
h1,h2,h3,p{margin:0 0 12px}h1{font-size:clamp(26px,4vw,40px);line-height:1.28;letter-spacing:-.8px}
h2{font-size:23px;line-height:1.4;margin-top:32px}h3{font-size:18px;margin-top:23px}
.label{font-size:12px;letter-spacing:1.6px;font-weight:bold;color:var(--teal);margin-bottom:13px}
a{color:var(--blue);text-decoration:underline;text-underline-offset:3px}
.sub,small,.note{color:var(--muted);font-size:13px}small{margin-left:6px}
nav{display:flex;flex-wrap:wrap;gap:8px 22px;font-size:14px}
.kpi{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:22px 0 15px}
.kpi div{background:#edf7f5;padding:18px 22px;border-left:4px solid var(--teal)}
.kpi div+div{background:#eef4ff;border-color:var(--blue)}
strong{display:block;font-size:36px;line-height:1.3;margin:3px 0 5px}
.teal,.met{color:var(--teal)}.blue{color:var(--blue)}
.line{display:grid;align-items:center;grid-template-columns:180px minmax(90px,1fr) 63px 63px;gap:10px;font-size:13px;min-height:30px;border-bottom:1px solid #eff3f5}
.line b{text-align:right}.tracks{position:relative;background:linear-gradient(90deg,transparent 24.9%,#d8e1e9 25%,transparent 25.2%,transparent 74.9%,#d8e1e9 75%,transparent 75.2%);padding:5px 0}
.tracks:after{content:"";position:absolute;left:50%;height:100%;top:0;border-left:1px dashed #956321}
i{display:block;background:var(--teal);height:7px}i+i{background:var(--blue);margin-top:3px}
.ticks{display:flex;justify-content:space-between}.ticks b{color:#915e12}
.line:nth-child(6){border-bottom:2px solid var(--rule)}.scroll{overflow:auto;margin-bottom:13px}
table{border-collapse:collapse;width:100%;font-size:13px;line-height:1.45;white-space:nowrap}
td,th{padding:7px 9px;text-align:right;border-bottom:1px solid #e4ebf1}
th{background:#f1f5f8;font-weight:600}th[colspan]{text-align:center;border-left:2px solid white}
td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#f2f7fc}em{font-style:normal;color:#91600d}
.green{--bar:#cef0e6}.gold{--bar:#fcf1d3}.navy{--bar:#dbeaff}.gray{--bar:#e9edf0}
.green,.gold,.navy,.gray{background:linear-gradient(to right,var(--bar) var(--pct),transparent var(--pct)) 0 50% / 100% 74% no-repeat}
aside{background:#f4f7fa;padding:14px 18px;margin:15px 0;border-left:3px solid #8ba0b5}
ul{padding-left:20px;margin:10px 0}li{margin-bottom:7px}code{font:13px Consolas,monospace;overflow-wrap:anywhere}
footer{border-top:1px solid var(--rule);margin-top:26px;padding-top:14px;color:var(--muted);font-size:12px}
@media(max-width:700px){main{margin:0;padding:24px 14px}.kpi{grid-template-columns:1fr;gap:9px}.line{grid-template-columns:112px minmax(40px,1fr) 43px 43px;gap:4px;font-size:11px}small{display:none}td,th{padding:6px}}
@media print{@page{size:A4;margin:15mm}body{background:white;font-size:10pt;print-color-adjust:exact;-webkit-print-color-adjust:exact}main{max-width:none;margin:0;padding:6mm 0 0}nav{display:none}h1{font-size:24pt}h2{font-size:15pt;margin-top:15px}h3{margin:12px 0 5px}.page{break-before:page}.scroll{overflow:visible}table{font-size:8.7pt}td,th{padding:4px 6px}.line{min-height:25px}.kpi div{padding:9px 13px}.kpi{margin:12px 0}strong{font-size:23pt}.note,.sub{font-size:9pt}tr,aside{break-inside:avoid}}
</style></head><body><main>
<header><div class="label">ASCEND 950PR　 /　 QWEN3.5　 /　 2026.12.28</div>
<h1>QFA 预处理与 Gate 性能报告</h1>
<p class="sub">同卡对测 · 56 个向量核 · 头维 256 · 基线为 <a href="https://github.com/vllm-project/vllm-ascend/blob/251298565f73c69c12602c321c6c26f7153e9592/vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py">PR #28504 原始 Triton 实现</a></p>
<nav><a href="#outcome">结论</a><a href="#pipeline">流水线与瓶颈</a><a href="#initial">原始规格</a><a href="#tp2">TP2</a><a href="#tp1">TP1</a><a href="#method">验证与口径</a></nav></header>
""" + f"""
<section id="outcome"><div class="kpi">
<div>预处理 · 当前入口支持的 12 组<strong class="teal">{gm(prep,supported):.2f}×</strong>{p_hits}/12 组达到 2×　·　范围 1.97–3.52×</div>
<div>Gate · 全部 33 组<strong class="blue">{gm(gate,gate):.2f}×</strong>{g_hits}/33 组两轮均达到 2×　·　最高 2.16×</div></div>
<p>预处理在 TP2 支持的 7 组长度上全部超过 2×。原始规格中，20,480 行、16 个 Q 头和 1 个 KV 头从 1,024.81 μs 降至 519.62 μs，达到 1.972×，是唯一未达目标的支持项。</p>
<p>Gate 的收益集中在短序列。TP2 单行从 1.727 μs 降到 0.798 μs，两轮分别为 2.214× 和 2.114×。7 行为 1.989×，未计入达标。TP2 从 16,384 行起，当前版本和原版耗时接近。</p>
<h2>相同规格下的两项加速比</h2>
<p class="note">下图仅含两项都能直接运行的规格。各项独立计时，虚线标出 2× 目标。左侧为组别、tokens 和 Q/KV 头数。</p>
<div class="chart"><div class="line"><span>规格</span><div class="ticks"><span>0</span><span>1×</span><b>2×</b><span>3×</span><span>4×</span></div><b class="teal">预处理</b><b class="blue">Gate</b></div>
{dot_series()}</div>
<aside>汇总采用各规格加速比的等权几何平均，预处理和 Gate 分母样本不同。两项没有相加，结果不代表整层或端到端推理加速。预处理另有 21 组仅在测试副本中放开入口限制，详见明细。</aside></section>
<section id="pipeline" class="page"><div class="label">01　 /　 硬件计数器</div><h2>Gate 在什么长度受数据搬运限制？</h2>
<p>Gate 计算 <code>Y = X × sigmoid(G)</code>，X 为 Attention 输出，G 来自预处理拆出的投影分量。每个元素读两个 BF16，写一个 BF16，共 6 字节逻辑流量。以下是 1 号卡单独开启 PipeUtilization 采集的结果。</p>
<div class="scroll"><table><thead><tr><th>规格</th><th>Tokens</th><th>MTE2 读</th><th>MTE3 写</th><th>Vector</th><th>Scalar</th><th>Gate μs</th><th>仅乘法 μs</th></tr></thead><tbody>
{counter_table()}</tbody></table></div>
<p class="note">各列均为中位数。流水线可重叠，比例不能相加。仅乘法对照保留两读一写，不保证与 Gate 相同的分块和调度，尤其是单行路径。它只用于定位瓶颈，不计作优化结果。</p>
<ul>
<li><b>TP2 的 1、128 行</b>　Scalar 活跃比例约 51%–55%。适合检查启动、地址计算与同步开销。单行 Gate 的专用路径比通用乘法对照更快。</li>
<li><b>TP2 的 2,048–6,656 行</b>　Vector 活跃比例约 76%–90%。同轮仅乘法对照比 Gate 少用约 12%–16% 的时间，向量计算仍有优化空间。</li>
<li><b>TP2 的 12,800 行</b>　MTE2 活跃比例达到 95.5%，但 Gate 的时间随执行顺序在约 69 和 79 μs 间波动。该点对缓存或执行顺序敏感，还不能据此判断带宽上限。</li>
<li><b>TP2 的 16,384、32,768 行及 TP1 的 32,768 行</b>　MTE2 占约 95%–98%，仅乘法对照的耗时下降不到 0.5%。主要瓶颈在读入路径，单靠简化 sigmoid 难以达到 2×。MTE2 活跃比例不能证明 HBM 峰值带宽已经跑满。</li>
</ul>
<h3>交付实现</h3>
<p><b>预处理</b>　在同一内核中拆分 Q、K、V、Gate，完成归一化、旋转位置编码、量化及 KV 缓存写入。Q 按核号正序分块，KV 按核号逆序分块，减少两段尾块集中落到同一批核上的机会。</p>
<p><b>Gate</b>　可整分的小输入由活动核各处理一个块，通用路径按大小选择单缓冲或双缓冲。用 FP32 计算 sigmoid，先转成 BF16 再与 X 相乘。保留原接口和补齐行语义，仍与 Attention 分开执行。</p>
<aside>两项推荐的后续检查均可保持算子接口不变。中等输入优先检查 SIMD 指令与流水线重叠，长输入优先控制冷热缓存和执行顺序，核对 L2 命中率与实际读带宽。</aside></section>
<section class="page" id="initial"><div class="label">02　 /　 分规格结果</div><h2>原始规格与 TP2</h2>
<p class="note">耗时均为设备 kernel 时间，单位 μs。加速比 = 原始 Triton 耗时 ÷ TLA 耗时。绿色加速比达到 2×。预处理入口标记仅适用于预处理，Gate 全部使用正常入口。</p>
<h3>原始 5 组</h3><p class="note">几何平均　预处理 {gm(prep,list(gate)[:5]):.3f}×　·　Gate {gm(gate,list(gate)[:5]):.3f}×。4,096 行的 8/2 使用离散槽位，其他四组使用连续页。</p>
{table("initial")}
<h3 id="tp2">TP2　·　每卡 8 个 Q 头、1 个 KV 头</h3>
<p class="note">预处理支持的 7 组几何平均 {gm(prep,[k for k in supported if k[0]=="TP2"]):.3f}×。Gate 全部 14 组几何平均 {gm(gate,[k for k in gate if k[0]=="TP2"]):.3f}×。</p>
{table("TP2")}
</section>
<section class="page" id="tp1"><div class="label">03　 /　 扩展规格与验证</div>
<h2>TP1　·　每卡 16 个 Q 头、2 个 KV 头</h2>
<p class="note">此布局的预处理仅在测试副本中放行，全部排除在预处理主结果之外。Gate 的 14 组几何平均为 {gm(gate,[k for k in gate if k[0]=="TP1"]):.3f}×。</p>
{table("TP1")}
<h3 id="method">测试口径与可靠性</h3>
<ul class="note">
<li>测试环境为 Ascend950PR_9579。原始实现来自 <a href="https://github.com/vllm-project/vllm-ascend/pull/28504">#28504</a> 的提交 <code>251298565f73c69c12602c321c6c26f7153e9592</code>。<a href="https://github.com/vllm-project/vllm-ascend/pull/27022">#27022</a> 提供本地形状。TP1 的 1、7、17、128 行来自测试矩阵，其余长度为对齐 TP2 扩展。未计 TP 通信。</li>
<li>预处理复用已测的 reverse 版，最终文件已检查预处理语法树一致。原始组 p30、TP2 组 p28、TP1 组 p26 分别在 1、0、1 号卡测量，热缓存 AB/BA 交替，每版各 64 次取中位数。TP 组从 slot 1023 开始，页间填充 256 字节。当前入口要求至少 1,024 行，且只支持 4/1、8/1、8/2、16/1。</li>
<li>Gate 取 1 号卡 p42 和 p46 两轮，每版每轮 96 次。先对每版两轮中位时长求均值，再相除。33 个测试项有两项同为 4,096 行、8 个 Q 头，按 Gate 输入去重有 32 种。硬件计数器另行采集，三实现轮换顺序，每项 21 次，去掉首轮轮换后保留 18 次。启用采集会改变耗时。</li>
<li>预处理核对 Q、scale、Gate 与完整 KV 缓存。Gate 35 组边界测试的 188,153,088 个值与原版逐元素比较均相等。38 项回归、12 项附加检查和 11 项 CPU 检查通过。0 号卡 p43 发生 80C98002 告警，已停止并剔除该轮，边界检查在 1 号卡重跑。未用 2 号卡。</li>
</ul>
<footer>交付包根目录包含 summary.csv、最终算子、补丁和复算脚本。运行 <code>python -B verify.py</code> 可离线核验。全部数值均来自已有测量，报告生成时未重新上卡。</footer></section></main></body></html>"""
(root / "report.html").write_bytes(html.encode("utf-8"))
