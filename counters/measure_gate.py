import csv, json, sys, statistics, os
from pathlib import Path
import torch,torch_npu
from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler, _ExperimentalConfig, AiCMetrics, ProfilerLevel
from triton_utils import init_device_properties_triton, get_vectorcore_num
import previous, split_qkv_rmsnorm_mrope_mxfp8 as current, traffic
assert torch.npu.device_count()==1 and "950" in torch.npu.get_device_name(0)
init_device_properties_triton()
assert get_vectorcore_num()==56
cases=[(1,8),(128,8),(2048,8),(4096,8),(6656,8),(12800,8),(16384,8),(32768,8),(32768,16)]
torch.manual_seed(27022)
inputs=[]
for n,h in cases:
    x=torch.randn((n,h,256),dtype=torch.bfloat16,device="npu")
    g=torch.randn((n,h*256),dtype=x.dtype,device=x.device)
    out=torch.empty_like(x)
    original=torch.empty_like(x)
    previous.triton_qfa_sigmoid_mul(x,g,original)
    current.triton_qfa_sigmoid_mul(x,g,out)
    torch.testing.assert_close(original,out,rtol=0.008,atol=1e-5)
    traffic.traffic_probe(x,g,out)
    assert torch.equal(x*g.view_as(x),out)
    inputs.append((x,g,out))
    print("PASS",n,h,flush=True)
ops=[("original",previous.triton_qfa_sigmoid_mul),("gate",current.triton_qfa_sigmoid_mul),("traffic",traffic.traffic_probe)]
torch.npu.synchronize()
for metric in sys.argv[1:]:
    folder=Path(metric).resolve()
    steps=[]
    config=_ExperimentalConfig(profiler_level=ProfilerLevel.Level1, aic_metrics=getattr(AiCMetrics,metric))
    with profile(activities=[ProfilerActivity.NPU],experimental_config=config,
                 on_trace_ready=tensorboard_trace_handler(str(folder))) as prof:
        for (n,h),args in zip(cases,inputs):
            for i in range(21):
                for name,fn in ops[i%3:]+ops[:i%3]:
                    fn(*args)
                    steps.append((n,h,i,name))
        torch.npu.synchronize()
        prof.step()
    (folder/'calls.json').write_text(json.dumps(steps))
    detail,=folder.rglob("kernel_details.csv")
    with detail.open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    assert len(steps)==len(rows)
    print(metric,list(rows[0].keys()),flush=True)
    for (n,h,i,name),r in zip(steps,rows):
        assert int(r["Device_id"])==1
        assert r["Name"].strip() in {"original":["_qfa_sigmoid_mul_kernel"],"gate":["_tla_qfa_sigmoid_mul_optimized_kernel","_gate_direct_kernel"],"traffic":["_tla_qfa_sigmoid_mul_traffic_kernel"]}[name]
    with open(metric+".csv","w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["tokens","heads","iteration","op",*rows[0].keys()])
        for s,r in zip(steps,rows):
            w.writerow([*s,*r.values()])
    print("CHECKED",metric,len(rows),flush=True)

