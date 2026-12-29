"""Shared-device matched gate-only measurements. Counts include every launch."""
import csv,importlib,hashlib,json,sys,math
from pathlib import Path
from statistics import median
import torch, torch_npu
from torch_npu.profiler import profile, ProfilerActivity, tensorboard_trace_handler
from triton_utils import init_device_properties_triton, get_vectorcore_num
from experiments.lib.tla_tuning import measure
from experiments.lib.tla_tuning.qfa_profile import describe
assert torch.npu.device_count()==1 and '950' in torch.npu.get_device_name(0)
init_device_properties_triton()
assert get_vectorcore_num()==56
reps=int(sys.argv[1])
names=sys.argv[2].split(',')
cases=[tuple(map(int,x.split('/'))) for x in sys.argv[3].split(',')]
assert reps%(2*len(names))==0 and len(set(cases))==len(cases)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,obj): Path(p).write_text(json.dumps(obj))
save('setup.json',dict(names=names,reps=reps,cases=cases,card=1,soc=torch.npu.get_device_name(0),
    sha={n:digest('sources/'+n+'.py') for n in names},bench=digest(__file__)))
ops=[importlib.import_module(n).triton_qfa_sigmoid_mul for n in names]
assert names[:2]==['original','optimized']
summary=[]
objects=set()
batch=min(6,2048//(len(names)*reps))
for first in range(0,len(cases),batch):
    fixture=[]
    folder=Path('batch'+str(first))
    folder.mkdir()
    for n,h in cases[first:first+batch]:
        gen=torch.Generator().manual_seed(27022)
        x=torch.randn((n,h,256),dtype=torch.bfloat16,generator=gen)
        g=torch.randn((n,h*256),dtype=x.dtype,generator=gen)
        expected=x*g.view_as(x).sigmoid()
        x,g=x.npu(),g.npu()
        y=torch.full((n+1,h,256),19.,dtype=x.dtype,device=x.device)
        for name,op in zip(names,ops):
            y[:n].fill_(float('nan'))
            result=op(x,g,y)
            assert result.data_ptr()==y.data_ptr()
            actual=result.cpu()
            assert (actual[n:]==19).all()
            torch.testing.assert_close(actual[:n],expected,rtol=.008,atol=1e-5)
            if name=='original':ref=actual
            else:torch.testing.assert_close(actual,ref,rtol=.008,atol=1e-5)
            if name=='optimized':current=actual
            elif name!='original':assert torch.equal(actual,current),name
        print('PASS',n,h,flush=True)
        fixture.append((n,h,x,g,y))
    torch.npu.synchronize()
    receipts,restore=measure.record_launches(describe)
    steps=[]
    try:
        with profile(activities=[ProfilerActivity.NPU],on_trace_ready=tensorboard_trace_handler(str(folder.resolve()))) as prof:
            for n,h,x,g,y in fixture:
                for i in range(reps):
                    idx=(i//2)%len(names)
                    order=list(range(idx,len(names)))+list(range(idx))
                    for j in (order if i%2==0 else order[::-1]):
                        ops[j](x,g,y)
                        steps.append([n,h,i,names[j]])
                        assert len(steps)==len(receipts)
            torch.npu.synchronize()
            prof.step()
    finally:
        restore()
    save(folder/'steps.json',steps)
    save(folder/'launches.json',receipts)
    detail,=folder.rglob('kernel_details.csv')
    (folder/'raw.csv').write_bytes(detail.read_bytes())
    stats={}
    with detail.open(encoding='utf-8-sig',newline='') as f:
        for r,(n,h,i,name),(sha,k,grid) in zip(csv.DictReader(f),steps,receipts,strict=True):
            assert int(r['Device_id'])==1 and r['Name'].strip()==k and grid[0]==int(r['Block Num'])
            us=float(r['Duration(us)'])
            assert math.isfinite(us) and us>0
            objects.add(sha)
            stats.setdefault((n,h),{}).setdefault(name,[]).append(us)
    for (n,h),vals in stats.items():
        times={nm:median(vals[nm]) for nm in names}
        print('TIME',n,h,*[round(times[nm],4) for nm in names],flush=True)
        summary.append([n,h,times])
    save('times.json',summary)
found={digest(p) for p in Path('dump').rglob('*.npubin')}
assert objects<=found
save('objects.json',sorted(objects))
print('CHECKED',len(summary),flush=True)

import checks
checks.main()
