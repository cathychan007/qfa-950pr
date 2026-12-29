"""Offline verification and per-shape summary of round 3 device traces."""
import csv, json, math, io, hashlib
from zipfile import ZipFile
from pathlib import Path
from statistics import median,geometric_mean
root=Path(__file__).resolve().parent
def sha(data):
    return hashlib.sha256(data).hexdigest()
def parse(f):
    tag=f.name.split('-')[0]
    trace=ZipFile(f)
    source=ZipFile(root/(tag+'-input.zip'))
    read=lambda name: json.loads(trace.read(name))
    cfg=read('setup.json')
    assert cfg['bench']==sha(source.read('bench.py'))
    assert cfg['card']==1
    logs=trace.read('health.txt').decode()
    assert 'health query failed' not in logs
    for field,expected in [('Health Status','OK'),('Error Code','NA')]:
        observed=[line.split(':')[-1].strip() for line in logs.splitlines() if field in line]
        assert len(observed)>=2 and set(observed)=={expected}
    for name,d in cfg['sha'].items():
        assert sha(source.read('sources/'+name+'.py'))==d
        file=root/('reference' if name in ['optimized','original'] else 'variants')/(name+'.py')
        assert sha(file.read_bytes())==d, file
    objects=set(read('objects.json'))
    times={(n,h):vals for n,h,vals in read('times.json')}
    names=cfg['names']
    reps=cfg['reps']
    samples={}
    for path in sorted(trace.namelist()):
        if not path.endswith('raw.csv'):continue
        folder=path[:-7]
        steps=read(folder+'steps.json')
        ids=read(folder+'launches.json')
        detail=csv.DictReader(io.StringIO(trace.read(path).decode('utf-8-sig')))
        for j,(row,(n,h,i,name),(binary,kernel,grid)) in enumerate(zip(detail,steps,ids,strict=True)):
            start=i//2%len(names)
            order=names[start:]+names[:start]
            assert (order if i%2==0 else order[::-1])[j%len(names)]==name
            assert binary in objects and kernel==row['Name'].strip()
            assert grid==[int(row['Block Num']),1,1] and int(row['Device_id'])==1
            duration=float(row['Duration(us)'])
            assert math.isfinite(duration) and duration>0
            seq=samples.setdefault((n,h,name),[])
            assert i==len(seq)
            seq.append(duration)
    for n,h in cfg['cases']:
        for name in names:
            vals=samples[n,h,name]
            assert len(vals)==reps and median(vals)==times[n,h][name]
        for name in names[2:]:
            ref,old,new=[times[n,h][x] for x in ['original','optimized',name]]
            ab,ba=(median(x/y for x,y in zip(samples[n,h,'optimized'][j::2],samples[n,h,name][j::2])) for j in range(2))
            yield dict(run=tag,variant=name,tokens=n,hq=h,samples=reps,triton_us=ref,previous_us=old,
                       candidate_us=new,vs_triton=ref/new,vs_previous=old/new,forward=ab,reverse=ba)
def main():
    assert __debug__
    rows=[r for f in sorted(root.glob('g3r*-records.zip')) for r in parse(f)]
    with (root/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(len(rows),'shape/candidate pairs verified')
    for tag,name in sorted({(r['run'],r['variant']) for r in rows}):
        subset=[r for r in rows if r['run']==tag and r['variant']==name]
        print(tag,name,len(subset),*[round(geometric_mean(r[k] for r in subset),4) for k in ('vs_previous','vs_triton')])
if __name__=='__main__':
    main()
