"""Test launch coverage with a CPU-only stand-in for TLA and compare non-Gate ASTs."""
from pathlib import Path
from types import SimpleNamespace
import ast
from random import Random

root=Path(__file__).resolve().parent
src=root/"split_qkv_rmsnorm_mrope_mxfp8.py"
def unchanged(f):
    return [ast.dump(n) for n in ast.parse(f.read_bytes()).body if "sigmoid_mul" not in getattr(n,"name","") and not getattr(n,"name","").startswith("_gate_")]
assert unchanged(src)==unchanged(root/'reference/optimized.py')
class Launcher:
    def __init__(self,name):
        self.name=name
    def __getitem__(self,grid):
        def launch(*args):
            launches.append((self.name,grid[0],args[3:]))
        return launch

tree=ast.parse(src.read_bytes())
env={n.name:Launcher(n.name) for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.endswith('_kernel')}
env.update(_HEAD_DIM=256,_INT32_LIMIT=2**31,torch=SimpleNamespace(bfloat16='bf16'),get_vectorcore_num=lambda:56)
tree.body=[n for n in tree.body if getattr(n,'name','')=='triton_qfa_sigmoid_mul']
exec(compile(tree,str(src),'exec'),env)
gen=Random(28504)
sizes=list(range(1,8194))+[65535,65536,65537,131071,131072,131073,8388607]+[gen.randrange(8194,8388607) for i in range(200)]
for n in sizes:
    size=n*256
    x=SimpleNamespace(ndim=3,shape=(n,1,256),dtype="bf16",device="npu",is_contiguous=lambda:True,numel=lambda:size)
    g=SimpleNamespace(shape=(n,256),dtype=x.dtype,device=x.device,is_contiguous=x.is_contiguous)
    out=SimpleNamespace(**vars(x))
    launches=[]
    assert env["triton_qfa_sigmoid_mul"](x,g,out) is out
    ((name,grid,args),)=launches
    assert 0<grid<=56
    if name.startswith('_gate_'):
        block,=args
        assert grid*block==size and block%256==0
    else:
        total,block,cores,single,*flags=args
        assert total==size and grid==cores==56 and 256<=block<=16384 and block%256==0
        if single: assert block*grid>=size
        if flags and flags[0]: assert size%block==0
print(len(sizes),'dispatch cases passed. Non-Gate code unchanged.')
