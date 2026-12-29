from pathlib import Path
import sys, tempfile, difflib, shutil, subprocess, hashlib
root=Path(__file__).resolve().parent
name=sys.argv[1]
rel=Path("vllm_ascend/ops/triton/linearnorm/split_qkv_rmsnorm_mrope_mxfp8.py")
src=root/'variants'/(name+'.py')
dst=root/rel.name
shutil.copyfile(src,dst)
for old,base in [('optimized','a189ec9'),('original','pr28504')]:
    ref=root/'reference'/(old+'.py')
    patch=root/(base+'-to-gate-r3.patch')
    patch.write_bytes(''.join(difflib.unified_diff(ref.read_text(encoding='utf8').splitlines(True),src.read_text(encoding='utf8').splitlines(True),fromfile='a/'+rel.as_posix(),tofile='b/'+rel.as_posix())).encode())
    with tempfile.TemporaryDirectory() as tmp:
        f=Path(tmp)/rel
        f.parent.mkdir(parents=True)
        shutil.copyfile(ref,f)
        subprocess.run(['git','-c','core.autocrlf=false','apply','--whitespace=error',str(patch)],cwd=tmp,check=True)
        assert f.read_bytes()==dst.read_bytes()
print('patches verified',hashlib.sha256(dst.read_bytes()).hexdigest())
subprocess.run([sys.executable,'-B',str(root/'check.py')],check=True)
