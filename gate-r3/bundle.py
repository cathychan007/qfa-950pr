from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parent
output = root / 'qfa-gate-round3.zip'
files = [
    'split_qkv_rmsnorm_mrope_mxfp8.py', 'a189ec9-to-gate-r3.patch',
    'pr28504-to-gate-r3.patch', 'gen.py', 'prepare.py', 'check.py',
    'replay.py', 'summary.py', 'bench.py', 'checks.py', 'retest.sh',
    'README.md', 'results.csv', 'final.csv', 'bundle.py',
]
for pattern in ['harness/**/*.py', 'reference/*.py', 'variants/*.py']:
    files.extend(sorted(f.relative_to(root).as_posix() for f in root.glob(pattern)))
for i in range(1, 11):
    files.extend(f'g3r{i:02d}-{tag}.zip' for tag in ['input', 'records'])
with ZipFile(output, 'w', ZIP_DEFLATED) as z:
    for name in files:
        z.write(root / name, name)
    z.writestr('SHA256SUMS', ''.join(
        hashlib.sha256((root / f).read_bytes()).hexdigest() + '  ' + f + '\n' for f in files))
with tempfile.TemporaryDirectory() as tmp, ZipFile(output) as z:
    assert z.testzip() is None
    z.extractall(tmp)
    for args in [['gen.py'], ['prepare.py', 'bounded'], ['summary.py']]:
        subprocess.run([sys.executable, '-B', *args], cwd=tmp, check=True)
    for name in files:
        assert (Path(tmp) / name).read_bytes() == z.read(name), name
print('Verified', output, output.stat().st_size, 'bytes')
