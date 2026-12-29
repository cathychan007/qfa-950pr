"""Rebuild final.csv and compare matched kernel durations for the final source."""
import csv
import json
from statistics import geometric_mean
from zipfile import ZipFile

import replay

ROOT = replay.root
RUN = 'g3r10'
TOKENS = {1, 7, 17, 128, 192, 256, 512, 1024, 2048, 4096, 6656, 12800, 16384, 32768}


def path(size, cores=56):
    if cores * 8192 < size <= cores * 7 * 4096:
        return '4096-full' if size % 4096 == 0 else '4096-tail'
    if cores * 1024 < size <= cores * 8192:
        per_core = (size + cores - 1) // cores
        block = 1 << (per_core - 1).bit_length()
        if size % block == 0 and size // block <= cores * 2 // 3:
            return 'linear'
    return 'previous'


def compare(label, rows):
    ratios = [geometric_mean(float(r[k]) for r in rows)
              for k in ['vs_triton', 'vs_previous']]
    print(label, len(rows), *(round(x, 5) for x in ratios),
          'faster vs previous:', sum(float(r['vs_previous']) > 1 for r in rows),
          '2x vs Triton:', sum(float(r['vs_triton']) >= 2 for r in rows))


def main():
    replay.main()
    with ZipFile(ROOT / (RUN + '-input.zip')) as src, ZipFile(ROOT / (RUN + '-records.zip')) as trace:
        assert src.read('sources/bounded.py') == (ROOT / 'split_qkv_rmsnorm_mrope_mxfp8.py').read_bytes()
        for file in ['bench.py', 'checks.py']:
            assert src.read(file) == (ROOT / file).read_bytes()
        checks = json.loads(trace.read('gate_checks.json'))
        assert len(checks) == 52 and len({(c['n'], c['h']) for c in checks}) == len(checks)
        print('checks:', len(checks), 'BF16 differences vs Triton:',
              sum(c['mismatches_vs_triton'] for c in checks))
        print('device:', json.loads(trace.read('setup.json'))['soc'])
    with (ROOT / 'results.csv').open(newline='') as f:
        rows = [r for r in csv.DictReader(f) if r['run'] == RUN]
    for r in rows:
        assert r['variant'] == 'bounded' and int(r['samples']) == 96
        n, h = int(r['tokens']), int(r['hq'])
        r['tp'] = {8: 'TP2', 16: 'TP1'}[h]
        r['suite'] = 'report' if n in TOKENS else 'extra'
        r['path'] = path(n * h * 256)
    standard = [r for r in rows if r['suite'] == 'report']
    assert len(rows) == 44 and len(standard) == 28
    assert {(int(r['tokens']), int(r['hq'])) for r in standard} == {(n, h) for n in TOKENS for h in (8, 16)}
    with (ROOT / 'final.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['suite', 'tp', 'path'] + list(rows[0])[:-3])
        writer.writeheader()
        writer.writerows(rows)
    for label, group in [('report', standard), ('all', rows)]:
        compare(label, group)
        for tp in ['TP2', 'TP1']:
            compare(tp, [r for r in group if r['tp'] == tp])
        compare('changed', [r for r in group if r['path'] != 'previous'])
        compare('unchanged', [r for r in group if r['path'] == 'previous'])


if __name__ == '__main__':
    main()
