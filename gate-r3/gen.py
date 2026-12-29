"""Generate independent QFA gate candidates from the frozen baseline."""
from pathlib import Path
import sys
root=Path(__file__).resolve().parent
src=root/'reference'
out=root/'variants'
out.mkdir(exist_ok=True)
base=(src/'optimized.py').read_text(encoding='utf8')
direct=base[base.index('@tla.jit\ndef _gate_direct_kernel'):base.index('@tla.jit\ndef _tla_qfa_sigmoid_mul_optimized_kernel')]
normal=base[base.index('@tla.jit\ndef _tla_qfa_sigmoid_mul_optimized_kernel'):base.index('def _valid_packet')]
start=base.index('    single = size <= cores * 8192')
tail=base[start:base.index('def apply_qfa_output_gate')]
def write(name,new):
    compile(new,name,'exec')
    (out/(name+'.py')).write_bytes(new.encode('utf8'))
def build(name,kernel,launch,body=normal):
    s=base.replace(direct+normal,direct+kernel+body).replace(tail,launch+tail)
    write(name,s)

def simple(unroll=4,partial=False,rev=False):
    k=direct.replace('_gate_direct_kernel','_gate_linear_kernel')
    i=k.index('            for j in')
    j=k.index('        tla.sync.set_flag(PIPE.V, PIPE.MTE3',i)
    math=k[k.index('                x =',i):j]
    loop='live' if partial else 'BLOCK'
    k=k[:i]+f"""            for i in tla.range({loop} // {64*unroll}):
                for j in tl.static_range({unroll}):
                    offset = i * {64*unroll} + j * 64
"""+''.join('    '+l for l in math.splitlines(keepends=True))+k[j:]
    if partial:
        k=k.replace('OUT, BLOCK:', 'OUT, size, BLOCK:').replace('start = tla.program_id(0) * BLOCK','start = tla.program_id(0) * BLOCK\n        live = tla.minimum(BLOCK, size - start)')
        for a,b in [('X','xb'),('G','gb')]:
            k=k.replace(f'tla.view({a} + start, (BLOCK,)), {b}',f'tla.view({a} + start, (live,)), tla.subview({b}, (0,), (live,))')
        k=k.replace('ob, tla.view(OUT + start, (BLOCK,))','tla.subview(ob, (0,), (live,)), tla.view(OUT + start, (live,))')
    return k
exact="""    if size <= cores * 8192:
        per_core = (size + cores - 1) // cores
        tile = max(256, 1 << (per_core - 1).bit_length())
        if size % tile == 0:
            _gate_linear_kernel[(size // tile,)](x, gate, out, tile)
            return out
"""
balance="""    if size <= cores * 12288:
        tile = ((size + cores * 256 - 1) // (cores * 256)) * 256
        _gate_linear_kernel[((size + tile - 1) // tile,)](x, gate, out, size, tile)
        return out
"""
build('fixed',simple(),exact)
build('evenly',simple(partial=True),balance)
def unrolled(n):
    return normal.replace('live // 256',f'live // {64*n}').replace('tl.static_range(4)',f'tl.static_range({n})').replace('i * 256 + j',f'i * {64*n} + j').replace('_tla_qfa_sigmoid_mul_optimized_kernel',f'_gate_unroll{n}_kernel')
def extend(n):
    return f"""    if size > cores * 8192 and size % {64*n} == 0:
        _gate_unroll{n}_kernel[(cores,)](x, gate, out, size, block, cores, False)
        return out
"""
for num in [8,16]:
    build('wide'+str(num),unrolled(num),extend(num))
# Compare a static trip count with loop unrolling on exactly divisible single waves.
choose="""    if size <= cores * 8192:
        per_core = (size + cores - 1) // cores
        tile = max(1024, 1 << (per_core - 1).bit_length())
        if size % tile == 0:
            _gate_direct_kernel[(size // tile,)](x, gate, out, tile)
            return out
"""
build('expanded','',choose)
build('linear8',simple(8),exact.replace('max(256,','max(1024,'))
def specialize(k):
    return k.replace('size, BLOCK:', 'tiles, BLOCK:').replace('tla.cdiv(size, BLOCK)','tiles').replace('            live = tla.minimum(size - start, BLOCK)\n','').replace('live','BLOCK')
def pairwise(k):
    first=k.index('                    for j in tl.static_range(4):')
    last=k.index('            if not SINGLE:',first)
    return k[:first]+"""                    for j in tl.static_range(2):
                        offset = i * 256 + j * 128
                        g0 = simd.vextf(simd.vlds(gb[bank, offset], dist="UNPK_B16"), tl.float32)
                        g1 = simd.vextf(simd.vlds(gb[bank, offset + 64], dist="UNPK_B16"), tl.float32)
                        s0 = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g0), 1.0))
                        s1 = simd.vdiv(one, simd.vadds(simd.vexpdif(zero, g1), 1.0))
                        w, unused = simd.vdintlv(simd.vcvt(s0, tl.bfloat16), simd.vcvt(s1, tl.bfloat16))
                        x = simd.vlds(xb[bank, offset])
                        simd.vsts(ob[bank, offset], simd.vmul(x, w))
"""+k[last:]
def whole(name,body):
    code=body.replace('_tla_qfa_sigmoid_mul_optimized_kernel', '_gate_'+name+'_kernel')
    build(name,code,f"""    if size > cores * 8192 and size % block == 0:
        _gate_{name}_kernel[(cores,)](x, gate, out, size // block, block, cores, False)
        return out
""")
whole("dense",specialize(normal))
whole("pair",specialize(pairwise(normal)))
def pairdirect(k):
    i=k.index('            for j in tl.static_range(BLOCK // 64):')
    j=k.index('        tla.sync.set_flag(PIPE.V, PIPE.MTE3',i)
    paired=pairwise(normal)
    body=paired[paired.index('                        g0 ='):paired.index('            if not SINGLE:',paired.index('                        g0 ='))]
    body=''.join(line[8:] for line in body.replace('[bank, offset','[offset').splitlines(keepends=True))
    return k[:i]+"""            for j in tl.static_range(BLOCK // 128):
                offset = j * 128
"""+body+k[j:]
for n in [1024,2048]:
    src=base.replace(direct,pairdirect(direct)).replace('if size <= cores * 1024:', 'if size <= cores * 2048:')
    src=src.replace('if size % 1024 == 0:\n            tile = 1024',f'''if size % {n} == 0:
            tile = {n}
        if size > cores * 1024:
            tile = 2048''')
    write("tiny"+str(n),src)
for n in [4096,6144,12288]:
    write("tile"+str(n),base.replace('    single = size <= cores * 8192',f'''    if size > cores * 8192:
        block = {n}
    single = size <= cores * 8192'''))
write('waves',base.replace('    single = size <= cores * 8192','''    if size > cores * 8192:
        waves = (size + cores * block - 1) // (cores * block)
        units = cores * waves * 256
        block = ((size + units - 1) // units) * 256
    single = size <= cores * 8192'''))
def smblock(name,method,tile):
    src=base.replace(direct,method.replace('_gate_linear_kernel','_gate_direct_kernel'))
    src=src.replace('if size % 1024 == 0:\n            tile = 1024',f'if size % {tile} == 0:\n            tile = {tile}')
    write(name,src)
smblock("single2",direct,2048)
smblock("loop2",simple(),2048)
smblock("loop4",simple(),4096)
smblock("loop1",simple(),1024)
def newversion(name,small='default',middle='dense',special=False):
    # For exact medium tiles avoid computing dynamic live bounds on every iteration.
    k=normal.replace('SINGLE: tl.constexpr):','SINGLE: tl.constexpr, FULL: tl.constexpr):')
    k=k.replace('live = tla.minimum(size - start, BLOCK)', 'live = BLOCK if FULL else tla.minimum(size - start, BLOCK)')
    branch="""    # At two to four 8192-element waves, smaller tiles reduce tail imbalance.
    if cores * 8192 < size <= cores * 32768:
        block = 4096
"""
    if middle=='waves':
        branch="""    # Round the work per core to a SIMD iteration and spread the last wave.
    if cores * 8192 < size <= cores * 32768:
        waves = (size + cores * 8192 - 1) // (cores * 8192)
        span = cores * waves * 256
        block = ((size + span - 1) // span) * 256
"""
    newtail=tail.replace('    _tla_qfa_sigmoid_mul_optimized_kernel[(cores,)](x, gate, out, size, block, cores, single)', '''    full = not single and size <= cores * 32768 and size % block == 0
    _tla_qfa_sigmoid_mul_optimized_kernel[(cores,)](x, gate, out, size, block, cores, single, full)''')
    src=base.replace(normal,k).replace(tail,branch+newtail)
    if special:
        src=src.replace(direct,direct+simple(8)).replace('    full = not single', '''        # A partially occupied wave can use the exact number of tiles.
        if block >= 2048 and size % block == 0 and size // block <= cores * 2 // 3:
            _gate_linear_kernel[(size // block,)](x, gate, out, block)
            return out
    full = not single''')
    if small=='pair':
        src=src.replace(direct,pairdirect(direct)).replace('if size % 1024 == 0:', '''if size > cores * 256 and size % 2048 == 0:
            tile = 2048
        elif size % 1024 == 0:''')
    write(name,src)
newversion("fast","pair","dense",True)
newversion("stable","default","waves",False)
# Keep the previous tiny path. Use fixed loops for lightly occupied single waves
# and 4096-element double buffering in the short multi-wave region only.
newversion('selected',special=True)

# Avoid the eighth 4096-element pass when the original four blocks per
# core already distribute the work evenly.
final_src = (out/'selected.py').read_text(encoding='utf8')
final_src = final_src.replace('    # At two to four 8192-element waves, smaller tiles reduce tail imbalance.\n    if cores * 8192 < size <= cores * 32768:', '''    # Use up to seven 4096-element tiles per core. Beyond that, the
    # original 8192-element tile covers the same work in four passes.
    short_multi = cores * 8192 < size <= cores * (7 * 4096)
    if short_multi:''').replace('not single and size <= cores * 32768 and', 'short_multi and')
write('bounded', final_src)
