# Builds ref.inc: the scalar reference (EeFpuModel and the VU flag updates)
# taken verbatim from the emulator's own sources, for test.cpp.
import re, sys
root = sys.argv[1]
def load(path):
    return open(root + path, encoding='utf-8').read().replace(chr(13), '')
def func(src, name):
    lines = src.split('\n')
    for i, l in enumerate(lines):
        if re.match(r'^(static |EEFPU_MODEL_CALL |__ri |__fi )*[\w:<> ]+\b' + re.escape(name) + r'\s*\(', l) and not l.rstrip().endswith(';'):
            depth = 0; out = []; started = False
            for l2 in lines[i:]:
                out.append(l2)
                depth += l2.count('{') - l2.count('}')
                if '{' in l2: started = True
                if started and depth == 0:
                    return '\n'.join(out)
    raise SystemExit('missing ' + name)
fpu = load('/pcsx2/FPU.cpp')
vuf = load('/pcsx2/VUflags.cpp')
vuo = load('/pcsx2/VUops.cpp')
out = ['namespace COP1 {']
for l in fpu.split('\n'):
    if l.startswith('static constexpr double kEe'):
        out.append(l)
for n in ['floatToBits', 'eeToDouble', 'eeRoundsOutOfRange', 'eeRoundToSingle', 'fpuGuardMask',
          'eeGuardedSum', 'eeBoothWindow', 'eeBoothPartial', 'eeBoothCorrection', 'eeCarrySaveAdd',
          'eeMulArray', 'eeMulOneUlpLow', 'eeMulRound']:
    out.append(func(fpu, n))
out.append('}')
model = fpu[fpu.index('namespace EeFpuModel\n{'):]
out.append('namespace EeFpuModel {')
out.append('using namespace COP1;')
for n in ['MakeResult', 'AddSub', 'Mul', 'MulAccumulate']:
    out.append(func(model, n))
out.append('}')
for n in ['VU_MAC_UPDATE', 'VU_STAT_UPDATE']:
    out.append(func(vuf, n).replace('VURegs * VU', 'MockVU* VU').replace('VURegs* VU', 'MockVU* VU'))
out.append(func(vuo, 'vuProductSticky'))
open(sys.argv[2], 'w').write('\n'.join(out) + '\n')
