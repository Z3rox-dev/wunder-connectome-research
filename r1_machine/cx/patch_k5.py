"""wlob5_c.c: make the AVX-512 VNNI path numerically IDENTICAL to the AVX2 path (as in wlob4_c.c).
The v5 kernel re-quantised the layer-norm inputs to 8 bits (zero point 128) only when the CPU has VNNI: predictions then differ from the AVX2 path
(max 0.015 on the 300 self-test rows), the self-test reference (made on an AVX2 build machine) is missed, and solution.py raises 'C kernel self-test failed' on a VNNI CPU.
usage: python patch_k5.py IN.c OUT.c"""
import sys, re
src = open(sys.argv[1]).read()
a = src.index('        /* On VNNI, upgrade LN-input layers from 6-bit (zp=64) to full 8-bit'); b = src.index('        q8_u8_dot_vnni(q, b, y, rows, sx8, 7);', a); e = src.index('        return;', b)
new = ('        /* fb 11-13: same 7-bit activations (zero point 64) as the AVX2 path -> bit-identical int32 dot products on every CPU\n'
       '           (the 8-bit upgrade made a VNNI CPU miss the self-test reference built on an AVX2 machine: "C kernel self-test failed") */\n'
       '        q8_u8_dot_vnni(q, b, y, rows, sx, 6);\n')
out = src[:a] + new + src[e:]
assert out.count('q8_u8_dot_vnni(q, b, y, rows, sx, 6);') == 1 and 'sx8' not in out
open(sys.argv[2], 'w').write(out); print('patched', len(src), '->', len(out))
