"""Average two (or more) teacher files: python mix_teacher.py OUT_TRAIN_PATH IN_TRAIN_PATH1 IN_TRAIN_PATH2 [...] (valid files = 'train_' -> 'valid_')."""
import sys, numpy as np
out, ins = sys.argv[1], sys.argv[2:]
for tag in ('train_', 'valid_'):
    srcs = [np.load(p.replace('train_', tag), mmap_mode='r') for p in ins]
    o = np.lib.format.open_memmap(out.replace('train_', tag), mode='w+', dtype=np.float16, shape=srcs[0].shape)
    for i in range(0, len(o), 256):
        o[i:i + 256] = (sum(s[i:i + 256].astype(np.float32) for s in srcs) / len(srcs)).astype(np.float16)
    o.flush(); print(tag, o.shape, flush=True)
