"""Rebuild the exact command line of a competition training run from the `Namespace(...)` line printed at the top of
its original log, so that every hyper-parameter is taken verbatim from the run that produced the shipped model.
Only file locations are remapped (teacher, init checkpoint, subset, output dir), via --set key=value.

usage: ns2cmd.py ORIGINAL_LOG SCRIPT [--set key=value ...] [--drop key ...]
prints the argument list (one shell-quoted string) for SCRIPT."""
import argparse
import ast
import re
import shlex
import sys

ap = argparse.ArgumentParser()
ap.add_argument('log'); ap.add_argument('script')
ap.add_argument('--set', action='append', default=[]); ap.add_argument('--drop', action='append', default=[])
a = ap.parse_args()

line = next(l for l in open(a.log, errors='replace') if 'Namespace(' in l)
body = line[line.index('Namespace(') + len('Namespace('):]
# cut at the matching closing parenthesis
depth, end = 1, None
for i, ch in enumerate(body):
    if ch == '(':
        depth += 1
    elif ch == ')':
        depth -= 1
        if depth == 0:
            end = i; break
ns = ast.literal_eval('{' + re.sub(r'(?:(?<=^)|(?<=, ))(\w+)=', r"'\1': ", body[:end]) + '}')

src = open(a.script).read()
opts = {}
for m in re.finditer(r"add_argument\(\s*'--(\w+)'([^)]*)", src):
    opts[m.group(1)] = 'store_true' in m.group(2) or 'store_false' in m.group(2)
for kv in a.set:
    k, v = kv.split('=', 1); ns[k] = v
for k in a.drop:
    ns.pop(k, None)
args = []
for k, v in ns.items():
    if k not in opts:
        sys.exit(f'option --{k} from the log is not accepted by {a.script}')
    if opts[k]:
        if v: args.append(f'--{k}')
        continue
    args += [f'--{k}', str(v)]
print(' '.join(shlex.quote(x) for x in args))
