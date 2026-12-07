#!/usr/bin/env python3
"""prov.py FILE.tnca [KEY...] : provenance entries of a compiled kernel container (schedule estimate, value-numbering merges, ...)."""
import json, struct, sys
b = open(sys.argv[1], 'rb').read()
n = struct.unpack('<I', b[12:16])[0]
d = json.loads(b[16:16 + n])
def walk(o, path=''):
    if isinstance(o, dict):
        for k, v in o.items():
            yield from walk(v, path + '/' + k)
    else:
        yield path, o
keys = sys.argv[2:]
for p, v in walk(d):
    if not keys or any(k in p for k in keys):
        print(p, json.dumps(v)[:200])
