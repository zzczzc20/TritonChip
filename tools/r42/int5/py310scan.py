import ast, sys, re
names = r"tomllib|typing\.Self|\bSelf\b|StrEnum|batched|sumprod|datetime\.UTC|TaskGroup|ExceptionGroup|enum\.verify|typing\.override|\.walk\(|math\.cbrt|math\.exp2|operator\.call|file_digest|LiteralString|reveal_type|assert_never|\bNever\b|NotRequired|Required|TypeVarTuple|Unpack|dataclass_transform|add_note|sys\.monitoring|tarfile\.data_filter|math\.fma|copy\.replace|itertools\.pairwise|removeprefix|bit_count"
bad = 0
for path in sys.argv[1:]:
    src = open(path).read()
    try:
        tree = ast.parse(src, feature_version=(3, 10))
    except SyntaxError as e:
        print(path, 'SYNTAX(3.10):', e); bad += 1; continue
    for n in ast.walk(tree):
        if isinstance(n, ast.JoinedStr):
            seg = ast.get_source_segment(src, n) or ''
            q = seg[seg.index(next(c for c in seg if c in '\'"')):][:1] if any(c in seg for c in '\'"') else ''
            # nested same-quote reuse or backslash/comment inside a replacement field (legal only from 3.12)
            for v in n.values:
                if isinstance(v, ast.FormattedValue):
                    s = ast.get_source_segment(src, v.value) or ''
                    if (q and q in s) or '\\' in s or '#' in s or '\n' in s:
                        print(path, n.lineno, 'f-string field uses outer quote / backslash / newline:', s[:60]); bad += 1
    for i, line in enumerate(src.splitlines(), 1):
        if re.search(names, line) and not line.lstrip().startswith('#'):
            print(path, i, 'NAME', line.strip()[:110])
print('syntax/fstring problems:', bad)
