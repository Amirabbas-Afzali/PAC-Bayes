"""Structural sanity check for report.tex (no LaTeX toolchain available here)."""
import re

import sys
s = open(sys.argv[1] if len(sys.argv)>1 else 'report.tex', encoding='utf-8').read()

envs = {}
for m in re.finditer(r'\\(begin|end)\{([^}]+)\}', s):
    envs.setdefault(m.group(2), [0, 0])[0 if m.group(1) == 'begin' else 1] += 1
bad = [(k, v) for k, v in envs.items() if v[0] != v[1]]
print('unbalanced environments:', bad if bad else 'none')

print('braces: { %d   } %d   -> %s' % (
    s.count('{'), s.count('}'),
    'ok' if s.count('{') == s.count('}') else 'MISMATCH'))

# strip escaped dollars before counting math delimiters
print('math $ balanced:', s.replace(r'\$', '').count('$') % 2 == 0)

labels = set(re.findall(r'\\label\{([^}]+)\}', s))
refs = set(re.findall(r'\\(?:eqref|autoref|ref)\{([^}]+)\}', s))
cites = set()
for cs in re.findall(r'\\cite[a-z]*\{([^}]+)\}', s):
    cites.update(c.strip() for c in cs.split(','))
bibs = set(re.findall(r'\\bibitem\[[^\]]*\]\{([^}]+)\}', s))

print('undefined refs :', sorted(refs - labels) or 'none')
print('unused labels  :', sorted(labels - refs) or 'none')
print('undefined cites:', sorted(cites - bibs) or 'none')
print('uncited bibs   :', sorted(bibs - cites) or 'none')

figs = sorted(set(re.findall(r'\\includegraphics\[[^\]]*\]\{([^}]+)\}', s)))
import os
SRC = ['../experiments/results', '../heterogeneous/results']
disk = {f: d for d in SRC if os.path.isdir(d)
        for f in os.listdir(d) if f.endswith('.png')}
print('figures (%d):' % len(figs))
for f in figs:
    print('    %-8s %-34s %s' % ('OK' if f in disk else 'MISSING', f,
                                 disk.get(f, '<-- not found on disk')))
unused = sorted(set(disk) - set(figs))
if unused:
    print('  on disk but unused by the report:')
    for f in unused:
        print('     ', f)

# tabular column-count check
for m in re.finditer(r'\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}', s, re.S):
    ncol = len(re.findall(r'[lcr]', m.group(1)))
    for line in m.group(2).split(r'\\'):
        line = re.sub(r'\\(toprule|midrule|bottomrule)', '', line).strip()
        if not line:
            continue
        got = line.count('&') + 1
        if got != ncol:
            print('  COLUMN MISMATCH (want %d got %d): %s' % (ncol, got, line[:70]))
print('tabular column check done')
