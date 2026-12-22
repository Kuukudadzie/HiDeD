"""Fig. 2 of the ICCS paper: critical-difference diagrams with the ICCS names HiDeD, L-only and xi-only (Python 3.8+).

Run from this folder:  python make_fig2_cd.py  [output.pdf]      (default: ../figures/fig_cd.pdf)

It re-runs make_tables_v5.py into a temporary folder with one change only: in the CD diagram the labels
LHRD-Dep, LHRD and Chatterjee-only read HiDeD, L-only and xi-only. The mean ranks and the Nemenyi critical
difference are computed from the raw stream results, not typed in. The script stops if any of the 436
numbers differs from reference/numbers_v5.tex.
"""
import re
import runpy
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
dst = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE.parent / 'figures' / 'fig_cd.pdf'
text = (HERE / 'make_tables_v5.py').read_text()
old = "'%s (%.2f)' % (m.replace(XI, 'xi-only'), r)"
assert text.count(old) == 1, 'make_tables_v5.py has changed; update this script'
text = text.replace(old, "'%s (%.2f)' % ({DEP: 'HiDeD', 'LHRD': 'L-only', XI: r'$\\xi$-only'}.get(m, m), r)")
tmp = HERE / '_fig2_cd_run.py'
tmp.write_text(text)
out = Path(tempfile.mkdtemp(prefix='fig2_cd_'))
argv = sys.argv
try:
    sys.argv = [str(tmp), str(out)]
    runpy.run_path(str(tmp), run_name='__main__')
finally:
    sys.argv = argv
    tmp.unlink()
pat = r'\\newcommand\{\\n(\w+)\}\{(.*)\}'
new = dict(re.findall(pat, (out / 'numbers_v5.tex').read_text()))
ref = dict(re.findall(pat, (HERE / 'reference' / 'numbers_v5.tex').read_text()))
if new != ref:
    sys.exit('STOP: numbers differ from reference/numbers_v5.tex')
dst.parent.mkdir(parents=True, exist_ok=True)
shutil.copy(str(out / 'figures' / 'fig_cd.pdf'), str(dst))
shutil.rmtree(str(out), ignore_errors=True)
print('all %d numbers unchanged; wrote %s' % (len(ref), dst))
