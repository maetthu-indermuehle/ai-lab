"""Run from module-01 with uv run --locked python check_lab.py."""
from pathlib import Path
import csv, json, sys
import ipykernel, numpy, sklearn, pandas, matplotlib, threadpoolctl
from sklearn.model_selection import GroupShuffleSplit
base=Path(__file__).resolve().parent
for name in ['01-foundations.ipynb','07-public-text.ipynb','reports/classification.ipynb']:
    assert json.loads((base/name).read_text())['nbformat']==4
with (base/'data/issues.csv').open() as handle:
    rows=list(csv.DictReader(handle))
assert len(rows)==len(set(r['id'] for r in rows))==1000
groups=[r['thread'] for r in rows]
assert len(set(groups))==500
a,b=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=41).split(rows,groups=groups))
assert not set(numpy.array(groups)[a]) & set(numpy.array(groups)[b])
print(sys.executable)
print('scikit-learn', sklearn.__version__)
print('Ready: 3 notebooks, 1,000 reports, 500 threads and disjoint groups.')
