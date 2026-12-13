# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Re-run only the notebook's Reddit test cell (after its kitchen-only tie-break was fixed) against the app bundle that
the full rebuild saved, and put the new source and outputs into GroupB_Milestone3.ipynb. The cell depends only on the
bundle (which holds the dish model), the embedded Reddit data and recipe_app.py, so its result is what the full run
would give. usage: python refresh_reddit_cell.py"""
import os, sys
import nbformat
from nbclient import NotebookClient
from dev_env import cells_of

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, 'GroupB_Milestone3.ipynb')
code = [s for k, s in cells_of('app_cells.py') if k == 'code']
data_cell = next(s for s in code if 'REDDIT_B64 =' in s[:400])
dish_cell = next(s for s in code if s.startswith('# the dish model'))
eval_cell = next(s for s in code if s.startswith('# Reddit test posts'))
setup = ('import os, sys, re, json, collections\nimport numpy as np, pandas as pd\n'
         'sys.path.insert(0, %r)\nimport recipe_app as ra, joblib\n'
         'app_bundle = joblib.load(os.path.join(%r, ra.BUNDLE_FILE))\n'
         "app_bundle['match_cache'], app_bundle['extra_cache'] = {}, {}\nra._start_learning(app_bundle, None)\n"
         "recipe_name = app_bundle['recipe_name']\n" % (os.path.join(ROOT, 'recipe_app_bundle'), os.path.join(ROOT, 'recipe_app_bundle')))
mini = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(s) for s in (setup, data_cell, dish_cell, eval_cell)])
mini.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
NotebookClient(mini, timeout=3600, kernel_name='python3', resources={'metadata': {'path': HERE}}).execute()
new = mini.cells[-1]

nb = nbformat.read(NB, as_version=4)
idx = [i for i, c in enumerate(nb.cells) if c.cell_type == 'code' and c.source.startswith('# Reddit test posts')]
assert len(idx) == 1
old = nb.cells[idx[0]]
old.source, old.outputs = eval_cell, new.outputs
nbformat.write(nb, NB)
print('replaced cell %d; output:' % idx[0])
for o in new.outputs:
    print(o.get('text', '') or o.get('data', {}).get('text/plain', ''))
