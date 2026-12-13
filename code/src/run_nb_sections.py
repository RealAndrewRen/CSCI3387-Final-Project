# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Executes the notebook sections added after the Milestone 3 feedback, each after a setup cell that recreates the
variables the notebook has at that point, so the merged notebook carries their outputs. merge_notebook.py takes the
cells from results/dev_work/<section>_nb_executed.ipynb.
  m3         the revised M3 (m3_cells.py with m3_nb_extra.py), after the shared preprocessing
  taskx1000  the evaluator on 1,000 requests (taskx1000_cells.py), after the app and Task X cells
usage: python run_nb_sections.py m3|taskx1000 ..."""
import os
import sys
import nbformat
from nbclient import NotebookClient
from dev_env import cells_of, HERE, WORK

SETUP = {
    'm3': '''
import sys
sys.path.insert(0, %(here)r)
from dev_env import load_env
globals().update(load_env())
from IPython.display import display
%%matplotlib inline''',
    'taskx1000': '''
import ast, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, %(here)r)
import exp_llm_baseline as E, pref_data
from dev_env import load_env
from pref_lab import make_split
from taskx import taskx_requests, taskx_ours, taskx_evaluate
from IPython.display import display
ra, app_bundle = E.load_app()
taskx_rules = E.load_rules()
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
pool_plus = pd.concat([R.assign(rating=R['rating'].astype(float)), pref_data.hummus_interactions(ns, R)], ignore_index=True)
S_app = make_split(data, 10, 11, 10, 60, pool_ratings=pool_plus)
recipe_text = pd.read_csv(E.foodcom_file('RAW_recipes.csv'), usecols=['id', 'ingredients']).set_index('id').reindex(
    app_bundle['recipe_ids'])
del ns, data, R, pool_plus''',
}


def section_cells(name):
    """The section's (kind, source) cells in notebook order."""
    if name == 'm3':
        m3, extra = cells_of('m3_cells.py'), cells_of('m3_nb_extra.py')
        return m3[:1] + extra[:2] + m3[1:] + extra[2:]
    return cells_of('%s_cells.py' % name)


def as_cells(pairs):
    return [nbformat.v4.new_markdown_cell(s) if k == 'markdown' else nbformat.v4.new_code_cell(s) for k, s in pairs]


def executed_path(name):
    return os.path.join(WORK, '%s_nb_executed.ipynb' % name)


if __name__ == '__main__':
    for name in sys.argv[1:]:
        nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(SETUP[name].strip() % {'here': HERE})]
                                      + as_cells(section_cells(name)))
        nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
        NotebookClient(nb, timeout=7200, kernel_name='python3', resources={'metadata': {'path': HERE}}).execute()
        nb.cells = nb.cells[1:]
        nbformat.write(nb, executed_path(name))
        for c in nb.cells:
            for o in c.get('outputs', []):
                if o.output_type == 'stream':
                    print(o.text[-1200:])
                elif o.output_type == 'error':
                    print('ERROR', o.ename, o.evalue)
                elif 'text/plain' in o.get('data', {}):
                    print(o['data']['text/plain'][:1500])
        print('wrote', executed_path(name), flush=True)
