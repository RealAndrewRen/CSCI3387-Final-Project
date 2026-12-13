# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev-only harness: run the Milestone 2 notebook cells (shared preprocessing +
Armand's XGBoost) in-process so my experiments can reuse the same variables.

Usage from another script:
    from dev_env import load_env
    ns = load_env()          # dict with every variable the notebook defines
"""
import json, os, pickle, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NB = os.path.join(ROOT, 'reference', 'GroupB_Milestone2.ipynb')
CACHE = os.path.join(ROOT, 'results', 'dev_env_cache.pkl')
WORK = os.path.join(ROOT, 'results', 'dev_work')


def m2_cells():
  nb = json.load(open(NB, encoding='utf-8'))
  return [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']


def _picklable(v):
  if isinstance(v, (types.ModuleType, types.FunctionType, type)):
    return False
  try:
    pickle.dumps(v)
    return True
  except Exception:
    return False


def load_env(rebuild=False):
  cells = m2_cells()
  os.makedirs(WORK, exist_ok=True)
  cwd = os.getcwd()
  os.chdir(WORK)
  try:
    if os.path.exists(CACHE) and not rebuild:
      ns = pickle.load(open(CACHE, 'rb'))
      # re-create functions/imports by re-running only definition lines cheaply
      exec('import os, json, ast\nimport numpy as np\nimport pandas as pd\nfrom scipy import sparse\n'
           'from sklearn.preprocessing import MultiLabelBinarizer, normalize\n', ns)
      for src in cells:
        if 'def ' in src:
          # keep only the def blocks (cells 5, 9, 11) - exec the function definitions
          lines, keep = src.split('\n'), []
          inside = False
          for ln in lines:
            if ln.startswith('def '):
              inside = True
            elif inside and ln and not ln.startswith((' ', '\t')):
              inside = False
            if inside or ln.startswith(('import', 'from')):
              keep.append(ln)
          exec('\n'.join(keep), ns)
      return ns
    ns = {'__name__': '__main__'}
    for i, src in enumerate(cells):
      t = time.time()
      exec(src, ns)
      print(f'[dev_env] cell {i} done in {time.time() - t:.1f}s', flush=True)
    keep = {k: v for k, v in ns.items() if not k.startswith('__') and _picklable(v)}
    pickle.dump(keep, open(CACHE, 'wb'), protocol=pickle.HIGHEST_PROTOCOL)
    return ns
  finally:
    os.chdir(cwd)


if __name__ == '__main__':
  ns = load_env(rebuild='--rebuild' in sys.argv)
  print(sorted(k for k in ns if not k.startswith('_'))[:200])


def cells_of(py_file):
  """Split a '# %%' cell file into (kind, source) pairs."""
  text = open(os.path.join(HERE, py_file), encoding='utf-8').read()
  out = []
  for chunk in text.split('# %%')[1:]:
    if chunk.startswith(' include '):      # "# %% include pref_lab.py" = that whole file as one code cell
      fname = chunk.split()[1]
      out.append(('code', open(os.path.join(HERE, fname), encoding='utf-8').read().strip('\n')))
      continue
    if chunk.startswith(' writefile '):    # "# %% writefile recipe_app.py" = a cell that writes that file to disk
      fname = chunk.split()[1]
      out.append(('code', '%%writefile ' + fname + '\n' + open(os.path.join(HERE, fname), encoding='utf-8').read().strip('\n') + '\n'))
      continue
    if chunk.startswith(' [markdown]'):
      body = chunk[len(' [markdown]'):].strip('\n')
      out.append(('markdown', '\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.split('\n'))))
    else:
      out.append(('code', chunk.strip('\n')))
  return out


def exec_cell(src, ns):
  """exec one notebook cell; a '%%writefile name' cell writes its body to name in the current folder instead."""
  if src.startswith('%%writefile '):
    first, body = src.split('\n', 1)
    open(first.split()[1], 'w', encoding='utf-8').write(body)
    if os.getcwd() not in sys.path:
      sys.path.insert(0, os.getcwd())
    return
  exec(src, ns)


def run_cells(ns, py_file, upto=None, verbose=True):
  code = [s for k, s in cells_of(py_file) if k == 'code']
  for i, src in enumerate(code[:upto]):
    t = time.time()
    exec(src, ns)
    if verbose:
      print(f'[{py_file} cell {i}] {time.time() - t:.1f}s', flush=True)
