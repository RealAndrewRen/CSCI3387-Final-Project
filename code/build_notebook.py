# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Build GroupB_Milestone3.ipynb = Milestone 2 notebook (verbatim, outputs cleared) + Andrew's M4 and
recommender sections, then execute it top to bottom in an empty folder with empty model/data caches
(the path Colab takes), and save the executed notebook with its outputs.

usage: python build_notebook.py [--no-run]
"""
import os, sys, time, shutil, tempfile
import nbformat
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, 'src'))
from dev_env import cells_of

OUT = os.path.join(HERE, 'GroupB_Milestone3.ipynb')

nb = nbformat.read(os.path.join(HERE, 'reference', 'GroupB_Milestone2.ipynb'), as_version=4)
for c in nb.cells:
  if c.cell_type == 'code':
    c.outputs, c.execution_count = [], None
for f in ['m4_cells.py', 'xgb_cells.py', 'rec_cells.py', 'rec_eval_cells.py', 'data_cells.py', 'pref_cells.py', 'more_cells.py',
          'limits_cells.py', 'choice_cells.py', 'app_cells.py']:      # data_cells needs X_fit, which pref_cells drops
  for kind, src in cells_of(f):
    nb.cells.append(nbformat.v4.new_markdown_cell(src) if kind == 'markdown' else nbformat.v4.new_code_cell(src))
if nb.nbformat_minor < 5:            # the Milestone 2 file predates cell ids
  for c in nb.cells:
    c.pop('id', None)
nb.metadata['kernelspec'] = {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}
nb.metadata['accelerator'] = 'GPU'
nb.metadata['colab'] = {'provenance': [], 'gpuType': 'T4'}
nbformat.validate(nb)
if '--no-run' in sys.argv:
  nbformat.write(nb, OUT)
  print('wrote', OUT, len(nb.cells), 'cells (not run)')
else:
  # the executed notebook in place stays until the new run has finished: a stopped or failed run never replaces it
  print('built %d cells; running them (the current %s is replaced only when the run succeeds)' % (len(nb.cells), os.path.basename(OUT)))
  run_dir = tempfile.mkdtemp(prefix='m3_run_')
  os.environ['HF_HOME'] = os.path.join(run_dir, 'hf_cache')            # fresh caches: nothing pre-downloaded
  os.environ['KAGGLEHUB_CACHE'] = os.path.join(run_dir, 'kaggle_cache')
  os.environ['PYTHONWARNINGS'] = 'ignore'
  os.environ['RECIPE_APP_DIR'] = os.path.join(HERE, 'recipe_app_bundle')   # keep the saved app (models + ratings) here
  if sys.platform == 'win32':
    # Keep the system and the screen on while this process runs (released automatically when it exits). On a Modern
    # Standby laptop the screen turning off puts the machine in standby even with sleep set to "never", which froze
    # the kernel for hours and made a cell hit the timeout (2026-11-24).
    import ctypes
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED, ES_DISPLAY_REQUIRED = 0x80000000, 0x00000001, 0x00000002
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_DISPLAY_REQUIRED)
  t = time.time()
  client = NotebookClient(nb, timeout=7200, kernel_name='python3', resources={'metadata': {'path': run_dir}})
  try:
    client.execute()
  except BaseException:
    failed = OUT.replace('.ipynb', '_failed.ipynb')
    nbformat.write(nb, failed)
    print('the run stopped after %.1f min; partial notebook in %s; %s unchanged' % (
      (time.time() - t) / 60, os.path.basename(failed), os.path.basename(OUT)))
    raise
  if os.path.exists(OUT):
    shutil.copy(OUT, os.path.join(HERE, 'results', 'GroupB_Milestone3_prev_run.ipynb'))
  nbformat.write(nb, OUT)
  print('executed in %.1f min; wrote %s (the previous one is results/GroupB_Milestone3_prev_run.ipynb); run folder %s' % (
    (time.time() - t) / 60, os.path.basename(OUT), run_dir))
  shutil.rmtree(run_dir, ignore_errors=True)
