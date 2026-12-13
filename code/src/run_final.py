# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Final check before submission: run GroupB_Milestone3_merged.ipynb top to bottom the way Colab would (an empty
folder, empty model and data caches, no saved app), log each cell's time and the kernel's memory, and save the
executed notebook as GroupB_Milestone3_final.ipynb. Colab's free tier has about 12.7 GB of RAM, so the peak memory
of the kernel and its child processes is recorded.
usage: python run_final.py"""
import json, os, sys, tempfile, threading, time, shutil
import nbformat, psutil
from nbclient import NotebookClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, 'GroupB_Milestone3_merged.ipynb')
OUT = os.path.join(ROOT, 'GroupB_Milestone3_final.ipynb')
WORK = os.path.join(ROOT, 'results', 'dev_work')
LOG = open(os.path.join(WORK, 'final_run.log'), 'a', encoding='utf-8', buffering=1)
T0 = time.time()
peak = {'gb': 0.0, 'cell': None}
current = {'cell': None}


def log(msg):
    LOG.write('[%6.1f min] %s\n' % ((time.time() - T0) / 60, msg))


def tree_gb():
    """resident memory of everything this process started (the kernel and its children), in GB"""
    tot = 0
    for p in psutil.Process().children(recursive=True):
        try:
            tot += p.memory_info().rss
        except psutil.Error:
            pass
    return tot / 1e9


def watch():
    while True:
        g = tree_gb()
        if g > peak['gb']:
            peak['gb'], peak['cell'] = g, current['cell']
        time.sleep(2)


nb = nbformat.read(SRC, as_version=4)
for c in nb.cells:
    if c.cell_type == 'code':
        c.outputs, c.execution_count = [], None
run_dir = tempfile.mkdtemp(prefix='final_run_')
os.environ['HF_HOME'] = os.path.join(run_dir, 'hf_cache')
os.environ['KAGGLEHUB_CACHE'] = os.path.join(run_dir, 'kaggle_cache')
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ.pop('RECIPE_APP_DIR', None)       # as on Colab: the app is saved inside the run folder
if sys.platform == 'win32':                  # keep the laptop and screen on while this runs
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)

starts = {}


def on_start(cell, cell_index):
    current['cell'] = cell_index
    starts[cell_index] = time.time()


def on_done(cell, cell_index, execute_reply):
    dt = time.time() - starts.get(cell_index, time.time())
    head = (cell.source.strip().splitlines() or [''])[0][:70]
    log('cell %3d done in %6.1f s | memory now %.1f GB, peak %.1f GB (cell %s) | %s' % (
        cell_index, dt, tree_gb(), peak['gb'], peak['cell'], head))


client = NotebookClient(nb, timeout=4 * 3600, kernel_name='python3', resources={'metadata': {'path': run_dir}},
                        on_cell_start=on_start, on_cell_executed=on_done)
threading.Thread(target=watch, daemon=True).start()
log('start: %d cells, run folder %s' % (len(nb.cells), run_dir))
try:
    client.execute()
except BaseException as e:
    nbformat.write(nb, os.path.join(WORK, 'GroupB_Milestone3_final_failed.ipynb'))
    log('FAILED at cell %s: %s: %s' % (current['cell'], type(e).__name__, str(e)[-1500:]))
    log('peak memory %.1f GB at cell %s' % (peak['gb'], peak['cell']))
    raise
nbformat.write(nb, OUT)
cells = [(i, c.get('metadata', {}).get('execution', {})) for i, c in enumerate(nb.cells)]
json.dump({'minutes': (time.time() - T0) / 60, 'peak_gb': peak['gb'], 'peak_cell': peak['cell']},
          open(os.path.join(WORK, 'final_run_summary.json'), 'w'), indent=1)
log('DONE in %.1f min; peak memory %.1f GB at cell %s; wrote %s' % (
    (time.time() - T0) / 60, peak['gb'], peak['cell'], os.path.basename(OUT)))
shutil.rmtree(run_dir, ignore_errors=True)
