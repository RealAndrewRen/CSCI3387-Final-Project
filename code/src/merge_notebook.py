# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Builds GroupB_Milestone3_merged.ipynb from the team's final notebook and Andrew's current cells.

Order (the team's, from reference/GroupB_Milestone3_team_final.ipynb):
  how-to-run intro | team: data, baselines B1-B4, M1, M2, M3 (Milestone 3 network)
  | Andrew: M4 and its numbers variant | team: model comparison, quantity-aware evaluator
  | the improved M3 (run_nb_sections.py 'm3') | Andrew: improved XGBoost onward, with the 1,000-request evaluator
The team notebook ends with older copies of Andrew's cells; they are dropped, since Andrew's current cells replace them."""
import json
import re
import sys
import nbformat
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'reference' / 'GroupB_Milestone3_team_final.ipynb'
OWN, OUT, FIRST = ROOT / 'GroupB_Milestone3.ipynb', ROOT / 'GroupB_Milestone3_merged.ipynb', 26
# Milestone 3 feedback: no personal names in the deliverables
RENAME = [(r'\s*\((Andrew|Armand|Ethan)\)', ''), (r'\((Andrew|Armand|Ethan); ', '('),
          (r"Armand's split", 'the shared split'), (r"Armand's XGBoost", 'the M2 XGBoost'),
          (r"Armand's like model", 'the M2 like model'), (r'^#Task X:Evaluator', '# Task X: Evaluator')]

team = nbformat.read(TEAM, as_version=4)
own = nbformat.read(OWN, as_version=4)
sys.path.insert(0, str(Path(__file__).parent))
from run_nb_sections import section_cells, as_cells, executed_path


def section(name):
  """The added section's cells, with outputs if run_nb_sections.py has run it."""
  path = Path(executed_path(name))
  if path.exists():
    return nbformat.read(path, as_version=4).cells
  print('note: %s cells have no outputs (run run_nb_sections.py %s first)' % (name, name))
  return as_cells(section_cells(name))


def at(cells, start, i0=0):
  """Index of the first markdown cell from i0 on whose text starts with `start`."""
  return next(i for i, c in enumerate(cells) if i >= i0 and c.cell_type == 'markdown' and c.source.startswith(start))


# the team's parts
t_m3, t_m4, t_cmp = at(team.cells, '# M3'), at(team.cells, '# M4'), at(team.cells, '# Model Evaluation')
t_qe = at(team.cells, '# Quantity-Aware Evaluator')
t_end = next(i for i, c in enumerate(team.cells) if i > t_qe and c.cell_type == 'code' and c.source.startswith('# successes and failures'))
assert team.cells[0].source.startswith('# **Constraint-Aware') and team.cells[1].source.startswith('# Data Preparation')
assert t_m3 < t_m4 < t_cmp < t_qe < t_end
team_models = team.cells[1:t_m4]                 # data, B1-B4, M1, M2, M3
team_compare = team.cells[t_cmp:t_end]           # model comparison, quantity-aware evaluator
dropped = team.cells[t_end:]                     # older copies of Andrew's cells

# Andrew's parts
mine = own.cells[FIRST:]
a_xgb = at(mine, '# Improving XGBoost')
assert mine[0].source.startswith('# M4')
m4 = mine[:a_xgb]
m4[0].source = re.sub(r'^# M4[^\n]*', team.cells[t_m4].source.splitlines()[0], m4[0].source, count=1)
rest = mine[a_xgb:]
k = 1 + next(i for i, c in enumerate(rest) if c.cell_type == 'code' and 'taskx_reqs = taskx_requests(' in c.source)
rest = rest[:k] + section('taskx1000') + rest[k:]

# the improved M3, after the comparison (its cells reuse names such as val_y and test_y that the team's comparison reads)
m3 = section('m3')
assert m3[0].source.startswith('# M3 - Neural Network')
m3[0].source = m3[0].source.replace('# M3 - Neural Network\n\nM3 learns its own recipe and user representations',
  '# M3, Improved: Popularity and Rating Habits as Inputs\n\nThe M3 section above is the Milestone 3 network. This '
  'section rewrites the same network so that overfitting can be seen and controlled, and trains the version chosen '
  'after the Milestone 3 feedback. M3 learns its own recipe and user representations', 1)

# every one of Andrew's cells is kept, and every dropped team cell is an older copy of one of them
own_text = [c.source for c in mine]
for c in dropped:
  if c.source not in own_text:
    import difflib
    best = max(difflib.SequenceMatcher(None, c.source, s, autojunk=False).quick_ratio() for s in own_text)
    assert best > 0.85, 'dropped team cell is not a copy of an Andrew cell: %r' % c.source[:80]

merged = nbformat.v4.new_notebook(metadata=team.metadata)
merged.nbformat, merged.nbformat_minor = 4, 5
merged.cells = team_models + m4 + team_compare + m3 + rest

# final submission: a how-to-run cell first, the free T4 GPU, and no unused Colab-only import (so it also runs elsewhere)
timing = ROOT / 'results' / 'dev_work' / 'final_run_timing.json'
t = json.load(open(timing)) if timing.exists() else {}
intro = (ROOT / 'src' / 'nb_intro.md').read_text(encoding='utf-8')
for key, v in t.items():
  intro = intro.replace('{%s}' % key, v)
merged.cells.insert(0, nbformat.v4.new_markdown_cell(intro.strip()))
first = next(c for c in merged.cells if c.cell_type == 'code')
assert 'from google.colab import files\n' in first.source and 'files.' not in first.source.replace('from google.colab import files', '')
first.source = first.source.replace('from google.colab import files\n', '')
merged.metadata.setdefault('colab', {})['gpuType'] = 'T4'
merged.metadata['accelerator'] = 'GPU'

for c in merged.cells:
  for pat, rep in RENAME:
    c.source = re.sub(pat, rep, c.source, flags=re.M)
  left = re.findall(r'.{0,40}\b(?:Andrew|Armand|Ethan|Rou Jing)\b.{0,40}', c.source)
  if left:
    print('name left:', left)

# unique cell ids (nbformat 4.5)
seen = set()
for i, c in enumerate(merged.cells):
  if not c.get('id') or c['id'] in seen:
    c['id'] = 'cell-%03d' % i
  seen.add(c['id'])

nbformat.validate(merged)
nbformat.write(merged, OUT)
print('intro + team %d + M4 %d + team comparison/evaluator %d + improved M3 %d + Andrew %d = %d cells (%d old team copies dropped) -> %s' % (
  len(team_models), len(m4), len(team_compare), len(m3), len(rest), len(merged.cells), len(dropped), OUT.name))
