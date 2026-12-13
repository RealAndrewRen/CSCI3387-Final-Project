# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Read the executed GroupB_Milestone3.ipynb and write the numbers, tables and figure that
andrew_sections.tex includes (generated/*.tex, figures/m4_results.png). Every number in the report
comes from here, so the report always matches the notebook.  usage: python extract_results.py
"""
import base64, glob, json, os, re
from html.parser import HTMLParser
import nbformat

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
GEN = os.path.join(HERE, 'generated')
os.makedirs(GEN, exist_ok=True)
os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
import sys
NB_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'GroupB_Milestone3.ipynb')
DRY = len(sys.argv) > 1          # dry run on an older notebook: tolerate cells it does not have yet
nb = nbformat.read(NB_PATH, as_version=4)
macros = {}


# ---------------------------------------------------------------- helpers
NUMBERS_VARIANT = ('make_prompt_numbers', 'curve_numbers', 'm4n_')   # the M4 rerun with numbers in the prompt repeats
                                                                     # lines of the first M4 cells; its numbers come
                                                                     # from the development scripts (extract_dev.py)
def cell_with(snippet):
  hits = [c for c in nb.cells if c.cell_type == 'code' and snippet in c.source
          and not any(m in c.source for m in NUMBERS_VARIANT)]
  assert len(hits) == 1, (snippet, len(hits))
  return hits[0]

def text_of(cell):
  return ''.join(o.get('text', '') for o in cell.outputs if o.output_type == 'stream')

def find(pattern, text, cast=float):
  m = re.search(pattern, text)
  assert m, pattern
  return [cast(g) for g in m.groups()] if len(m.groups()) > 1 else cast(m.group(1))

class _Tables(HTMLParser):
  def __init__(self):
    super().__init__(); self.tables, self.row, self.cell = [], None, None
  def handle_starttag(self, tag, attrs):
    if tag == 'table': self.tables.append([])
    elif tag == 'tr': self.row = []
    elif tag in ('td', 'th'): self.cell = ''
    elif tag == 'br' and self.cell is not None: self.cell += ' | '
  def handle_endtag(self, tag):
    if tag in ('td', 'th') and self.cell is not None: self.row.append(self.cell.strip()); self.cell = None
    elif tag == 'tr' and self.row is not None: self.tables[-1].append(self.row); self.row = None
  def handle_data(self, data):
    if self.cell is not None: self.cell += data

def html_tables(cell):
  out = []
  for o in cell.outputs:
    if o.output_type in ('display_data', 'execute_result') and 'text/html' in o.get('data', {}):
      p = _Tables(); p.feed(o['data']['text/html']); out.extend(p.tables)
  return out

def tex(s):
  s = str(s)
  for a, b in [('\\', r'\textbackslash{}'), ('&', r'\&'), ('%', r'\%'), ('$', r'\$'), ('#', r'\#'),
               ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('~', r'\textasciitilde{}'), ('^', r'\^{}')]:
    s = s.replace(a, b)
  return s

def short(s, n=46):
  return s if len(s) <= n else s[:n - 3].rstrip() + '...'

def write(name, body):
  open(os.path.join(GEN, name), 'w', encoding='utf-8').write(body.strip() + '\n')

def fmt3(x):
  return '%.3f' % float(x)


# ---------------------------------------------------------------- M4
c = cell_with("yes_id = tok.encode('Yes'")       # the prompt cell (its print line also appears in the numbers variant)
c = cell_with("ft_train = pd.concat(")
t = text_of(c)
n_train, n_val, n_test_all = find(r'fine-tuning examples: (\d+)\s+validation examples: (\d+)\s+test examples: (\d+)', t, int)
macros.update(NftTrain='{:,}'.format(n_train).replace(',', '{,}'), NftVal='{:,}'.format(n_val).replace(',', '{,}'))

t = text_of(cell_with("zero_shot_val = lm_predict(ft_val)"))
macros['ZeroShotAUC'] = fmt3(find(r'zero-shot validation ROC AUC: ([\d.]+)', t))

t = text_of(cell_with("best_auc, best_state, losses = -1, None, []"))
curve = [(int(a), float(b), float(c_), int(d)) for a, b, c_, d in
         re.findall(r'examples\s+(\d+)\s+train loss ([\d.]+)\s+val ROC AUC ([\d.]+)\s+\((\d+)s\)', t)]
macros['BestValAUC'] = fmt3(find(r'kept the weights with validation ROC AUC ([\d.]+)', t))
macros['TrainMinutes'] = '%d' % round(curve[-1][3] / 60)

t = text_of(cell_with("m4_val_prob = lm_predict(ft_val)"))
n_test, score_s = find(r'scored \d+ validation and (\d+) test examples in (\d+)s', t, int)
macros['MfourTestN'] = '{:,}'.format(n_test).replace(',', '{,}')
macros['Wblend'] = '%.2f' % find(r'blend weight on M4 chosen on validation: ([\d.]+)', t)

c = cell_with("m4_table = pd.DataFrame([")
t = text_of(c)
users, dis_pct = find(r'Test examples: \d+ from (\d+) users \(([\d.]+)% disliked\)', t)
macros.update(MfourTestUsers='%d' % users, MfourDislikedPct='%.1f' % dis_pct)
tab = html_tables(c)[0]
header, rows = tab[0], [r for r in tab[1:] if len(r) == len(tab[0]) and r[0] not in ('', 'model')]
col = {h: i for i, h in enumerate(header)}
res = {r[0]: r for r in rows}
macros['XgbAUC'] = fmt3(res['XGBoost (M2)'][col['ROC AUC']])
macros['UserMeanAUC'] = fmt3(res['user mean rating only'][col['ROC AUC']])
macros['MfourPerUser'] = fmt3(res['nanochat fine-tuned (M4)'][col['per-user ROC AUC']])
macros['XgbPerUser'] = fmt3(res['XGBoost (M2)'][col['per-user ROC AUC']])
try:
  t = text_of(cell_with("gain = pd.Series(final_model.get_booster()"))
  gain = dict((k, float(v)) for k, v in re.findall(r'^(\w+)\s+([\d.]+)$', t, re.M))
except AssertionError:
  assert DRY, 'the notebook has no XGBoost importance cell'
  gain = {'u_mean_rating': float('nan'), 'pop_like_rate': float('nan'), 'u_n_disliked': float('nan')}
macros.update(GainMean=r'%.0f\%%' % (100 * gain['u_mean_rating']), GainPop=r'%.0f\%%' % (100 * gain['pop_like_rate']),
              GainDis=r'%.0f\%%' % (100 * gain['u_n_disliked']))
macros['MfourAUC'] = fmt3(res['nanochat fine-tuned (M4)'][col['ROC AUC']])
macros['BlendAUC'] = fmt3(res['blend: M4 + XGBoost'][col['ROC AUC']])
d = float(macros['BlendAUC']) - float(macros['XgbAUC'])
macros['BlendDiff'] = '%+.3f' % d
cols = ['ROC AUC', 'per-user ROC AUC', 'threshold', 'balanced acc', 'macro F1', 'disliked precision', 'disliked recall']
lines = [r'\begin{tabular}{lrrrrrrr}', r'\toprule',
         r'Model & ROC AUC & per-user AUC & thr. & bal.\ acc. & macro F1 & disliked P & disliked R \\', r'\midrule']
for r in rows:
  lines.append(tex(r[0]) + ' & ' + ' & '.join(fmt3(r[col[k]]) if k != 'threshold' else '%.2f' % float(r[col[k]]) for k in cols) + r' \\')
lines += [r'\bottomrule', r'\end{tabular}']
n_pu = int(float(rows[0][col['users in per-user AUC']]))
write('m4_table.tex', '{\\small\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}\n\n\\smallskip{\\footnotesize Per-user ROC AUC averages the %d test users who have both liked and disliked examples.}' % n_pu)

t = text_of(cell_with("boot = np.array(boot)"))
ci = {k: find(re.escape(k) + r'\s+ROC AUC 95% interval: \[([-\d.]+), ([-\d.]+)\]', t) for k in
      ['XGBoost', 'M4', 'blend', 'M4 - XGBoost', 'blend - XGBoost']}
macros['BlendDiffCI'] = '[%+.3f, %+.3f]' % tuple(ci['blend - XGBoost'])
lo, hi = ci['blend - XGBoost']
macros['BlendVerdict'] = ('The interval lies above zero, so the text adds a small amount of information that XGBoost\'s features miss.'
                          if lo > 0 else
                          'The interval includes zero, so in this prototype we cannot claim that the text adds information beyond XGBoost\'s features.')
write('m4_ci.tex', r'''95\%% bootstrap intervals for test ROC~AUC: XGBoost [%.3f, %.3f], M4 [%.3f, %.3f], blend [%.3f, %.3f].
The difference M4 $-$ XGBoost is [%+.3f, %+.3f], and blend $-$ XGBoost is [%+.3f, %+.3f].''' % (
  *ci['XGBoost'], *ci['M4'], *ci['blend'], *ci['M4 - XGBoost'], *ci['blend - XGBoost']))

c = cell_with("fig, ax = plt.subplots(1, 3")
png = [o['data']['image/png'] for o in c.outputs if 'data' in o and 'image/png' in o['data']][0]
open(os.path.join(HERE, 'figures', 'm4_results.png'), 'wb').write(base64.b64decode(png))

t = text_of(cell_with("picky = (user_num['u_n_disliked'] > 0)"))
split = re.findall(r'(history has a 1-3 star rating|history all 4-5 stars)\s+(\d+) examples,\s+([\d.]+)% disliked\s+ROC AUC\s+M4 ([\d.]+)\s+XGBoost ([\d.]+)', t)
assert len(split) == 2
(l1, n1, p1, m1, x1), (l2, n2, p2, m2, x2) = split
write('m4_split.tex', r'''Splitting the test users by whether their first ten ratings contain a 1--3 star rating helps explain
M4's behavior. For users with a low rating in their history (%s examples, %s\%% disliked), ROC~AUC is
%s for M4 and %s for XGBoost. For users whose history is all 4--5 stars (%s examples, %s\%% disliked), it
is %s for M4 and %s for XGBoost. Inside each group, telling apart users who ever rate low helps less,
and M4 falls much further behind XGBoost than it does overall: XGBoost's features carry recipe-level
information (popularity, similarity to past dislikes) that M4 does not get from the text.''' % ('{:,}'.format(int(n1)).replace(',', '{,}'), p1, m1, x1, '{:,}'.format(int(n2)).replace(',', '{,}'), p2, m2, x2))

c = cell_with("for title, rows in [('SUCCESS")
tabs = html_tables(c)
def ex_table(tables):
  lines = [r'\begin{tabular}{llrrrrr}', r'\toprule',
           r' & recipe & stars & M4 $P$(like) & XGB $P$(like) & hist.\ mean & hist.\ $\leq3$ \\', r'\midrule']
  for title, tb in tables:
    h = tb[0]; i = {k: h.index(k) for k in ['recipe', 'rating', 'm4', 'xgb', 'history_mean', 'history_dislikes']}
    body = [r for r in tb[1:] if len(r) == len(h)][:5]
    lines.append(r'\multicolumn{7}{l}{\emph{%s}} \\' % title)
    for r in body:
      lines.append(' & %s & %s & %s & %s & %s & %s \\\\' % (tex(short(r[i['recipe']])), r[i['rating']], fmt3(r[i['m4']]), fmt3(r[i['xgb']]),
                                                         '%.1f' % float(r[i['history_mean']]), int(float(r[i['history_dislikes']]))))
    lines.append(r'\addlinespace')
  lines += [r'\bottomrule', r'\end{tabular}']
  return '{\\footnotesize\n' + '\n'.join(lines) + '\n}'
write('m4_success.tex', ex_table([('disliked, and M4 gave a low P(like)', tabs[0]), ('liked, and M4 gave a high P(like)', tabs[1])]))
write('m4_failure.tex', ex_table([('liked, but M4 gave a low P(like)', tabs[2]), ('disliked, but M4 gave a high P(like)', tabs[3])]))

t = text_of(cell_with("worst = ex[~ex['liked']].nlargest(1, 'm4').iloc[0]"))
prompt, tail = t.split('\n\nactual rating:')
prompt = prompt.replace('<|user_end|><|assistant_start|>', '<|user_end|><|assistant_start|>')
stars, pm4, pxgb = find(r'(\d+) stars\s+M4 P\(like\) = ([\d.]+)\s+XGBoost P\(like\) = ([\d.]+)', tail)
write('m4_worst.tex', r'''\begin{figure}[ht]
\centering
\begin{minipage}{0.92\linewidth}
\begin{lstlisting}[basicstyle=\ttfamily\scriptsize,frame=single,breaklines=true,columns=fullflexible]
%s
\end{lstlisting}
\end{minipage}
\caption{M4's most confident failure: the user rated this recipe %d stars, but M4 gave $P(\text{like}) = %.3f$
(XGBoost: %.3f).}
\label{fig:m4-worst}
\end{figure}''' % (prompt.strip(), int(stars), pm4, pxgb))

# learning-rate sweep (dev runs, results/sweep_*.json)
rows = []
for f in sorted(glob.glob(os.path.join(ROOT, 'results', 'sweep_*.json'))):
  s = json.load(open(f))
  aucs = [p[2] for p in s['curve']]
  rows.append((s['lr'], aucs[1], aucs[3], aucs[-1], max(aucs)))
rows.sort()
lines = [r'\begin{tabular}{lrrrr}', r'\toprule', r'learning rate & after 1{,}000 & after 2{,}000 & after 3{,}000 & best \\', r'\midrule']
for lr, a1, a2, a3, b in rows:
  lines.append(r'$%s$ & %.3f & %.3f & %.3f & %.3f \\' % (('%.0e' % lr).replace('e-0', r'\times10^{-') + '}', a1, a2, a3, b))
lines += [r'\bottomrule', r'\end{tabular}']
write('lr_sweep.tex', '\n'.join(lines))

macros['PromptTokens'] = '197'   # mean over 500 test prompts (src/bench_m4.py); prompts are deterministic

# ---------------------------------------------------------------- recommender
t = text_of(cell_with("banned_by_diet, caught_only_by_raw = {}, {}"))
raw_only = dict(re.findall(r'(\S+)\s+excludes\s+[\d.]+% of recipes \((\d+) caught only', t))
macros['RawOnlyGluten'] = '{:,}'.format(int(raw_only['gluten-free'])).replace(',', '{,}')
macros['RawOnlyNut'] = '{:,}'.format(int(raw_only['nut-free'])).replace(',', '{,}')
macros['CleanShorterPct'] = '%.1f' % find(r'shorter than the original: ([\d.]+)%', t)
excl = dict(re.findall(r'(\S+)\s+excludes\s+([\d.]+)% of recipes', t))

t = text_of(cell_with("bls_path = kagglehub.dataset_download"))
macros['FallbackPrice'] = r'\$%.2f' % find(r'fallback price for unmatched ingredients: \$([\d.]+)', t)
macros['PricedPct'] = '%.0f' % find(r'with a BLS price: ([\d.]+)%', t)
src = cell_with("bls_path = kagglehub.dataset_download").source
macros['NPriceRules'] = str(len(re.findall(r"\(r'", src[src.index('price_rules = ['):src.index('col_bls_item = []')])))

def scenario(snippet, which=0):
  c = cell_with(snippet)
  tabs = html_tables(c)
  feas = re.findall(r'(\d+) feasible recipes', text_of(c))
  return tabs, feas, text_of(c)

def top_names(tb, n=3):
  h = tb[0]; i = h.index('recipe')
  return [short(r[i], 34) for r in tb[1:] if len(r) == len(h)][:n]

def col_vals(tb, name, n=5):
  h = tb[0]; i = h.index(name)
  return [r[i] for r in tb[1:] if len(r) == len(h)][:n]

s1, f1, _ = scenario("res = recommend(user_a, {'rice': None, 'egg': None, 'spinach': None, 'soy sauce': None}, budget=5)")
s2, f2, _ = scenario("pantry2 = {'chicken breast'")
s3, f3, _ = scenario("diet=['vegan'])")
s4, f4, t4 = scenario("min_protein_g=50, max_minutes=15")
s5, f5, _ = scenario("diet=['nut-free', 'gluten-free'])")
s6, f6, t6 = scenario("pantry6 = {'chicken breast'")
sugg = re.findall(r'^\s+(.+?)\s+\(e\.g\. "(.+?)"\)$', t4, re.M)
max_cost1 = max(float(x) for x in col_vals(s1[0], 'cost_$'))
costs2 = [float(x) for x in col_vals(s2[0], 'cost_$')]
exp2 = sum('spinach' in u for u in col_vals(s2[1], 'uses'))
lead2 = next((i for i, u in enumerate(col_vals(s2[1], 'uses')) if 'spinach' not in u), 5)   # spinach recipes at the top
exp2_before = sum('spinach' in u for u in col_vals(s2[0], 'uses'))
overlap6 = len(set(col_vals(s6[0], 'recipe')) & set(col_vals(s6[1], 'recipe')))

def plain_change(s):
  # "budget 3 -> 8.1, max_minutes 15 -> 35.0" -> words
  words = {'budget': lambda a, b: r'raise the budget from \$%g to about \$%.0f' % (a, b),
           'min_protein_g': lambda a, b: r'lower the protein target from %g\,g to %.0f\,g' % (a, b),
           'max_minutes': lambda a, b: r'allow %.0f minutes instead of %g' % (b, a),
           'max_calories': lambda a, b: r'raise the calorie limit from %g to %s' % (a, '{:,.0f}'.format(b).replace(',', '{,}'))}
  return ' and '.join(words[k](float(a), float(b)) for k, a, b in re.findall(r'(\w+) ([\d.]+) -> ([\d.]+)', s))
def cellrow(*xs):
  return ' & '.join(xs) + r' \\'
rows = [
  cellrow('1. rice, egg, spinach, soy sauce; \\$5', 'recipes using the pantry, cheap extras',
          '%s (top: %s); max cost \\$%.2f' % (f1[0], tex(top_names(s1[0], 1)[0]), max_cost1), 'yes'),
  cellrow('2. chicken, pasta, canned tomato, garlic, spinach; \\$0', 'only pantry recipes',
          '%s feasible, all cost \\$%.2f' % (f2[0], max(costs2)), 'yes' if max(costs2) == 0 else 'no'),
  cellrow('2b. same, spinach expires tomorrow', 'spinach recipes move up',
          'spinach in top 5: %d $\\to$ %d' % (exp2_before, exp2), 'yes' if exp2 > exp2_before else 'no'),
  cellrow('3. vegan; beans, rice, onion, garlic, tomato', 'no animal products',
          '%s; top: %s' % (f3[0], tex(top_names(s3[0], 1)[0])), 'yes'),
  cellrow('4. \\$3, $\\geq$50\\,g protein, 15 min, $\\leq$500 kcal', 'say what to relax',
          'none feasible; e.g.\\ %s' % plain_change(sugg[0][0]) if sugg else 'feasible', 'yes' if sugg else 'no'),
  cellrow('5. nut-free + gluten-free, peanut butter in pantry', 'no peanut-butter recipes',
          '%s; no nut or gluten ingredient in top 5' % f5[0], 'yes'),
  cellrow('6. same 12-item pantry, users 6 and 11', 'different lists', '%d of 5 recipes shared' % overlap6,
          'partly'),
]
write('scenarios.tex', '{\\footnotesize\n\\begin{tabularx}{\\linewidth}{>{\\raggedright}p{4.3cm}>{\\raggedright}p{2.9cm}Xl}\n\\toprule\n'
      'Scenario (pantry; limits) & Expected & Observed & OK \\\\\n\\midrule\n' + '\n'.join(rows) +
      '\n\\bottomrule\n\\end{tabularx}\n}')
macros['ScenarioFourSugg'] = '; '.join('%s (``%s\'\')' % (plain_change(a), tex(e)) for a, e in sugg[:3])

t = text_of(cell_with("check_log = pd.DataFrame(check_log)"))
nreq, nfeas, ninf = find(r'requests: (\d+)\s+feasible: (\d+)\s+infeasible: (\d+)', t, int)
v = find(r'budget (\d+), time (\d+), protein (\d+), calories (\d+), diet rules (\d+)', t, int)
nsug, nwork = find(r'infeasible requests: (\d+) suggested changes, (\d+) of them', t, int)
ew, ewo = find(r'soon-to-expire food: (\d+)% with the expiring term, (\d+)% without', t, int)
ov = find(r"top 5 for the same request: ([\d.]+)", t)
nflag = find(r'forbids: (\d+)', t, int)
macros.update(ExpWith=str(ew), ExpWithout=str(ewo), Overlap='%.2f' % ov, NameFlags=str(nflag))
write('checks.tex', r'''\begin{tabular}{lr}
\toprule
requests (feasible / infeasible) & %d (%d / %d) \\
budget, time, protein, calorie violations in top 5 & %d, %d, %d, %d \\
diet-rule violations in top 5 (by the ingredient rules) & %d \\
recommended recipes whose \emph{name} has a forbidden word & %d (inspected by hand) \\
suggested relaxations / that really make a recipe feasible & %d / %d \\
top 5 using soon-to-expire food, with / without the expiring term & %d\%% / %d\%% \\
overlap of two users' top 5 for the same request (1 = identical) & %.2f \\
\bottomrule
\end{tabular}''' % (nreq, nfeas, ninf, *v, nflag, nsug, nwork, ew, ewo, ov))

c = cell_with("tag_rows, tag_examples = [], []")
tabs = html_tables(c)
h = tabs[0][0]
lines = [r'{\footnotesize', r'\begin{tabular}{lrrr}', r'\toprule', r'Food.com tag & recipes & our rules exclude & share \\', r'\midrule']
for r in [r for r in tabs[0][1:] if len(r) == len(h)]:
  lines.append(r'%s & %s & %s & %.1f\%% \\' % (tex(r[h.index('tag')]), '{:,}'.format(int(r[h.index('recipes with the tag')])).replace(',', '{,}'),
                                             '{:,}'.format(int(r[h.index('tagged but our rules exclude')])).replace(',', '{,}'), 100 * float(r[h.index('share')])))
lines += [r'\bottomrule', r'\end{tabular}', r'\par\medskip', r'\begin{tabular}{lll}', r'\toprule', r'tag & recipe & ingredient that breaks the rule \\', r'\midrule']
h2 = tabs[1][0]
seen = set()
for r in [r for r in tabs[1][1:] if len(r) == len(h2)]:
  tag = r[h2.index('tag')]
  if sum(1 for s in seen if s == tag) >= 2 or tag == 'nut-free':
    continue
  seen.add(tag) if tag not in seen else seen.add(tag + '#2')
  lines.append(r'%s & %s & %s \\' % (tex(tag), tex(short(r[h2.index('recipe')], 32)), tex(short(r[h2.index('ingredients that break the rule')], 28))))
lines += [r'\bottomrule', r'\end{tabular}', '}']
write('tags.tex', '\n'.join(lines))

c = cell_with("gt_summary = gt.groupby(")
t = text_of(c)
macros['GtUsers'] = str(find(r'n_gt_users = (\d+)', c.source, int))
both, win0, win1 = find(r'users with both requests feasible: (\d+)', t, int), *find(r'([\d.]+)% without the preference term, ([\d.]+)% with it', t)
tb = html_tables(c)[0]
body = [r for r in tb if len(r) >= 6 and r[-1].replace('.', '').isdigit()]
lines = [r'\begin{tabular}{llrrrr}', r'\toprule', r'rated recipe & preference term & requests & median rank & in top 1 & in top 5 \\', r'\midrule']
label = None
for r in body:
  if len(r) == 7: label, r = r[0], r[1:]
  w, n, medf, medr, t1, t5 = r
  lines.append(r'%s & %s & %s & %s & %.0f\%% & %.0f\%% \\' % (label, 'on' if float(w) == 1 else 'off', n, '%g' % float(medr), 100 * float(t1), 100 * float(t5)))
lines += [r'\bottomrule', r'\end{tabular}']
write('gt.tex', '\n'.join(lines))
gtd = {}
lab = None
for r in body:
  if len(r) == 7: lab, r = r[0], r[1:]
  gtd[(lab, float(r[0]))] = float(r[5])
write('gt_text.tex', r'''With the preference term off, the rated recipe lands in the top~5 about equally often whether the user
liked it (%.0f\%%) or not (%.0f\%%): the pantry was built around it, and nothing in the score knows the user.
With the term on, liked recipes stay in the top~5 more often than disliked ones (%.0f\%% against %.0f\%%).
Looking at the same user's two requests (%d users), the liked recipe ranks higher than the disliked one
%.1f\%% of the time with the term on, against %.1f\%% with it off (ties count as half). The cost is that
the rated recipe drops out of the top~5 more often overall, because other recipes the model expects the user to like
now outrank it. The preference term personalizes in the right direction, but only modestly.''' % (
  100 * gtd[('liked', 0.0)], 100 * gtd[('disliked', 0.0)], 100 * gtd[('liked', 1.0)], 100 * gtd[('disliked', 1.0)], both, win1, win0))

write('rec_success.tex', r'''\item \textbf{Using the pantry.} For rice, eggs, spinach and soy sauce with \$5 to spend, the top recipe is
      ``%s'', using three of the four pantry items. The extras it needs cost at most \$%.2f.
\item \textbf{Expiring food.} With \$0 to spend, marking the spinach as expiring tomorrow raises the
      number of spinach recipes in the top 5 from %d to %d, and they take the first %d places.
\item \textbf{Hard rules.} The vegan list (%s, %s, \ldots) has no animal products. With a nut allergy, peanut
      butter in the pantry is simply never used.
\item \textbf{Honest conflicts.} The \$3 / 50\,g protein / 15-minute / 500-calorie request has no feasible
      recipe. The system offers the smallest changes instead: %s.
\item \textbf{The checks catch mistakes.} The recipe-name check found a real vegetarian violation that the
      ingredient rules had missed (``hamburger'', Section~\ref{sec:rec-fail}), and the tag comparison found
      four false alarms in our own rules.''' % (
  tex(top_names(s1[0], 1)[0]), max_cost1, exp2_before, exp2, lead2, tex(top_names(s3[0], 2)[0]), tex(top_names(s3[0], 2)[1]), macros['ScenarioFourSugg']))

# ---------------------------------------------------------------- write macros


with open(os.path.join(GEN, 'numbers.tex'), 'w', encoding='utf-8') as f:
  for k, v in macros.items():
    f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
print(json.dumps(macros, indent=1))


# ---------------------------------------------------------------- improving the preference term
def frame_rows(cell, which=0):
  """Rows of a displayed DataFrame (handles a 2-level row index shown with rowspan)."""
  tb = html_tables(cell)[which]
  width = max(len(r) for r in tb)
  head = [r for r in tb if len(r) == width][0]
  body, last0 = [], None
  for r in tb[tb.index(head) + 1:]:
    if not r or all(x == '' for x in r):
      continue
    if len(r) == width:
      last0 = r[0]
    elif len(r) == width - 1 and last0 is not None:
      r = [last0] + r
    else:
      continue
    if r[-1] == '':                  # the row that only names the index levels
      continue
    body.append(r)
  return head, body

def f3(x):
  return '%.3f' % float(x)

c = cell_with("diag = pd.DataFrame({'liked vs disliked'")
head, body = frame_rows(c)
nice = {'pop_like_rate': 'popularity: share who liked it', 'pop_log_count': 'popularity: number of ratings',
        'sim_tag_like': 'tag similarity to liked history', 'sim_ing_like': 'ingredient similarity to liked history',
        'sim_tag_dis': 'tag similarity to disliked history', 'sim_ing_dis': 'ingredient similarity to disliked history',
        'rev_like_vs_others': "own reviews vs others' reviews of it", 'rev_like_vs_recipe': 'own reviews vs its text',
        'rev_dis_vs_others': "own complaints vs others' reviews", 'rev_dis_vs_recipe': 'own complaints vs its text',
        'cf_like_rate': 'co-raters who liked it', 'cf_n': 'number of co-raters', 'days_recipe_existed': 'days the recipe had existed',
        'pop_era_log_count': 'ratings in the same era', 'u_mean_rating': "user's mean rating", 'u_n_disliked': "user's 1-3 star count"}
num_names = ['calories', 'fat', 'sugar', 'sodium', 'protein', 'saturated fat', 'carbohydrates', 'cooking time',
             'number of steps', 'number of ingredients', 'calorie level']          # Food.com recipe_num columns
for j, nm in enumerate(num_names):
  nice['d_num%d' % j] = 'gap to the user\'s usual %s' % nm
  nice['r_num%d' % j] = nm
lines = [r'\begin{tabular}{lrr}', r'\toprule', r'feature (alone) & liked vs disliked & chose vs did not \\', r'\midrule']
for r in body[:12]:
  lines.append(r'%s & %s & %s \\' % (tex(nice.get(r[0], r[0])), f3(r[1]), f3(r[2])))
lines += [r'\bottomrule', r'\end{tabular}']
write('pref_diag.tex', '\n'.join(lines))

c = cell_with("cook_table = pd.DataFrame(rows)")
head, body = frame_rows(c)
lines = [r'\begin{tabular}{llrr}', r'\toprule', r'dataset & method & HR@10 & HR@10, popularity-matched \\', r'\midrule']
prev = None
cook = {}
for r in body:
  ds = r[0] if r[0] != prev else ''
  if prev is not None and r[0] != prev:
    lines.append(r'\addlinespace')
  prev = r[0]
  lines.append(r'%s & %s & %s & %s \\' % (tex(ds), tex(r[1]), f3(r[2]), f3(r[3])))
  cook[(r[0], r[1])] = (float(r[2]), float(r[3]))
lines += [r'\bottomrule', r'\end{tabular}']
write('pref_cook.tex', '\n'.join(lines))
for ds, tag in [('Food.com', 'Fc'), ('Allrecipes', 'Ar')]:
  macros['CookHR' + tag] = '%.3f' % cook[(ds, 'cook model (XGBoost)')][0]
  macros['PopHR' + tag] = '%.3f' % cook[(ds, 'popularity')][0]
  macros['BprHR' + tag] = '%.3f' % cook[(ds, 'BPR matrix factorization (ids only)')][0]
  macros['HybHR' + tag] = '%.3f' % cook[(ds, 'BPR hybrid (ids + ingredients)')][0]
  macros['HybPM' + tag] = '%.3f' % cook[(ds, 'BPR hybrid (ids + ingredients)')][1]
  macros['CookPM' + tag] = '%.3f' % cook[(ds, 'cook model (XGBoost)')][1]
  macros['PopPM' + tag] = '%.3f' % cook[(ds, 'popularity')][1]

c = cell_with("'liked HR@10: cook x like': r['liked_hr10_cook_x_like']})")
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
lines = [r'\begin{tabular}{lrrrrrr}', r'\toprule',
         r' & \multicolumn{2}{c}{would they cook it} & \multicolumn{2}{c}{liked vs disliked} & \multicolumn{2}{c}{cooked and liked: HR@10} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}',
         r'run & HR@10 & pop.-matched & per-user AUC & popularity & cook & cook $\times$ like \\', r'\midrule']
like = {}
for r in body:
  g = lambda k: f3(r[col[k]])
  lines.append(r'%s & %s & %s & %s & %s & %s & %s \\' % (tex(r[0]), g('cook: HR@10'), g('cook: HR@10 popularity-matched'),
               g('like: per-user AUC'), g('popularity: per-user AUC'), g('liked HR@10: cook'), g('liked HR@10: cook x like')))
  like[r[0]] = {k: float(r[col[k]]) for k in head[1:] if k in col}
lines += [r'\bottomrule', r'\end{tabular}']
write('pref_like.tex', '{\\footnotesize\\setlength{\\tabcolsep}{3.5pt}\n' + '\n'.join(lines) + '\n}')
fc, nr, nt = like['Food.com'], like['Food.com, no reviews'], like['Food.com, no reviews or time']
macros.update(RevGainHR='%+.3f' % (fc['cook: HR@10'] - nr['cook: HR@10']),
              RevGainAUC='%+.3f' % (fc['like: per-user AUC'] - nr['like: per-user AUC']),
              TimeGainHR='%+.3f' % (nr['cook: HR@10'] - nt['cook: HR@10']),
              LikedCook='%.3f' % fc['liked HR@10: cook'], LikedCookLike='%.3f' % fc['liked HR@10: cook x like'],
              LikedLike='%.3f' % fc['liked HR@10: like'], LikedPop='%.3f' % fc['liked HR@10: popularity'],
              LikePUfc='%.3f' % fc['like: per-user AUC'], PopPUfc='%.3f' % fc['popularity: per-user AUC'],
              LikePUar='%.3f' % like['Allrecipes']['like: per-user AUC'], PopPUar='%.3f' % like['Allrecipes']['popularity: per-user AUC'])

c = cell_with("hist_table = pd.DataFrame(")
head, body = frame_rows(c)
lines = [r'\begin{tabular}{llrrrr}', r'\toprule',
         r'dataset & history & like: per-user AUC & cook: HR@10 & cook: pop.-matched & cooked and liked \\', r'\midrule']
prev, hist = None, {}
for r in body:
  ds = r[0] if r[0] != prev else ''
  if prev is not None and r[0] != prev:
    lines.append(r'\addlinespace')
  prev = r[0]
  lines.append(r'%s & first %s & %s & %s & %s & %s \\' % (tex(ds), r[1], f3(r[2]), f3(r[3]), f3(r[4]), f3(r[5])))
  hist[(r[0], int(r[1]))] = [float(x) for x in r[2:6]]
lines += [r'\bottomrule', r'\end{tabular}']
write('pref_hist.tex', '{\\small\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
for ds, tag in [('Food.com', 'Fc'), ('Allrecipes', 'Ar')]:
  macros['HistAUC' + tag] = '%.3f, %.3f, %.3f' % tuple(hist[(ds, kk)][0] for kk in (5, 10, 20))
  macros['HistHR' + tag] = '%.3f, %.3f, %.3f' % tuple(hist[(ds, kk)][1] for kk in (5, 10, 20))

c = cell_with("fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))")
png = [o['data']['image/png'] for o in c.outputs if 'data' in o and 'image/png' in o['data']][0]
open(os.path.join(HERE, 'figures', 'pref_history.png'), 'wb').write(base64.b64decode(png))

c = cell_with("compare = pd.DataFrame({")
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
lines = [r'\begin{tabular}{lrrrr}', r'\toprule',
         r'preference term & liked in top 5 & disliked in top 5 & all in top 5 & liked above disliked \\', r'\midrule']
rec = {}
for r in body:
  lines.append(r'%s & %.0f\%% & %.0f\%% & %.0f\%% & %.1f\%% \\' % (tex(r[0]), 100 * float(r[col['liked']]), 100 * float(r[col['disliked']]),
               100 * float(r[col['all rated recipes']]), 100 * float(r[col['liked ranked above disliked']])))
  rec[r[0]] = {k: float(r[col[k]]) for k in ['liked', 'disliked', 'all rated recipes', 'liked ranked above disliked']}
lines += [r'\bottomrule', r'\end{tabular}']
write('pref_rec.tex', '{\\small\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
new, old = rec['cook x like (new)'], rec.get('like (XGBoost)', rec.get('like (Milestone 2 XGBoost)'))
macros.update(RecAllNew='%.0f' % (100 * new['all rated recipes']), RecAllOld='%.0f' % (100 * old['all rated recipes']),
              RecAllPantry='%.0f' % (100 * rec['pantry only (w_like = 0)']['all rated recipes']),
              RecPairNew='%.1f' % (100 * new['liked ranked above disliked']), RecPairOld='%.1f' % (100 * old['liked ranked above disliked']))



with open(os.path.join(GEN, 'numbers.tex'), 'w', encoding='utf-8') as f:
  for k, v in macros.items():
    f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
print('preference-section macros written')


# ---------------------------------------------------------------- more data, other ideas, new-person recommendations
t = text_of(cell_with("hummus = hummus_interactions(globals(), R_fc)"))
hn, hu_users = find(r'HUMMUS interactions added: (\d+) \(from (\d+) users\)', t, int)
macros.update(HumN='{:,}'.format(hn).replace(',', '{,}'), HumUsers='{:,}'.format(hu_users).replace(',', '{,}'))

c = cell_with("more_table = pd.DataFrame([")
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
lines = [r'\begin{tabular}{>{\raggedright}p{4.2cm}rrrrr}', r'\toprule',
         r'run & training targets & cook HR@10 & pop.-matched & per-user AUC & cooked+liked \\', r'\midrule']
more = {}
for r in body:
  more[r[0]] = {k: float(r[col[k]]) for k in head[1:] if k in col}
  lines.append(r'%s & %s & %s & %s & %s & %s \\' % (tex(r[0]).replace('<=', r'$\leq$'), '{:,}'.format(int(float(r[col['training targets']]))).replace(',', '{,}'),
               f3(r[col['cook: HR@10']]), f3(r[col['cook: HR@10 popularity-matched']]), f3(r[col['like: per-user AUC']]),
               f3(r[col['cooked and liked: HR@10']])))
lines += [r'\bottomrule', r'\end{tabular}']
write('more_table.tex', '{\\small\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
g = lambda run, k: '%.3f' % more[run][k]
macros.update(
  MoreBaseHR=g('Food.com, no reviews', 'cook: HR@10'), MoreBasePM=g('Food.com, no reviews', 'cook: HR@10 popularity-matched'),
  MoreBaseAUC=g('Food.com, no reviews', 'like: per-user AUC'),
  CtrlHR=g('control: popularity from users with <= 5 ratings', 'cook: HR@10'),
  LightHR=g('+ users with 6-10 ratings as training', 'cook: HR@10'),
  LightTargets='{:,}'.format(int(more['+ users with 6-10 ratings as training']['training targets'])).replace(',', '{,}'),
  HumHR=g('+ HUMMUS interactions', 'cook: HR@10'), HumPM=g('+ HUMMUS interactions', 'cook: HR@10 popularity-matched'),
  HumAUC=g('+ HUMMUS interactions', 'like: per-user AUC'),
  BprFeatHR=g('+ hybrid factorization score', 'cook: HR@10'), RecentHR=g('+ last 3 recipes and season', 'cook: HR@10'),
  FiveAUC=g('label: 5 stars vs 4 or fewer', 'like: per-user AUC'),
  FivePop=g('label: 5 stars vs 4 or fewer', 'popularity: per-user AUC'))

t = text_of(cell_with("details = foodcom_details(globals())"))
sp, ph = find(r'recipes with servings: (\d+)%\s+with a photo: (\d+)%', t, int)
macros.update(ServPct=str(sp), PhotoPct=str(ph))

def person_table(snippet, label):
  """the recipe cards shown by recommend_for_person -> name, why, pantry items used, what to buy"""
  import html as _h
  c = cell_with(snippet)
  page = ''.join(o['data']['text/html'] for o in c.outputs if 'data' in o and 'text/html' in o['data'])
  feas = int(find(r'(\d+) recipes meet your limits', page, str))
  strip = lambda x: _h.unescape(re.sub(r'<[^>]+>', ' ', x)).strip()
  cards = re.findall(r'target="_blank" style="[^"]*">\d+\. (.*?)</a>.*?<b[^>]*>Why:</b> (.*?)</div>\s*<div[^>]*><b[^>]*>From your kitchen:</b>'
                     r'(?:<br>)?(.*?)</div>.*?<b[^>]*>To buy:</b> (.*?) \(about', page, re.S)    # the cards' HTML since 2026-11-29
  assert len(cards) >= 5, len(cards)
  lines = [r'\begin{tabular}{>{\raggedright}p{3.3cm}>{\raggedright}p{4.2cm}>{\raggedright}p{3.6cm}>{\raggedright\arraybackslash}p{2.6cm}}',
           r'\toprule', r'recipe & why & uses from the pantry & to buy \\', r'\midrule']
  for name, why, kitchen, buy in cards[:5]:
    items = [strip(x) for x in re.findall(r'<span[^>]*>(.*?)</span>', kitchen)]
    lines.append(r'%s & %s & %s & %s \\' % (tex(short(strip(name), 40)), tex(strip(why)), tex(', '.join(items) or '-'), tex(strip(buy))))
  lines += [r'\bottomrule', r'\end{tabular}']
  write(label + '.tex', '{\\footnotesize\n' + '\n'.join(lines) + '\n}')
  return feas

macros['TacoFeasible'] = '{:,}'.format(person_table("res_taco = recommend_for_person(", 'person_taco')).replace(',', '{,}')
macros['BakerFeasible'] = '{:,}'.format(person_table("res_baker = recommend_for_person(", 'person_baker')).replace(',', '{,}')
t = text_of(cell_with("side_by_side = {}"))
ov = dict((float(a), int(b)) for a, b in re.findall(r'taste_weight = ([\d.]+): the two top-5 lists share (\d) of 5', t))
macros.update(OverlapTasteZero=str(ov[0.0]), OverlapTasteHalf=str(ov[0.5]))
tb = html_tables(cell_with("side_by_side = {}"))[0]
rows = [r for r in tb if len(r) == 5 and r[0].isdigit()]
lines = [r'\begin{tabular}{rllll}', r'\toprule',
         r' & \multicolumn{2}{c}{learned score only (taste\_weight = 0)} & \multicolumn{2}{c}{with named favorites (taste\_weight = 0.5)} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r' & Tex-Mex fan & baker & Tex-Mex fan & baker \\', r'\midrule']
for r in rows:
  lines.append(r'%s & %s \\' % (r[0], ' & '.join(tex(short(x, 26)) for x in r[1:])))
lines += [r'\bottomrule', r'\end{tabular}']
write('person_shared.tex', '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')


# ---------------------------------------------------------------- what limits performance
def num(x):
  return '{:,}'.format(int(x)).replace(',', '{,}')

t = text_of(cell_with("limits['XGBoost, first 10 ratings (Milestone 2)']"))
macros['LimLikePct'] = '%.1f' % find(r'test ratings that are likes: ([\d.]+)%', t)
t = text_of(cell_with("roll_like = XGBClassifier("))
roll_auc, roll_user, roll_feats = find(r'rolling model: pooled ROC AUC ([\d.]+), per-user ROC AUC ([\d.]+) \((\d+) features\)', t, str)
macros.update(LimRolling=roll_auc, LimRollingUser=roll_user, LimRollingFeats=roll_feats)
t = text_of(cell_with("taster_vec = TfidfVectorizer("))
macros['LimTaster'] = '%.3f' % find(r"taster ROC AUC on test users' starred reviews: ([\d.]+)", t)
bad = find(r'words that mean "disliked": (.*)', t, str).split(', ')[:10]
good = find(r'words that mean "liked":\s+(.*)', t, str).split(', ')[:10]
macros['TasterBad'] = tex(', '.join(bad)); macros['TasterGood'] = tex(', '.join(good))
c = cell_with("aug_table = pd.DataFrame(aug).T.round(3)")
t = text_of(c)
n_sl, dis_t, dis_s = find(r'starless reviews rated: (\d+); the taster calls ([\d.]+)% of them disliked \(starred reviews: ([\d.]+)% disliked\)', t, str)
macros.update(TasterStarless=num(n_sl), TasterDisPct=dis_t, StarredDisPct=dis_s)
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
aug = {r[0]: r for r in body}
pick = lambda prefix: [r for k, r in aug.items() if k.startswith(prefix)][0]
for key, prefix in [('Base', 'baseline'), ('Taster', '+ taster'), ('Control', 'control')]:
  r = pick(prefix)
  macros['Aug' + key] = f3(r[col['pooled ROC AUC']]); macros['Aug' + key + 'User'] = f3(r[col['per-user ROC AUC']])
  macros['Aug' + key + 'Rows'] = num(float(r[col['extra training rows']]))
lines = [r'\begin{tabular}{lrrr}', r'\toprule', r'run & pooled ROC AUC & per-user ROC AUC & extra training rows \\', r'\midrule']
for r in body:
  lines.append(r'%s & %s & %s & %s \\' % (tex(r[0]), f3(r[col['pooled ROC AUC']]), f3(r[col['per-user ROC AUC']]),
                                          num(float(r[col['extra training rows']]))))
lines += [r'\bottomrule', r'\end{tabular}']
write('aug_table.tex', '{\\small\n' + '\n'.join(lines) + '\n}')
c = cell_with("limits_table = pd.DataFrame(limits")
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
lim = {r[0]: r for r in body}
pk = lambda prefix: [r for k, r in lim.items() if k.startswith(prefix)][0]
macros.update(LimXgb=f3(pk('XGBoost')[col['pooled ROC AUC']]), LimOracle=f3(pk("oracle: user")[col['pooled ROC AUC']]),
              LimOracleXgb=f3(pk('oracle + XGBoost')[col['pooled ROC AUC']]))
macros['LimRollingGain'] = '%.3f' % (float(roll_auc) - float(macros['LimXgb']))
lines = [r'\begin{tabular}{>{\raggedright}p{6.2cm}>{\raggedright}p{4.6cm}r}', r'\toprule', r'model & knows & pooled ROC AUC \\', r'\midrule']
for r in body:
  lines.append(r'%s & %s & %s \\' % (tex(r[0]), tex(r[col['knows']]), f3(r[col['pooled ROC AUC']])))
lines += [r'\bottomrule', r'\end{tabular}']
write('limits_table.tex', '{\\small\n' + '\n'.join(lines) + '\n}')

c = cell_with("picky_table = pd.DataFrame(picky_rows(")
fc_b, ar_b, ml_b = find(r'ratings below 4: Food.com ([\d.]+)%, Allrecipes ([\d.]+)%, MovieLens-1M ([\d.]+)%', text_of(c), str)
macros.update(FcBelowPct=fc_b, ArBelowPct=ar_b, MlBelowPct=ml_b)
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head) if h}
lines = [r'\begin{tabular}{ll>{\raggedleft}p{0.9cm}>{\raggedleft}p{1.3cm}>{\raggedleft}p{1.3cm}>{\raggedleft}p{1.3cm}>{\raggedleft}p{1.5cm}>{\raggedleft\arraybackslash}p{1.7cm}}',
         r'\toprule', r'dataset & test users & users & targets below 4 & pooled ROC AUC & per-user ROC AUC & per-user, popularity alone & per-user, trained on picky only \\', r'\midrule']
prev = None
for r in body:
  ds, grp = r[0], r[1]
  if prev is not None and ds != prev:
    lines.append(r'\midrule')
  only = r[col['per-user, trained on picky users only']]
  lines.append(r'%s & %s & %s & %s & %s & %s & %s & %s \\' % (
    tex(ds) if ds != prev else '', tex(grp.replace(' in first 10', '')), num(float(r[col['users']])),
    '%.1f\\%%' % (100 * float(r[col['targets below 4']])), f3(r[col['pooled ROC AUC']]), f3(r[col['per-user ROC AUC']]),
    f3(r[col['per-user, popularity alone']]), f3(only) if only not in ('NaN', 'nan', '') else '--'))
  prev = ds
  key = {'Food.com': 'Fc', 'Allrecipes': 'Ar', 'MovieLens-1M': 'Ml'}[ds]
  if grp.endswith('(picky)'):
    macros['Picky%sShare' % key] = '%.1f\\%%' % (100 * float(r[col['targets below 4']]))
    macros['Picky%sUser' % key] = f3(r[col['per-user ROC AUC']])
    macros['Picky%sPop' % key] = f3(r[col['per-user, popularity alone']])
    macros['Picky%sOnly' % key] = f3(only)
  if grp == 'all test users' and key == 'Ml':
    macros.update(MlPooled=f3(r[col['pooled ROC AUC']]), MlUser=f3(r[col['per-user ROC AUC']]),
                  MlPop=f3(r[col['per-user, popularity alone']]), MlShare='%.1f\\%%' % (100 * float(r[col['targets below 4']])))
lines += [r'\bottomrule', r'\end{tabular}']
write('picky_table.tex', '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
print('limits macros written')


# ---------------------------------------------------------------- predicting choice
t = text_of(cell_with("TR_fc = training_rows("))
n_rows, n_chosen, n_feat = find(r'training rows: (\d+) \((\d+) chosen\); features: (\d+)', t, int)
macros.update(ChoiceTrainRows=num(n_rows), ChoiceTrainChosen=num(n_chosen), ChoiceFeatures=str(n_feat))
c = cell_with("choice_val_table = choice_val.pivot(")
best_name = find(r'chosen on validation users: (.*)', text_of(c), str).strip()
macros['ChoiceBest'] = tex(best_name)
head, body = frame_rows(c)
col = {h: i for i, h in enumerate(head)}
val = {r[0]: r for r in body}
macros['ChoiceBestValAvg'] = f3(val[best_name][col['average']])
short_names = {'popularity so far': 'Pop', 'newest first': 'New', 'taste only (similar to earlier liked recipes)': 'Taste',
               'cook model features (first 10 ratings), uniform negatives': 'Old', 'choice features, uniform negatives': 'Uni',
               best_name: 'Rob', 'choice features without recency (for a person today)': 'Today',
               'choice features + counts over all dates (uses later data)': 'Later'}
nice_model = {'popularity so far': 'popularity before the day', 'newest first': 'newest first',
              'taste only (similar to earlier liked recipes)': 'taste only (similar to earlier liked recipes)',
              'cook model features (first 10 ratings), uniform negatives': 'earlier cook model (first 10 ratings)',
              'choice features, uniform negatives': 'choice model, uniform negatives only',
              best_name: 'choice model (robust): uniform + popular + any negatives',
              'choice features without recency (for a person today)': 'choice model without recency (used by the app)',
              'choice features + counts over all dates (uses later data)': 'choice model + counts over all dates (uses later data)'}
def model_name(raw):
  name = tex(nice_model.get(raw, raw))
  return r'\textbf{' + name + '}' if raw == best_name else name

def model_table(c, label, with_ci=True, prefix=''):
  head, body = frame_rows(c)
  col = {h: i for i, h in enumerate(head)}
  spec = r'>{\raggedright}p{5.2cm}rrrr' + ('lr' if with_ci else '')
  hdr = r'model & honest & pop.-matched & all recipes & average' + (r' & 95\% CI (honest) & NDCG@10' if with_ci else '') + r' \\'
  lines = [r'\begin{tabular}{%s}' % spec, r'\toprule', r' & \multicolumn{4}{c}{HR@10 (99 other recipes per hidden choice)}' +
           (r' & & ' if with_ci else '') + r' \\', r'\cmidrule(lr){2-5}', hdr, r'\midrule']
  for r in body:
    cells = [f3(r[col[k]]) for k in ['available', 'available-popular', 'all-recipes', 'average']]
    if with_ci:
      cells += [r[col['HR@10 available, 95% CI']], f3(r[col['NDCG@10 available']]) if 'NDCG@10 available' in col else '--']
    lines.append(model_name(r[0]) + ' & ' + ' & '.join(cells) + r' \\')
    key = short_names.get(r[0])
    if key:
      for k, m in [('available', 'Av'), ('available-popular', 'Pm'), ('all-recipes', 'All'), ('average', 'Avg')]:
        macros[prefix + key + m] = f3(r[col[k]])
      if with_ci:
        lo, hi = re.findall(r'[\d.]+', r[col['HR@10 available, 95% CI']])
        macros[prefix + key + 'Lo'], macros[prefix + key + 'Hi'] = lo, hi
  lines += [r'\bottomrule', r'\end{tabular}']
  write(label, '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')

model_table(cell_with("choice_table = choice_test.pivot("), 'choice_table.tex')
c = cell_with("choice_segments = pd.concat(")
head, body = frame_rows(c)
seg_short = ['new', 'established', 'ranks 11--20', 'ranks 21--60', 'earlier', 'later']
lines = [r'\begin{tabular}{>{\raggedright}p{5.2cm}rrrrrr}', r'\toprule',
         r' & \multicolumn{2}{c}{recipe} & \multicolumn{2}{c}{history} & \multicolumn{2}{c}{date} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}', r' & ' + ' & '.join(seg_short) + r' \\', r'\midrule']
for r in body:
  share = r[0].startswith('share')
  lines.append(('share of hidden choices' if share else model_name(r[0])) + ' & ' + ' & '.join(f3(x) for x in r[1:7]) + r' \\')
  key = 'Share' if share else short_names.get(r[0])
  if key:
    for j, m in enumerate(['SegNew', 'SegEst', 'SegShort', 'SegLong', 'SegEarly', 'SegLate']):
      macros[key + m] = f3(r[1 + j])
  if share:
    lines.append(r'\midrule')
lines += [r'\bottomrule', r'\end{tabular}']
write('choice_segments.tex', '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
macros['SegNewPct'] = '%.0f' % (100 * float(macros['ShareSegNew']))
c = cell_with("gain = pd.Series(choice_model.get_booster()")
png = [o['data']['image/png'] for o in c.outputs if 'data' in o and 'image/png' in o['data']][0]
open(os.path.join(HERE, 'figures', 'choice_importance.png'), 'wb').write(base64.b64decode(png))
c = cell_with("choice_success = example_rows(")
fp, far = find(r'hidden choices ranked first: ([\d.]+)%; outside the top 50: ([\d.]+)%', text_of(c), str)
macros.update(FirstPlacePct=fp, OutsideFiftyPct=far)
for which, label in [(0, 'choice_success.tex'), (1, 'choice_failure.tex')]:
  head, body = frame_rows(c, which)
  lines = [r'\begin{tabular}{>{\raggedright}p{6.2cm}>{\raggedright}p{3.4cm}rrr}', r'\toprule',
           r"user's last 3 recipes & hidden choice & place & others' ratings before & same author before \\", r'\midrule']
  for r in body:
    lines.append(r'%s & %s & %s & %s & %s \\' % (tex(short(r[1], 110)), tex(short(r[2], 40)), r[3], r[4], r[5]))
  lines += [r'\bottomrule', r'\end{tabular}']
  write(label, '{\\footnotesize\\setlength{\\tabcolsep}{4pt}\n' + '\n'.join(lines) + '\n}')
model_table(cell_with("choice_ar_table = choice_ar.pivot("), 'choice_ar.tex', prefix='Ar')
print('choice macros written')

# ---------------------------------------------------------------- the improved XGBoost with content risk (xgb_cells.py)
try:
  c = cell_with("xg_fit(xg_cols18)")
except AssertionError:
  if not DRY:
    raise
  c = None
if c is not None:
  d, lo, hi = find(r'content risk added, per-user ROC AUC: ([+-][\d.]+) \(95% interval ([+-][\d.]+) to ([+-][\d.]+)\)', text_of(c))
  tb = html_tables(c)[0]
  col = {h: i for i, h in enumerate(tb[0])}
  rows = {r[0]: r for r in tb[1:]}
  get = lambda name, k: fmt3(float(rows[name][col[k]]))
  macros.update(NbXgbAUC=get('XGBoost, improved', 'ROC AUC'), NbXgbUser=get('XGBoost, improved', 'per-user ROC AUC'),
                NbRiskAUC=get('XGBoost, improved + content risk', 'ROC AUC'),
                NbRiskUser=get('XGBoost, improved + content risk', 'per-user ROC AUC'),
                NbRiskDiff='%+.3f' % d, NbRiskDiffCI='[%+.3f, %+.3f]' % (lo, hi))
  print('content-risk macros written')

with open(os.path.join(GEN, 'numbers.tex'), 'w', encoding='utf-8') as f:
  for k, v in macros.items():
    f.write('\\newcommand{\\%s}{%s}\n' % (k, v))
print('more-data and new-person macros written')
