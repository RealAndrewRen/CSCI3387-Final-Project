# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Dev only: check the saved app (recipe_app.py + bundle) against the notebook's previous app code, test that ratings
# are saved and learned from, and use the app in Edge (Playwright). Also leaves a fresh bundle in
# project_milestone3/recipe_app_bundle for running the app on this laptop. Not part of the notebook.
import os, sys, time, json, shutil, matplotlib; matplotlib.use('Agg')
import numpy as np, pandas as pd
from dev_env import load_env, cells_of, exec_cell, ROOT
T0 = time.time()
log = lambda *a: print('[%4.0fs]' % (time.time() - T0), *a, flush=True)
APP_DIR = os.path.join(ROOT, 'recipe_app_bundle')
TEST = os.path.join(ROOT, 'results', 'dev_work', 'app_test')
FIG = os.path.join(ROOT, 'report', 'figures')
shutil.rmtree(TEST, ignore_errors=True); os.makedirs(TEST)
if os.path.exists(os.path.join(APP_DIR, 'feedback.csv')):
    raise SystemExit('recipe_app_bundle/feedback.csv exists: keep the real ratings, not overwritten by a test')
os.environ['RECIPE_APP_DIR'] = APP_DIR

# ---- minimal notebook state for the app (as in dev_shot.py)
ns = load_env()
ns['display'] = lambda x: None
m4 = [s for k, s in cells_of('m4_cells.py') if k == 'code']
for i in (0, 1, 2): exec(m4[i], ns)
for src in [s for k, s in cells_of('rec_cells.py') if k == 'code']: exec(src, ns)
pref = [s for k, s in cells_of('pref_cells.py') if k == 'code']
for i in (1, 2): exec(pref[i], ns)
exec("pref_fc, review_vec = foodcom(globals(), with_reviews=False)\npref_res = {}", ns)
more = [s for k, s in cells_of('more_cells.py') if k == 'code']
exec(more[1].replace("pref_res['+ HUMMUS interactions'], S_app", "pref_res['h'], S_app").replace("R_fc)", "pref_fc['ratings'])")
     .replace("R_fc.assign(rating=R_fc['rating']", "pref_fc['ratings'].assign(rating=pref_fc['ratings']['rating']"), ns)
lim = [s for k, s in cells_of('limits_cells.py') if k == 'code']
exec(lim[2], ns)
c2 = lim[3]
exec(c2[:c2.index('T_roll = targets(C_fc)')], ns)
exec("limits = {}", ns)
exec(lim[4], ns)
exec("TR_fc = training_rows(C_fc, 3, 3, 2)\ncols_choice = [c for c in TR_fc['X'].columns if c not in LATER_DATA]\n"
     "cols_today = [c for c in cols_choice if c not in RECENCY]\n"
     "choice_today_model = fit_choice(TR_fc, cols_today, ('uniform', 'popular', 'any'))\ndel TR_fc", ns)
log('notebook state ready')

# ---- 1. the previous app code (reference)
old = [s for k, s in cells_of(os.path.join(ROOT, 'results', 'legacy', 'app_cells_before_bundle.py')) if k == 'code']
for src in old[:5]:
    exec(src, ns)
ref = {'taco': ns['res_taco']['recipes'][:30].copy(), 'baker': ns['res_baker']['recipes'][:30].copy(),
       'shared': dict(ns['side_by_side'])}
# (reference card HTML no longer compared; see below)
liked, disliked = ns['res_taco']['liked'], ns['res_taco']['disliked']
cand = np.r_[ns['res_taco']['recipes'][:400], ns['res_baker']['recipes'][:400]]
P, u = ns['add_person'](ns['S_app'], liked, disliked)
ref_X = ns['person_choice_features'](P, u, liked, disliked, cand)
log('reference (previous code) done')

# ---- 2. the new code, exactly as the notebook runs it (cwd = a test folder, as in Colab)
os.chdir(TEST)
new = [s for k, s in cells_of('app_cells.py') if k == 'code']
t = time.time()
for src in new[:6]:                      # details, writefile, save bundle, three examples
    exec_cell(src, ns)
log('new cells ran (%.0fs); bundle folder:' % (time.time() - t), sorted(os.listdir(APP_DIR)))
ra, B = ns['ra'], ns['app_bundle']
same = lambda a, b: len(a) == len(b) and bool(np.all(np.asarray(a) == np.asarray(b)))
checks = {'taco top 30 same': same(ns['res_taco']['recipes'][:30], ref['taco']),
          'baker top 30 same': same(ns['res_baker']['recipes'][:30], ref['baker']),
          'shared lists same': ns['side_by_side'] == ref['shared']}
# (the card HTML matched the previous code exactly on 2026-11-23; the cards were restyled on 2026-11-29 for dark
# browser themes and a one-screen layout, so the HTML is no longer compared)
new_X = ra.person_features(B, liked, disliked, cand)
cols = sorted(set(B['choice_model'].feature_cols_) | set(B['like_model'].feature_names_in_))
diff = {c: float(np.nanmax(np.abs(new_X[c].values.astype(float) - ref_X[c].values.astype(float)))) for c in cols}
nan_same = all(np.array_equal(np.isnan(new_X[c].values), np.isnan(ref_X[c].values)) for c in cols)
checks['features identical (%d columns)' % len(cols)] = max(diff.values()) == 0 and nan_same
if max(diff.values()) > 0:
    log('largest feature differences:', sorted(diff.items(), key=lambda kv: -kv[1])[:5])

# ---- 3. a fresh process-like load from disk
t = time.time()
B2 = ra.load_bundle(APP_DIR)
load_s = time.time() - t
r2 = ra.recommend(B2, ['chicken enchiladas', 'beef tacos', 'mexican rice'], ['tuna casserole'],
                  {'chicken breast': None, 'onion': None, 'tortilla': None, 'cheddar': None, 'garlic': None, 'tomato': 2,
                   'sour cream': 1}, budget=8, max_minutes=45, min_servings=4)
checks['reloaded bundle gives the same list'] = same(r2['recipes'][:30], ref['taco'])
log('loaded from disk in %.1fs; size %.0f MB' % (load_s, sum(os.path.getsize(os.path.join(APP_DIR, f)) for f in os.listdir(APP_DIR)) / 1e6))

# ---- 4. learning from ratings (simulated people who care about using their pantry), in a test folder
fb_dir = os.path.join(TEST, 'fb_sim'); os.makedirs(fb_dir)
ra.attach(B2, fb_dir)
rng = np.random.default_rng(0)
pantries = [{'chicken breast': None, 'onion': None, 'garlic': None, 'tomato': None, 'rice': None},
            {'egg': None, 'milk': None, 'flour': None, 'butter': None, 'sugar': None, 'banana': 1},
            {'pasta': None, 'tomato': None, 'garlic': None, 'spinach': 2, 'cheddar': None}]
likes_pool = [['chicken enchiladas', 'mexican rice'], ['banana bread', 'blueberry muffins'], ['spaghetti', 'lasagna']]
w_before = dict(B2['weights'])
for i in range(60):
    k = i % 3
    res = ra.recommend(B2, likes_pool[k], [], pantries[k], budget=10)
    parts = res['parts'].iloc[:6]
    up = (parts['pantry'] >= parts['pantry'].median()).values         # these simulated people like pantry-heavy picks
    ra.record_ratings(B2, [{'item': int(r), 'liked': int(up[j]), 'source': 'sim', 'shown_rank': j + 1,
                            **{p: float(parts[p].iloc[j]) for p in ra.PARTS}} for j, r in enumerate(res['recipes'][:6])])
w_after = dict(B2['weights'])
fb = pd.read_csv(os.path.join(fb_dir, 'feedback.csv'))
checks['ratings saved to feedback.csv'] = len(fb) == 360
checks['pantry weight went up'] = w_after['pantry'] > w_before['pantry']
checks['community score set for rated recipes'] = np.abs(B2['community']).max() > 0
log('weights before', {k: round(v, 2) for k, v in w_before.items()}, 'after 360 ratings', {k: round(v, 2) for k, v in w_after.items()})
B3 = ra.load_bundle(APP_DIR); ra.attach(B3, fb_dir)
checks['learning survives a restart'] = B3['n_learned'] == 360 and np.allclose(list(B3['weights'].values()), list(w_after.values()))
del B3

# ---- 5. the web app in Edge: recommend, rate two picks, save, then the cooked-it note
ui_dir = os.path.join(TEST, 'fb_ui'); os.makedirs(ui_dir)
ra.attach(B2, ui_dir)
app = ra.build_app(B2)
app.launch(share=False, inline=False, inbrowser=False, prevent_thread_lock=True, quiet=True)
url = app.local_url
from playwright.sync_api import sync_playwright
ui = {}
with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(viewport={'width': 1360, 'height': 900}, device_scale_factor=1.5)
    page.goto(url)
    page.wait_for_selector('text=What should I cook?', timeout=60000)
    page.wait_for_timeout(1500)
    page.get_by_text(ra.EXAMPLE_LABELS[0]).first.click()       # the examples are named buttons in the "You" tab
    page.wait_for_timeout(1000)
    page.get_by_role('button', name='Recommend').click()
    page.wait_for_function("document.body.innerText.includes('recipes meet your limits')", timeout=180000)
    page.wait_for_timeout(3000)
    first_before = page.locator('a[target=_blank]').first.inner_text()
    page.get_by_role('tab', name='Rate').click()           # the ratings are in their own tab
    page.wait_for_timeout(800)
    ui['radio labels'] = [page.get_by_text(ra.UP).nth(i).is_visible() for i in range(6)]
    page.get_by_text(ra.UP).nth(0).click()
    page.get_by_text(ra.DOWN).nth(1).click()
    page.screenshot(path=os.path.join(TEST, 'ui_rating.png'), full_page=True)
    page.get_by_role('button', name='Save ratings').click()
    page.wait_for_selector('text=Saved 2 ratings', timeout=60000)
    page.wait_for_timeout(2500)
    page.wait_for_function("document.body.innerText.includes('recipes meet your limits')", timeout=180000)
    page.wait_for_timeout(3000)
    ui['message'] = page.locator('text=Saved 2 ratings').first.inner_text()
    ui['first card before'], ui['first card after'] = first_before, page.locator('a[target=_blank]').first.inner_text()
    ui['radios reset'] = not page.get_by_label(ra.UP).nth(0).is_checked()
    page.screenshot(path=os.path.join(TEST, 'ui_after_rating.png'), full_page=True)
    page.screenshot(path=os.path.join(FIG, 'app_results.png'), full_page=True)
    page.get_by_role('tab', name='Cooked').click()
    page.wait_for_timeout(800)
    page.get_by_label('How was it?').fill('Way too salty and a bit dry. I would not make it again.')
    page.get_by_role('button', name='Send').click()
    page.wait_for_selector('text=The taster reads this', timeout=60000)
    page.wait_for_timeout(4000)
    ui['note message'] = page.locator('text=The taster reads this').first.inner_text()
    page.screenshot(path=os.path.join(TEST, 'ui_after_note.png'), full_page=True)
    browser.close()
fb = pd.read_csv(os.path.join(ui_dir, 'feedback.csv'))
checks['UI: two ratings + one note saved'] = len(fb) == 3 and list(fb['source']) == ['thumbs', 'thumbs', 'note']
checks['UI: rated recipe left the list'] = ui['first card after'] != ui['first card before']
checks['UI: parts saved with each rating'] = fb.loc[fb['source'] == 'thumbs', ra.PARTS].notna().all().all()
log('UI:', json.dumps(ui, ensure_ascii=True)[:1200])
log('feedback rows:\n' + fb[['recipe', 'liked', 'source', 'shown_rank'] + ra.PARTS].round(3).to_string())
app.close()

for k, v in checks.items():
    log('%-45s %s' % (k, 'OK' if v else 'FAILED'))
log('all checks passed' if all(checks.values()) else 'SOME CHECKS FAILED')
