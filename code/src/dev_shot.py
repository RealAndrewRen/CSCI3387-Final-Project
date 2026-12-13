# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# SUPERSEDED by dev_bundle.py (the app now lives in recipe_app.py); kept for reference, no longer runs as is.
# Dev only: start the notebook's app with the minimum state it needs, use it in Edge (Playwright), and save
# screenshots for the report (report/figures/app_*.png). Not part of the notebook.
import os, sys, time, matplotlib; matplotlib.use('Agg')
from dev_env import load_env, cells_of
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(os.path.dirname(HERE), 'report', 'figures')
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
exec(lim[2], ns)                                   # choice_lab
c2 = lim[3]
exec(c2[:c2.index('T_roll = targets(C_fc)')], ns)  # build C_fc only
exec("limits = {}", ns)
exec(lim[4], ns)                                   # the taster
exec("TR_fc = training_rows(C_fc, 3, 3, 2)\ncols_choice = [c for c in TR_fc['X'].columns if c not in LATER_DATA]\n"
     "cols_today = [c for c in cols_choice if c not in RECENCY]\n"
     "choice_today_model = fit_choice(TR_fc, cols_today, ('uniform', 'popular', 'any'))\ndel TR_fc", ns)
for src in [s for k, s in cells_of('app_cells.py') if k == 'code']:
    exec(src, ns)
url = ns['recipe_app'].local_url
print('app at', url, flush=True)

from playwright.sync_api import sync_playwright
with sync_playwright() as p:
    browser = p.chromium.launch(channel='msedge', headless=True)
    page = browser.new_page(viewport={'width': 1360, 'height': 900}, device_scale_factor=1.5)
    page.goto(url)
    page.wait_for_selector('text=What should I cook?', timeout=60000)
    page.wait_for_timeout(1500)
    page.locator('.gallery-item, .examples button, tr.tr-body').first.click()
    page.wait_for_timeout(1000)
    page.get_by_role('button', name='Recommend').click()
    page.wait_for_selector('text=recipes meet your limits', timeout=180000)
    page.wait_for_timeout(4000)                      # photos
    page.screenshot(path=os.path.join(FIG, 'app_results.png'), full_page=True)
    page.get_by_label('How was it?').fill('Way too salty and a bit dry. I would not make it again.')
    page.get_by_role('button', name='Send').click()
    page.wait_for_selector('text=The taster reads this', timeout=60000)
    page.wait_for_selector('text=recipes meet your limits', timeout=180000)
    page.wait_for_timeout(4000)
    page.screenshot(path=os.path.join(FIG, 'app_feedback.png'), full_page=True)
    print(page.locator('text=The taster reads this').first.inner_text())
    browser.close()
print('screenshots saved', flush=True)
