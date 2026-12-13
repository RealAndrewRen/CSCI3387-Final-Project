# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Check the 2026-12-03 notebook changes before the rebuild (development script; writes nothing into the notebook):
  1. xgb_cells.py with the content-risk features, on the Milestone 2 data: both models' rows, and xg_features() on
     recommender-style rows (what rec_cells.py calls);
  2. the dish-model fix in recipe_app.py (every dish phrase a recipe's name holds): the notebook's Reddit cells (data,
     dish model, test) run against the saved bundle with the fixed module, next to the same cells with the old matching.
Exits with code 1 if anything fails. usage: python dev_risk_dish_cells.py [xgb|reddit]"""
import os, sys, time, traceback, importlib
import numpy as np, pandas as pd
from dev_env import load_env, cells_of, ROOT
T0 = time.time()
log = lambda m: print('[%5.0fs] %s' % (time.time() - T0, m), flush=True)
HERE = os.path.dirname(os.path.abspath(__file__))
parts = sys.argv[1:] or ['xgb', 'reddit']
ok = True

if 'xgb' in parts:
    ns = load_env()
    try:
        code = [s for k, s in cells_of('xgb_cells.py') if k == 'code']
        for i, s in enumerate(code):
            exec(s, ns)
            log('xgb cell %d ran' % i)
        print(pd.DataFrame(ns['xg_rows']).set_index('model').round(4).to_string())
        sample = ns['test'].iloc[:500]
        X = pd.concat([ns['X_test_df'][ns['feature_cols']].iloc[:500].reset_index(drop=True), ns['xg_features'](sample)], axis=1)[ns['xg_cols']]
        p = np.mean([m.predict_proba(X)[:, 1] for m in ns['xg_models']], axis=0)
        assert np.allclose(p, ns['xg_test_prob'][:500], atol=1e-5), 'recommender-style features differ from the test rows'
        log('xg_features on recommender-style rows: %d columns, predictions match the test rows' % X.shape[1])
    except Exception:
        ok = False
        traceback.print_exc()
    del ns

if 'reddit' in parts:
    try:
        import joblib
        sys.path.insert(0, HERE)
        import recipe_app as ra
        code = [s for k, s in cells_of('app_cells.py') if k == 'code']
        data_cell = next(s for s in code if 'REDDIT_B64 =' in s[:400])
        dish_cell = next(s for s in code if s.startswith('# the dish model'))
        eval_cell = next(s for s in code if s.startswith('# Reddit test posts'))
        tables = {}
        for label in ('old matching (longest phrase)', 'fixed (every phrase)'):
            if label.startswith('old'):
                ra._all_phrases_fixed = ra._all_phrases
                ra._all_phrases = lambda text, vocab, max_n=3: sorted(set(ra._phrases(text, vocab, max_n)))
            else:
                ra._all_phrases = ra._all_phrases_fixed
            bundle = joblib.load(os.path.join(ROOT, 'recipe_app_bundle', ra.BUNDLE_FILE))
            bundle['match_cache'], bundle['extra_cache'] = {}, {}
            ra._start_learning(bundle, None)
            ns = {'ra': ra, 'app_bundle': bundle, 'recipe_name': bundle['recipe_name'], 'np': np, 'pd': pd}
            exec('import os, sys, re, json, collections, gzip, base64', ns)
            for s in (data_cell, dish_cell, eval_cell):
                exec(s, ns)
            tables[label] = ns['reddit_table']
            log('%s: %d recipes name a dish of the model' % (label, (ns['app_bundle']['dish_model']['recipe_dish'].getnnz(axis=1) > 0).sum()))
        for k, t in tables.items():
            print('---', k)
            print(t.round(3).to_string())
    except Exception:
        ok = False
        traceback.print_exc()

log('ALL OK' if ok else 'FAILED')
sys.exit(0 if ok else 1)
