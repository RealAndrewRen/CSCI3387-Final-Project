# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""B6 ablation: the single-prompt Claude model (claude_single_prompt/) without the features built from the user's own
test rows (how many, their dates and gaps, same-day activity, the other target recipes). A deployed recommender does
not know which recipes a person will rate later, or when, so these features are not available to our models.
Reuses the agent's code unchanged; writes claude_single_prompt/predictions_no_target_rows.csv and prints the CV score.
usage: python claude_ablation.py"""
import os, sys, time
import numpy as np, pandas as pd

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'claude_single_prompt')
sys.path.insert(0, D)
os.chdir(D)
from cv import feature_cols, run_cv, report                      # noqa: E402
from features import CACHE, K_FOLDS, Data, build_features         # noqa: E402
from models import fit_models, predict_models                     # noqa: E402

TARGET_ROWS = ['u_n_targets', 't_pos', 't_span', 't_d_from_first', 't_gap_prev', 't_gap_next', 'u_sameday', 'u_week',
               'u_day_frac', 'uc_t_n', 'u_n_contribs', 'cos_t']
t0 = time.time()
F = pd.read_parquet(CACHE + 'train_feat.parquet')
cols = feature_cols(F, exclude=TARGET_ROWS)
print('%d features (dropped %d)' % (len(cols), len(feature_cols(F)) - len(cols)), flush=True)
oof = run_cv(F, cols, verbose=False)
report(F, oof, 'without the user\'s own test rows (CV, 1 seed)')
models = fit_models(F, cols)
data = Data()
preds = [predict_models(models, build_features(data, data.pool_without(k), data.Q)[cols]) for k in range(K_FOLDS)]
out = pd.DataFrame({'row_id': data.Q.row_id.values, 'p_liked': np.mean(preds, axis=0)})
out.to_csv(os.path.join(D, 'predictions_no_target_rows.csv'), index=False)
print('wrote predictions_no_target_rows.csv in %.1f min' % ((time.time() - t0) / 60))
