# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""A 'taster' that reads reviews without stars and rates them, to create more labeled data.
Everything is scored on the SAME real test ratings (Milestone 2 split); taster labels are never used for testing."""
import json, os, time
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier, XGBRegressor
from dev_env import load_env
import pref_lab, pref_data

t0 = time.time()
ns = load_env()
rr, users, is_test_m2 = ns['recipe_row'], ns['users'], ns['is_test']
test_ids = set(users[is_test_m2])
res = {}
def save():
    json.dump(res, open('../results/exp_taster.json', 'w'), indent=1, default=float)

# ------------------------------------------------------------------ 1. the taster: review text -> liked?
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'date', 'rating', 'review'])
raw = raw[raw['recipe_id'].isin(rr.index)].copy()
raw['review'] = raw['review'].fillna('')
starred = raw[raw['rating'] > 0]
train_rev = starred[~starred['user_id'].isin(test_ids)].sample(400000, random_state=0)
check_rev = starred[starred['user_id'].isin(test_ids)]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=300000, sublinear_tf=True, stop_words=None)
Xt = vec.fit_transform(train_rev['review'])
taster = LogisticRegression(C=4.0, max_iter=2000, solver='liblinear')
taster.fit(Xt, (train_rev['rating'] >= 4).astype(int))
p_check = taster.predict_proba(vec.transform(check_rev['review']))[:, 1]
res['taster'] = {'auc_on_test_users_starred_reviews': roc_auc_score(check_rev['rating'] >= 4, p_check)}
print('taster: ROC AUC %.3f for liked vs disliked from review text alone (test users\' starred reviews)  (%.0fs)' % (
    res['taster']['auc_on_test_users_starred_reviews'], time.time() - t0), flush=True)
# threshold: the one that gives the same liked share as the starred training reviews
p_train = taster.predict_proba(Xt)[:, 1]
thr = np.quantile(p_train, 1 - (train_rev['rating'] >= 4).mean())
words = np.array(vec.get_feature_names_out()); coef = taster.coef_[0]
print('words that mean "disliked":', ', '.join(words[np.argsort(coef)[:15]]))
print('words that mean "liked":   ', ', '.join(words[np.argsort(-coef)[:15]]))

# ------------------------------------------------------------------ 2. rate the reviews without stars
unrated = raw[(raw['rating'] == 0) & raw['review'].str.strip().ne('') & ~raw['user_id'].isin(test_ids)].copy()
unrated['p_like'] = taster.predict_proba(vec.transform(unrated['review']))[:, 1]
unrated['pseudo_liked'] = (unrated['p_like'] >= thr).astype(int)
res['unrated'] = {'n': len(unrated), 'share_rated_disliked_by_taster': 1 - unrated['pseudo_liked'].mean(),
                  'share_disliked_in_starred_data': (starred['rating'] <= 3).mean(), 'threshold': thr}
print('starless reviews rated: %d; taster calls %.1f%% of them disliked (starred data: %.1f%% disliked)' % (
    len(unrated), 100 * res['unrated']['share_rated_disliked_by_taster'], 100 * res['unrated']['share_disliked_in_starred_data']), flush=True)
save()

# ------------------------------------------------------------------ 3. use the new labels
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
hummus = pref_data.hummus_interactions(ns, R)
pseudo = pd.DataFrame({'user': unrated['user_id'].values, 'item': rr[unrated['recipe_id']].values,
                       'rating': np.where(unrated['pseudo_liked'] == 1, 5.0, 2.0), 'date': unrated['date'].values,
                       'p_like': unrated['p_like'].values})
pool_base = pd.concat([R.assign(rating=R['rating'].astype(float)), hummus], ignore_index=True)
pool_taster = pd.concat([pool_base, pseudo.drop(columns='p_like')], ignore_index=True)

def evaluate(name, pool, extra=None, soft=False, eval_neg=None, cook_extra=True):
    """like model (pooled, per-user AUC) and cook model (HR@10) on the real test targets.
    extra: additional (u, item, label) TRAINING rows for training users (never test users)."""
    S = pref_lab.make_split(data, 10, 11, 10, 60, pool_ratings=pool)
    T = S['targ']; te = S['is_test'][T['u'].values]; va = S['is_val'][T['u'].values]
    Xl = pref_lab.pair_features(S, T['u'].values, T['item'].values, use_reviews=False)
    Xtr, ytr, vtr = Xl[~te], T['y'].values[~te].astype(float), va[~te]
    ext_u = np.array([], int); ext_r = np.array([], int)
    if extra is not None:
        ext_u, ext_r, ext_y = extra['u'].values, extra['item'].values, extra['label'].values
        Xtr = pd.concat([Xtr, pref_lab.pair_features(S, ext_u, ext_r, use_reviews=False)], ignore_index=True)
        ytr = np.r_[ytr, ext_y if soft else (ext_y >= 0.5).astype(float)]
        vtr = np.r_[vtr, S['is_val'][ext_u]]
    m = XGBRegressor(objective='reg:logistic', n_estimators=1000, learning_rate=0.1, max_depth=6, reg_lambda=10.0,
                     tree_method='hist', random_state=67, early_stopping_rounds=50)
    m.fit(Xtr[~vtr], ytr[~vtr], eval_set=[(Xtr[vtr], ytr[vtr])], verbose=False)
    p = m.predict(Xl[te])
    out = {'pooled_auc': roc_auc_score(T['y'].values[te], p), 'per_user_auc': pref_lab.user_auc(T['u'].values[te], T['y'].values[te], p),
           'extra_rows': int(len(ext_u)), 'extra_disliked': int((extra['label'] < 0.5).sum()) if extra is not None else 0}
    # cook: positives = training targets (+ the extra reviewed recipes: reviewing = cooking)
    rng = np.random.default_rng(42)
    pu = np.r_[T['u'].values[~te], ext_u if cook_extra else []].astype(int)
    pr = np.r_[T['item'].values[~te], ext_r if cook_extra else []].astype(int)
    nu, nr = pref_lab.sample_negatives(S, np.repeat(pu, 3), 1, rng, 'uniform')
    cu, cr = np.r_[pu, nu], np.r_[pr, nr]; cy = np.r_[np.ones(len(pu)), np.zeros(len(nu))]
    Xc = pref_lab.pair_features(S, cu, cr, use_reviews=False)
    mc = XGBClassifier(objective='binary:logistic', **pref_lab.XGB)
    mc.fit(Xc[~S['is_val'][cu]], cy[~S['is_val'][cu]], eval_set=[(Xc[S['is_val'][cu]], cy[S['is_val'][cu]])], verbose=False)
    pos = T[te]
    test_users = np.flatnonzero(S['is_test'])
    if eval_neg is None:
        eval_neg = {how: pref_lab.sample_negatives(S, test_users, 99, np.random.default_rng(7 if how == 'uniform' else 8), how)
                    for how in ['uniform', 'popular']}
    ps = mc.predict_proba(pref_lab.pair_features(S, pos['u'].values, pos['item'].values, use_reviews=False))[:, 1]
    for how, (eu, er) in eval_neg.items():
        out['cook_hr10_' + how], _ = pref_lab.hit_ndcg(pos['u'].values, ps, eu,
                                                       mc.predict_proba(pref_lab.pair_features(S, eu, er, use_reviews=False))[:, 1])
    res[name] = out
    print('%-52s pooled %.4f  per-user %.4f  cook HR@10 %.4f  pop-matched %.4f  (+%d rows, %d disliked)  (%.0fs)' % (
        name, out['pooled_auc'], out['per_user_auc'], out['cook_hr10_uniform'], out['cook_hr10_popular'],
        out['extra_rows'], out['extra_disliked'], time.time() - t0), flush=True)
    save()
    return S, m, eval_neg

S0, teacher, EN = evaluate('baseline (Food.com + HUMMUS interactions)', pool_base)
evaluate('+ taster-rated reviews in the popularity counts', pool_taster, eval_neg=EN)
# extra training rows: training users' own starless reviews, labeled by the taster
uidx = pd.Series(np.arange(S0['n_u']), index=np.sort(S0['hist']['user'].unique()))
own = pseudo[pseudo['user'].isin(uidx.index)].copy()
own['u'] = uidx[own['user']].values
own = own[~S0['is_test'][own['u'].values]]
own['label'] = own['p_like']
evaluate('+ taster-rated own reviews as training rows', pool_base, extra=own[['u', 'item', 'label']], eval_neg=EN)
evaluate('+ both (popularity counts and training rows)', pool_taster, extra=own[['u', 'item', 'label']], eval_neg=EN)
evaluate('+ both, with the taster\'s probabilities as soft labels', pool_taster, extra=own[['u', 'item', 'label']], soft=True, eval_neg=EN)

# control: self-training (no new information) - the trained model labels random unrated recipes of training users
rng = np.random.default_rng(3)
tr_users = np.flatnonzero(~S0['is_test'])
su, sr = pref_lab.sample_negatives(S0, np.repeat(tr_users, 3), 1, rng, 'popular')
soft_y = teacher.predict(pref_lab.pair_features(S0, su, sr, use_reviews=False))
evaluate('control: self-training (model labels its own extra rows)', pool_base,
         extra=pd.DataFrame({'u': su, 'item': sr, 'label': soft_y}), soft=True, eval_neg=EN, cook_extra=False)
