# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Do the improved-XGBoost features hold up on other datasets? External validation of src/exp_xgb.py on Food.com,
Allrecipes (Gao et al. 2020) and MovieLens-1M, all through the preference pipeline's split (pref_lab.make_split: the
first 10 ratings are the history, ratings 11-60 the targets, 20% test users, popularity and co-raters from users who
are neither example users nor targets, so nothing is left out and nothing leaks).
The like model (pref_lab's XGBoost on pair_features, without reviews) is compared with the same model plus the new
features every dataset supports: the spread of the user's first 10 ratings, their last 3, their share of 1-2 ratings,
how long the history took and how long ago it ended, the year, the target's position, and the item's mean rating and
its spread among pool users. (Food.com's author and dislike co-rater features have no counterpart elsewhere.)
usage: python exp_validate.py [names...]   (writes ../results/exp_validate.json; waits while free RAM < 5 GB)"""
import json, os, sys, time
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, '..', 'results', 'exp_validate.json')
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)


def wait_for_ram(gb=5.0, max_hours=3):
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [('dwLength', ctypes.c_ulong), ('dwMemoryLoad', ctypes.c_ulong), ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong), ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong), ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong), ('ullAvailExtendedVirtual', ctypes.c_ulonglong)]
    t = time.time()
    while time.time() - t < max_hours * 3600:
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        if m.ullAvailPhys / 2 ** 30 >= gb:
            return
        log('free RAM %.1f GB < %.0f GB: waiting' % (m.ullAvailPhys / 2 ** 30, gb))
        time.sleep(120)


def user_auc(u, y, p):
    d = pd.DataFrame({'u': u, 'y': np.asarray(y, float), 'p': p})
    d['rk'] = d.groupby('u')['p'].rank(method='average')
    g = d.assign(rp=d['rk'] * d['y']).groupby('u').agg(npos=('y', 'sum'), n=('y', 'size'), rp=('rp', 'sum'))
    g = g[(g['npos'] > 0) & (g['npos'] < g['n'])]
    return float(((g['rp'] - g['npos'] * (g['npos'] + 1) / 2) / (g['npos'] * (g['n'] - g['npos']))).mean())


def new_features(S, data, T):
    day = lambda d: pd.to_datetime(d).values.astype('datetime64[D]').astype(np.int64)
    hist, n_u, k = S['hist'], S['n_u'], S['k']
    g = hist.groupby('u')
    hu = pd.DataFrame({'u_std': g['rating'].std(ddof=0), 'u_last3': g['rating'].apply(lambda s: s.values[-3:].mean()),
                       'u_frac_low': g['rating'].apply(lambda s: (s.values <= 2).mean())}).reindex(range(n_u))
    hd = pd.DataFrame({'u': hist['u'].values, 'd': day(hist['date'])}).groupby('u')['d'].agg(['min', 'max']).reindex(range(n_u))
    R = data['ratings']
    pool = R[~R['user'].isin(set(hist['user'].unique()))]
    pool = pool[pool['rating'].notna()]
    n = S['n_items']
    c = np.bincount(pool['item'], minlength=n).astype(float)
    s1 = np.bincount(pool['item'], pool['rating'].astype(float), minlength=n)
    s2 = np.bincount(pool['item'], pool['rating'].astype(float) ** 2, minlength=n)
    gm = pool['rating'].mean()
    u, r, t = T['u'].values, T['item'].values, day(T['date'])
    X = pd.DataFrame({'u_std': hu['u_std'].values[u], 'u_last3': hu['u_last3'].values[u], 'u_frac_low': hu['u_frac_low'].values[u],
                      'u_hist_span': hd['max'].values[u] - hd['min'].values[u], 't_since_hist': t - hd['max'].values[u],
                      't_position': T['rank'].values - k, 't_year': t / 365.25,
                      'r_mean_stars': (s1[r] + 5 * gm) / (c[r] + 5),
                      'r_std_stars': np.where(c[r] > 1, np.sqrt(np.clip(s2[r] / np.maximum(c[r], 1) - (s1[r] / np.maximum(c[r], 1)) ** 2, 0, None)), np.nan)})
    return X.astype(np.float32)


def evaluate(name, data, max_users=None):
    from pref_lab import make_split, pair_features, fit_xgb
    t = time.time()
    S = make_split(data, 10, 11, 10, 60, max_users=max_users)
    T = S['targ'].reset_index(drop=True)
    te, va = S['is_test'][T['u'].values], S['is_val'][T['u'].values]
    y, u = T['y'].values, T['u'].values
    base = pair_features(S, u, T['item'].values, use_reviews=False).reset_index(drop=True)
    full = pd.concat([base, new_features(S, data, T)], axis=1)
    log('%s: %d example users, %d targets (%d test), %.0f%% liked; features %d -> %d (%.0fs)' % (
        name, S['n_u'], len(T), te.sum(), 100 * y.mean(), base.shape[1], full.shape[1], time.time() - t))
    res = {'users': int(S['n_u']), 'test_targets': int(te.sum()), 'liked_share': float(y.mean())}
    probs = {}
    for key, X in [('base', base), ('new', full)]:
        ps = []
        for seed in [67, 1, 2]:
            import pref_lab
            old = dict(pref_lab.XGB)
            pref_lab.XGB['random_state'] = seed
            m = fit_xgb(X[~te], y[~te], va[~te])
            pref_lab.XGB.clear(); pref_lab.XGB.update(old)
            ps.append(m.predict_proba(X[te])[:, 1])
        probs[key] = np.mean(ps, axis=0)
        res[key] = {'pooled_auc': float(roc_auc_score(y[te], probs[key])), 'per_user_auc': user_auc(u[te], y[te], probs[key])}
    res['popularity_per_user_auc'] = user_auc(u[te], y[te], base['pop_like_rate'].values[te])
    res['popularity_pooled_auc'] = float(roc_auc_score(y[te], base['pop_like_rate'].values[te]))
    ut = u[te]; yt = y[te]
    users = np.unique(ut)
    pos = pd.Series(np.arange(len(ut))).groupby(ut).apply(np.array).reindex(users).values
    per = pd.DataFrame({'u': ut, 'y': yt, 'a': probs['new'], 'b': probs['base']}).groupby('u').apply(
        lambda d: roc_auc_score(d['y'], d['a']) - roc_auc_score(d['y'], d['b']) if 0 < d['y'].sum() < len(d) else np.nan).reindex(users).values
    rng = np.random.default_rng(0)
    bp, bu = [], []
    for _ in range(500):
        s = rng.integers(0, len(users), len(users)); idx = np.concatenate(pos[s])
        bp.append(roc_auc_score(yt[idx], probs['new'][idx]) - roc_auc_score(yt[idx], probs['base'][idx]))
        bu.append(np.nanmean(per[s]))
    q = lambda x: [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
    res['diff_pooled'] = res['new']['pooled_auc'] - res['base']['pooled_auc']; res['diff_pooled_ci'] = q(bp)
    res['diff_per_user'] = float(np.nanmean(per)); res['diff_per_user_ci'] = q(bu)
    log('%s: base %.4f / %.4f, + new features %.4f / %.4f (pooled / per-user); diff %+.4f %s, %+.4f %s; popularity per-user %.4f' % (
        name, res['base']['pooled_auc'], res['base']['per_user_auc'], res['new']['pooled_auc'], res['new']['per_user_auc'],
        res['diff_pooled'], np.round(res['diff_pooled_ci'], 4), res['diff_per_user'], np.round(res['diff_per_user_ci'], 4),
        res['popularity_per_user_auc']))
    return res


if __name__ == '__main__':
    import pref_data
    names = sys.argv[1:] or ['MovieLens-1M', 'Allrecipes', 'Food.com']
    out = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in names:
        wait_for_ram()
        if name == 'MovieLens-1M':
            data = pref_data.movielens_1m()
            out[name] = evaluate(name, data, max_users=3000)     # as in the notebook: the other users are the pool
        elif name == 'Allrecipes':
            data = pref_data.allrecipes()
            out[name] = evaluate(name, data, max_users=10000)
        else:
            from dev_env import load_env
            data, _ = pref_data.foodcom(load_env(), with_reviews=False)
            out[name] = evaluate(name, data)
        del data
        json.dump(out, open(OUT, 'w'), indent=1, default=float)
    log('done')
