# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""Data loading, rating pools and per-row feature construction."""
import numpy as np
import pandas as pd
import scipy.sparse as sp

D = "~/Classes/ML_Projects/claude_single_prompt/"
CACHE = D + "cache/"
EPOCH = pd.Timestamp("1970-01-01")
BIG = 100000  # date (days) < BIG, used for (recipe, date) sort keys
K_FOLDS = 5


def to_days(s):
    """Date strings to integer days since 1970."""
    return (pd.to_datetime(s) - EPOCH).dt.days.astype(np.int64)


class Data:
    """All raw tables with integer recipe / user indices."""

    def __init__(self):
        self.rf = pd.read_parquet(CACHE + "recipes_feat.parquet")
        self.X = sp.load_npz(CACHE + "recipes_tfidf.npz").tocsr()
        rid_to_idx = pd.Series(np.arange(len(self.rf)), index=self.rf.recipe_id.values)
        H = pd.read_csv(D + "histories.csv")
        T = pd.read_csv(D + "train.csv")
        O = pd.read_csv(D + "other_ratings.csv")
        Q = pd.read_csv(D + "test.csv")
        users = pd.Index(pd.unique(np.concatenate([O.user_id.values, H.user_id.values, Q.user_id.values])))
        self.n_users = len(users)
        self.n_recipes = len(self.rf)
        for df in (H, T, O, Q):
            df["d"] = to_days(df["date"])
            df["r"] = rid_to_idx.loc[df.recipe_id.values].values
            df["u"] = users.get_indexer(df.user_id.values)
        self.H, self.T, self.O, self.Q = H, T, O, Q
        test_users = set(Q.user_id)
        hist_keys = set(zip(H.user_id, H.recipe_id))
        # full pool: every known rating once
        A = pd.concat([O, T, H[H.user_id.isin(test_users)]], ignore_index=True)
        A["is_hist"] = [k in hist_keys for k in zip(A.user_id, A.recipe_id)]
        self.A = A[["u", "r", "d", "stars", "is_hist"]].copy()
        # contributor of each recipe as a user index (-1 if the contributor never rated)
        self.contrib_u = users.get_indexer(self.rf.contributor_id.values)
        self.contrib_code = pd.factorize(self.rf.contributor_id.values)[0]
        # fold of each training user
        tr_users = np.sort(T.user_id.unique())
        rng = np.random.RandomState(42)
        fold = rng.randint(0, K_FOLDS, len(tr_users))
        self.user_fold = pd.Series(fold, index=tr_users)
        T["fold"] = T.user_id.map(self.user_fold).values

    def pool_without(self, fold):
        """Pool with the non-history ratings of training users in `fold` removed (None = full pool)."""
        if fold is None:
            return self.A
        users_k = self.user_fold.index[self.user_fold.values == fold]
        uk = np.isin(self.A.u.values, self.H.loc[self.H.user_id.isin(users_k), "u"].unique())
        return self.A[~uk | self.A.is_hist.values]


def baseline_biases(pool, n_users, n_recipes, y, lam_u=3.0, lam_i=5.0, iters=12):
    """Global mean + user bias + item bias fitted by alternating ridge updates."""
    u, r = pool.u.values, pool.r.values
    mu = y.mean()
    bu = np.zeros(n_users)
    bi = np.zeros(n_recipes)
    nu = np.bincount(u, minlength=n_users)
    ni = np.bincount(r, minlength=n_recipes)
    for _ in range(iters):
        bi = np.bincount(r, weights=y - mu - bu[u], minlength=n_recipes) / (ni + lam_i)
        bu = np.bincount(u, weights=y - mu - bi[r], minlength=n_users) / (nu + lam_u)
    return mu, bu, bi


def range_sums(keys, cums, lo, hi):
    """Counts and column sums of sorted rows with lo <= key < hi."""
    a = np.searchsorted(keys, lo, "left")
    b = np.searchsorted(keys, hi, "left")
    return b - a, [c[b] - c[a] for c in cums]


def build_features(data, pool, tg):
    """Features for target rows tg (u, r, d) using ratings in pool and histories in data.H.

    tg rows of the same user are also used as implicit context (their recipes and dates, never stars).
    """
    rf = data.rf
    nU, nR = data.n_users, data.n_recipes
    H = data.H
    f = pd.DataFrame(index=tg.index)
    u, r, d = tg.u.values, tg.r.values, tg.d.values
    ps = pool.stars.values.astype(float)
    pl = (ps >= 4).astype(float)
    plow = (ps <= 2).astype(float)
    pu, pr, pd_ = pool.u.values, pool.r.values, pool.d.values

    # recipe totals
    rn = np.bincount(pr, minlength=nR).astype(float)
    rs = np.bincount(pr, weights=ps, minlength=nR)
    rl = np.bincount(pr, weights=pl, minlength=nR)
    rs2 = np.bincount(pr, weights=ps ** 2, minlength=nR)
    rlow = np.bincount(pr, weights=plow, minlength=nR)
    prior_like = pl.mean()
    f["r_n"] = rn[r]
    f["r_mean"] = np.where(rn[r] > 0, rs[r] / np.maximum(rn[r], 1), np.nan)
    f["r_like"] = np.where(rn[r] > 0, rl[r] / np.maximum(rn[r], 1), np.nan)
    f["r_dis_n"] = (rn - rl)[r]
    f["r_low_n"] = rlow[r]
    f["r_like_b"] = (rl[r] + 5 * prior_like) / (rn[r] + 5)
    f["r_std"] = np.where(rn[r] > 1, np.sqrt(np.maximum(rs2[r] / np.maximum(rn[r], 1) - (rs[r] / np.maximum(rn[r], 1)) ** 2, 0)), np.nan)

    # debiased recipe / user effects
    mu_s, bu_s, bi_s = baseline_biases(pool, nU, nR, ps)
    mu_l, bu_l, bi_l = baseline_biases(pool, nU, nR, pl, lam_u=5.0, lam_i=10.0)
    f["r_bi_star"] = bi_s[r]
    f["r_bi_like"] = bi_l[r]
    f["u_bu_star"] = bu_s[u]
    f["u_bu_like"] = bu_l[u]
    # rater leniency of the recipe's audience
    f["r_rater_bu"] = np.where(rn[r] > 0, np.bincount(pr, weights=bu_s[pu], minlength=nR)[r] / np.maximum(rn[r], 1), np.nan)
    # item effects under weaker / stronger shrinkage, low-star counts, and the verdict of strict raters
    f["r_bi_star_l2"] = baseline_biases(pool, nU, nR, ps, lam_i=2.0)[2][r]
    f["r_bi_star_l20"] = baseline_biases(pool, nU, nR, ps, lam_i=20.0)[2][r]
    for sv in (1, 2, 3):
        f[f"r_n{sv}"] = np.bincount(pr, weights=(ps == sv).astype(float), minlength=nR)[r]
    strict = bu_s[pu] < -0.1
    res = ps - mu_s - bu_s[pu]
    n_st = np.bincount(pr[strict], minlength=nR).astype(float)
    f["r_n_strict"] = n_st[r]
    f["r_res_strict"] = (np.bincount(pr[strict], weights=res[strict], minlength=nR)[r] + 0.0) / (n_st[r] + 3.0)

    # recipe ratings before / on / after the target date and in a +-3 day window
    order = np.lexsort((pd_, pr))
    keys = pr[order].astype(np.int64) * BIG + pd_[order]
    cums = [np.concatenate([[0], np.cumsum(x[order])]) for x in (ps, pl)]
    base = r.astype(np.int64) * BIG
    nb, (sb, lb) = range_sums(keys, cums, base, base + d)
    na, (sa, la) = range_sums(keys, cums, base + d + 1, base + BIG)
    n0, _ = range_sums(keys, cums, base + d, base + d + 1)
    nw, (sw, lw) = range_sums(keys, cums, base + d - 3, base + d + 4)
    n90, (s90, l90) = range_sums(keys, cums, base + d - 90, base + d + 91)
    f["r_n_before"] = nb
    f["r_like_before"] = np.where(nb > 0, lb / np.maximum(nb, 1), np.nan)
    f["r_mean_before"] = np.where(nb > 0, sb / np.maximum(nb, 1), np.nan)
    f["r_n_after"] = na
    f["r_like_after"] = np.where(na > 0, la / np.maximum(na, 1), np.nan)
    f["r_n_sameday"] = n0
    f["r_n_week"] = nw
    f["r_like_week"] = np.where(nw > 0, lw / np.maximum(nw, 1), np.nan)
    f["r_n_90"] = n90
    f["r_like_90"] = np.where(n90 > 0, l90 / np.maximum(n90, 1), np.nan)
    first = np.full(nR, np.nan)
    first_d = pd.Series(pd_).groupby(pr).min()
    first[first_d.index.values] = first_d.values
    f["r_days_since_first"] = d - first[r]
    f["r_age"] = d - rf.submitted.values[r]

    # static recipe content
    for c in ["minutes", "n_steps", "n_ingredients", "nut_cal", "nut_fat", "nut_sugar", "nut_sodium", "nut_protein",
              "nut_satfat", "nut_carbs", "n_tags", "desc_len", "name_len", "steps_len", "submitted"] + [f"svd{i}" for i in range(16)]:
        f[c] = rf[c].values[r]

    # contributor stats over the contributor's other recipes
    cc = data.contrib_code
    nC = cc.max() + 1
    cn = np.bincount(cc[pr], minlength=nC).astype(float)
    cs = np.bincount(cc[pr], weights=ps, minlength=nC)
    cl = np.bincount(cc[pr], weights=pl, minlength=nC)
    cbi = np.bincount(cc, weights=bi_s, minlength=nC)
    n_rec_c = np.bincount(cc, minlength=nC)
    c = cc[r]
    con = cn[c] - rn[r]
    f["c_n"] = con
    f["c_like"] = np.where(con > 0, (cl[c] - rl[r]) / np.maximum(con, 1), np.nan)
    f["c_mean"] = np.where(con > 0, (cs[c] - rs[r]) / np.maximum(con, 1), np.nan)
    f["c_n_recipes"] = n_rec_c[c]
    f["c_bi_mean"] = np.where(n_rec_c[c] > 1, (cbi[c] - bi_s[r]) / np.maximum(n_rec_c[c] - 1, 1), np.nan)
    # contributor as a rater
    cu = data.contrib_u[r]
    un = np.bincount(pu, minlength=nU).astype(float)
    us = np.bincount(pu, weights=ps, minlength=nU)
    f["c_given_n"] = np.where(cu >= 0, un[np.maximum(cu, 0)], 0)
    f["c_given_mean"] = np.where((cu >= 0) & (un[np.maximum(cu, 0)] > 0), us[np.maximum(cu, 0)] / np.maximum(un[np.maximum(cu, 0)], 1), np.nan)

    # user-level history features (history stars are known for all users)
    hs = H.stars.values.astype(float)
    hr = H.r.values
    hu = H.u.values
    # recipe mean of history recipes excluding the user's own rating (history ratings are in every pool)
    own_excl_n = rn[hr] - 1
    rmean_ex = np.where(own_excl_n > 0, (rs[hr] - hs) / np.maximum(own_excl_n, 1), np.nan)
    hdf = pd.DataFrame({"u": hu, "s": hs, "l": (hs >= 4).astype(float), "low": (hs <= 2).astype(float),
                        "res": hs - rmean_ex, "rm": rmean_ex, "d": H.d.values, "c": cc[hr]})
    g = hdf.groupby("u")
    ustat = pd.DataFrame({"h_mean": g.s.mean(), "h_like": g.l.mean(), "h_low": g.low.sum(), "h_dis": (1 - g.l.mean()) * 10, "h_min": g.s.min(),
                          "h_res": g.res.mean(), "h_rm": g.rm.mean(), "h_first": g.d.min(), "h_last": g.d.max()})
    us_ = ustat.reindex(u)
    f["u_h_mean"] = us_.h_mean.values
    f["u_h_like"] = us_.h_like.values
    f["u_h_low"] = us_.h_low.values
    f["u_h_dis"] = us_.h_dis.values
    f["u_h_min"] = us_.h_min.values
    f["u_h_res"] = us_.h_res.values
    f["u_h_rm"] = us_.h_rm.values
    f["r_minus_u_rm"] = f["r_mean"].values - us_.h_rm.values
    f["d_since_hist"] = d - us_.h_last.values
    f["hist_span"] = (us_.h_last - us_.h_first).values
    # history ratings for this recipe's contributor
    hc = hdf.groupby(["u", "c"]).s.agg(["size", "mean"])
    idx = pd.MultiIndex.from_arrays([u, c])
    hcm = hc.reindex(idx)
    f["uc_h_n"] = hcm["size"].fillna(0).values
    f["uc_h_mean"] = hcm["mean"].values

    # implicit context from the user's own target rows (recipes and dates only)
    t = pd.DataFrame({"u": u, "d": d, "c": c, "i": np.arange(len(u))})
    gt = t.groupby("u")
    n_t = gt.d.transform("size").values
    f["u_n_targets"] = n_t
    f["t_pos"] = gt.d.rank(method="average").values / n_t
    f["t_span"] = (gt.d.transform("max") - gt.d.transform("min")).values
    f["t_d_from_first"] = d - gt.d.transform("min").values
    ts = t.sort_values(["u", "d", "i"])
    prev = ts.groupby("u").d.shift(1)
    nxt = ts.groupby("u").d.shift(-1)
    f["t_gap_prev"] = pd.Series((ts.d - prev).values, index=ts.i.values).reindex(np.arange(len(u))).values
    f["t_gap_next"] = pd.Series((nxt - ts.d).values, index=ts.i.values).reindex(np.arange(len(u))).values
    # same-day / same-week activity (targets + history)
    act = pd.concat([pd.DataFrame({"u": u, "d": d}), pd.DataFrame({"u": hu, "d": H.d.values})])
    day_cnt = act.groupby(["u", "d"]).size()
    f["u_sameday"] = day_cnt.reindex(pd.MultiIndex.from_arrays([u, d])).values
    tw = t.sort_values(["u", "d"])
    kk = tw.u.values.astype(np.int64) * BIG + tw.d.values
    lo = np.searchsorted(kk, kk - 3, "left")
    hi = np.searchsorted(kk, kk + 4, "left")
    f["u_week"] = pd.Series(hi - lo, index=tw.i.values).reindex(np.arange(len(u))).values
    f["u_day_frac"] = f["u_sameday"].values / n_t
    # same contributor among the user's target rows
    tc = t.groupby(["u", "c"]).size()
    f["uc_t_n"] = tc.reindex(pd.MultiIndex.from_arrays([u, c])).values - 1
    f["u_n_contribs"] = t.groupby("u").c.transform("nunique").values / n_t

    # authorship and reciprocity
    f["u_is_contrib"] = (cu == u).astype(float)
    auth = np.bincount(data.contrib_u[data.contrib_u >= 0], minlength=nU)
    f["u_n_authored"] = auth[u]
    # ratings in the pool given by the contributor of r to recipes authored by u
    pc_author = data.contrib_u[pr]
    m = pc_author >= 0
    recip = pd.DataFrame({"rater": pu[m], "author": pc_author[m], "s": ps[m]}).groupby(["rater", "author"]).s.agg(["size", "mean"])
    rc = recip.reindex(pd.MultiIndex.from_arrays([cu, u]))
    f["recip_n"] = rc["size"].fillna(0).values
    f["recip_mean"] = rc["mean"].values

    # content similarity of the recipe to the user's history and target sets
    X = data.X
    def profile(users, recipes, w):
        P = sp.csr_matrix((w, (users, recipes)), shape=(nU, nR)) @ X
        nrm = np.sqrt(np.asarray(P.multiply(P).sum(1)).ravel())
        return P, nrm
    xsq = np.asarray(X.multiply(X).sum(1)).ravel()
    def cos(P, nrm, uu, rr, sub=False):
        num = np.asarray(X[rr].multiply(P[uu]).sum(1)).ravel()
        if sub:  # remove the row's own recipe from its profile
            self_ = xsq[rr]
            n2 = np.sqrt(np.maximum(nrm[uu] ** 2 - 2 * num + self_, 0))
            return np.where((n2 > 1e-6) & (self_ > 0), (num - self_) / np.maximum(n2, 1e-6), np.nan)
        return np.where((nrm[uu] > 0) & (xsq[rr] > 0), num / np.maximum(nrm[uu], 1e-9), np.nan)
    hl = (hs >= 4).astype(float)
    Pl, nl = profile(hu, hr, hl)
    Pd, ndis = profile(hu, hr, 1 - hl)
    Pa, na_ = profile(hu, hr, np.ones_like(hs))
    Pt, nt = profile(u, r, np.ones(len(u)))
    f["cos_h_like"] = cos(Pl, nl, u, r)
    f["cos_h_dis"] = cos(Pd, ndis, u, r)
    f["cos_h_all"] = cos(Pa, na_, u, r)
    f["cos_t"] = cos(Pt, nt, u, r, sub=True)

    return f


def per_user_auc(users, y, p):
    """Mean ROC AUC over users with both classes (rank formula, ties averaged), plus the number of such users."""
    df = pd.DataFrame({"u": users, "y": np.asarray(y, float), "p": p})
    df["rk"] = df.groupby("u").p.rank(method="average")
    g = df.groupby("u")
    npos = g.y.sum()
    n = g.y.size()
    nneg = n - npos
    srk = df.rk.where(df.y > 0, 0).groupby(df.u).sum()
    ok = (npos > 0) & (nneg > 0)
    auc = (srk[ok] - npos[ok] * (npos[ok] + 1) / 2) / (npos[ok] * nneg[ok])
    return float(auc.mean()), int(ok.sum())
