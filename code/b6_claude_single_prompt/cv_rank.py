# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""CV of within-user ranking objectives (XGBoost pairwise, LightGBM lambdarank) and blends with the binary model."""
import sys
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.special import logit

from cv import PARAMS, feature_cols, report, run_cv
from features import CACHE, K_FOLDS

XGB_RANK = dict(objective="rank:pairwise", eta=0.05, max_depth=6, min_child_weight=20, subsample=0.8,
                colsample_bytree=0.7, reg_lambda=10.0, tree_method="hist", max_bin=64, nthread=8,
                lambdarank_pair_method="mean", lambdarank_num_pair_per_sample=8, seed=0)
XGB_ROUNDS = 400


def run_cv_xgb_rank(F, cols, params=XGB_RANK, n_rounds=XGB_ROUNDS):
    """Out-of-fold pairwise-ranking scores (one query group per user)."""
    oof = np.zeros(len(F))
    qid = pd.factorize(F.user_id.values)[0]
    for k in range(K_FOLDS):
        tr = F.fold.values != k
        dtr = xgb.DMatrix(F.loc[tr, cols], F.y.values[tr], qid=qid[tr])
        m = xgb.train(params, dtr, n_rounds)
        oof[~tr] = m.predict(xgb.DMatrix(F.loc[~tr, cols]))
    return oof


def zscore_by_user(users, s):
    """Standardize scores within each user."""
    g = pd.Series(s).groupby(users)
    return ((pd.Series(s) - g.transform("mean")) / (g.transform("std").fillna(1.0) + 1e-6)).values


def main():
    F = pd.read_parquet(CACHE + "train_feat.parquet")
    cols = feature_cols(F)
    p_bin = np.load(CACHE + "oof_lgb.npy")
    report(F, p_bin, "binary (saved)")
    t0 = time.time()
    which = sys.argv[1:] or ["xgb", "lgbrank"]
    if "xgb" in which:
        s = run_cv_xgb_rank(F, cols)
        np.save(CACHE + "oof_xgbrank.npy", s)
        report(F, s, "xgb rank:pairwise")
        print("time", time.time() - t0, flush=True)
    if "lgbrank" in which:
        p = dict(PARAMS, objective="lambdarank", lambdarank_truncation_level=60, label_gain=[0, 1], metric="ndcg")
        s2 = run_cv(F, cols, params=p, rank=True, verbose=False)
        np.save(CACHE + "oof_lgbrank.npy", s2)
        report(F, s2, "lgb lambdarank")
        print("time", time.time() - t0, flush=True)
    # blends: binary logit plus within-user standardized ranking score
    lb = logit(np.clip(p_bin, 1e-6, 1 - 1e-6))
    for name in ["xgbrank", "lgbrank"]:
        try:
            s = np.load(CACHE + f"oof_{name}.npy")
        except FileNotFoundError:
            continue
        z = zscore_by_user(F.user_id.values, s)
        for w in [0.25, 0.5, 1.0, 2.0]:
            report(F, lb + w * z, f"blend binary + {w} * z({name})")


if __name__ == "__main__":
    main()
