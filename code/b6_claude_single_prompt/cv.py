# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""User-grouped cross-validation on the training users (per-user AUC and pooled AUC)."""
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from features import CACHE, K_FOLDS, per_user_auc

DROP = ["user_id", "fold", "y", "stars"]

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.7,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=10.0, max_bin=63, verbose=-1, num_threads=8, seed=0)
N_ROUNDS = 300


def feature_cols(F, exclude=()):
    """Model input columns."""
    return [c for c in F.columns if c not in DROP and c not in exclude]


def user_weights(users, power):
    """Row weights n_u^-power so that users with many rows do not dominate the loss (power 0 = unweighted)."""
    n = pd.Series(users).map(pd.Series(users).value_counts()).values.astype(float)
    w = n ** -power
    return w / w.mean()


def run_cv(F, cols, params=PARAMS, n_rounds=N_ROUNDS, rank=False, verbose=True, weight_power=0.0):
    """Out-of-fold predictions for all training rows."""
    oof = np.zeros(len(F))
    w_all = user_weights(F.user_id.values, weight_power)
    for k in range(K_FOLDS):
        tr = F.fold.values != k
        va = ~tr
        if rank:  # rows of a user are contiguous in F
            grp = F.user_id[tr].groupby(F.user_id[tr], sort=False).size().values
            ds = lgb.Dataset(F.loc[tr, cols], F.y.values[tr], group=grp, params={"max_bin": params.get("max_bin", 255)})
        else:
            ds = lgb.Dataset(F.loc[tr, cols], F.y.values[tr], weight=w_all[tr], params={"max_bin": params.get("max_bin", 255)})
        m = lgb.train(params, ds, n_rounds)
        oof[va] = m.predict(F.loc[va, cols])
        if verbose:
            pu, nu = per_user_auc(F.user_id.values[va], F.y.values[va], oof[va])
            print(f"  fold {k}: per-user {pu:.4f} ({nu} users)  pooled {roc_auc_score(F.y.values[va], oof[va]):.4f}")
    return oof


def report(F, p, name):
    """Print overall per-user and pooled AUC."""
    pu, nu = per_user_auc(F.user_id.values, F.y.values, p)
    fold_pu = [per_user_auc(F.user_id.values[F.fold.values == k], F.y.values[F.fold.values == k], p[F.fold.values == k])[0]
               for k in range(K_FOLDS)]
    print(f"{name}: per-user AUC {pu:.4f} (fold sd {np.std(fold_pu):.4f}, {nu} users)  pooled AUC {roc_auc_score(F.y, p):.4f}")
    return pu


def load_train():
    """Training-feature table (out-of-fold features of every training row)."""
    return pd.read_parquet(CACHE + "train_feat.parquet")


def main():
    F = load_train()
    cols = feature_cols(F)
    print(len(F), "rows", len(cols), "features", "liked rate", F.y.mean())
    if "single" in sys.argv:
        res = []
        for c in cols:
            x = F[c].fillna(F[c].median())
            res.append((c, per_user_auc(F.user_id.values, F.y.values, x.values)[0], roc_auc_score(F.y, x)))
        res = pd.DataFrame(res, columns=["feat", "pu", "pooled"])
        res["pu_dev"] = (res.pu - 0.5).abs()
        print(res.sort_values("pu_dev", ascending=False).head(40).to_string())
    t0 = time.time()
    wp = float(sys.argv[sys.argv.index("wpow") + 1]) if "wpow" in sys.argv else 0.0
    oof = run_cv(F, cols, weight_power=wp)
    report(F, oof, f"lgb binary (user weight power {wp})")
    print("time", time.time() - t0)
    np.save(CACHE + "oof_lgb.npy", oof)
    if "imp" not in sys.argv:
        return
    m = lgb.train(PARAMS, lgb.Dataset(F[cols], F.y.values), N_ROUNDS)
    imp = pd.Series(m.feature_importance("gain"), index=cols).sort_values(ascending=False)
    print((imp / imp.sum()).head(30).round(4).to_string())


if __name__ == "__main__":
    main()
