# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""Train the final models on all training rows and write predictions.csv for the test rows.

Test features are built K times, each time from the same pool that training fold k saw (all ratings except
fold k's training-user rows), so test features follow the training-feature distribution; the K predictions
are averaged.
"""
import time

import numpy as np
import pandas as pd

from cv import feature_cols
from features import CACHE, D, K_FOLDS, Data, build_features
from models import fit_models, predict_models


def main():
    t0 = time.time()
    data = Data()
    F = pd.read_parquet(CACHE + "train_feat.parquet")
    cols = feature_cols(F)
    models = fit_models(F, cols)
    print("trained", time.time() - t0)
    Q = data.Q
    preds = []
    for k in range(K_FOLDS):
        pool = data.pool_without(k)
        fq = build_features(data, pool, Q)
        preds.append(predict_models(models, fq[cols]))
        if k == 0:  # train vs test feature means as a shift check
            chk = ["r_n", "r_bi_star", "r_like_b", "u_bu_star", "u_n_targets", "d_since_hist"]
            print(pd.DataFrame({"train": F[chk].mean(), "test": fq[chk].mean()}).round(4).to_string())
        print("test pool", k, time.time() - t0, flush=True)
    p = np.mean(preds, axis=0)
    out = pd.DataFrame({"row_id": Q.row_id.values, "p_liked": p})
    out.to_csv(D + "predictions.csv", index=False)
    print("wrote", out.shape, out.p_liked.describe().round(4).to_dict(), time.time() - t0)


if __name__ == "__main__":
    main()
