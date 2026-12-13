# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""Out-of-fold features for every training row: fold k's rows use a pool without fold k's own ratings."""
import time

import pandas as pd

from features import CACHE, K_FOLDS, Data, build_features


def main():
    t0 = time.time()
    data = Data()
    print("loaded", time.time() - t0)
    parts = []
    for k in range(K_FOLDS):
        pool = data.pool_without(k)
        tg = data.T[data.T.fold == k]
        f = build_features(data, pool, tg)
        f["user_id"] = tg.user_id.values
        f["fold"] = k
        f["y"] = (tg.stars.values >= 4).astype(int)
        f["stars"] = tg.stars.values
        parts.append(f)
        print("fold", k, len(tg), "pool", len(pool), time.time() - t0)
    F = pd.concat(parts).sort_index()
    F.to_parquet(CACHE + "train_feat.parquet")
    print("saved", F.shape, time.time() - t0)


if __name__ == "__main__":
    main()
