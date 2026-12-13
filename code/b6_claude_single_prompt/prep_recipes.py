# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""Parse recipes.csv once into numeric recipe features and a sparse tag/ingredient matrix."""
import ast
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

D = "~/Classes/ML_Projects/claude_single_prompt/"
CACHE = D + "cache/"


def parse_list(s):
    """Parse a stringified python list, empty list on failure."""
    try:
        return ast.literal_eval(s)
    except Exception:
        return []


def main():
    t0 = time.time()
    r = pd.read_csv(D + "recipes.csv")
    r = r.sort_values("id").reset_index(drop=True)
    tags = r["tags"].fillna("[]").map(parse_list)
    ingr = r["ingredients"].fillna("[]").map(parse_list)
    nutr = np.array([x if len(x) == 7 else [np.nan] * 7 for x in r["nutrition"].fillna("[]").map(parse_list)], dtype=float)
    print("parsed", time.time() - t0)

    out = pd.DataFrame({"recipe_id": r["id"].values})
    out["contributor_id"] = r["contributor_id"].values
    out["minutes"] = np.log1p(r["minutes"].clip(0, 60 * 24 * 30)).values
    out["n_steps"] = r["n_steps"].values
    out["n_ingredients"] = r["n_ingredients"].values
    out["submitted"] = (pd.to_datetime(r["submitted"], errors="coerce") - pd.Timestamp("1970-01-01")).dt.days.values
    for i, nm in enumerate(["cal", "fat", "sugar", "sodium", "protein", "satfat", "carbs"]):
        out["nut_" + nm] = nutr[:, i]
    out["n_tags"] = tags.map(len).values
    out["desc_len"] = r["description"].fillna("").str.len().values
    out["name_len"] = r["name"].fillna("").str.len().values
    out["steps_len"] = r["steps"].fillna("").str.len().values

    # tag + ingredient tokens, one token per tag / ingredient
    docs = [["t_" + t.replace(" ", "_") for t in a] + ["i_" + g.replace(" ", "_") for g in b] for a, b in zip(tags, ingr)]
    vec = TfidfVectorizer(analyzer=lambda x: x, min_df=5, sublinear_tf=True)
    X = vec.fit_transform(docs).astype(np.float32)
    print("tfidf", X.shape, time.time() - t0)
    svd = TruncatedSVD(n_components=16, random_state=0)
    Z = svd.fit_transform(X)
    for i in range(Z.shape[1]):
        out[f"svd{i}"] = Z[:, i].astype(np.float32)
    out.to_parquet(CACHE + "recipes_feat.parquet")
    sp.save_npz(CACHE + "recipes_tfidf.npz", X.tocsr())
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
