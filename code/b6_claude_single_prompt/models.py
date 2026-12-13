# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) on its own from the
# single prompt in PROMPT.md, as baseline B6 of the report; nobody edited it.
"""Final model set: LightGBM binary classifiers (several seeds), averaged."""
import lightgbm as lgb
import numpy as np

from cv import N_ROUNDS, PARAMS

SEEDS = [0, 1, 2]


def fit_models(F, cols):
    """Fit one LightGBM binary model per seed on all training rows."""
    models = []
    for s in SEEDS:
        p = dict(PARAMS, seed=s)
        models.append(lgb.train(p, lgb.Dataset(F[cols], F.y.values), N_ROUNDS))
    return models


def predict_models(models, X):
    """Average predicted probability."""
    return np.mean([m.predict(X) for m in models], axis=0)
