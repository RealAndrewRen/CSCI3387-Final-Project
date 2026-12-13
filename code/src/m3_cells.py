# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # M3 - Neural Network
#
# M3 learns its own recipe and user representations instead of using the hand-built matching features of M1 and M2.
# Three small networks are trained together: $f$ turns a recipe (numeric features, the average of its ingredient
# vectors and the average of its tag vectors) into a 32-number vector; $g$ turns each history recipe and its star
# rating into a vector, and their average is the user vector; $h$ scores the user vector, the candidate's vector and
# their elementwise product. The data, users and splits are the same as for M1 and M2.
#
# The Milestone 3 version used Adam with learning rate 0.001, batch 512 and early stopping on validation ROC AUC
# (patience 3). Its validation loss rose from the second epoch on while the training loss kept falling, so it
# overfit almost at once. The dictionary `m3_settings` turns on the changes tested after the Milestone 3 feedback:
# weight decay, dropout, a lower learning rate, smaller vectors, and the two inputs M3 lacked, recipe popularity and
# the user's rating habits. Every epoch records the training and validation loss, so overfitting is visible.

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (roc_auc_score, balanced_accuracy_score, f1_score, accuracy_score,
                             precision_score, recall_score, confusion_matrix)

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", device)

# model and training settings (Milestone 3 values; m3_settings can override them)
m3 = dict(emb_dim=32, hidden_dim=64, batch_size=512, learning_rate=0.001, num_epochs=30, patience=3,
          weight_decay=0.0, dropout=0.0, popularity=False, habits=False, seed=111)
m3.update(globals().get("m3_settings", {}))
print(m3)

# %%
# recipe numeric features, standardized
recipe_numeric_np = np.hstack([recipe_num, techniques]).astype(np.float64)
recipe_numeric_np = (recipe_numeric_np - recipe_numeric_np.mean(axis=0)) / (recipe_numeric_np.std(axis=0) + 1e-6)
if m3["popularity"]:
    # recipe popularity from ratings outside every training target (no label leakage), smoothed toward the prior
    pool_m3 = pop_ratings.drop(index=train.index, errors="ignore")
    n_rec = len(recipe_numeric_np)
    liked_m3 = np.bincount(pool_m3["r"].values, (pool_m3["y"].values == 1).astype(float), minlength=n_rec)
    count_m3 = np.bincount(pool_m3["r"].values, minlength=n_rec).astype(float)
    prior_m3 = liked_m3.sum() / count_m3.sum()
    pop_m3 = np.c_[(liked_m3 + 10 * prior_m3) / (count_m3 + 10), np.log1p(count_m3)]
    recipe_numeric_np = np.hstack([recipe_numeric_np, (pop_m3 - pop_m3.mean(0)) / (pop_m3.std(0) + 1e-6)])
recipe_numeric = torch.tensor(recipe_numeric_np, dtype=torch.float32).to(device)


def pad_lists(lists):
    """Integer IDs for a list of string lists, padded with 0; returns the table and the vocabulary size."""
    vocab = {}
    for items in lists:
        for item in items:
            if item not in vocab:
                vocab[item] = len(vocab) + 1
    table = np.zeros((len(lists), max(len(items) for items in lists)), dtype=np.int64)
    for row, items in enumerate(lists):
        table[row, :len(items)] = [vocab[item] for item in items]
    return torch.tensor(table).to(device), len(vocab) + 1


recipe_ingredients, n_ingredient_ids = pad_lists(ingredient_lists)
recipe_tags, n_tag_ids = pad_lists(tag_lists)

# user histories: each user's first k recipes and their ratings (1 star -> -1, 5 stars -> +1)
hist = history.sort_values(["u", "rank"])
hist_recipes = torch.tensor(hist["r"].values.reshape(n_users, k)).to(device)
hist_stars = hist["rating"].values.reshape(n_users, k).astype(float)
hist_ratings = torch.tensor((hist_stars - 3) / 2, dtype=torch.float32).to(device)
# rating habits: mean stars, share of 5 stars, number of 1-3 star ratings
habits_np = np.c_[hist_stars.mean(1), (hist_stars == 5).mean(1), (hist_stars <= 3).sum(1)]
user_habits = torch.tensor((habits_np - habits_np.mean(0)) / (habits_np.std(0) + 1e-6), dtype=torch.float32).to(device)

# %%
# examples: (user, candidate recipe, liked)
train_u = torch.tensor(train["u"].values)
train_r = torch.tensor(train["r"].values)
train_y = torch.tensor((train["y"].values == 1).astype(np.float32))
fit_u, fit_r, fit_y = train_u[fit_idx], train_r[fit_idx], train_y[fit_idx]
val_u, val_r, val_y = train_u[val_idx], train_r[val_idx], train_y[val_idx]
test_u = torch.tensor(test["u"].values)
test_r = torch.tensor(test["r"].values)
test_y = (test["y"].values == 1).astype(int)
print("Fit examples:", len(fit_y), " Validation examples:", len(val_y), " Test examples:", len(test_y))

# %%
class RecipeNet(nn.Module):
    """f encodes recipes, g encodes (history recipe, rating) pairs, h scores a user-recipe pair."""

    def __init__(self, emb_dim, hidden_dim, dropout=0.0, habits=False):
        super().__init__()
        self.emb_dim, self.habits = emb_dim, habits
        self.ingredient_emb = nn.EmbeddingBag(n_ingredient_ids, emb_dim, mode="mean", padding_idx=0)
        self.tag_emb = nn.EmbeddingBag(n_tag_ids, emb_dim, mode="mean", padding_idx=0)
        self.f = nn.Sequential(nn.Linear(recipe_numeric.shape[1] + 2 * emb_dim, hidden_dim), nn.ReLU(),
                               nn.Dropout(dropout), nn.Linear(hidden_dim, emb_dim))
        self.g = nn.Sequential(nn.Linear(emb_dim + 1, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
                               nn.Linear(hidden_dim, emb_dim))
        n_in = 3 * emb_dim + (user_habits.shape[1] if habits else 0)
        self.h = nn.Sequential(nn.Linear(n_in, hidden_dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1))

    def encode_recipes(self, r):
        x = torch.cat([recipe_numeric[r], self.ingredient_emb(recipe_ingredients[r]), self.tag_emb(recipe_tags[r])], dim=1)
        return self.f(x)

    def encode_users(self, u):
        e_hist = self.encode_recipes(hist_recipes[u].reshape(-1)).reshape(len(u), k, self.emb_dim)
        pairs = torch.cat([e_hist, hist_ratings[u].unsqueeze(2)], dim=2)
        return self.g(pairs).mean(dim=1)

    def forward(self, u, r):
        u, r = u.to(device), r.to(device)
        e_u, e_r = self.encode_users(u), self.encode_recipes(r)
        parts = [e_u, e_r, e_u * e_r] + ([user_habits[u]] if self.habits else [])
        return self.h(torch.cat(parts, dim=1)).squeeze(1)


# %%
def m3_predict(model, u, r, batch=4096):
    """P(liked) for each (user, recipe) pair."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(u), batch):
            out.append(torch.sigmoid(model(u[i:i + batch], r[i:i + batch])).cpu().numpy())
    return np.concatenate(out)


def m3_logloss(p, y):
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


torch.manual_seed(m3["seed"])
np.random.seed(m3["seed"])
m3_model = RecipeNet(m3["emb_dim"], m3["hidden_dim"], m3["dropout"], m3["habits"]).to(device)
optimizer = torch.optim.AdamW(m3_model.parameters(), lr=m3["learning_rate"], weight_decay=m3["weight_decay"])
m3_curve, best_auc, best_state, bad_epochs = [], -1.0, None, 0
val_y_np = val_y.numpy()
for epoch in range(1, m3["num_epochs"] + 1):
    m3_model.train()
    order = torch.randperm(len(fit_y))
    total = 0.0
    for i in range(0, len(order), m3["batch_size"]):
        b = order[i:i + m3["batch_size"]]
        loss = F.binary_cross_entropy_with_logits(m3_model(fit_u[b], fit_r[b]), fit_y[b].to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(b)
    val_p = m3_predict(m3_model, val_u, val_r)
    val_auc = roc_auc_score(val_y_np, val_p)
    m3_curve.append(dict(epoch=epoch, train_loss=total / len(fit_y), val_loss=m3_logloss(val_p, val_y_np), val_auc=val_auc))
    print("epoch %2d  train loss %.4f  validation loss %.4f  validation ROC AUC %.4f" % (
        epoch, total / len(fit_y), m3_curve[-1]["val_loss"], val_auc))
    if val_auc > best_auc:
        best_auc, bad_epochs = val_auc, 0
        best_state = {n: t.detach().clone() for n, t in m3_model.state_dict().items()}
    else:
        bad_epochs += 1
        if bad_epochs >= m3["patience"]:
            print("early stop: no validation improvement for %d epochs" % m3["patience"])
            break
m3_model.load_state_dict(best_state)
print("best validation ROC AUC %.4f" % best_auc)

# %%
def per_user_auc(users, y, p):
    """Mean ROC AUC over users who have both a liked and a disliked example."""
    aucs = [roc_auc_score(y[m], p[m]) for m in (users == u for u in np.unique(users)) if 0 < y[m].sum() < m.sum()]
    return float(np.mean(aucs)), len(aucs)


m3_val_prob = m3_predict(m3_model, val_u, val_r)
m3_test_prob = m3_predict(m3_model, test_u, test_r)
grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
m3_threshold = float(grid[np.argmax([f1_score(val_y_np, m3_val_prob >= t, average="macro") for t in grid])])
pred = (m3_test_prob >= m3_threshold).astype(int)
m3_user_auc, m3_user_n = per_user_auc(test["u"].values, test_y, m3_test_prob)
m3_results = {
    "ROC AUC": roc_auc_score(test_y, m3_test_prob), "per-user ROC AUC": m3_user_auc,
    "balanced accuracy": balanced_accuracy_score(test_y, pred), "macro F1": f1_score(test_y, pred, average="macro"),
    "accuracy": accuracy_score(test_y, pred), "disliked precision": precision_score(test_y, pred, pos_label=0),
    "disliked recall": recall_score(test_y, pred, pos_label=0), "disliked F1": f1_score(test_y, pred, pos_label=0),
    "threshold": m3_threshold, "best validation ROC AUC": best_auc, "epochs run": len(m3_curve)}
print("M3 on %d test examples (%d users with both classes):" % (len(test_y), m3_user_n))
display(pd.Series(m3_results).round(4).to_frame("M3"))
print("Confusion matrix (rows = actual disliked/liked, columns = predicted):")
print(confusion_matrix(test_y, pred, labels=[0, 1]))
