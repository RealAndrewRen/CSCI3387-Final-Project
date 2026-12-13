# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # M4: Fine-Tuned nanochat Language Model (Andrew)
#
# M4 asks whether a language model reading recipe names and ingredients can predict preferences.
# We start from `nanochat-d20`, the 561M-parameter chat model trained with Karpathy's nanochat
# "speedrun" recipe [Karpathy 2025], converted to Hugging Face format by the nanochat-students group.
# Each example becomes a prompt: the user's first k ratings (recipe name + stars), then the candidate
# recipe's name and ingredients, then the question "Will this user rate the new recipe 4 or 5 stars?".
# The score is P(Yes) / (P(Yes) + P(No)) from the model's next-token probabilities.
# We fine-tune the top 4 transformer blocks on training users and freeze the other 16.
# This section needs a GPU runtime; it took about 25 minutes on our laptop GPU (RTX 4070, 35 W).

# %%
# NanoChat needs transformers >= 5
import importlib.metadata, os, subprocess, sys
if int(importlib.metadata.version('transformers').split('.')[0]) < 5:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'transformers'], check=True)

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'garbage_collection_threshold:0.8')
import time
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

device = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = True
if device == 'cuda':
    torch.cuda.set_per_process_memory_fraction(0.9)
print('device:', torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU')

# %%
lm_name = 'nanochat-students/nanochat-d20'
n_ft_train = 12000
n_ft_val = 3000
n_trainable_blocks = 4
lr = 3e-5
batch_size = 16
eval_batch_size = 32
eval_every = 2000 // batch_size
n_m4_test_users = 600
lm_seed = 0
if device == 'cpu':        # no GPU: a tiny run (its numbers mean nothing)
    print('No GPU found. For real M4 results use Runtime > Change runtime type > T4 GPU.')
    n_ft_train, n_ft_val, n_m4_test_users, eval_every = 32, 64, 3, 2

# %%
# recipe text for the prompts
recipe_text = pd.read_csv(os.path.join(path, 'RAW_recipes.csv'), usecols=['id', 'name', 'ingredients'])
recipe_text = recipe_text.set_index('id').loc[recipes['id']]
recipe_name = recipe_text['name'].fillna('').str.split().str.join(' ').values
recipe_ingr_text = [', '.join(ast.literal_eval(s)) for s in recipe_text['ingredients']]

history_text = {}
for u, h in history.groupby('u'):
    history_text[u] = '\n'.join('- ' + recipe_name[r] + ': ' + str(s) + ' stars' for r, s in zip(h['r'], h['rating']))

tok = AutoTokenizer.from_pretrained(lm_name)
tok.padding_side = 'right'

def make_prompt(u, r):
    question = ('A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + history_text[u] +
                '\n\nNew recipe: ' + recipe_name[r] + '\nIngredients: ' + recipe_ingr_text[r] +
                '\n\nWill this user rate the new recipe 4 or 5 stars? Answer Yes or No.')
    return tok.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True)

yes_id = tok.encode('Yes', add_special_tokens=False)[0]
no_id = tok.encode('No', add_special_tokens=False)[0]
print(make_prompt(test['u'].iloc[0], test['r'].iloc[0]))

# %%
# Armand's split of the training users
rng = np.random.default_rng(lm_seed)
fit_rows = train.iloc[fit_idx]
val_rows = train.iloc[val_idx]
liked_rows = fit_rows[fit_rows['y'] == 1]
disliked_rows = fit_rows[fit_rows['y'] == -1]
n_half = min(n_ft_train // 2, len(disliked_rows))
ft_train = pd.concat([liked_rows.iloc[rng.choice(len(liked_rows), n_half, replace=False)],
                      disliked_rows.iloc[rng.choice(len(disliked_rows), n_half, replace=False)]])
ft_train = ft_train.iloc[rng.permutation(len(ft_train))]
val_pick = np.sort(rng.choice(len(val_rows), min(n_ft_val, len(val_rows)), replace=False))
ft_val = val_rows.iloc[val_pick]
print('fine-tuning examples:', len(ft_train), ' validation examples:', len(ft_val), ' test examples:', len(test))

# %%
# the top blocks stay float32 (float16 overflows to NaN on a T4)
lm = AutoModelForCausalLM.from_pretrained(lm_name, dtype=torch.float32).to(device).eval()
lm.config.use_cache = False
half = torch.bfloat16 if device == 'cuda' and torch.cuda.get_device_capability()[0] >= 8 else torch.float16

def full_precision(forward):
    def run(*args, **kwargs):
        with torch.autocast(device_type='cuda', enabled=False):
            return forward(*args, **kwargs)
    return run

for p in lm.parameters():
    p.requires_grad = False
top_blocks = lm.model.layers[-n_trainable_blocks:]
for block in top_blocks:
    block.forward = full_precision(block.forward)
    for p in block.parameters():
        p.requires_grad = True

yes_no_head = torch.nn.Parameter(lm.lm_head.weight[[yes_id, no_id]].detach().clone())
print('trainable parameters: %.1fM of %.1fM' % (
    (sum(p.numel() for b in top_blocks for p in b.parameters()) + yes_no_head.numel()) / 1e6,
    sum(p.numel() for p in lm.parameters()) / 1e6))

def lm_logit(prompts):
    # log P(Yes) - log P(No) per prompt
    enc = tok(prompts, return_tensors='pt', padding=True, add_special_tokens=False).to(device)
    with torch.autocast(device_type='cuda', dtype=half, enabled=device == 'cuda'):
        h = lm.model(input_ids=enc['input_ids'], attention_mask=enc['attention_mask']).last_hidden_state
    last = enc['attention_mask'].sum(1) - 1
    h_last = h[torch.arange(len(last), device=device), last].float()
    logits = 15 * torch.tanh(h_last @ yes_no_head.T / 15)
    return logits[:, 0] - logits[:, 1]

def lm_predict(rows):
    prompts = [make_prompt(u, r) for u, r in zip(rows['u'], rows['r'])]
    order = np.argsort([len(p) for p in prompts])
    out = np.zeros(len(prompts))
    with torch.no_grad():
        for i in range(0, len(prompts), eval_batch_size):
            idx = order[i:i + eval_batch_size]
            out[idx] = lm_logit([prompts[j] for j in idx]).cpu().numpy()
    return 1 / (1 + np.exp(-out))

# %%
from sklearn.metrics import roc_auc_score

# zero-shot
t = time.time()
zero_shot_val = lm_predict(ft_val)
print('zero-shot validation ROC AUC: %.3f  (%.0fs)' % (roc_auc_score(ft_val['y'] == 1, zero_shot_val), time.time() - t))

# %%
# fine-tune, keeping the best weights on validation
torch.manual_seed(lm_seed)
params = [p for b in top_blocks for p in b.parameters()] + [yes_no_head]
optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
n_steps = len(ft_train) // batch_size
warmup = max(1, n_steps // 20)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
monitor = ft_val.iloc[:1000]
curve = []
best_auc, best_state, losses = -1, None, []
t = time.time()
for step in range(n_steps):
    batch = ft_train.iloc[step * batch_size:(step + 1) * batch_size]
    target = torch.tensor((batch['y'].values == 1).astype(np.float32), device=device)
    loss = F.binary_cross_entropy_with_logits(lm_logit([make_prompt(u, r) for u, r in zip(batch['u'], batch['r'])]), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    losses.append(loss.item())
    if (step + 1) % eval_every == 0 or step == n_steps - 1:
        auc = roc_auc_score(monitor['y'] == 1, lm_predict(monitor))
        curve.append(((step + 1) * batch_size, np.mean(losses), auc))
        losses = []
        print('examples %5d   train loss %.3f   val ROC AUC %.3f   (%.0fs)' % (*curve[-1], time.time() - t))
        if auc > best_auc:
            best_auc, best_state = auc, [p.detach().clone() for p in params]
with torch.no_grad():
    for p, best in zip(params, best_state):
        p.copy_(best)
print('kept the weights with validation ROC AUC %.3f' % best_auc)

# %%
# score validation and test examples
m4_test_users = np.random.default_rng(lm_seed).choice(np.unique(test['u']), n_m4_test_users, replace=False)
m4_mask = np.isin(test['u'].values, m4_test_users)
m4_test = test[m4_mask]
t = time.time()
m4_val_prob = lm_predict(ft_val)
m4_test_prob = lm_predict(m4_test)
print('scored %d validation and %d test examples in %.0fs' % (len(ft_val), len(m4_test), time.time() - t))

xgb_val_prob = val_prob[val_pick]
xgb_m4_test_prob = test_prob[m4_mask]

# blend the two models' log-odds
def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

blend_weights = np.round(np.linspace(0, 1, 21), 2)
blend_val_auc = [roc_auc_score(ft_val['y'] == 1, w * logit(m4_val_prob) + (1 - w) * logit(xgb_val_prob)) for w in blend_weights]
w_blend = blend_weights[int(np.argmax(blend_val_auc))]
blend_val_prob = 1 / (1 + np.exp(-(w_blend * logit(m4_val_prob) + (1 - w_blend) * logit(xgb_val_prob))))
blend_test_prob = 1 / (1 + np.exp(-(w_blend * logit(m4_test_prob) + (1 - w_blend) * logit(xgb_m4_test_prob))))
print('blend weight on M4 chosen on validation: %.2f' % w_blend)

# %%
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

def per_user_auc(rows, prob):
    d = pd.DataFrame({'u': rows['u'].values, 'liked': rows['y'].values == 1, 'p': prob})
    aucs = [roc_auc_score(g['liked'], g['p']) for _, g in d.groupby('u') if g['liked'].nunique() == 2]
    return np.mean(aucs), len(aucs)

def scores(name, val_p, test_p):
    grid = np.round(np.linspace(0.01, 0.99, 99), 2)
    val_liked = ft_val['y'].values == 1
    thr = grid[np.argmax([f1_score(val_liked, val_p >= g, average='macro') for g in grid])]
    liked = m4_test['y'].values == 1
    pred = test_p >= thr
    pu, n_users_both = per_user_auc(m4_test, test_p)
    return {'model': name, 'ROC AUC': roc_auc_score(liked, test_p), 'per-user ROC AUC': pu, 'threshold': thr,
            'balanced acc': balanced_accuracy_score(liked, pred), 'macro F1': f1_score(liked, pred, average='macro'),
            'disliked precision': precision_score(~liked, ~pred, zero_division=0),
            'disliked recall': recall_score(~liked, ~pred, zero_division=0), 'users in per-user AUC': n_users_both}

val_X = X_train_df.iloc[val_idx[val_pick]]
test_X = X_test_df[m4_mask]
m4_table = pd.DataFrame([
    scores('popularity only', val_X['pop_like_rate'].values, test_X['pop_like_rate'].values),
    scores('user mean rating only', val_X['u_mean_rating'].values / 5, test_X['u_mean_rating'].values / 5),
    scores('XGBoost (M2)', xgb_val_prob, xgb_m4_test_prob),
    scores('nanochat fine-tuned (M4)', m4_val_prob, m4_test_prob),
    scores('blend: M4 + XGBoost', blend_val_prob, blend_test_prob),
]).set_index('model').round(3)
print('Test examples: %d from %d users (%.1f%% disliked). Zero-shot nanochat validation ROC AUC: %.3f' % (
    len(m4_test), n_m4_test_users, 100 * (m4_test['y'] == -1).mean(), roc_auc_score(ft_val['y'] == 1, zero_shot_val)))
m4_table

# %%
# user-level bootstrap intervals
liked = m4_test['y'].values == 1
rows_of_user = [np.flatnonzero(m4_test['u'].values == u) for u in m4_test_users]
boot_rng = np.random.default_rng(1)
boot = []
for _ in range(500):
    idx = np.concatenate([rows_of_user[i] for i in boot_rng.integers(0, len(rows_of_user), len(rows_of_user))])
    boot.append([roc_auc_score(liked[idx], p[idx]) for p in (xgb_m4_test_prob, m4_test_prob, blend_test_prob)])
boot = np.array(boot)
for name, b in [('XGBoost', boot[:, 0]), ('M4', boot[:, 1]), ('blend', boot[:, 2]),
                ('M4 - XGBoost', boot[:, 1] - boot[:, 0]), ('blend - XGBoost', boot[:, 2] - boot[:, 0])]:
    print('%-16s ROC AUC 95%% interval: [%.3f, %.3f]' % (name, *np.percentile(b, [2.5, 97.5])))

# %%
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

colors = {'XGBoost': '#2a78d6', 'M4 nanochat': '#eb6834', 'blend': '#1baf7a', 'reference': '#8a8984'}
ink, grid = '#52514e', '#e6e5e1'
plt.rcParams.update({'axes.edgecolor': grid, 'axes.labelcolor': ink, 'xtick.color': ink, 'ytick.color': ink,
                     'axes.titlecolor': '#0b0b0b', 'axes.grid': True, 'grid.color': grid, 'grid.linewidth': 0.8,
                     'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
c = np.array(curve)
ax[0].plot(c[:, 0], c[:, 2], 'o-', lw=1.6, ms=6, c=colors['M4 nanochat'], label='M4, validation ROC AUC')
ax[0].axhline(roc_auc_score(monitor['y'] == 1, zero_shot_val[:len(monitor)]), ls='--', lw=1.2, c=colors['reference'],
              label='zero-shot nanochat')
ax[0].set_xlabel('fine-tuning examples seen')
ax[0].set_ylabel('ROC AUC')
ax[0].set_title('M4 fine-tuning')
ax[0].legend()
for name, p, lw, alpha in [('blend', blend_test_prob, 3.2, 0.5), ('XGBoost', xgb_m4_test_prob, 1.6, 1),
                           ('M4 nanochat', m4_test_prob, 1.6, 1)]:
    fpr, tpr, _ = roc_curve(liked, p)
    ax[1].plot(fpr, tpr, lw=lw, alpha=alpha, c=colors[name], label='%s (%.3f)' % (name, roc_auc_score(liked, p)))
fpr, tpr, _ = roc_curve(liked, test_X['pop_like_rate'].values)
ax[1].plot(fpr, tpr, lw=1.2, ls='--', c=colors['reference'],
           label='popularity only (%.3f)' % roc_auc_score(liked, test_X['pop_like_rate'].values))
ax[1].plot([0, 1], [0, 1], c=colors['reference'], lw=1, ls=':')
ax[1].set_xlabel('false positive rate')
ax[1].set_ylabel('true positive rate')
ax[1].set_title('ROC curves, %d test examples' % len(m4_test))
ax[1].legend(loc='lower right')
bins = np.linspace(m4_test_prob.min(), m4_test_prob.max(), 41)
ax[2].hist(m4_test_prob[liked], bins=bins, density=True, color=colors['M4 nanochat'], alpha=0.45, label='liked (4-5 stars), filled')
ax[2].hist(m4_test_prob[~liked], bins=bins, density=True, histtype='step', lw=1.6, color=ink, label='disliked (1-3 stars), outline')
ax[2].set_xlabel('M4 P(like)')
ax[2].set_ylabel('density')
ax[2].set_title('M4 scores by true label')
ax[2].legend()
plt.tight_layout()
plt.show()

# %%
# XGBoost gain importance
gain = pd.Series(final_model.get_booster().get_score(importance_type='total_gain'))
print((gain / gain.sum()).sort_values(ascending=False).head(6).round(3).to_string())

# %%
# does M4 read the user's history?
picky = (user_num['u_n_disliked'] > 0).reindex(np.arange(n_users), fill_value=False).values[m4_test['u'].values]
for label, m in [('history has a 1-3 star rating', picky), ('history all 4-5 stars', ~picky)]:
    print('%-31s %5d examples, %4.1f%% disliked   ROC AUC  M4 %.3f   XGBoost %.3f' % (
        label, m.sum(), 100 * (~liked[m]).mean(), roc_auc_score(liked[m], m4_test_prob[m]), roc_auc_score(liked[m], xgb_m4_test_prob[m])))

# %%
# most confident right and wrong M4 predictions
ex = m4_test.assign(m4=m4_test_prob, xgb=xgb_m4_test_prob, liked=liked)
ex['recipe'] = recipe_name[ex['r']]
ex['history_mean'] = user_num['u_mean_rating'].reindex(ex['u']).values.round(2)
ex['history_dislikes'] = user_num['u_n_disliked'].reindex(ex['u']).values
cols = ['u', 'recipe', 'rating', 'm4', 'xgb', 'history_mean', 'history_dislikes']
def most_confident(rows, ascending):
    return rows.sort_values('m4', ascending=ascending).groupby('u').head(2).head(8)

for title, rows in [('SUCCESS: disliked, and M4 gave a low P(like)', most_confident(ex[~ex['liked']], True)),
                    ('SUCCESS: liked, and M4 gave a high P(like)', most_confident(ex[ex['liked']], False)),
                    ('FAILURE: liked, but M4 gave a low P(like)', most_confident(ex[ex['liked']], True)),
                    ('FAILURE: disliked, but M4 gave a high P(like)', most_confident(ex[~ex['liked']], False))]:
    print(title)
    display(rows[cols].round(3))

# %%
worst = ex[~ex['liked']].nlargest(1, 'm4').iloc[0]
print(make_prompt(worst['u'], worst['r']))
print('\nactual rating: %d stars   M4 P(like) = %.3f   XGBoost P(like) = %.3f' % (worst['rating'], worst['m4'], worst['xgb']))

# %% [markdown]
# ### Variant: the numbers XGBoost relies on, written into the prompt
# The interpretation above is that the prompt lacks XGBoost's strongest signals. This variant writes four of the
# Milestone 2 feature values into every prompt: the user's mean rating and number of 1-3 star ratings, and how many
# other users rated the recipe and what share of them liked it. Nothing else changes: the model is loaded again and
# fine-tuned with the same examples, seed and settings, then scored on the same test examples. It takes about as long
# as the first run. (The report lists the other variants we tried; they are development scripts because they did not
# help.)

# %%
import gc
prompt_feat = {}
for X_, T_ in [(X_train_df, train), (X_test_df, test)]:
    for key in zip(T_['u'].values, T_['r'].values, X_['u_mean_rating'].values, X_['u_n_disliked'].values,
                   X_['pop_like_rate'].values, X_['pop_log_count'].values):
        prompt_feat[key[:2]] = key[2:]

def make_prompt_numbers(u, r):
    mean, n_dis, like_rate, log_count = prompt_feat[(u, r)]
    question = ('A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + history_text[u] +
                '\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (mean, n_dis) +
                '\n\nNew recipe: ' + recipe_name[r] + '\nIngredients: ' + recipe_ingr_text[r] +
                '\nOther users rated this recipe %d times, and about %d%% of them gave it 4 or 5 stars.'
                % (round(np.expm1(log_count)), round(100 * like_rate)) +
                '\n\nWill this user rate the new recipe 4 or 5 stars? Answer Yes or No.')
    return tok.apply_chat_template([{'role': 'user', 'content': question}], tokenize=False, add_generation_prompt=True)

make_prompt_plain = make_prompt
make_prompt = make_prompt_numbers
print(make_prompt(test['u'].iloc[0], test['r'].iloc[0]))

del lm, optimizer, scheduler, best_state, params
gc.collect()
if device == 'cuda':
    torch.cuda.empty_cache()
lm = AutoModelForCausalLM.from_pretrained(lm_name, dtype=torch.float32).to(device).eval()
lm.config.use_cache = False
for p in lm.parameters():
    p.requires_grad = False
top_blocks = lm.model.layers[-n_trainable_blocks:]
for block in top_blocks:
    block.forward = full_precision(block.forward)
    for p in block.parameters():
        p.requires_grad = True
yes_no_head = torch.nn.Parameter(lm.lm_head.weight[[yes_id, no_id]].detach().clone())

# %%
torch.manual_seed(lm_seed)
params = [p for b in top_blocks for p in b.parameters()] + [yes_no_head]
optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
curve_numbers = []
best_auc, best_state, losses = -1, None, []
t = time.time()
for step in range(n_steps):
    batch = ft_train.iloc[step * batch_size:(step + 1) * batch_size]
    target = torch.tensor((batch['y'].values == 1).astype(np.float32), device=device)
    loss = F.binary_cross_entropy_with_logits(lm_logit([make_prompt(u, r) for u, r in zip(batch['u'], batch['r'])]), target)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step()
    optimizer.zero_grad()
    scheduler.step()
    losses.append(loss.item())
    if (step + 1) % eval_every == 0 or step == n_steps - 1:
        auc = roc_auc_score(monitor['y'] == 1, lm_predict(monitor))
        curve_numbers.append(((step + 1) * batch_size, np.mean(losses), auc))
        losses = []
        print('examples %5d   train loss %.3f   val ROC AUC %.3f   (%.0fs)' % (*curve_numbers[-1], time.time() - t))
        if auc > best_auc:
            best_auc, best_state = auc, [p.detach().clone() for p in params]
with torch.no_grad():
    for p, best in zip(params, best_state):
        p.copy_(best)
print('kept the weights with validation ROC AUC %.3f' % best_auc)

# %%
# score, blend and compare on the same resamples
m4n_val_prob = lm_predict(ft_val)
m4n_test_prob = lm_predict(m4_test)
blendn_val_auc = [roc_auc_score(ft_val['y'] == 1, w * logit(m4n_val_prob) + (1 - w) * logit(xgb_val_prob)) for w in blend_weights]
w_blend_n = blend_weights[int(np.argmax(blendn_val_auc))]
blendn_val_prob = 1 / (1 + np.exp(-(w_blend_n * logit(m4n_val_prob) + (1 - w_blend_n) * logit(xgb_val_prob))))
blendn_test_prob = 1 / (1 + np.exp(-(w_blend_n * logit(m4n_test_prob) + (1 - w_blend_n) * logit(xgb_m4_test_prob))))
m4_table_numbers = pd.DataFrame([
    scores('XGBoost (M2)', xgb_val_prob, xgb_m4_test_prob),
    scores('M4: names and ingredients', m4_val_prob, m4_test_prob),
    scores('M4 + numbers in the prompt', m4n_val_prob, m4n_test_prob),
    scores('blend: M4 + numbers, with XGBoost', blendn_val_prob, blendn_test_prob),
]).set_index('model').round(3)
boot_rng = np.random.default_rng(1)
boot_n = []
for _ in range(500):
    idx = np.concatenate([rows_of_user[i] for i in boot_rng.integers(0, len(rows_of_user), len(rows_of_user))])
    boot_n.append([roc_auc_score(liked[idx], p[idx]) for p in (xgb_m4_test_prob, m4n_test_prob, blendn_test_prob)])
boot_n = np.array(boot_n)
print('blend weight on M4 + numbers, chosen on validation: %.2f' % w_blend_n)
for name, b in [('M4 + numbers - XGBoost', boot_n[:, 1] - boot_n[:, 0]), ('its blend - XGBoost', boot_n[:, 2] - boot_n[:, 0])]:
    print('%-24s ROC AUC 95%% interval: [%.3f, %.3f]' % (name, *np.percentile(b, [2.5, 97.5])))
make_prompt = make_prompt_plain
m4_table_numbers
