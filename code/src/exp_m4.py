# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Dev experiments with M4 (same fine-tuning set-up, seeds and test users as the notebook; only what is listed changes):
  --all-examples   task A1: every balanced example (all dislikes of the fitting users, as many likes), not 12,000
  --epochs N       task A1: N passes over the fine-tuning examples (validation every 2,000 examples, best kept)
  --desc           the candidate recipe's description (first 60 words) in the prompt
  --numbers        the user's mean rating and number of 1-3 star ratings, and the recipe's popularity and like
                   rate among other users (exactly the Milestone 2 feature values XGBoost uses for that row)
  --eval-every N   check validation ROC AUC every N fine-tuning examples (default 2,000)
  --lora           task A2: LoRA adapters (rank 16) on every linear layer of all 20 blocks instead of fully training
                   the top 4 blocks (learning rate 2e-4)
  --stage1 N       task A3: first continue pretraining the top 4 blocks on N Food.com recipe texts (name,
                   description, ingredients, steps; next-token loss), then fine-tune as usual. In place of
                   RecipeNLG, which is not downloaded here; Food.com's own recipes are the target domain anyway.
  --stage1-text K  what stage 1 reads: recipe (default), review (recipe + a fitting user's stars and review),
                   user (20 consecutive recipes one fitting user rated, with stars; these two follow the M2 feedback),
                   or recipenlg (RecipeNLG recipes from sites other than Food.com, task A1)
  --stack          task A5: also score every test example and a sample of validation users' examples, and stack
                   M4 with XGBoost (logistic regression and a small XGBoost fit on validation users)
Descriptions come from RAW_recipes.csv. For the 3,957 recipes without one, irkaal's crawl adds only 25 real ones:
its other 3,929 "descriptions" are Food.com's placeholder ("Make and share this ... recipe from Food.com."), so the
pages themselves have none and there is nothing to scrape. Those prompts simply have no description line.
usage: python exp_m4.py NAME [--all-examples] [--epochs N] [--desc] [--numbers]"""
import json, os, re, sys, time
# 8 GB laptop GPU: Windows lets CUDA spill into shared RAM instead of failing, so PyTorch never empties its cache and
# long scoring runs grow past the GPU (slow, then out of memory). Cap PyTorch at 90% and reclaim cached blocks early.
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'garbage_collection_threshold:0.8')
import numpy as np, pandas as pd
from dev_env import load_env, cells_of
from pref_data import kaggle_file

name = sys.argv[1]
ALL, DESC, NUM = '--all-examples' in sys.argv, '--desc' in sys.argv, '--numbers' in sys.argv
LORA, STACK = '--lora' in sys.argv, '--stack' in sys.argv
arg = lambda flag, default: int(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default
EPOCHS, EVAL_EVERY, STAGE1 = arg('--epochs', 1), arg('--eval-every', 2000), arg('--stage1', 0)
STAGE1_TEXT = sys.argv[sys.argv.index('--stage1-text') + 1] if '--stage1-text' in sys.argv else 'recipe'
T0 = time.time()
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
assert 'loss.backward()' in code[6] and 'boot = []' in code[9]
for src in code[:3]:
    exec(src, ns)
exec('from sklearn.metrics import roc_auc_score', ns)   # normally imported by the zero-shot cell, which is skipped
SMOKE = os.environ.get('SMOKE') == '1'                  # quick end-to-end check on the CPU with tiny sizes
if SMOKE:
    ns.update(n_ft_train=32, n_ft_val=64, n_m4_test_users=3, eval_every=1)
    ALL = False

# the candidate's description (RAW_recipes; else a real one from irkaal's crawl; else none)
ids = ns['recipes']['id'].values
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'description']).set_index('id').reindex(ids)
desc = np.array(raw['description'].fillna('').str.split().str.join(' ').tolist(), dtype=object)   # writable copy
ir = pd.read_parquet(kaggle_file('irkaal/foodcom-recipes-and-reviews', 'recipes.parquet'), columns=['RecipeId', 'Description'])
ir = ir.dropna(subset=['RecipeId']).drop_duplicates('RecipeId'); ir.index = ir['RecipeId'].astype(int).values
alt = np.array(ir['Description'].reindex(ids).fillna('').str.split().str.join(' ').tolist(), dtype=object)
placeholder = re.compile(r'^Make and share this .* recipe from Food\.com\.?$')
fill = (desc == '') & (alt != '') & np.array([not placeholder.match(x) for x in alt])
desc[fill] = alt[fill]
desc = np.array([' '.join(d.split()[:60]) + (' ...' if len(d.split()) > 60 else '') for d in desc], dtype=object)
print('descriptions: %d recipes have one (%d added from irkaal), %d have none' % ((desc != '').sum(), fill.sum(), (desc == '').sum()), flush=True)

feat = {}
for X, T in [(ns['X_train_df'], ns['train']), (ns['X_test_df'], ns['test'])]:
    for key in zip(T['u'].values, T['r'].values, X['u_mean_rating'].values, X['u_n_disliked'].values,
                   X['pop_like_rate'].values, X['pop_log_count'].values):
        feat[key[:2]] = key[2:]
ns.update(prompt_feat=feat, recipe_desc=desc, USE_DESC=DESC, USE_NUM=NUM)
exec('''
def make_prompt(u, r):
    q = 'A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\\n' + history_text[u]
    if USE_NUM:
        mean, n_dis, like_rate, log_count = prompt_feat[(u, r)]
        q += '\\nTheir average is %.1f stars, and %d of these ratings are 1 to 3 stars.' % (mean, n_dis)
    q += '\\n\\nNew recipe: ' + recipe_name[r]
    if USE_DESC and recipe_desc[r]:
        q += '\\nDescription: ' + recipe_desc[r]
    q += '\\nIngredients: ' + recipe_ingr_text[r]
    if USE_NUM:
        q += '\\nOther users rated this recipe %d times, and about %d%% of them gave it 4 or 5 stars.' % (
            round(np.expm1(log_count)), round(100 * like_rate))
    q += '\\n\\nWill this user rate the new recipe 4 or 5 stars? Answer Yes or No.'
    return tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True)
''', ns)
if ALL:
    ns['n_ft_train'] = 10 ** 9                   # n_half becomes the number of dislikes available
exec(code[3], ns)                                # fine-tuning / validation rows
if EPOCHS > 1:
    one = ns['ft_train']
    ns['ft_train'] = pd.concat([one] + [one.sample(frac=1, random_state=e) for e in range(1, EPOCHS)])
lens = [len(ns['tok'](ns['make_prompt'](u, r))['input_ids']) for u, r in zip(ns['ft_val']['u'].values[:500], ns['ft_val']['r'].values[:500])]
print('%s: %d fine-tuning examples (%d distinct, %d passes), prompts %.0f tokens on average' % (
    name, len(ns['ft_train']), len(ns['ft_train']) // EPOCHS, EPOCHS, np.mean(lens)), flush=True)
print(ns['make_prompt'](ns['test']['u'].iloc[0], ns['test']['r'].iloc[0]), flush=True)
ns['eval_every'] = 1 if SMOKE else max(1, EVAL_EVERY // ns['batch_size'])
import torch
if torch.cuda.is_available():               # the 90% cap (see the top of this file)
    torch.cuda.set_per_process_memory_fraction(0.9)


class LoRA(torch.nn.Module):
    """base(x) + (alpha / r) * B A x, with the base layer frozen and B starting at zero (Hu et al. 2022)"""
    def __init__(self, base, r=16, alpha=32, drop=0.05):
        super().__init__()
        self.base, self.scale, self.drop = base, alpha / r, torch.nn.Dropout(drop)
        dev = base.weight.device
        self.A = torch.nn.Parameter(torch.empty(r, base.in_features, device=dev))
        torch.nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=dev))
    def forward(self, x):
        return self.base(x) + (self.drop(x) @ self.A.T.to(x.dtype) @ self.B.T.to(x.dtype)) * self.scale


def stage1_texts(ns, n_docs, kind):
    """Stage-1 documents. 'recipe': recipe texts (name, description, ingredients, steps). The other two follow the
    Milestone 2 feedback, and use only the fitting users (never validation or test users):
    'review': a recipe followed by one fitting user's stars and review of it (recipe-review pairs);
    'user':   up to 20 consecutive recipes one fitting user rated, with stars, oldest first (the prompt's history format)."""
    rng = np.random.default_rng(0)
    name, ingr = ns['recipe_name'], ns['recipe_ingr_text']
    fit_users = np.unique(ns['train']['u'].values[ns['fit_idx']])
    if kind == 'recipe':
        raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'steps']).set_index('id').reindex(ids)
        steps = [' '.join(s.strip("[]'").split("', '")) if isinstance(s, str) else '' for s in raw['steps']]
        rated = np.unique(ns['train']['r'].values)            # recipes the training users rated
        pick = rng.choice(rated, min(n_docs, len(rated)), replace=False)
        return [name[r] + '\n' + (ns['recipe_desc'][r] + '\n' if ns['recipe_desc'][r] else '') +
                'Ingredients: ' + ingr[r] + '\nSteps: ' + steps[r] for r in pick]
    if kind == 'recipenlg':                       # task A1: RecipeNLG (Bien et al. 2020), recipes from other sites
        f = kaggle_file('paultimothymooney/recipenlg', 'RecipeNLG_dataset.csv')
        keep = []
        for ch in pd.read_csv(f, usecols=['title', 'ingredients', 'directions', 'link'], chunksize=200000):
            ch = ch[~ch['link'].fillna('').str.contains('food.com', regex=False)].dropna(subset=['title'])
            keep.append(ch.sample(frac=min(1.0, 2.0 * n_docs / 2.2e6), random_state=len(keep)))
        df = pd.concat(keep).sample(frac=1.0, random_state=0).head(n_docs)
        lst = lambda s: ', '.join(json.loads(s)) if isinstance(s, str) and s.startswith('[') else str(s)
        return [str(t).strip() + '\nIngredients: ' + lst(i) + '\nSteps: ' + lst(d).replace('., ', '. ')
                for t, i, d in zip(df['title'], df['ingredients'], df['directions'])]
    UR = ns['user_ratings']
    UR = UR[UR['u'].isin(fit_users)]
    if kind == 'review':
        rv = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'review'])
        rv = UR[['user_id', 'recipe_id', 'r', 'rating']].merge(rv.dropna(subset=['review']), on=['user_id', 'recipe_id'])
        rv = rv[rv['review'].str.split().str.len() >= 5]
        rv = rv.sample(min(n_docs, len(rv)), random_state=0)
        return [name[r] + '\nIngredients: ' + ingr[r] + '\nA cook gave it %d stars and wrote: %s' % (s, ' '.join(t.split()[:120]))
                for r, s, t in zip(rv['r'], rv['rating'], rv['review'])]
    assert kind == 'user', kind
    seqs = [(h['r'].values, h['rating'].values) for _, h in UR.sort_values(['u', 'rank']).groupby('u')]
    starts = [(i, s) for i, (r, _) in enumerate(seqs) for s in range(0, max(1, len(r) - 19), 10)]   # windows of 20, step 10
    pick = rng.choice(len(starts), min(n_docs, len(starts)), replace=False)
    texts = []
    for j in pick:
        i, s = starts[j]
        r, st = seqs[i][0][s:s + 20], seqs[i][1][s:s + 20]
        texts.append('A Food.com user cooked and rated these recipes (1 to 5 stars), oldest first:\n' +
                     '\n'.join('- %s: %d stars' % (name[a], b) for a, b in zip(r, st)))
    return texts


def stage1(ns, n_docs, kind='recipe', lr=3e-5, bs=8, max_len=256):
    """continue next-token training of the top blocks on Food.com texts (domain adaptation)"""
    lm, tok, dev = ns['lm'], ns['tok'], ns['device']
    texts = stage1_texts(ns, n_docs, kind)
    print('stage 1 (%s): %d texts, for example:\n%s' % (kind, len(texts), texts[0][:600]), flush=True)
    params = [p for b in ns['top_blocks'] for p in b.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    t, losses = time.time(), []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i + bs], return_tensors='pt', padding=True, truncation=True, max_length=max_len).to(dev)
        labels = enc['input_ids'].masked_fill(enc['attention_mask'] == 0, -100)
        with torch.autocast(device_type='cuda', dtype=ns['half'], enabled=dev == 'cuda'):
            loss = lm(input_ids=enc['input_ids'], attention_mask=enc['attention_mask'], labels=labels).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad()
        losses.append(loss.item())
        if (i // bs + 1) % 250 == 0:
            print('  stage 1: %5d texts  next-token loss %.3f  (%.0fs)' % (i + bs, np.mean(losses[-250:]), time.time() - t), flush=True)
    return float(np.mean(losses[:50])), float(np.mean(losses[-250:]))


stage1_loss = None
for i, src in enumerate(code[4:10], start=4):
    if i == 5:                                   # zero-shot check: not needed here
        ns['zero_shot_val'] = np.full(len(ns['ft_val']), 0.5)
        continue
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    if i == 6 and STAGE1:
        stage1_loss = stage1(ns, STAGE1, STAGE1_TEXT)
        print('stage 1 done: next-token loss %.3f -> %.3f (peak GPU memory %.1f GB)' % (
            *stage1_loss, torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0), flush=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if i == 6 and LORA:
        lm = ns['lm']
        for p in lm.parameters():
            p.requires_grad = False
        wrapped = []
        for block in lm.model.layers:
            for parent in list(block.modules()):
                for child_name, child in list(parent.named_children()):
                    if isinstance(child, torch.nn.Linear):
                        w = LoRA(child); setattr(parent, child_name, w); wrapped.append(w)
        lm.eval()                                # like the notebook's M4: no dropout (new modules start in training mode)
        ns['lora_params'] = [p for w in wrapped for p in (w.A, w.B)]
        ns['lr'] = 2e-4
        print('LoRA: %d linear layers, %.1fM trainable parameters' % (len(wrapped), sum(p.numel() for p in ns['lora_params']) / 1e6), flush=True)
        old = 'params = [p for b in top_blocks for p in b.parameters()] + [yes_no_head]'
        assert old in src
        src = src.replace(old, 'params = lora_params + [yes_no_head]')
        # LoRA back-propagates through all 20 blocks: 9.4 GB at batch 16 on an 8 GB GPU. Same batch of 16, run as two
        # halves of 8 whose gradients add up to the gradient of the batch mean loss (peak memory about half).
        old = ("    loss = F.binary_cross_entropy_with_logits(lm_logit([make_prompt(u, r) for u, r in zip(batch['u'], batch['r'])]), target)\n"
               "    loss.backward()\n")
        assert old in src
        src = src.replace(old, (
            "    loss = 0\n"
            "    for h in range(0, len(batch), 8):\n"
            "        part = batch.iloc[h:h + 8]\n"
            "        l = F.binary_cross_entropy_with_logits(lm_logit([make_prompt(u, r) for u, r in zip(part['u'], part['r'])]),\n"
            "                                               target[h:h + 8], reduction='sum') / len(batch)\n"
            "        l.backward(); loss = loss + l.detach()\n"))
    t = time.time()
    exec(src, ns)
    print('=== m4 cell %d done (%.0fs, peak GPU memory %.1f GB)' % (
        i, time.time() - t, torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0), flush=True)
    if i == 4:      # GPU memory (8 GB laptop): scoring needs no key/value cache (only used to generate text); same scores
        ns['lm'].config.use_cache = False
    if i == 6:      # free training-only memory before scoring; the description prompts are the longest -> smaller batches
        for k in ('optimizer', 'scheduler', 'best_state', 'loss'):
            ns.pop(k, None)
        import gc; gc.collect(); torch.cuda.empty_cache()
        if DESC:
            ns['eval_batch_size'] = 16

stack = None
if STACK:                                        # task A5: stacking on validation users, tested on the whole test set
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from xgboost import XGBClassifier
    lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    val_rows, test = ns['train'].iloc[ns['val_idx']], ns['test']
    vs = np.sort(np.random.default_rng(3).choice(len(val_rows), min(60 if SMOKE else 15000, len(val_rows)), replace=False))
    if SMOKE:                                    # only a few hundred test rows (M4's own rows + some more)
        keep_t = ns['m4_mask'] | (np.arange(len(test)) < 80)
        test = test[keep_t]; ns['test_prob'] = ns['test_prob'][keep_t]; ns['X_test_df'] = ns['X_test_df'][keep_t]
        ns['m4_mask'] = ns['m4_mask'][keep_t]
    t = time.time()
    m4_v = ns['lm_predict'](val_rows.iloc[vs])
    m4_t = np.zeros(len(test)); m4_t[ns['m4_mask']] = ns['m4_test_prob']
    m4_t[~ns['m4_mask']] = ns['lm_predict'](test[~ns['m4_mask']])
    print('stacking: scored %d validation and %d more test examples (%.0fs)' % (len(vs), (~ns['m4_mask']).sum(), time.time() - t), flush=True)
    xv, xt = ns['val_prob'][vs], ns['test_prob']
    Fv = ns['X_train_df'].iloc[ns['val_idx'][vs]]; Ft = ns['X_test_df']
    yv, yt = val_rows['y'].values[vs] == 1, test['y'].values == 1
    side = ['u_mean_rating', 'u_n_disliked', 'pop_like_rate', 'pop_log_count']
    Zv = np.c_[lg(xv), lg(m4_v)]; Zt = np.c_[lg(xt), lg(m4_t)]
    lr_meta = LogisticRegression().fit(Zv, yv)
    xg_meta = XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=67).fit(
        np.c_[Zv, Fv[side].values], yv)
    w = ns['w_blend']
    preds = {'XGBoost (M2)': xt, 'M4 variant': m4_t, 'blend (weight from validation)': w * lg(m4_t) + (1 - w) * lg(xt),
             'stacked: logistic regression': lr_meta.predict_proba(Zt)[:, 1],
             'stacked: small XGBoost (+ 4 user/recipe features)': xg_meta.predict_proba(np.c_[Zt, Ft[side].values])[:, 1]}
    from pref_lab import user_auc
    stack = {k: {'ROC AUC': float(roc_auc_score(yt, p)), 'per-user ROC AUC': float(user_auc(test['u'].values, yt, p))} for k, p in preds.items()}
    users = np.unique(test['u'].values); rows_of = {u: np.flatnonzero(test['u'].values == u) for u in users}
    rb = np.random.default_rng(1); diffs = {k: [] for k in preds if k != 'XGBoost (M2)'}
    for _ in range(300):
        idx = np.concatenate([rows_of[u] for u in rb.choice(users, len(users))])
        base = roc_auc_score(yt[idx], xt[idx])
        for k in diffs:
            diffs[k].append(roc_auc_score(yt[idx], preds[k][idx]) - base)
    for k, d in diffs.items():
        stack[k]['minus XGBoost, 95% interval'] = [float(x) for x in np.percentile(d, [2.5, 97.5])]
    print('STACKING on all %d test examples:\n%s' % (len(test), pd.DataFrame(stack).T.to_string()), flush=True)
tab = ns['m4_table']
print(tab.to_string(), flush=True)
boot = ns['boot']
iv = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]
out = {'name': name, 'all_examples': ALL, 'epochs': EPOCHS, 'desc': DESC, 'numbers': NUM, 'lora': LORA, 'stage1': STAGE1, 'stage1_text': STAGE1_TEXT,
       'stage1_loss': stage1_loss, 'stack': stack, 'n_train': len(ns['ft_train']),
       'prompt_tokens': float(np.mean(lens)), 'table': tab.reset_index().to_dict('records'), 'curve': ns['curve'],
       'ci': {'xgb': iv(boot[:, 0]), 'm4': iv(boot[:, 1]), 'blend': iv(boot[:, 2]),
              'm4_minus_xgb': iv(boot[:, 1] - boot[:, 0]), 'blend_minus_xgb': iv(boot[:, 2] - boot[:, 0])},
       'w_blend': float(ns['w_blend']), 'minutes': (time.time() - T0) / 60}
json.dump(out, open('../results/exp_m4_%s%s.json' % (name, '_smoke' if SMOKE else ''), 'w'), indent=1, default=float)
print('done in %.0f min' % out['minutes'], flush=True)
