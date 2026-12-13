# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""M4 with reasoning (Milestone 3 feedback: "if you require the model to explain its justification in the output,
sometimes it increases the performance"). Same model, fine-tuning rows, seeds, budget and test examples as the
notebook's M4; what changes is the training: each step adds a second task, distilling step-by-step (Hsieh et al.,
2023). For the same prompt ending "Explain briefly, then answer Yes or No.", nanochat learns to write the teacher's
explanation (exp_m4_rationales.py) followed by "Answer: Yes/No" (next-token loss on the answer part, weight LAM).
The checkpoint is kept by validation ROC AUC of the direct answer, as in M4. Two ways of scoring:
  direct    M4's score: P(Yes) right after the question (does training on explanations improve it?)
  explain   the model writes its explanation (greedy, at most 60 tokens), then P(Yes) after "Answer:"
Both are scored on M4's 12,218 test examples and 1,000 validation examples, against XGBoost on the same rows.
usage: python exp_m4_reason.py [--lam 1.0]     (SMOKE=1 for a tiny CPU check)"""
import json, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'garbage_collection_threshold:0.8')
import numpy as np, pandas as pd
from dev_env import load_env, cells_of, ROOT

LAM = float(sys.argv[sys.argv.index('--lam') + 1]) if '--lam' in sys.argv else 1.0
SMOKE = os.environ.get('SMOKE') == '1'
T0 = time.time()
log = lambda *a: print('[%5.0fs]' % (time.time() - T0), *a, flush=True)
ns = load_env()
ns['display'] = lambda x: None
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
assert 'loss.backward()' in code[6] and 'boot = []' in code[9]
for src in code[:3]:
    exec(src, ns)
exec('from sklearn.metrics import roc_auc_score', ns)
if SMOKE:
    ns.update(n_ft_train=32, n_ft_val=64, n_m4_test_users=3, eval_every=1)
exec(code[3], ns)                                  # M4's fine-tuning and validation rows
rat = {}
for line in open(os.path.join(ROOT, 'results', 'dev_work', 'm4_rationales.jsonl'), encoding='utf-8'):
    d = json.loads(line)
    rat[(d['u'], d['r'])] = d['why']
ft = ns['ft_train']
if SMOKE:                                          # the tiny smoke rows have no teacher explanation
    for u, r in zip(ft['u'], ft['r']):
        rat.setdefault((int(u), int(r)), 'The user rates most recipes like this one highly.')
has = np.array([(int(u), int(r)) in rat for u, r in zip(ft['u'], ft['r'])])
log('explanations for %d of %d fine-tuning examples' % (has.sum(), len(ft)))
exec(code[4], ns)                                  # model, lm_logit, lm_predict
import torch
import torch.nn.functional as F
tok, lm, device, half = ns['tok'], ns['lm'], ns['device'], ns['half']


def explain_prompt(u, r):
    q = ('A Food.com user gave these star ratings (1 to 5) to recipes they cooked:\n' + ns['history_text'][u] +
         '\n\nNew recipe: ' + ns['recipe_name'][r] + '\nIngredients: ' + ns['recipe_ingr_text'][r] +
         '\n\nWill this user rate the new recipe 4 or 5 stars? Explain briefly, then answer Yes or No.')
    return tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True)


ids_of = lambda s: tok(s, add_special_tokens=False)['input_ids']
YES, NO = ids_of(' Yes'), ids_of(' No')
assert len(YES) == 1 and len(NO) == 1, (YES, NO)
YES, NO = YES[0], NO[0]
PAD = tok.pad_token_id if tok.pad_token_id is not None else 0


def pad_right(seqs, labels=None):
    n = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), n), PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), n), dtype=torch.long)
    lab = torch.full((len(seqs), n), -100, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s); mask[i, :len(s)] = 1
        if labels is not None:
            lab[i, :len(s)] = torch.tensor(labels[i])
    return ids.to(device), mask.to(device), lab.to(device)


def head(h):
    return 15 * torch.tanh(ns['lm'].lm_head(h.float()) / 15)       # nanochat's soft-capped output layer


def rationale_loss(rows):
    """Next-token loss on 'explanation\\nAnswer: Yes/No' after the explain prompt."""
    seqs, labs = [], []
    for u, r, y in zip(rows['u'], rows['r'], rows['y']):
        p = ids_of(explain_prompt(u, r))
        t = ids_of(rat[(int(u), int(r))] + '\nAnswer:') + [YES if y == 1 else NO]
        seqs.append(p + t); labs.append([-100] * len(p) + t)
    ids, mask, lab = pad_right(seqs, labs)
    with torch.autocast(device_type='cuda', dtype=half, enabled=device == 'cuda'):
        h = lm.model(input_ids=ids, attention_mask=mask).last_hidden_state
    nxt = lab[:, 1:]
    sel = nxt != -100
    return F.cross_entropy(head(h[:, :-1][sel]), nxt[sel])


# ---------------------------------------------------------------- fine-tuning: M4's loop plus the explanation task
torch.manual_seed(ns['lm_seed'])
top_blocks, yes_no_head = ns['top_blocks'], ns['yes_no_head']
params = [p for b in top_blocks for p in b.parameters()] + [yes_no_head]
optimizer = torch.optim.AdamW(params, lr=ns['lr'], weight_decay=0.01)
bs = ns['batch_size']
n_steps = len(ft) // bs
warmup = max(1, n_steps // 20)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: min(1.0, (s + 1) / warmup))
monitor = ns['ft_val'].iloc[:1000]
curve, best_auc, best_state, la, lb = [], -1, None, [], []
t = time.time()
for step in range(n_steps):
    batch = ft.iloc[step * bs:(step + 1) * bs]
    target = torch.tensor((batch['y'].values == 1).astype(np.float32), device=device)
    loss_a = F.binary_cross_entropy_with_logits(ns['lm_logit']([ns['make_prompt'](u, r) for u, r in zip(batch['u'], batch['r'])]), target)
    loss_a.backward()
    la.append(loss_a.item())
    expl = batch[has[step * bs:(step + 1) * bs]]
    for h0 in range(0, len(expl), 8):              # halves of 8: about M4's peak memory
        part = expl.iloc[h0:h0 + 8]
        loss_b = rationale_loss(part) * (len(part) / len(expl)) * LAM
        loss_b.backward()
        lb.append(loss_b.item() / LAM * len(expl) / len(part))
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    optimizer.step(); optimizer.zero_grad(); scheduler.step()
    if (step + 1) % ns['eval_every'] == 0 or step == n_steps - 1:
        auc = roc = ns['roc_auc_score'](monitor['y'] == 1, ns['lm_predict'](monitor))
        curve.append(((step + 1) * bs, float(np.mean(la)), float(np.mean(lb)) if lb else None, float(auc)))
        la, lb = [], []
        log('examples %5d   answer loss %.3f   explanation loss %.3f   val ROC AUC %.3f   (%.0fs)' % (
            curve[-1][0], curve[-1][1], curve[-1][2] or 0, auc, time.time() - t))
        if auc > best_auc:
            best_auc, best_state = auc, [p.detach().clone() for p in params]
with torch.no_grad():
    for p, b in zip(params, best_state):
        p.copy_(b)
log('kept the weights with validation ROC AUC %.3f' % best_auc)
for k in ('optimizer', 'scheduler'):
    ns.pop(k, None)
del optimizer, best_state
import gc; gc.collect(); torch.cuda.empty_cache()

# ---------------------------------------------------------------- direct scoring: M4's own cells
ns['zero_shot_val'] = np.full(len(ns['ft_val']), 0.5)   # the zero-shot cell is skipped
for i in (7, 8, 9):
    exec(code[i], ns)
direct = ns['m4_table'].reset_index().to_dict('records')
log(ns['m4_table'].to_string())


# ---------------------------------------------------------------- explain, then answer
def explain_predict(rows, batch=32, max_new=60):
    """The model's explanation (greedy) and P(Yes) after 'Answer:'."""
    prompts = [explain_prompt(u, r) for u, r in zip(rows['u'], rows['r'])]
    order = np.argsort([len(p) for p in prompts])
    score, texts = np.zeros(len(prompts)), [''] * len(prompts)
    lm.config.use_cache = True
    for i in range(0, len(prompts), batch):
        idx = order[i:i + batch]
        pids = [ids_of(prompts[j]) for j in idx]
        n = max(len(s) for s in pids)
        ids = torch.full((len(idx), n), PAD, dtype=torch.long); mask = torch.zeros_like(ids)
        for k_, s in enumerate(pids):                              # left padding for generation
            ids[k_, n - len(s):] = torch.tensor(s); mask[k_, n - len(s):] = 1
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=half, enabled=device == 'cuda'):
            gen = lm.generate(input_ids=ids.to(device), attention_mask=mask.to(device), max_new_tokens=max_new,
                              do_sample=False, pad_token_id=PAD)
        outs = tok.batch_decode(gen[:, n:], skip_special_tokens=True)
        reasons = [o.split('Answer')[0].strip() for o in outs]
        seqs = [p + ids_of(rsn + '\nAnswer:') for p, rsn in zip(pids, reasons)]
        sid, smask, _ = pad_right(seqs)
        with torch.no_grad(), torch.autocast(device_type='cuda', dtype=half, enabled=device == 'cuda'):
            h = lm.model(input_ids=sid, attention_mask=smask).last_hidden_state
        last = smask.sum(1) - 1
        lg = head(h[torch.arange(len(last), device=device), last])
        score[idx] = (lg[:, YES] - lg[:, NO]).cpu().numpy()
        for k_, j in enumerate(idx):
            texts[j] = reasons[k_]
        if i // batch % 50 == 0:
            log('  explain-scored %d / %d' % (i + len(idx), len(prompts)))
    lm.config.use_cache = False
    return 1 / (1 + np.exp(-score)), texts


t = time.time()
val_e, val_txt = explain_predict(monitor)
test_rows = ns['m4_test']
test_e, test_txt = explain_predict(test_rows)
log('explain scoring: %.0f min' % ((time.time() - t) / 60))
from sklearn.metrics import roc_auc_score
from pref_lab import user_auc
liked = test_rows['y'].values == 1
xgb = ns['xgb_m4_test_prob']
rows_of = ns['rows_of_user']
rb = np.random.default_rng(1)
d_dir, d_exp = [], []
for _ in range(500):
    idx = np.concatenate([rows_of[k] for k in rb.integers(0, len(rows_of), len(rows_of))])
    base = roc_auc_score(liked[idx], xgb[idx])
    d_dir.append(roc_auc_score(liked[idx], ns['m4_test_prob'][idx]) - base)
    d_exp.append(roc_auc_score(liked[idx], test_e[idx]) - base)
iv = lambda b: [float(x) for x in np.percentile(b, [2.5, 97.5])]
u = test_rows['u'].values
res = {'lam': LAM, 'n_explained': int(has.sum()), 'best_val_auc_direct': float(best_auc), 'curve': curve,
       'val_auc_explain': float(roc_auc_score(monitor['y'] == 1, val_e)),
       'test': {'direct': {'ROC AUC': float(roc_auc_score(liked, ns['m4_test_prob'])), 'per-user ROC AUC': float(user_auc(u, liked, ns['m4_test_prob'])),
                           'minus XGBoost CI': iv(d_dir)},
                'explain': {'ROC AUC': float(roc_auc_score(liked, test_e)), 'per-user ROC AUC': float(user_auc(u, liked, test_e)),
                            'minus XGBoost CI': iv(d_exp)},
                'XGBoost': {'ROC AUC': float(roc_auc_score(liked, xgb)), 'per-user ROC AUC': float(user_auc(u, liked, xgb))}},
       'direct_table': direct, 'examples': [dict(u=int(a), r=int(b), liked=bool(c), p=float(p), why=w) for a, b, c, p, w in
                                            list(zip(u, test_rows['r'].values, liked, test_e, test_txt))[:40]],
       'minutes': (time.time() - T0) / 60}
out = os.path.join(ROOT, 'results', 'exp_m4_reason%s.json' % ('_smoke' if SMOKE else ''))
json.dump(res, open(out, 'w'), indent=1, default=float)
if not SMOKE:   # test scores in m4_test's row order, for the main results table (src/score_main.py)
    np.save(os.path.join(ROOT, 'results', 'dev_work', 'm4_reason_test_prob.npy'),
            np.vstack([ns['m4_test_prob'], test_e]))
log(json.dumps(res['test'], indent=1))
for e in res['examples'][:6]:
    log('  %s p=%.2f: %s' % ('liked' if e['liked'] else 'disliked', e['p'], e['why']))
log('done')
