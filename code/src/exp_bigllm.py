# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Bigger language model, same task as M4. Fine-tunes an open model (Qwen3 1.7B / 4B / 8B) with LoRA on M4's exact
examples (exp_bigllm_export.py) and scores M4's 600 test users.
Same recipe as M4: the score is logit(Yes) - logit(No) after the chat prompt, binary cross-entropy on that score,
balanced fine-tuning examples, batch 16, one pass, validation ROC AUC every 2,000 examples on the notebook's 3,000
validation examples, best checkpoint kept, test scored once. Differences: the base model, LoRA (rank 16 on every
linear layer of every block) instead of training the top blocks, and only the two answer rows of the output layer
are kept (and trained), as M4 trains its "Yes"/"No" rows.
Resumable: progress is saved at every validation check; rerun the same command to continue.
usage: python exp_bigllm.py NAME [--model Qwen/Qwen3-1.7B] [--prompt num|plain] [--train train12k|trainall]
                            [--epochs 1] [--quant bf16|4bit] [--micro 4] [--limit N] [--check-pad]"""
import argparse, json, math, os, sys, time
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'garbage_collection_threshold:0.8')
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, 'results', 'dev_work', 'bigllm')

ap = argparse.ArgumentParser()
ap.add_argument('name')
ap.add_argument('--model', default='Qwen/Qwen3-1.7B')
ap.add_argument('--prompt', choices=['num', 'plain'], default='num')
ap.add_argument('--train', choices=['train12k', 'trainall'], default='train12k')
ap.add_argument('--epochs', type=int, default=1)
ap.add_argument('--quant', choices=['bf16', '4bit'], default='bf16')
ap.add_argument('--lora-r', type=int, default=16)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--batch', type=int, default=16)
ap.add_argument('--micro', type=int, default=4)
ap.add_argument('--eval-micro', type=int, default=16)
ap.add_argument('--eval-every', type=int, default=2000)
ap.add_argument('--data', default='data.parquet', help='prompt file in results/dev_work/bigllm (ext_build.py writes ext_*.parquet)')
ap.add_argument('--extra-train', default='', help='extra training rows, comma-separated FILE:SPLIT[:N] (e.g. ext_yelp.parquet:train12k:6000)')
ap.add_argument('--seed', type=int, default=None, help='repeat run: seeds the LoRA start and reshuffles the training order (default: unseeded, file order)')
ap.add_argument('--limit', type=int, default=0, help='smoke test: N training and validation examples, a few test users')
ap.add_argument('--check-pad', action='store_true', help='compare left-padded batch scores with one-at-a-time scores')
args = ap.parse_args()
RUN = os.path.join(OUT, args.name)
os.makedirs(RUN, exist_ok=True)
log_f = open(os.path.join(RUN, 'log.txt'), 'a', encoding='utf-8')


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    log_f.write(s + '\n'); log_f.flush()


if os.name == 'nt':           # keep Windows awake while this process runs (released when it exits)
    import ctypes
    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)

# data
df = pd.read_parquet(os.path.join(OUT, args.data))
tr, va, te = (df[df.split == s].reset_index(drop=True) for s in (args.train, 'val', 'test'))
if args.extra_train:                     # other datasets' fine-tuning rows, shuffled in with this one's
    extra = [tr]
    for item in args.extra_train.split(','):
        f, s, *n = item.split(':')                       # FILE:SPLIT or FILE:SPLIT:N (first N rows; rows are shuffled)
        e = pd.read_parquet(os.path.join(OUT, f))
        e = e[e.split == s]
        extra.append(e.iloc[:int(n[0])] if n else e)
    tr = pd.concat(extra, ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
if args.limit:
    tr, va = tr.iloc[:args.limit], va.iloc[:args.limit]
    te = te[te.u.isin(te.u.unique()[:max(3, args.limit // 16)])].reset_index(drop=True)
if args.seed is not None:
    torch.manual_seed(args.seed)
    tr = tr.sample(frac=1, random_state=args.seed).reset_index(drop=True)
if args.epochs > 1:
    tr = pd.concat([tr] + [tr.sample(frac=1, random_state=e) for e in range(1, args.epochs)], ignore_index=True)
qcol = 'q_' + args.prompt

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
tok = AutoTokenizer.from_pretrained(args.model)
tmpl_kw = {'enable_thinking': False} if 'qwen3' in args.model.lower() else {}


def render(q):
    return tok.apply_chat_template([{'role': 'user', 'content': q}], tokenize=False, add_generation_prompt=True, **tmpl_kw)


yes_id, no_id = (tok.encode(w, add_special_tokens=False) for w in ('Yes', 'No'))
assert len(yes_id) == 1 and len(no_id) == 1
yes_id, no_id = yes_id[0], no_id[0]
pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
enc = lambda frame: [tok(render(q), add_special_tokens=False)['input_ids'] for q in frame[qcol]]
ids_tr, ids_va, ids_te = enc(tr), enc(va), enc(te)
lens = [len(x) for x in ids_va]
log('run', args.name, vars(args))
log('examples: train %d, val %d, test %d (%d users); prompt tokens mean %.0f, max %d' % (
    len(ids_tr), len(ids_va), len(ids_te), te.u.nunique(), np.mean(lens), max(max(len(x) for x in l) for l in (ids_tr, ids_va, ids_te))))
log(render(te[qcol].iloc[0])[-400:].replace('\n', ' | '))

# model: LoRA on every linear layer; the output layer cut to its "Yes" and "No" rows
torch.backends.cuda.matmul.allow_tf32 = True
torch.cuda.set_per_process_memory_fraction(0.9)
kw = dict(dtype=torch.bfloat16, device_map={'': 0}, attn_implementation='sdpa')
if args.quant == '4bit':
    kw['quantization_config'] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                   bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
n_base = sum(p.numel() for p in model.parameters())


class AnswerHead(torch.nn.Module):
    """logits for "Yes" and "No" only, in float32"""
    def __init__(self, rows):
        super().__init__()
        self.weight = torch.nn.Parameter(rows.float().clone())
    def forward(self, h):
        return F.linear(h.float(), self.weight)


with torch.no_grad():
    rows = model.get_output_embeddings().weight[[yes_id, no_id]].detach()
model.lm_head = AnswerHead(rows)
model.config.tie_word_embeddings = False
del rows
torch.cuda.empty_cache()
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.config.use_cache = False
from peft import LoraConfig, get_peft_model
model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                         target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],
                                         task_type='CAUSAL_LM'))
head = model.base_model.model.lm_head
for p in head.parameters():
    p.requires_grad_(True)
trainable = {n: p for n, p in model.named_parameters() if p.requires_grad}
log('base parameters %.2fB, trainable %.1fM, GPU memory after load %.2f GB' % (
    n_base / 1e9, sum(p.numel() for p in trainable.values()) / 1e6, torch.cuda.memory_allocated() / 2 ** 30))


def scores_of(batch_ids):
    """left-pad, run the model, return logit(Yes) - logit(No) at the last position"""
    L = max(len(x) for x in batch_ids)
    inp = torch.full((len(batch_ids), L), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch_ids), L), dtype=torch.long)
    for i, x in enumerate(batch_ids):
        inp[i, L - len(x):] = torch.tensor(x)
        att[i, L - len(x):] = 1
    pos = (att.cumsum(1) - 1).clamp(min=0)
    out = model(input_ids=inp.cuda(), attention_mask=att.cuda(), position_ids=pos.cuda(), logits_to_keep=1)
    lg = out.logits[:, -1, :]
    return lg[:, 0] - lg[:, 1]


@torch.no_grad()
def predict(ids):
    model.eval()
    order = np.argsort([len(x) for x in ids])
    s = np.zeros(len(ids), np.float32)
    for k in range(0, len(ids), args.eval_micro):
        idx = order[k:k + args.eval_micro]
        s[idx] = scores_of([ids[i] for i in idx]).float().cpu().numpy()
    model.train()
    return s


if args.check_pad:
    a = predict(ids_va[:8])
    b = np.array([predict([x])[0] for x in ids_va[:8]])
    log('padding check: batch vs single max |diff| = %.4f (scores %s)' % (np.abs(a - b).max(), np.round(b, 2)))

y_tr = torch.tensor(tr['y'].values, dtype=torch.float32)
y_va = va['y'].values
params = list(trainable.values())
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
n_steps = math.ceil(len(ids_tr) / args.batch)
warmup = min(30, n_steps)
eval_steps = max(1, args.eval_every // args.batch)
state_f, best_f = os.path.join(RUN, 'state.pt'), os.path.join(RUN, 'best.pt')
start, best_auc, curve = 0, -1.0, []
if os.path.exists(state_f):
    st = torch.load(state_f, map_location='cpu', weights_only=False)
    with torch.no_grad():
        for n, p in trainable.items():
            p.copy_(st['params'][n])
    opt.load_state_dict(st['opt'])
    start, best_auc, curve = st['step'], st['best_auc'], st['curve']
    log('resumed at step %d of %d (best validation AUC %.4f)' % (start, n_steps, best_auc))
else:
    t = time.time()
    zs = predict(ids_va)
    curve.append((0, float(roc_auc_score(y_va, zs))))
    log('zero-shot validation ROC AUC %.4f (%.0fs)' % (curve[-1][1], time.time() - t))

model.train()
t0, seen, run_loss = time.time(), 0, []
for step in range(start, n_steps):
    lo = step * args.batch
    idx = np.arange(lo, min(lo + args.batch, len(ids_tr)))
    for g in opt.param_groups:
        g['lr'] = args.lr * min(1.0, (step + 1) / warmup)
    opt.zero_grad(set_to_none=True)
    tot = 0.0
    for k in range(0, len(idx), args.micro):
        sub = idx[k:k + args.micro]
        s = scores_of([ids_tr[i] for i in sub])
        loss = F.binary_cross_entropy_with_logits(s, y_tr[sub].cuda(), reduction='sum') / len(idx)
        loss.backward()
        tot += loss.item()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    run_loss.append(tot)
    seen += len(idx)
    if (step + 1) % 25 == 0:
        rate = seen / (time.time() - t0)
        log('step %d/%d  loss %.4f  %.2f ex/s  peak %.2f GB  eta %.0f min' % (
            step + 1, n_steps, np.mean(run_loss[-25:]), rate, torch.cuda.max_memory_allocated() / 2 ** 30,
            (len(ids_tr) - (step + 1) * args.batch) / rate / 60))
    if (step + 1) % eval_steps == 0 or step + 1 == n_steps:
        t = time.time()
        auc = float(roc_auc_score(y_va, predict(ids_va)))
        curve.append(((step + 1) * args.batch, auc))
        if auc > best_auc:
            best_auc = auc
            torch.save({n: p.detach().cpu().clone() for n, p in trainable.items()}, best_f)
        torch.save({'params': {n: p.detach().cpu().clone() for n, p in trainable.items()}, 'opt': opt.state_dict(),
                    'step': step + 1, 'best_auc': best_auc, 'curve': curve}, state_f)
        log('validation ROC AUC %.4f after %d examples (best %.4f, %.0fs)' % (auc, (step + 1) * args.batch, best_auc, time.time() - t))

# test, once, with the best checkpoint
best = torch.load(best_f, map_location='cpu', weights_only=False)
with torch.no_grad():
    for n, p in trainable.items():
        p.copy_(best[n])
t = time.time()
s_va, s_te = predict(ids_va), predict(ids_te)
log('scored validation + test in %.0fs' % (time.time() - t))
np.save(os.path.join(RUN, 'val_scores.npy'), s_va)
np.save(os.path.join(RUN, 'test_scores.npy'), s_te)


def per_user(frame, p):
    d = pd.DataFrame({'u': frame['u'].values, 'y': frame['y'].values, 'p': p})
    return pd.Series({u: roc_auc_score(g['y'], g['p']) for u, g in d.groupby('u') if 0 < g['y'].sum() < len(g)})


def boot(a, b, n=2000):
    d = (a - b).dropna().values
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return [float(d.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]


pu = per_user(te, s_te)
res = {'name': args.name, 'args': vars(args), 'base_params_B': n_base / 1e9, 'curve': curve,
       'best_val_auc': best_auc, 'test_pooled': float(roc_auc_score(te['y'], s_te)), 'test_per_user': float(pu.mean()),
       'users': int(len(pu)), 'minutes': None}
REF = {'p_m2': 'M2', 'p_best': 'best', 'p_b6m': 'B6-', 'p_xgb': 'XGBoost', 'p_pop': 'popularity'}
refs = [(REF.get(c, c), c) for c in te.columns if c.startswith('p_')]
for k, col in refs:
    other = per_user(te, te[col].values)
    res['ref_' + k] = {'pooled': float(roc_auc_score(te['y'], te[col])), 'per_user': float(other.mean()),
                       'diff_per_user': boot(pu, other)}
res['minutes'] = (time.time() - t0) / 60
json.dump(res, open(os.path.join(RUN, 'result.json'), 'w'), indent=1)
log('TEST pooled %.4f  per-user %.4f (%d users)' % (res['test_pooled'], res['test_per_user'], res['users']))
for k, _ in refs:
    r = res['ref_' + k]
    log('  vs %-5s (%.4f / %.4f): per-user diff %+.4f [%+.4f, %+.4f]' % (k, r['pooled'], r['per_user'], *r['diff_per_user']))
log('end', args.name)
