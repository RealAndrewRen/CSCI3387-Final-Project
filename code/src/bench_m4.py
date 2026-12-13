# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import time, sys, numpy as np, torch
from dev_env import load_env, run_cells
ns = load_env()
run_cells(ns, 'm4_cells.py')
tok = ns['tok']; mp = ns['make_prompt']; test = ns['test']
p = mp(test['u'].iloc[0], test['r'].iloc[0])
ids = tok(p, add_special_tokens=False)['input_ids']
print('first ids', ids[:3], 'bos id', tok.bos_token_id, ' last ids', ids[-3:], tok.convert_ids_to_tokens(ids[-3:]))
lens = [len(tok(mp(u, r), add_special_tokens=False)['input_ids']) for u, r in zip(test['u'].values[:2000:4], test['r'].values[:2000:4])]
print('prompt tokens: mean %.0f median %.0f p95 %.0f max %d' % (np.mean(lens), np.median(lens), np.percentile(lens, 95), max(lens)))
for half in [torch.bfloat16, torch.float16]:
  ns['half'] = half
  rows = ns['ft_val'].iloc[:512]
  torch.cuda.synchronize(); t = time.time()
  pr = ns['lm_predict'](rows)
  torch.cuda.synchronize(); dt = time.time() - t
  print(half, 'eval %.1f ex/s' % (len(rows) / dt), 'nan', np.isnan(pr).sum(), 'mean P(yes) %.3f' % pr.mean(), 'peak mem %.2f GB' % (torch.cuda.max_memory_allocated() / 1e9))
  from sklearn.metrics import roc_auc_score
  print('   zero-shot AUC on 512 val:', roc_auc_score(rows['y'] == 1, pr))
# training step timing
ns['half'] = torch.float16
params = [q for b in ns['top_blocks'] for q in b.parameters()] + [ns['yes_no_head']]
opt = torch.optim.AdamW(params, lr=3e-5)
ft = ns['ft_train']
torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.time()
for s in range(10):
  b = ft.iloc[s * 16:(s + 1) * 16]
  logit = ns['lm_logit']([mp(u, r) for u, r in zip(b['u'], b['r'])])
  loss = torch.nn.functional.binary_cross_entropy_with_logits(logit, torch.tensor((b['y'].values == 1).astype(np.float32), device='cuda'))
  loss.backward(); opt.step(); opt.zero_grad()
  print(' step', s, 'loss %.3f' % loss.item(), 'finite grads', all(torch.isfinite(q.grad).all().item() if q.grad is not None else True for q in params))
torch.cuda.synchronize(); dt = time.time() - t
print('train %.1f ex/s (fp16 bottom), peak mem %.2f GB' % (160 / dt, torch.cuda.max_memory_allocated() / 1e9))
