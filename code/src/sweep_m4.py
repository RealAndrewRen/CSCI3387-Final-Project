# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# quick learning-rate sweep on a small fine-tuning set (runs only the cells up to and including training)
import json, sys, time, numpy as np, torch
from sklearn.metrics import roc_auc_score
from dev_env import load_env, cells_of
lr = float(sys.argv[1]); n = int(sys.argv[2])
ns = load_env()
code = [s for k, s in cells_of('m4_cells.py') if k == 'code']
assert 'loss.backward()' in code[6], 'cell 6 should be the training cell'
exec(code[0], ns); exec(code[1], ns)
ns.update(lr=lr, n_ft_train=n, n_ft_val=1000, eval_every=500 // 16, eval_batch_size=32)
for src in code[2:7]:
    exec(src, ns)
json.dump({'lr': lr, 'n': n, 'curve': ns['curve'], 'zero_shot_val_auc': float(roc_auc_score(ns['ft_val']['y'] == 1, ns['zero_shot_val']))},
          open(f'../results/sweep_lr{lr}_n{n}.json', 'w'))
print('done', lr, n, flush=True)
