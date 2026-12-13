# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Milestone 3 feedback on M3 (the curves showed overfitting): train longer, regularize, shrink the model, and add the
two inputs M3 lacked (recipe popularity, the user's rating habits; tasks T1-T2). Every variant runs m3_cells.py with
different settings on the shared split; choices are made on validation users, and every variant's test numbers are
reported. Results go to results/exp_m3.json (a rerun skips variants already there).
usage: python exp_m3.py [VARIANT ...]"""
import json, os, sys, time
import numpy as np
from dev_env import load_env, cells_of, ROOT

VARIANTS = {
    'milestone3': {},                                                           # the Milestone 3 settings
    'longer': dict(num_epochs=60, patience=60),                                 # no early stopping
    'weight_decay': dict(weight_decay=1e-4, num_epochs=60, patience=10),
    'dropout': dict(dropout=0.3, weight_decay=1e-5, num_epochs=60, patience=10),
    'smaller': dict(emb_dim=16, hidden_dim=32, num_epochs=60, patience=10),
    'pop_habits': dict(popularity=True, habits=True),
    'pop_habits_reg': dict(popularity=True, habits=True, dropout=0.3, weight_decay=1e-5, num_epochs=60, patience=10),
    'pop_habits_wd': dict(popularity=True, habits=True, weight_decay=1e-4, num_epochs=60, patience=10),
    # second round: the weight decays above are far below AdamW's usual 0.01, and a lower learning rate may let the
    # training and validation losses fall together
    'wd_strong': dict(weight_decay=0.05, num_epochs=60, patience=10),
    'lr_low': dict(learning_rate=1e-4, num_epochs=60, patience=10),
    'pop_habits_lr_low': dict(popularity=True, habits=True, learning_rate=1e-4, num_epochs=60, patience=10),
    'pop_habits_strong': dict(popularity=True, habits=True, dropout=0.3, weight_decay=0.05, learning_rate=3e-4,
                              num_epochs=60, patience=10),
}
OUT = os.path.join(ROOT, 'results', 'exp_m3.json')
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
names = sys.argv[1:] or list(VARIANTS)
base = load_env()
base['display'] = lambda x: print(x.to_string() if hasattr(x, 'to_string') else x)
code = [s for kind, s in cells_of('m3_cells.py') if kind == 'code']
for name in names:
    if name in res:
        print('skip', name, '(done)'); continue
    t = time.time()
    ns = dict(base)
    ns['m3_settings'] = VARIANTS[name]
    for src in code:
        exec(src, ns)
    res[name] = {'settings': ns['m3'], 'curve': ns['m3_curve'], 'test': {k: float(v) for k, v in ns['m3_results'].items()},
                 'minutes': (time.time() - t) / 60}
    if name == 'milestone3' or name == max(res, key=lambda n: res[n]['test']['best validation ROC AUC']):
        np.save(os.path.join(ROOT, 'results', 'dev_work', 'm3_test_prob_%s.npy' % name), ns['m3_test_prob'])
    json.dump(res, open(OUT, 'w'), indent=1)
    print('=== %s done in %.1f min: %s' % (name, res[name]['minutes'], json.dumps(res[name]['test'])), flush=True)
    import torch; del ns; torch.cuda.empty_cache()
print('end exp_m3')
