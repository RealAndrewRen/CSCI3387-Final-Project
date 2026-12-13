# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Pretrained sentence embeddings of each recipe (name + description + tags) as taste features for the cook model
import json, os, time, numpy as np, pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
from sentence_transformers import SentenceTransformer
from dev_env import load_env
import pref_lab, pref_data
ns = load_env()
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_recipes.csv'), usecols=['id', 'name', 'description', 'tags'])
raw = raw.set_index('id').loc[ns['recipes']['id']]
text = (raw['name'].fillna('') + '. ' + raw['description'].fillna('').str.slice(0, 300) + ' Tags: ' +
        raw['tags'].fillna('').str.slice(0, 200)).tolist()
t = time.time()
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2', device='cuda')
E = model.encode(text, batch_size=256, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
print('embedded %d recipes in %.0fs' % (len(E), time.time() - t), flush=True)
data, _ = pref_data.foodcom(ns, with_reviews=False)
S = pref_lab.make_split(data, 10, 11, 10, 60)
def profile(h):
    M = sparse.csr_matrix((np.ones(len(h)), (h['u'], h['item'])), shape=(S['n_u'], S['n_items']))
    return normalize(np.asarray(M @ E))
hist = S['hist']
P_like, P_dis = profile(hist[hist['y'] == 1]), profile(hist[hist['y'] == 0])
def f_emb(S_, u, r):
    u, r = np.asarray(u), np.asarray(r)
    return {'emb_sim_like': np.einsum('ij,ij->i', P_like[u], E[r]), 'emb_sim_dis': np.einsum('ij,ij->i', P_dis[u], E[r])}
keys = ['cook_hr10_uniform', 'cook_hr10_popular', 'liked_hr10_cook_x_like', 'like_per_user_auc', 'like_per_user_auc_popularity']
res = {}
for name, fn in [('baseline', None), ('+ sentence embeddings', f_emb)]:
    out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, S=S, use_reviews=False, verbose=False, extra_fn=fn, diagnostics=(fn is not None))
    res[name] = {k: out[k] for k in keys}
    print('%-24s' % name, '  '.join('%s %.3f' % (k, out[k]) for k in keys), flush=True)
    if fn is not None:
        print('single-feature per-user AUC, chose vs did not (popularity-matched): emb_sim_like %.3f  sim_tag_like %.3f' % (
            out['diag_cook_popular']['emb_sim_like'], out['diag_cook_popular']['sim_tag_like']))
        print('single-feature per-user AUC, liked vs disliked: emb_sim_like %.3f  emb_sim_dis %.3f' % (
            out['diag_like']['emb_sim_like'], out['diag_like']['emb_sim_dis']))
json.dump(res, open('../results/exp_embed.json', 'w'), indent=1)
