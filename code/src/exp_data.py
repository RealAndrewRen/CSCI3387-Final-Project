# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Idea 3 (light users as training examples) and extra scraped interactions (HUMMUS), same test users and targets
import json, os, time, numpy as np, pandas as pd
from dev_env import load_env
import pref_lab, pref_data
ns = load_env()
data, _ = pref_data.foodcom(ns, with_reviews=False)
R = data['ratings']
cnt = R.groupby('user').size()
light = R[R['user'].isin(cnt[cnt.between(6, 10)].index)]          # 6,939 users with 6-10 ratings
small = R[R['user'].isin(cnt[cnt <= 5].index)]                    # users with 1-5 ratings
# HUMMUS ratings on our recipes that our data does not have, up to our data's end date
K = os.path.expanduser(r'~\.cache\kagglehub\datasets')
hu = pd.read_csv(os.path.join(K, r'raiyanahmed\hummus\versions\1', 'pp_reviews.csv'), usecols=['member_id', 'recipe_id', 'rating', 'last_modified_date'])
rr = ns['recipe_row']
hu = hu[(hu['rating'] > 0) & hu['recipe_id'].isin(rr.index)]
hu = pd.DataFrame({'user': hu['member_id'].values, 'item': rr[hu['recipe_id']].values, 'rating': hu['rating'].round().astype(int).values,
                   'date': pd.to_datetime(hu['last_modified_date'], errors='coerce').dt.tz_localize(None).values})
have = set(zip(R['user'], R['item']))
hu = hu[[p not in have for p in zip(hu['user'], hu['item'])] & (hu['date'] <= '2018-12-20').values]
both = pd.concat([R, hu], ignore_index=True)
print('extra HUMMUS ratings: %d; combined ratings: %d' % (len(hu), len(both)), flush=True)
keys = ['train_targets', 'cook_hr10_uniform', 'cook_hr10_popular', 'liked_hr10_cook_x_like', 'like_per_user_auc', 'like_per_user_auc_popularity']
res = {}
def go(name, **kw):
    t = time.time()
    out, _ = pref_lab.run_experiment(data, 10, 11, 10, 60, use_reviews=False, verbose=False, **kw)
    res[name] = {k: out[k] for k in keys}
    print('%-46s' % name, '  '.join(('%s %d' if k == 'train_targets' else '%s %.3f') % (k, out[k]) for k in keys), ' (%.0fs)' % (time.time() - t), flush=True)
    json.dump(res, open('../results/exp_data.json', 'w'), indent=1)
go('baseline (pool = all other users)')
go('control: pool = users with <= 5 ratings', pool_ratings=small)
go('idea 3: + users with 6-10 ratings as training', extra_train=light)
go('HUMMUS: bigger pool', pool_ratings=both)
cb = both.groupby('user').size()
extra_users = both[both['user'].isin(cb[cb >= 6].index)]
go('HUMMUS: bigger pool + extra training users (>= 6)', pool_ratings=both, extra_train=extra_users)
