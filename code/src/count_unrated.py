# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
import os, sys, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding='utf-8')
from dev_env import load_env
ns = load_env()
rr = ns['recipe_row']; users = ns['users']; is_test = ns['is_test']
raw = pd.read_csv(os.path.join(ns['path'], 'RAW_interactions.csv'), usecols=['user_id', 'recipe_id', 'date', 'rating', 'review'])
raw = raw[raw['recipe_id'].isin(rr.index)]
un = raw[(raw['rating'] == 0) & raw['review'].fillna('').str.strip().ne('')]
test_ids, ex_ids = set(users[is_test]), set(users)
print('Food.com reviews without stars on our recipes: %d (by test users %d, by other example users %d, by pool users %d)' % (
    len(un), un['user_id'].isin(test_ids).sum(), (un['user_id'].isin(ex_ids) & ~un['user_id'].isin(test_ids)).sum(), (~un['user_id'].isin(ex_ids)).sum()))
print('their average length: %.0f words' % un['review'].str.split().str.len().mean())
print(un.sample(6, random_state=0)['review'].str.slice(0, 160).to_string())
K = os.path.expanduser(r'~\.cache\kagglehub\datasets')
hu = pd.read_csv(os.path.join(K, r'raiyanahmed\hummus\versions\1', 'pp_reviews.csv'), usecols=['member_id', 'recipe_id', 'rating', 'text', 'last_modified_date'], dtype={'text': str})
hu = hu[hu['recipe_id'].isin(rr.index) & (hu['rating'] == 2.5) & hu['text'].fillna('').str.strip().ne('')]
have = set(zip(raw['user_id'], raw['recipe_id']))
hu = hu[[p not in have for p in zip(hu['member_id'], hu['recipe_id'])]]
print('HUMMUS text entries without stars, new to us: %d (by test users %d)' % (len(hu), hu['member_id'].isin(test_ids).sum()))
