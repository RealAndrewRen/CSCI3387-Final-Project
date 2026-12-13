# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Notebook cells after the Task X cell (Milestone 3 feedback: the evaluator was shown on too few requests).

# %% [markdown]
# ### The evaluator on 1,000 requests
# The Milestone 3 feedback asked for the evaluator to be tried on many more requests. The cell below builds 1,000
# requests the same way (the first 100 are the ones above) and scores our system on all of them; Claude is not asked.
# It takes about 10 minutes.

# %%
# the evaluator on 1,000 requests (our system only)
taskx_reqs_1000 = taskx_requests(app_bundle, S_app['hist'], S_app['targ'], np.flatnonzero(S_app['is_test']), n=1000)
taskx_lists_1000 = taskx_ours(ra, app_bundle, taskx_reqs_1000)
taskx_table_1000, taskx_taste_1000, taskx_random_1000 = taskx_evaluate(
    taskx_rules, app_bundle, taskx_reqs_1000, taskx_lists_1000, lambda r: ast.literal_eval(recipe_text['ingredients'].iloc[r]),
    {}, {})
print('%d requests, %d with a diet; median %d feasible recipes per request. Random order in the taste test: HR@10 = %.2f' % (
    len(taskx_reqs_1000), sum(bool(q['diet']) for q in taskx_reqs_1000),
    np.median([o['feasible'] for o in taskx_lists_1000]), taskx_random_1000))
display(taskx_table_1000.round(3).T)
taskx_taste_1000.round(3)
