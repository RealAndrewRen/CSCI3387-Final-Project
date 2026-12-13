# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Tables and numbers for the report from the development scripts (src/exp_*.py), which are not in the notebook:
the M4 variants, stacking, M4 on the choice target, the choice-model additions, the learning curves, the star
regression and the "Task X" evaluator with Claude. A result that is not there yet is shown as "running".
usage: python extract_dev.py      (writes generated/dev_*.tex)"""
import json, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, '..', 'results')
GEN = os.path.join(HERE, 'generated')
load = lambda f: json.load(open(os.path.join(RES, f))) if os.path.exists(os.path.join(RES, f)) else None
f3 = lambda x: '%.3f' % x
iv = lambda a: '[%+.3f, %+.3f]' % tuple(a)
RUN = r'\emph{running}'
macros = {}


def write(name, lines):
    open(os.path.join(GEN, name), 'w', encoding='utf-8').write('\n'.join(lines) + '\n')


def m4_row(d):
    t = {r['model']: r for r in d['table']}['nanochat fine-tuned (M4)']
    ci = d['ci']
    m = ci.get('m4_minus_xgb', ci.get('m4_numbers_minus_xgb'))
    return [f3(t['ROC AUC']), f3(t['per-user ROC AUC']), iv(m), iv(ci['blend_minus_xgb'])]


# ---- M4 variants ------------------------------------------------------------------------------------------------
nb = open(os.path.join(GEN, 'm4_ci.tex'), encoding='utf-8').read()
nb_m4 = re.findall(r'\[(-?[\d.]+), (\+?-?[\d.]+)\]', nb.split('difference')[1])[0]      # M4 - XGBoost in the notebook
variants = [('the notebook\'s M4', None),
            ('+ the user\'s mean rating, number of dislikes and the recipe\'s popularity, in words (A4)', 'exp_prompt.json'),
            ('+ the candidate recipe\'s description', 'exp_m4_desc.json'),
            ('all $\\approx$16{,}000 balanced examples, 2 passes (A1)', 'exp_m4_a1.json'),
            ('LoRA on every layer of all 20 blocks instead of the top 4 blocks (A2)', 'exp_m4_lora.json'),
            ('first, next-token training on 12{,}000 recipe texts (A3)', 'exp_m4_stage1.json'),
            ('first, on 12{,}000 recipe--review pairs', 'exp_m4_stage1_review.json'),
            ('first, on 12{,}000 runs of 20 recipes one user rated in a row', 'exp_m4_stage1_user.json'),
            ('first, on 30{,}000 RecipeNLG recipes from other sites', 'exp_m4_stage1_recipenlg.json')]
lines = [r'\begin{tabular}{>{\raggedright}p{6.2cm}cccc}', r'\toprule',
         r'variant & ROC~AUC & per-user & M4 $-$ XGBoost & blend $-$ XGBoost \\', r'\midrule']
for label, f in variants:
    if f is None:
        cells = [r'\MfourAUC{}', r'\MfourPerUser{}', '[%s, %s]' % nb_m4, r'\BlendDiffCI{}']
    else:
        d = load(f)
        cells = m4_row(d) if d else [RUN, '', '', '']
    lines.append('%s & %s \\\\' % (label, ' & '.join(cells)))
lines += [r'\bottomrule', r'\end{tabular}']
write('dev_m4_variants.tex', lines)

# ---- stacking (A5, in the A1 run) ---------------------------------------------------------------------------------
d = load('exp_m4_a1.json')
if d and d.get('stack'):
    lines = [r'\begin{tabular}{lccc}', r'\toprule', r'model (all test examples) & ROC~AUC & per-user & $-$ XGBoost, 95\% \\', r'\midrule']
    for k, v in d['stack'].items():
        lines.append(r'%s & %s & %s & %s \\' % (k.replace('&', r'\&'), f3(v['ROC AUC']), f3(v['per-user ROC AUC']),
                                                 iv(v['minus XGBoost, 95% interval']) if 'minus XGBoost, 95% interval' in v else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
else:
    lines = [r'\emph{(stacking: running)}']
write('dev_stack.tex', lines)

# ---- M4 on the choice target (A6) ---------------------------------------------------------------------------------
d = load('exp_m4_choice.json')
if d:
    res = d['results']
    tests = list(dict.fromkeys(r['test'] for r in res))
    models = list(dict.fromkeys(r['model'] for r in res))
    get = {(r['model'], r['test']): r for r in res}
    lines = [r'\begin{tabular}{l' + 'c' * len(tests) + '}', r'\toprule', 'HR@10 (%d test choices) & %s \\\\' % (d['n_test_choices'], ' & '.join(tests)), r'\midrule']
    for m in models:
        lines.append('%s & %s \\\\' % (m, ' & '.join('%s {\\scriptsize [%s, %s]}' % (f3(get[m, t]['HR@10']), f3(get[m, t]['low']), f3(get[m, t]['high'])) for t in tests)))
    lines += [r'\bottomrule', r'\end{tabular}']
else:
    lines = [r'\emph{(M4 on the choice target: running)}']
write('dev_m4_choice.tex', lines)

# ---- choice-model additions ---------------------------------------------------------------------------------------
d = load('exp_seq.json')
if d:
    g = d['gain']
    hr = {r['model']: r['HR@10'] for r in d['test'] if r['test'] == 'available'}
    macros.update(AddSvd='%+.3f' % g['+ co-choice embeddings (SVD)']['gain'], AddTopics='%+.3f' % g['+ recipe topics and clusters']['gain'],
                  AddSeq='%+.3f' % g['+ sequence model score']['gain'], AddAll='%+.3f' % g['+ all three']['gain'],
                  AddAllCI='[%+.3f, %+.3f]' % (g['+ all three']['low'], g['+ all three']['high']),
                  SeqAlone=f3(hr['sequence model alone']), SeqPop=f3(hr['popularity so far']), SeqCutoff=d['cutoff'],
                  SeqCover='%.0f' % (100 * d['coverage']['test choices whose recipe the sequence model knows']))

# ---- learning curves and star regression --------------------------------------------------------------------------
d = load('exp_learning_curve.json')
if d:
    import pandas as pd
    L = pd.DataFrame(d['like']).groupby('share of fitting users')[['users', 'ROC AUC', 'per-user ROC AUC']].mean()
    C = pd.DataFrame(d['choice']).groupby('share of training users')[['users', 'average HR@10']].mean()
    lines = [r'\begin{tabular}{rcccc}', r'\toprule',
             r'share of training users & like: ROC~AUC & like: per-user & choice: average HR@10 \\', r'\midrule']
    for s in L.index:
        lines.append(r'%.0f\%% & %s & %s & %s \\' % (100 * s, f3(L.loc[s, 'ROC AUC']), f3(L.loc[s, 'per-user ROC AUC']),
                                                    f3(C.loc[s, 'average HR@10']) if s in C.index else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
    st = d['stars']
    macros.update(StarRmse='%.2f' % st['RMSE, XGBoost regressor'], StarRmseMean='%.2f' % st['RMSE, user mean rating'],
                  StarRmseAll='%.2f' % st['RMSE, overall mean'], StarAuc=f3(st['ROC AUC liked, from predicted stars']),
                  StarAucUser=f3(st['per-user ROC AUC liked, from predicted stars']), ClfAuc=f3(st['ROC AUC liked, classifier']),
                  ClfAucUser=f3(st['per-user ROC AUC liked, classifier']),
                  FivePct='%.0f' % (100 * st['share of test ratings that are 5 stars']),
                  FourPct='%.0f' % (100 * st['share of test ratings that are 4 stars']))
else:
    lines = [r'\emph{(learning curves: running)}']
write('dev_learning.tex', lines)

# ---- the evaluator ("Task X"), its fixes, and Claude ---------------------------------------------------------------
s = load(os.path.join('llm_baseline', 'summary.json'))
fix = load('exp_budget_fix.json')
cols = ['feasible', 'diet violations', 'within budget', 'within time', 'pantry share used', 'expiring items used']
cell = lambda r: ['%.3f' % r[c] if r[c] == r[c] else '--' for c in cols]
if s and not s.get('dev') and fix:
    lines = [r'\begin{tabular}{>{\raggedright}p{5.6cm}' + 'c' * len(cols) + '}', r'\toprule',
             r'top 10 of 100 requests & feasible & diet breaks & budget & time & pantry used & use-soon used \\', r'\midrule']
    for key, label in [('lists before the fixes, literal reading', 'ours before, strings read literally'),
                       ('lists before the fixes, dictionary', 'ours before, read through the dictionary'),
                       ('lists after the fixes, dictionary', 'ours after both fixes')]:
        lines.append('%s & %s \\\\' % (label, ' & '.join(cell(fix[key]))))
    for r in s['lists']:
        if r['system'] == 'our recommender':          # the saved app as it is now (weights learned on Reddit, dish part)
            lines.append('%s & %s \\\\' % ('ours now, with the weights learned on Reddit posts', ' & '.join(cell(r))))
            macros.update(FeasNow='%.1f' % (100 * r['feasible']), PantryNow='%.0f' % (100 * r['pantry share used']),
                          SoonNow='%.0f' % (100 * r['expiring items used']))
        else:
            lines.append('%s (%d requests) & %s \\\\' % (r['system'], r['requests'], ' & '.join(cell(r))))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_llm_lists.tex', lines)
    rem = fix['remaining failures']
    macros.update(FeasBefore='%.1f' % (100 * fix['lists before the fixes, literal reading']['feasible']),
                  FeasDict='%.1f' % (100 * fix['lists before the fixes, dictionary']['feasible']),
                  FeasAfter='%.1f' % (100 * fix['lists after the fixes, dictionary']['feasible']),
                  FailLeft=str(rem['n']), FailOf='{:,}'.format(rem['of']).replace(',', '{,}'))
else:
    write('dev_llm_lists.tex', [r'\emph{(evaluator: running)}'])
pt = load('exp_pref_term.json')
if pt and s and not s.get('dev'):
    lines = [r'\begin{tabular}{lcc}', r'\toprule',
             r'preference term (ranking 100 recipes) & validation (%s) & test (%d) \\' % (
                 '{:,}'.format(pt['n_val']).replace(',', '{,}'), pt['n_test']), r'\midrule']
    names = {'chosen mix': 'the new mix (the app now)', 'previous mix (taste 0.5, no popularity)': 'the previous mix (half similarity)',
             'learned P(choose) x P(like) alone': r'learned $P(\text{choose})\times P(\text{like})$ alone',
             'P(choose) alone': r'$P(\text{choose})$ alone', 'P(like) alone': r'$P(\text{like})$ alone'}
    for r in pt['table']:
        label = names.get(r['preference term'], r['preference term'])
        lines.append(r'%s & %s & %s \\' % (label, f3(r['validation HR@10']), '%.2f' % r['test HR@10']))
    for r in s['ranking']:
        if r['system'] == 'Claude':
            lines.append(r'Claude & -- & %s \\' % f3(r['HR@10 among the candidates']))
    lines += [r'random order & 0.100 & 0.10 \\', r'\bottomrule', r'\end{tabular}']
    write('dev_llm_rank.tex', lines)
    b, d = pt['best'], pt['diffs']
    tw, ps = b['taste_weight'], b['popularity_share']
    ci = lambda k: '%+.2f [%+.2f, %+.2f]' % (d[k]['mean'], d[k]['low'], d[k]['high'])
    ci3 = lambda k: '%+.3f [%+.3f, %+.3f]' % (d[k]['mean'], d[k]['low'], d[k]['high'])
    tab = {r['preference term']: r for r in pt['table']}
    macros.update(PrefLearned='%.3f' % ((1 - tw) * (1 - ps)), PrefPopShare='%.3f' % ((1 - tw) * ps), PrefTaste='%.2f' % tw,
                  PrefNewTest='%.2f' % tab['chosen mix']['test HR@10'], PrefOldTest='%.2f' % tab['previous mix (taste 0.5, no popularity)']['test HR@10'],
                  PrefPopTest='%.2f' % tab['popularity alone']['test HR@10'], PrefNewVal=f3(tab['chosen mix']['validation HR@10']),
                  PrefPopVal=f3(tab['popularity alone']['validation HR@10']), PrefSimVal=f3(tab['similarity to the named recipes alone']['validation HR@10']),
                  PrefLearnedVal=f3(tab['learned P(choose) x P(like) alone']['validation HR@10']),
                  PrefDiffOld=ci('chosen minus previous, test'), PrefDiffPop=ci('chosen minus popularity, test'),
                  PrefDiffPopVal=ci3('chosen minus popularity, validation'),
                  PrefNVal='{:,}'.format(pt['n_val']).replace(',', '{,}'))
else:
    write('dev_llm_rank.tex', [r'\emph{(taste test: running)}'])
# ---- the choice model: ranking objective and the whole catalog (src/exp_choice_rank.py) ---------------------------
cr = load('exp_choice_rank.json')
if cr:
    val = {r['model']: r for r in cr['validation']}
    tests = ['available', 'available-popular', 'all-recipes', 'average']
    lines = [r'\begin{tabular}{lccccc}', r'\toprule',
             r'model & honest & popularity-matched & all recipes & average & validation average \\', r'\midrule']
    for r in cr['test']:
        name = r['model']
        label = {'classifier (the robust choice model)': 'the robust choice model (classifier)',
                 'ranker, rank:pairwise': 'ranker, pairwise loss', 'ranker, rank:ndcg': 'ranker, NDCG loss'}.get(name, name)
        lines.append(r'%s & %s & %s \\' % (label, ' & '.join(f3(r[t]) for t in tests), f3(val[name]['average']) if name in val else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_choice_rank.tex', lines)
    fc = cr['full_catalog']
    lines = [r'\begin{tabular}{lccccc}', r'\toprule',
             r'ranking every recipe & HR@10 & HR@100 & HR@1000 & median rank & median percentile \\', r'\midrule']
    for name, m in fc.items():
        label = {'classifier (the robust choice model)': 'the robust choice model (classifier)', 'ranker, rank:ndcg': 'ranker, NDCG loss',
                 'ranker, rank:pairwise': 'ranker, pairwise loss'}.get(name, name)
        lines.append(r'%s & %s & %s & %s & %s & %.1f\%% \\' % (label, f3(m['HR@10']), f3(m['HR@100']), f3(m['HR@1000']),
                                                              '{:,.0f}'.format(m['median rank']).replace(',', '{,}'), m['median percentile']))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_full_catalog.tex', lines)
    d = cr['ranker_minus_classifier']
    clf = fc['classifier (the robust choice model)']
    pop = fc['popularity so far']
    macros.update(RankDiff='%+.3f [%+.3f, %+.3f]' % (d['mean'], d['low'], d['high']),
                  RankBest={'ranker, rank:pairwise': 'pairwise', 'ranker, rank:ndcg': 'NDCG'}[cr['best_ranker']],
                  FullN=str(cr['full_catalog_n']), FullCand='{:,.0f}'.format(cr['full_catalog_median_candidates']).replace(',', '{,}'),
                  FullClfTen=f3(clf['HR@10']), FullClfHundred=f3(clf['HR@100']), FullClfThousand=f3(clf['HR@1000']),
                  FullPopTen=f3(pop['HR@10']), FullPopHundred=f3(pop['HR@100']), FullPopThousand=f3(pop['HR@1000']),
                  FullClfPct='%.1f' % clf['median percentile'], FullPopPct='%.1f' % pop['median percentile'],
                  FullClfRank='{:,.0f}'.format(clf['median rank']).replace(',', '{,}'),
                  FullClfTenN='%d' % round(clf['HR@10'] * cr['full_catalog_n']), FullPopTenN='%d' % round(pop['HR@10'] * cr['full_catalog_n']),
                  RankNdcgTest=f3({r['model']: r for r in cr['test']}['ranker, rank:ndcg']['average']),
                  RankClfTest=f3({r['model']: r for r in cr['test']}['classifier (the robust choice model)']['average']))
else:
    write('dev_choice_rank.tex', [r'\emph{(ranking objective: running)}'])
    write('dev_full_catalog.tex', [r'\emph{(whole-catalog test: running)}'])

pb = load('dev_patch_bundle.json')
if pb:
    macros.update(DictStrings='{:,}'.format(pb['dictionary strings']).replace(',', '{,}'),
                  DroppedUses='{:,}'.format(pb['dropped uses']).replace(',', '{,}'),
                  DroppedPct='%.1f' % (100 * pb['recipes with a dropped string'] / pb['recipes']))

# ---- improving XGBoost (src/exp_xgb.py) ---------------------------------------------------------------------------
xg = load('exp_xgb.json')
if xg and 'V3x5' in xg['rows']:
    R = xg['rows']
    order = [('V0', "Milestone~2's XGBoost"), ('V1c', 'popularity from a pool without targets'),
             ('V1', 'settings tuned on validation users'), ('V2', '+ 18 features from the same information, tuned'),
             ('V2x5', '\\quad averaged over 5 seeds (the notebook)'), ('V3x5', '+ every earlier rating (5 seeds)')]
    lines = [r'\begin{tabular}{>{\raggedright}p{5.4cm}ccccc}', r'\toprule',
             r'XGBoost & ROC~AUC & per-user & disliked AP & macro F1 & ROC~AUC $-$ M2 \\', r'\midrule']
    for key, label in order:
        r = R[key]
        d = r.get('vs_V0')
        lines.append('%s & %s & %s & %s & %s & %s \\\\' % (label, f3(r['test_auc']), f3(r['test_user_auc']), f3(r['test_ap_disliked']),
                                                       f3(r['test_macro_f1']), '%+.3f %s' % (d['pooled'], iv(d['pooled_ci'])) if d else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_xgb.tex', lines)
    v2, v5, v3 = R['V2'], R['V2x5'], R['V3x5']
    leak = load('exp_xgb_leak.json')
    macros.update(XgbNewAUC=f3(v5['test_auc']), XgbNewUser=f3(v5['test_user_auc']), XgbOldAUC=f3(R['V0']['test_auc']),
                  XgbOldUser=f3(R['V0']['test_user_auc']), XgbNewDiff='%+.3f' % v5['vs_V0']['pooled'], XgbNewDiffCI=iv(v5['vs_V0']['pooled_ci']),
                  XgbNewUserDiff='%+.3f' % v5['vs_V0']['per_user'], XgbNewUserDiffCI=iv(v5['vs_V0']['per_user_ci']),
                  XgbTunedDiff='%+.3f' % R['V1']['vs_V0']['pooled'], XgbCleanDiff='%+.3f' % R['V1c']['vs_V0']['pooled'],
                  XgbRollAUC=f3(v3['test_auc']), XgbRollUser=f3(v3['test_user_auc']),
                  XgbLeakVal=f3(leak['val_auc']) if leak else RUN, XgbLeakTest=f3(leak['test_auc']) if leak else RUN,
                  XgbNewF=f3(v5['test_macro_f1']), XgbOldF=f3(R['V0']['test_macro_f1']),
                  XgbPopUser=f3(xg['popularity']['test_user_auc']) if 'popularity' in xg else RUN)
else:
    write('dev_xgb.tex', [r'\emph{(XGBoost: running)}'])

# ---- validation on other datasets and a later period (src/exp_validate.py, src/exp_later.py) ------------------------
va, la = load('exp_validate.json'), load('exp_later.json')
if va and la and all(k in va for k in ['Food.com', 'Allrecipes', 'MovieLens-1M']):
    lines = [r'\begin{tabular}{>{\raggedright}p{4.2cm}ccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{like model} & \multicolumn{2}{c}{+ new features} & \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'test set & ROC~AUC & per-user & ROC~AUC & per-user & ROC~AUC difference \\', r'\midrule']
    for name in ['Food.com', 'Allrecipes', 'MovieLens-1M']:
        r = va[name]
        lines.append('%s (%s ratings) & %s & %s & %s & %s & %+.3f %s \\\\' % (
            name, '{:,}'.format(r['test_targets']).replace(',', '{,}'), f3(r['base']['pooled_auc']), f3(r['base']['per_user_auc']),
            f3(r['new']['pooled_auc']), f3(r['new']['per_user_auc']), r['diff_pooled'], iv(r['diff_pooled_ci'])))
    lines.append(r'\midrule')
    for group, lab in [('all', 'Food.com users, rated 2019--2022'), ('test users', '\\quad test users only')]:
        g = la[group]
        lines.append('%s (%s ratings) & %s & %s & %s & %s & %s \\\\' % (
            lab, '{:,}'.format(g['n']).replace(',', '{,}'), f3(g['XGBoost (Milestone 2)']['pooled_auc']), '--',
            f3(g['XGBoost, improved']['pooled_auc']), '--',
            '%+.3f %s' % (la['diff_pooled'], iv(la['diff_pooled_ci'])) if group == 'all' else ''))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_validate.tex', lines)
    macros.update(ValFcDiff='%+.3f' % va['Food.com']['diff_pooled'], ValArDiff='%+.3f' % va['Allrecipes']['diff_pooled'],
                  ValMlDiff='%+.3f' % va['MovieLens-1M']['diff_pooled'], ValFcDiffCI=iv(va['Food.com']['diff_pooled_ci']),
                  ValArDiffCI=iv(va['Allrecipes']['diff_pooled_ci']), ValMlDiffCI=iv(va['MovieLens-1M']['diff_pooled_ci']),
                  ValArUserDiff='%+.3f' % va['Allrecipes']['diff_per_user'], ValFcUserDiff='%+.3f' % va['Food.com']['diff_per_user'],
                  ValMlUserDiff='%+.3f' % va['MovieLens-1M']['diff_per_user'],
                  LaterN='{:,}'.format(la['n']).replace(',', '{,}'), LaterUsers='{:,}'.format(la['users']).replace(',', '{,}'),
                  LaterDis='%.0f' % (100 * la['disliked_share']), LaterDiff='%+.3f' % la['diff_pooled'], LaterDiffCI=iv(la['diff_pooled_ci']),
                  LaterOld=f3(la['all']['XGBoost (Milestone 2)']['pooled_auc']), LaterNew=f3(la['all']['XGBoost, improved']['pooled_auc']),
                  LaterPop=f3(la['all']['popularity']['pooled_auc']),
                  LaterOldUser=f3(la['all']['XGBoost (Milestone 2)']['per_user_auc']), LaterNewUser=f3(la['all']['XGBoost, improved']['per_user_auc']),
                  LaterPopUser=f3(la['all']['popularity']['per_user_auc']))
else:
    write('dev_validate.tex', [r'\emph{(validation on other datasets: running)}'])

# ---- examples of success and failure (src/exp_examples.py), the recommender and the app with the improvements -------
ex = load('exp_examples.json')
if ex:
    lines = [r'\begin{tabular}{>{\raggedright}p{5.2cm}ccc}', r'\toprule',
             r"recipe (stars given) & user's first 10: mean, spread, last 3 & recipe's mean stars & $P(\text{like})$: M2 $\to$ improved \\",
             r'\midrule']
    for kind in ['success: disliked, moved down', 'success: liked, moved up', 'failure: disliked, moved up', 'failure: liked, moved down']:
        rows = [r for r in ex['xgb'] if r['kind'] == kind][:2]
        lines.append(r'\multicolumn{4}{l}{\emph{%s}} \\' % kind.replace('success: ', 'Success: ').replace('failure: ', 'Failure: '))
        for r in rows:
            lines.append(r'%s (%d) & %.1f, %.1f, %.1f & %.2f & %.2f $\to$ %.2f \\' % (
                r['recipe'].replace('&', r'\&'), r['stars'], r['user_mean_first10'], r['user_std_first10'], r['user_last3'],
                r['recipe_mean_stars'], r['p_like_m2'], r['p_like_new']))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_xgb_examples.tex', lines)
    macros.update(ExDisDown='%.0f' % (100 * ex['share_dislikes_moved_down']), ExLikeUp='%.0f' % (100 * ex['share_likes_moved_up']),
                  RuleMissN=str(len(ex['rule_misses'])))
rx = load('exp_rec_xgb.json')
if rx:
    S_ = {(r['term'], r['label']): r for r in rx['summary']}
    w = rx['liked_above_disliked']
    macros.update(RecXgbWinNone='%.1f' % (100 * w['no preference term']), RecXgbWinOld='%.1f' % (100 * w['XGBoost (Milestone 2)']),
                  RecXgbWinNew='%.1f' % (100 * w['XGBoost, improved']), RecXgbWinDiff='%+.1f' % (100 * rx['win_diff']),
                  RecXgbWinCI='[%+.1f, %+.1f]' % tuple(100 * np.array(rx['win_diff_ci'])),
                  RecXgbDisRankOld='%.1f' % S_[('XGBoost (Milestone 2)', 'disliked')]['median_rank'],
                  RecXgbDisRankNew='%.1f' % S_[('XGBoost, improved', 'disliked')]['median_rank'],
                  RecXgbDisTopOld='%.0f' % (100 * S_[('XGBoost (Milestone 2)', 'disliked')]['top5']),
                  RecXgbDisTopNew='%.0f' % (100 * S_[('XGBoost, improved', 'disliked')]['top5']),
                  RecXgbLikeTopOld='%.0f' % (100 * S_[('XGBoost (Milestone 2)', 'liked')]['top5']),
                  RecXgbLikeTopNew='%.0f' % (100 * S_[('XGBoost, improved', 'liked')]['top5']),
                  RecXgbUsers=str(rx['users_with_both']))
al = load('exp_app_like.json')
if al:
    macros.update(AppLikeOld=f3(al['like_model']['base']['pooled_auc']), AppLikeNew=f3(al['like_model']['new']['pooled_auc']),
                  AppLikeOldUser=f3(al['like_model']['base']['per_user_auc']), AppLikeNewUser=f3(al['like_model']['new']['per_user_auc']),
                  AppTasteOld=f3(al['validation']['app']), AppTasteNew=f3(al['validation']['app_new_like_model']),
                  AppTasteDiff='%+.3f' % al['validation']['diff'], AppTasteCI=iv(al['validation']['diff_ci']),
                  AppTasteTestOld=f3(al['test']['app']), AppTasteTestNew=f3(al['test']['app_new_like_model']))

# ---- FoodOn diet rules (src/exp_foodon.py) --------------------------------------------------------------------------
fo = load('exp_foodon.json')
if fo and 'audit' in fo:
    A = fo['audit']
    names = [('meat', 'meat or fish'), ('dairy', 'dairy'), ('egg', 'egg'), ('honey', 'honey'), ('gluten', 'gluten'), ('nut', 'nuts')]
    lines = [r'\begin{tabular}{lcccccc}', r'\toprule',
             r' & \multicolumn{3}{c}{100 random recipes: \% correct} & \multicolumn{3}{c}{100 where they disagree: \% correct} \\',
             r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}', r'group & word lists & FoodOn & either & word lists & FoodOn & either \\', r'\midrule']
    for g, label in names:
        a, b = A['random'][g], A['disagree'][g]
        lines.append('%s & %s \\\\' % (label, ' & '.join('%.0f' % (100 * x[m]['correct']) for x in (a, b) for m in ('rules', 'foodon', 'either'))))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_foodon.tex', lines)
    st, cp = fo['stats'], fo['comparison']
    macros.update(FoodOnUses='%.0f' % (100 * st['original_matched_uses']), FoodOnStrings='%.0f' % (100 * st['original_matched']),
                  FoodOnGluten='%.0f' % (100 * cp['gluten']['foodon']), RulesGluten='%.0f' % (100 * cp['gluten']['rules']),
                  FoodOnEgg='%.0f' % (100 * cp['egg']['foodon']), RulesEgg='%.0f' % (100 * cp['egg']['rules']),
                  FoodOnEggAcc='%.0f' % (100 * A['random']['egg']['foodon']['correct']),
                  FoodOnGlutenAcc='%.0f' % (100 * A['random']['gluten']['foodon']['correct']),
                  RulesMinAcc='%.0f' % (100 * min(A['random'][g]['rules']['correct'] for g, _ in names)))
else:
    write('dev_foodon.tex', [r'\emph{(FoodOn: running)}'])

# ---- nutrition flags (src/exp_nutrition.py) -------------------------------------------------------------------------
nu = load('exp_nutrition.json')
if nu:
    macros.update(NutrFlagPct='%.1f' % nu['flagged_pct'], NutrFlagN='{:,}'.format(nu['flagged']).replace(',', '{,}'),
                  NutrUnknownFlag='%.0f' % nu['servings_unknown_flagged_pct'], NutrUnknownOther='%.0f' % nu['servings_unknown_others_pct'],
                  NutrProtBefore='{:,}'.format(nu['protein60_feasible_before']).replace(',', '{,}'),
                  NutrProtFlagged='%d' % nu['protein60_flagged_before'],
                  NutrProtPct='%.0f' % (100 * nu['protein60_flagged_before'] / nu['protein60_feasible_before']))

# ---- which recipes to ask about (src/exp_elicit.py) ------------------------------------------------------------------
el = load('exp_elicit.json')
if el and 'test' in el:
    strat = ['random', 'most popular', 'popular and divisive (log pop x entropy)', 'most divisive (entropy)', 'every named recipe (up to 10)']
    labels = ['random', 'most popular', 'popular and divisive \\cite{rashid2002getting}', 'most divisive', 'all named recipes (up to 10)']
    get = lambda split, k, s: {(r['k'], r['strategy']): r['HR@10'] for r in el[split]}[(k, s)]
    lines = [r'\begin{tabular}{lcccc}', r'\toprule', r' & \multicolumn{2}{c}{keep 3} & \multicolumn{2}{c}{keep 5} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'recipes kept & validation & test & validation & test \\', r'\midrule']
    for s, lab in zip(strat, labels):
        lines.append('%s & %s \\\\' % (lab, ' & '.join(f3(get(sp, k, s)) for k in (3, 5) for sp in ('validation', 'test'))))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_elicit.tex', lines)
else:
    write('dev_elicit.tex', [r'\emph{(elicitation: running)}'])

# ---- context (src/exp_context.py) -------------------------------------------------------------------------------------
cx = load('exp_context.json')
if cx:
    cats = cx['describe']['like rate by category (test ratings, 8 largest)']
    macros.update(CtxDiff='%+.3f' % cx['diff'], CtxDiffCI=iv(cx['diff_ci']), CtxUser=f3(cx['v2_context']['test_user_auc']),
                  CtxCatLo='%.3f' % min(v['mean'] for v in cats.values()), CtxCatHi='%.3f' % max(v['mean'] for v in cats.values()),
                  CtxInSeason='%.3f' % cx['describe']['seasonal recipes, in season'],
                  CtxOutSeason='%.3f' % cx['describe']['seasonal recipes, out of season'],
                  CtxDayLo='%.3f' % min(cx['describe']['like rate by weekday'].values()),
                  CtxDayHi='%.3f' % max(cx['describe']['like rate by weekday'].values()))

# ---- the preference term on feasible sets, and weighting the two models (src/exp_pref_feasible.py) ----------------------
pf = load('exp_pref_feasible.json')
if pf and 'random 99' in pf:
    lines = [r'\begin{tabular}{>{\raggedright}p{6.3cm}cccc}', r'\toprule',
             r' & \multicolumn{2}{c}{feasible recipes} & \multicolumn{2}{c}{99 random recipes} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}', r'preference term (HR@10) & validation & test & validation & test \\', r'\midrule']
    bf, br = pf['feasible']['best'], pf['random 99']['best']
    rows_r = {r['term']: r for r in pf['random 99']['table']}
    same = {'current app mix (a 0.5, taste 0.05, popularity 0.1)': "the app's mix (taste 0.05, popularity 0.1)",
            'popularity alone': 'popularity alone', 'similarity alone': 'similarity to the named recipes alone',
            'P(choose) alone': '$P(\\text{choose})$ alone', 'P(like) alone': '$P(\\text{like})$ alone'}
    for r in pf['feasible']['table']:
        t = r['term']
        if t.startswith('best plain product'):
            lab, rr = 'best on feasible validation sets (taste %.2f, popularity %.1f)' % (pf['feasible']['best_product']['taste_weight'],
                                                                                         pf['feasible']['best_product']['popularity_share']), None
        elif t.startswith('best overall'):
            lab, rr = '\\quad with $P(\\text{choose})^{%.1f}\\,P(\\text{like})^{%.1f}$' % (bf['a'], 1 - bf['a']), None
        else:
            lab, rr = same[t], rows_r[t]
        lines.append('%s & %s & %s & %s & %s \\\\' % (lab, f3(r['val HR@10']), f3(r['test HR@10']),
                                                     f3(rr['val HR@10']) if rr else '--', f3(rr['test HR@10']) if rr else '--'))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_pref_feasible.tex', lines)
    cv, tab = pf['feasible']['cv'], {r['term'].split(' (')[0].split(' here')[0]: r for r in pf['feasible']['table']}
    cur = tab['current app mix']
    macros.update(FeasCand='%d' % pf['feasible']['median_candidates'], FeasBestA='%.1f' % bf['a'], FeasBestTw='%.2f' % bf['taste_weight'],
                  FeasBestPs='%.1f' % bf['popularity_share'], RandBestA='%.1f' % br['a'],
                  FeasCurVal=f3(cur['val HR@10']), FeasCurTest=f3(cur['test HR@10']),
                  FeasCvNew=f3(cv['chosen']), FeasCvCur=f3(cv['current']), FeasCvDiff='%+.3f' % cv['diff'], FeasCvCI=iv(cv['diff_ci']),
                  FeasTestDiff='%+.3f' % cv['test_diff'], FeasTestCI=iv(cv['test_diff_ci']),
                  FeasPopVal=f3(tab['popularity alone']['val HR@10']), FeasPopTest=f3(tab['popularity alone']['test HR@10']))
else:
    write('dev_pref_feasible.tex', [r'\emph{(feasible-set tuning: running)}'])

# ---- the choice model: recent negatives, seeds, a later period (src/exp_choice_c1.py) ----------------------------------
c1 = load('exp_choice_c1.json')
if c1 and 'full_catalog' in c1:
    T = {r['model']: r for r in c1['negatives']['test']}
    FC = c1['full_catalog']
    names = ['robust classifier (as in the notebook)', '+ recent-popular negatives', 'popularity so far', 'popularity, last 30 days']
    labs = ['robust classifier (the notebook)', '+ 3 negatives popular in the last 30 days', 'popularity so far', 'popularity in the last 30 days']
    lines = [r'\begin{tabular}{>{\raggedright}p{4.6cm}ccccc}', r'\toprule',
             r' & \multicolumn{2}{c}{HR@10 against 99} & \multicolumn{3}{c}{whole catalog} \\',
             r'\cmidrule(lr){2-3}\cmidrule(lr){4-6}', r'model & usual 3 tests & recent-popular & HR@10 & HR@100 & median pct. \\', r'\midrule']
    for n, lab in zip(names, labs):
        t, f = T[n], FC[n]
        lines.append('%s & %s & %s & %s & %s & %.1f\\%% \\\\' % (lab, f3(t['average of the usual three']), f3(t['recent-popular']),
                                                             f3(f['HR@10']), f3(f['HR@100']), f['median percentile']))
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_choice_c1.tex', lines)
    sd = np.std([s['average of the usual three'] for s in c1['seeds']], ddof=1)
    LP = {r['model']: r for r in c1['later_period']['after_cut']}
    macros.update(ChoiceFullN=str(c1['full_catalog_n']), ChoiceSeedSD='%.4f' % sd,
                  ChoiceSeedLo=f3(min(s['average of the usual three'] for s in c1['seeds'])),
                  ChoiceSeedHi=f3(max(s['average of the usual three'] for s in c1['seeds'])),
                  ChoiceLateAll=f3(LP['trained on every year (as in the notebook)']['average of the usual three']),
                  ChoiceLateEarly=f3(LP['trained before 2009 only']['average of the usual three']),
                  ChoiceLatePop=f3(LP['popularity so far']['average of the usual three']),
                  ChoiceLateN='{:,}'.format(c1['later_period']['test_choices_after']).replace(',', '{,}'),
                  ChoiceRecentGain='%+.3f' % (T['+ recent-popular negatives']['recent-popular'] - T['robust classifier (as in the notebook)']['recent-popular']),
                  ChoiceUsualGain='%+.3f' % (T['+ recent-popular negatives']['average of the usual three'] - T['robust classifier (as in the notebook)']['average of the usual three']),
                  ChoiceFullClf=f3(FC[names[0]]['HR@10']), ChoiceFullRec=f3(FC[names[1]]['HR@10']), ChoiceFullPop=f3(FC[names[2]]['HR@10']),
                  ChoiceFullClfPct='%.1f' % FC[names[0]]['median percentile'], ChoiceFullRecPct='%.1f' % FC[names[1]]['median percentile'])
    better_top = FC[names[1]]['HR@10'] > FC[names[0]]['HR@10'] + 0.01
    macros['ChoiceSummary'] = (
        'negatives popular in the last 30 days %s the whole-catalog top 10 (HR@10 %s against %s) and cost %s on the usual tests, '
        'so the notebook keeps its negatives; three seeds agree within %s, and a model trained before 2009 still scores %s '
        'on later choices (popularity %s).' % ('improve' if better_top else 'do not improve', f3(FC[names[1]]['HR@10']),
                                              f3(FC[names[0]]['HR@10']), '%.3f' % abs(T[names[1]]['average of the usual three'] - T[names[0]]['average of the usual three']),
                                              '%.3f' % (max(s['average of the usual three'] for s in c1['seeds']) - min(s['average of the usual three'] for s in c1['seeds'])),
                                              f3(LP['trained before 2009 only']['average of the usual three']), f3(LP['popularity so far']['average of the usual three'])))
else:
    write('dev_choice_c1.tex', [r'\emph{(choice model, C1: running)}'])

# ---- real requests from Reddit (reddit_eval.py), the gamed feasible-set test (exp_feasible_rank.py), and the check
#      of the new weights on people with a history (exp_weights_check.py)
rd, fr, wc = load('reddit_eval.json'), load('exp_feasible_rank.json'), load('exp_weights_check.json')
cnt = lambda n: '{:,}'.format(int(n)).replace(',', '{,}')
pm = lambda v: '%+.2f [%+.2f, %+.2f]' % tuple(v)
if rd:
    T = rd['test']
    key = lambda label, prefix: next(k for k in T[label]['terms'] if k.startswith(prefix))
    ROWS = [('random order', 'random'), ('popularity only', 'popularity only'), ('kitchen use only', 'pantry use only'),
            ("the app's previous weights", 'app score'), ('dish model only', 'dish model only'),
            ('app + dish model', 'app + dish model'), ('learned ranker (LightGBM)', 'learned ranker'),
            ('weights learned on validation posts (now the app\'s)', 'app, weights learned')]
    labels = [('hit', 'any dish'), ('hit_consensus', 'suggested in 2+ comments'), ('hit_specific', 'dish of 2+ words')]
    lines = [r'\begin{tabular}{lccc}', r'\toprule',
             ' & '.join(['DishHit@10 on %d test posts' % T['hit']['requests']] + [name for _, name in labels]) + r' \\', r'\midrule']
    for name, prefix in ROWS:
        vals = []
        for lab, _ in labels:
            v = T[lab]['terms'][key(lab, prefix)]['DishHit@10']
            vals.append(('\\textbf{%s}' % f3(v)) if prefix == 'app, weights learned' else f3(v))
        lines.append(' & '.join([name] + vals) + r' \\')
    lines += [r'\midrule', ' & '.join(['chance (share of a post\'s feasible recipes that match)'] +
                                      [f3(T[lab]['chance']) for lab, _ in labels]) + r' \\', r'\bottomrule', r'\end{tabular}']
    write('dev_reddit.tex', lines)
    wl = rd['weights_learned']
    gl = lambda lab, prefix: T[lab]['terms'][key(lab, prefix)]
    macros.update(RedditPosts=cnt(rd['n_posts']), RedditReq=cnt(rd['n_requests']), RedditTest=str(T['hit']['requests']),
                  RedditTrain=cnt(rd['n_scored']['train']), RedditDishes=str(rd['dish_models']),
                  RedditSpecN=str(T['hit_specific']['requests']), RedditConsN=str(T['hit_consensus']['requests']),
                  RedditAppAny=f3(gl('hit', 'app score')['DishHit@10']), RedditNewAny=f3(gl('hit', 'app, weights learned')['DishHit@10']),
                  RedditNewAnyCI=pm(gl('hit', 'app, weights learned')['vs app']),
                  RedditAppCons=f3(gl('hit_consensus', 'app score')['DishHit@10']), RedditNewCons=f3(gl('hit_consensus', 'app, weights learned')['DishHit@10']),
                  RedditNewConsCI=pm(gl('hit_consensus', 'app, weights learned')['vs app']),
                  RedditAppSpec=f3(gl('hit_specific', 'app score')['DishHit@10']), RedditNewSpec=f3(gl('hit_specific', 'app, weights learned')['DishHit@10']),
                  RedditNewSpecCI=pm(gl('hit_specific', 'app, weights learned')['vs app']),
                  RedditKitchenSpec=f3(gl('hit_specific', 'pantry use only')['DishHit@10']), RedditRandAny=f3(gl('hit', 'random')['DishHit@10']),
                  RedditDishSpec=f3(gl('hit_specific', 'dish model only')['DishHit@10']), RedditRankAny=f3(gl('hit', 'learned ranker')['DishHit@10']),
                  RedditWPref='%g' % wl[0], RedditWPantry='%g' % wl[1], RedditWCost='%g' % wl[2], RedditWDish='%g' % wl[4])
else:
    write('dev_reddit.tex', [r'\emph{(Reddit test: running)}'])
if fr:
    F = fr['test']['terms']
    macros.update(FRArtHR=f3(F['construction features only']['HR@10']), FRAppHR=f3(F['app mix']['HR@10']),
                  FRPopHR=f3(F['popularity']['HR@10']), FRHR=f3(F['FR (feasible-set ranker)']['HR@10']),
                  FRReq=cnt(fr['n_requests']['test']), FRTrain=cnt(fr['n_requests']['train']))
if wc:
    Hh = wc['history']
    kc = next(k for k in Hh if k.startswith('current'))
    kn = next(k for k in Hh if k.startswith('learned on Reddit'))
    k0 = next(k for k in Hh if k.startswith('no preference'))
    macros.update(WcUsers=str(wc['n_users']), WcCur=f3(Hh[kc]['liked above disliked']), WcNew=f3(Hh[kn]['liked above disliked']),
                  WcNewCI=pm(Hh[kn]['vs current']), WcNone=f3(Hh[k0]['liked above disliked']))
for k in ['RedditPosts', 'RedditReq', 'RedditTest', 'RedditTrain', 'RedditDishes', 'RedditSpecN', 'RedditConsN', 'RedditAppAny',
          'RedditNewAny', 'RedditNewAnyCI', 'RedditAppCons', 'RedditNewCons', 'RedditNewConsCI', 'RedditAppSpec', 'RedditNewSpec',
          'RedditNewSpecCI', 'RedditKitchenSpec', 'RedditRandAny', 'RedditDishSpec', 'RedditRankAny', 'RedditWPref', 'RedditWPantry',
          'RedditWCost', 'RedditWDish', 'FRArtHR', 'FRAppHR', 'FRPopHR', 'FRHR', 'FRReq', 'FRTrain', 'WcUsers', 'WcCur', 'WcNew',
          'WcNewCI', 'WcNone']:
    macros.setdefault(k, r'\emph{[running]}')

# ---- per-user ROC AUC: content risk (exp_risk.py), the generosity-corrected score (exp_risk_centred.py), and where the
#      headroom is (exp_headroom.py)
rk, rc, hr = load('exp_risk.json'), load('exp_risk_centred.json'), load('exp_headroom.json')
pci = lambda d: '%+.3f %s' % (d['per_user'], iv(d['per_user_ci']))
if rk and rc and 'test' in rk and 'test' in rc:
    cv, te = rk['cv']['per_user'], rk['test']
    rows = [('the improved model (18 features)', cv['base'], te['per_user']['base'], te['pooled']['base']),
            ('+ content risk', cv['base_risk'], te['per_user']['base_risk'], te['pooled']['base_risk']),
            ('+ 47 per-user features (other users\' reviews, complaints, item-item CF, matrix factorization, '
             'sentence embeddings)', cv['all'], te['per_user']['all'], te['pooled']['all']),
            ('\\textbf{+ 47 features + content risk}', cv['all_risk'], te['per_user']['all_risk'], te['pooled']['all_risk']),
            ('\\quad + the generosity-corrected score', rc['cv']['per_user']['all_risk_cen'], rc['test']['per_user']['all_risk_cen'],
             rc['test']['pooled']['all_risk_cen'])]
    lines = [r'\begin{tabular}{>{\raggedright}p{6.6cm}ccc}', r'\toprule',
             r'XGBoost & per-user, CV & per-user, test & ROC~AUC, test \\', r'\midrule']
    lines += ['%s & %s & %s & %s \\\\' % (a, f3(b), f3(c), f3(d)) for a, b, c, d in rows]
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_risk.tex', lines)
    B = rk['test_rows_by_pool_count']
    n_all = sum(v['rows'] for v in B.values())
    macros.update(RiskOof=f3(rk['content_model']['oof_rating_auc']), RiskM=str(rk['content_model']['m_content']),
                  RiskColdPct='%.0f' % (100 * (B['0']['rows'] + B['1-4']['rows']) / n_all),
                  RiskZeroAuc=f3(B['0']['auc_content_post']), RiskFewAuc=f3(B['1-4']['auc_content_post']),
                  RiskFewGlobal=f3(B['1-4']['auc_global_post']), RiskCvUsers=cnt(rk['cv']['n_users_both']),
                  RiskCvDiff='%+.3f %s' % (rk['cv']['diffs']['base_risk - base']['diff'], iv(rk['cv']['diffs']['base_risk - base']['ci'])),
                  RiskCvAllDiff='%+.3f %s' % (rk['cv']['diffs']['all_risk - all']['diff'], iv(rk['cv']['diffs']['all_risk - all']['ci'])),
                  RiskTestDiff=pci(te['diffs']['base_risk - base']), RiskTestAllDiff=pci(te['diffs']['all_risk - all']),
                  RiskBestUser=f3(te['per_user']['all_risk']), RiskNbUser=f3(te['notebook_per_user']),
                  RiskBestVsNb=pci(te['diffs']['all_risk - notebook']),
                  RiskBestPooledVsNb='%+.3f %s' % (te['diffs']['all_risk - notebook']['pooled'], iv(te['diffs']['all_risk - notebook']['pooled_ci'])),
                  CenSingle=f3(rc['single_feature_train']['cen_post']), CenSingleOld=f3(rc['single_feature_train']['risk_post']),
                  CenCvDiff='%+.3f %s' % (rc['cv']['diffs']['all_risk_cen - all_risk']['diff'], iv(rc['cv']['diffs']['all_risk_cen - all_risk']['ci'])),
                  CenTestDiff=pci(rc['test']['diffs']['all_risk_cen - all_risk']))
else:
    write('dev_risk.tex', [r'\emph{(content risk: running)}'])
if hr:
    cm = hr['communities']
    macros.update(HrUsers=cnt(hr['users']), HrHonestLike=f3(hr['honest']['like rate']), HrHonestCen=f3(hr['honest']['rater-centred mean']),
                  HrOracleLike=f3(hr['oracle']['like rate']), HrOracleCen=f3(hr['oracle']['rater-centred mean']),
                  HrCommLo=f3(min(cm.values())), HrCommHi=f3(max(cm.values())), HrDiff=f3(hr['difficulty']['index']),
                  HrDiffMin=f3(hr['difficulty']['log minutes']), HrSkillLo=f3(min(hr['difficulty_by_skill'].values())),
                  HrSkillHi=f3(max(hr['difficulty_by_skill'].values())), HrStretch=f3(hr['stretch']['per_user']))

# ---- the dish model: every dish phrase in a name, and a shared embedding model (exp_dish_embed.py)
de = load('exp_dish_embed.json')
if de and 'test' in de:
    T = de['test']
    rows = [('one model per dish, longest phrase in the name (the app before)', 'old'),
            ('\\textbf{one model per dish, every phrase in the name (the app now)}', 'old_allsub'),
            ('shared embedding model, Food.com pseudo-requests only', 'fc'),
            ('shared embedding model, Reddit training posts only', 'reddit'),
            ('shared embedding model, both', 'both')]
    labs = [('hit', 'any dish'), ('hit_consensus', '2+ comments'), ('hit_specific', '2+ words')]
    lines = [r'\begin{tabular}{>{\raggedright}p{6.4cm}cccc}', r'\toprule',
             r'dish part of the score & any dish & 2+ comments & 2+ words & 2+ words, $-$ the app now \\', r'\midrule']
    for name, k in rows:
        vals = [f3(T[lab][k]['DishHit10']) for lab, _ in labs]
        d = T['hit_specific'][k]['vs_old_allsub']
        lines.append(' & '.join([name] + vals + ['--' if k == 'old_allsub' else '%+.3f [%+.3f, %+.3f]' % tuple(d)]) + r' \\')
    lines += [r'\bottomrule', r'\end{tabular}']
    write('dev_dish.tex', lines)
    rs = de['recall']
    macros.update(DishSpecOld=f3(T['hit_specific']['old']['DishHit10']), DishSpecNew=f3(T['hit_specific']['old_allsub']['DishHit10']),
                  DishSpecNewCI='%+.3f [%+.3f, %+.3f]' % tuple(T['hit_specific']['old_allsub']['vs_old']),
                  DishAnyOld=f3(T['hit']['old']['DishHit10']), DishAnyNew=f3(T['hit']['old_allsub']['DishHit10']),
                  DishConsOld=f3(T['hit_consensus']['old']['DishHit10']), DishConsNew=f3(T['hit_consensus']['old_allsub']['DishHit10']),
                  DishFcSpec=f3(T['hit_specific']['fc']['DishHit10']), DishBothSpec=f3(T['hit_specific']['both']['DishHit10']),
                  DishFcRecipes=cnt(de['fc_recipes']), DishVocab=str(de['n_dishes']), DishOldN=str(de['old_dishes_with_model']),
                  DishRecallOld=f3(rs['old']['recall10']), DishRecallBoth=f3(rs['both']['recall10']),
                  DishRareN=str(rs['both']['n_rare']), DishRareBoth=f3(rs['both']['recall10_dishes_without_old_model']),
                  DishValOld=f3(de['val']['old']), DishValNew=f3(de['val']['old_allsub']), DishValReddit=f3(de['val']['reddit']),
                  DishCeBase='%.2f' % de['base_val_ce'],
                  DishCeReddit='%.2f' % np.mean([v['best_val_ce'] for k, v in de['train_info'].items() if k.startswith('reddit')]),
                  DishCeBoth='%.2f' % np.mean([v['best_val_ce'] for k, v in de['train_info'].items() if k.startswith('both')]))
else:
    write('dev_dish.tex', [r'\emph{(dish model: running)}'])

# ---- the LLM recipe critic (exp_llm_critic.py)
lc = load('exp_llm_critic.json')
if lc and 'auc' in lc:
    A, D = lc['auc'], lc['diffs']
    macros.update(CriticModel=lc['model'].replace('_', r'\_'), CriticN=str(lc['n']), CriticRatings=cnt(lc['ratings']),
                  CriticAuc=f3(A['LLM critic']), CriticContentAuc=f3(A['content model']), CriticBothAuc=f3(A['both']),
                  CriticDiff='%+.3f [%+.3f, %+.3f]' % tuple(D['LLM critic - content model']),
                  CriticBothDiff='%+.3f [%+.3f, %+.3f]' % tuple(D['both - content model']),
                  CriticRho='%.2f' % lc['spearman_llm_content'],
                  CriticProblems=', '.join('``%s\'\'' % p for p in list(lc['top_problems'])[:5]))
    qty = re.compile(r'quantit|measur|amount|proportion|ratio')
    for suf, key in (('', 'CriticQtyPct'), ('_v2', 'CriticTwoQtyPct')):
        fn = os.path.join(RES, 'dev_work', 'llm_critic', 'answers%s.jsonl' % suf)
        if os.path.exists(fn):
            ans = [json.loads(l) for l in open(fn, encoding='utf-8')]
            ans = [a for a in ans if 'p' in a and a.get('model') == lc['model']]
            if len(ans) >= lc['n']:
                macros[key] = '%.0f' % (100 * np.mean([any(qty.search(p.lower()) for p in a.get('problems', [])) for a in ans]))
lc2 = load('exp_llm_critic_v2.json')
if lc2 and 'auc' in lc2:
    A2, D2 = lc2['auc'], lc2['diffs']
    macros.update(CriticTwoAuc=f3(A2['LLM critic']), CriticTwoBothAuc=f3(A2['both']),
                  CriticTwoDiff='%+.3f [%+.3f, %+.3f]' % tuple(D2['LLM critic - content model']),
                  CriticTwoBothDiff='%+.3f [%+.3f, %+.3f]' % tuple(D2['both - content model']),
                  CriticTwoRho='%.2f' % lc2['spearman_llm_content'],
                  CriticTwoProblems=', '.join('``%s\'\'' % p for p in list(lc2['top_problems'])[:4]))

for k in ['AddSvd', 'AddTopics', 'AddSeq', 'AddAll', 'AddAllCI', 'SeqAlone', 'SeqPop', 'SeqCutoff', 'SeqCover', 'StarRmse',
          'StarRmseMean', 'StarRmseAll', 'StarAuc', 'StarAucUser', 'ClfAuc', 'ClfAucUser', 'FivePct', 'FourPct',
          'ChoiceFullN', 'ChoiceSeedSD', 'ChoiceSeedLo', 'ChoiceSeedHi', 'ChoiceLateAll', 'ChoiceLateEarly', 'ChoiceLatePop',
          'ChoiceLateN', 'ChoiceRecentGain', 'ChoiceUsualGain', 'ChoiceSummary', 'ChoiceFullClf', 'ChoiceFullRec',
          'ChoiceFullPop', 'ChoiceFullClfPct', 'ChoiceFullRecPct',
          'RiskOof', 'RiskM', 'RiskColdPct', 'RiskZeroAuc', 'RiskFewAuc', 'RiskFewGlobal', 'RiskCvUsers', 'RiskCvDiff',
          'RiskCvAllDiff', 'RiskTestDiff', 'RiskTestAllDiff', 'RiskBestUser', 'RiskNbUser', 'RiskBestVsNb', 'RiskBestPooledVsNb',
          'CenSingle', 'CenSingleOld', 'CenCvDiff', 'CenTestDiff', 'HrUsers', 'HrHonestLike', 'HrHonestCen', 'HrOracleLike',
          'HrOracleCen', 'HrCommLo', 'HrCommHi', 'HrDiff', 'HrDiffMin', 'HrSkillLo', 'HrSkillHi', 'HrStretch',
          'DishSpecOld', 'DishSpecNew', 'DishSpecNewCI', 'DishAnyOld', 'DishAnyNew', 'DishConsOld', 'DishConsNew', 'DishFcSpec',
          'DishBothSpec', 'DishFcRecipes', 'DishVocab', 'DishOldN', 'DishRecallOld', 'DishRecallBoth', 'DishRareN', 'DishRareBoth',
          'DishValOld', 'DishValNew', 'DishValReddit', 'DishCeBase', 'DishCeReddit', 'DishCeBoth', 'CriticModel', 'CriticN', 'CriticRatings', 'CriticAuc', 'CriticContentAuc',
          'CriticBothAuc', 'CriticDiff', 'CriticBothDiff', 'CriticRho', 'CriticProblems', 'CriticQtyPct', 'CriticTwoQtyPct',
          'CriticTwoAuc', 'CriticTwoBothAuc', 'CriticTwoDiff', 'CriticTwoBothDiff', 'CriticTwoRho', 'CriticTwoProblems']:
    macros.setdefault(k, r'\emph{[running]}')
write('dev_numbers.tex', [r'\providecommand{\%s}{}\renewcommand{\%s}{%s}' % (k, k, v) for k, v in macros.items()])
print('written: generated/dev_*.tex (%d macros)' % len(macros))
