# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Figure: M3 training and validation loss, and validation ROC AUC, by epoch (from results/exp_m3.json).
Left: the Milestone 3 network trained 60 epochs with no early stopping. Right: the model chosen on validation users. Gray levels, dash styles and direct labels only, no color.
Writes report/team_report/rebuild/figures/fig_m3_curves.png."""
import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
res = json.load(open(os.path.join(ROOT, 'results', 'exp_m3.json')))
best = max(res, key=lambda n: res[n]['test']['best validation ROC AUC'])
panels = [('longer', 'Milestone 3 network, 60 epochs, no early stopping'),
          (best, 'Chosen model: + popularity and habits, regularized')]
INK, MUTED, GRID = '#1a1a1a', '#6b6b6b', '#e3e3e3'

fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex='col', gridspec_kw=dict(height_ratios=[1.25, 1]))
for col, (name, title) in enumerate(panels):
    curve = res[name]['curve']
    ep = [c['epoch'] for c in curve]
    best = max(curve, key=lambda c: c['val_auc'])['epoch']
    top, bot = axes[0, col], axes[1, col]
    top.plot(ep, [c['train_loss'] for c in curve], color=INK, lw=2, label='training loss')
    top.plot(ep, [c['val_loss'] for c in curve], color=MUTED, lw=2, ls='--', label='validation loss')
    top.text(ep[-1], curve[-1]['train_loss'], ' training', va='center', ha='left', fontsize=9, color=INK)
    top.text(ep[-1], curve[-1]['val_loss'], ' validation', va='center', ha='left', fontsize=9, color=INK)
    top.set_title(title, fontsize=10, color=INK, loc='left')
    bot.plot(ep, [c['val_auc'] for c in curve], color=INK, lw=2, marker='o', ms=3.5)
    bot.text(ep[-1], curve[-1]['val_auc'], ' validation\n ROC AUC', va='center', ha='left', fontsize=9, color=INK)
    for ax in (top, bot):
        ax.axvline(best, color=MUTED, lw=1, ls=':')
        ax.grid(axis='y', color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        for s in ('left', 'bottom'):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=INK, labelsize=9)
        ax.set_xlim(0.5, ep[-1] * 1.22 + 1)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    top.text(best, top.get_ylim()[1], ' best validation AUC\n (weights kept)', va='top', ha='left', fontsize=8,
             color=MUTED)
    bot.set_xlabel('epoch', fontsize=9, color=INK)
    if col == 0:
        top.set_ylabel('binary cross-entropy', fontsize=9, color=INK)
        bot.set_ylabel('ROC AUC', fontsize=9, color=INK)
    top.legend(frameon=False, fontsize=8.5, loc='center right', bbox_to_anchor=(1.0, 0.62))
fig.tight_layout()
out = os.path.join(ROOT, 'report', 'team_report', 'rebuild', 'figures', 'fig_m3_curves.png')
fig.savefig(out, dpi=200)
print('wrote', out)
