# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
"""Figures for the video slides (read by make_slides.ps1 through slides_spec.json): one real test user's ratings, the
two per-user AUC comparisons and XGBoost's gain shares. Gray shades plus marker shape, never color alone.
usage: python slides_figs.py   (writes report/slides/figures/*.png)"""
import os, re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, 'report', 'slides', 'figures')
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({'font.family': 'Calibri', 'font.size': 14, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#808080', 'xtick.color': '#404040', 'ytick.color': '#1F1F1F'})
INK, MID, LIGHT = '#1F1F1F', '#8A8A8A', '#BDBDBD'


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, facecolor='white')
    plt.close(fig)
    print('wrote', name)


def user_strip():
    """User 6 of the test set (the same person as the M4 prompt slide): 10 history stars, then the later ratings."""
    d = pd.read_parquet(os.path.join(ROOT, 'results', 'dev_work', 'bigllm', 'data.parquet'))
    g = d[(d.split == 'test') & (d.u == 6)].sort_values('test_row')
    hist = re.findall(r'^- .*: (\d) stars?$', g.iloc[0].q_num, re.M)
    tgt = g.y.tolist()
    fig, ax = plt.subplots(figsize=(12.1, 2.15))
    ax.set_xlim(0, 12.1); ax.set_ylim(0, 2.15); ax.axis('off')
    w, gap, x0, y = 0.52, 0.1, 0.05, 0.85
    for i, s in enumerate(hist):
        x = x0 + i * (w + gap)
        ax.add_patch(plt.Rectangle((x, y), w, w, fc='white', ec=INK, lw=1))
        ax.text(x + w / 2, y + w / 2, s + '★', ha='center', va='center', fontsize=14, color=INK,
                family=['Calibri', 'Segoe UI Symbol'])
    hx1 = x0 + 10 * (w + gap) - gap
    sx = hx1 + 0.55
    for i, liked in enumerate(tgt):
        x = sx + i * (w + gap)
        ax.add_patch(plt.Rectangle((x, y), w, w, fc=INK if liked else '#D9D9D9', ec=INK, lw=1))
        ax.text(x + w / 2, y + w / 2, '4–5' if liked else '1–3', ha='center', va='center', fontsize=12,
                color='white' if liked else INK)
    tx1 = sx + len(tgt) * (w + gap) - gap
    ax.plot([hx1 + 0.275] * 2, [0.55, 1.65], color=MID, lw=1, ls=(0, (4, 3)))
    for a, b, txt in [(x0, hx1, 'first 10 ratings: the history the model sees'),
                      (sx, tx1, 'later ratings: what it predicts (liked = 4–5 stars)')]:
        ax.plot([a, a, b, b], [0.68, 0.6, 0.6, 0.68], color=MID, lw=1)
        ax.text((a + b) / 2, 0.42, txt, ha='center', va='top', fontsize=14, color=INK)
    ax.text(x0, 1.62, 'One test user\'s ratings', fontsize=14, color='#5F6368', va='bottom')
    fig.subplots_adjust(0, 0, 1, 1)
    save(fig, 'slide_user.png')


STYLE = {'base': dict(marker='s', mfc='white', mec=INK, ms=9, label='baseline'),
         'ours': dict(marker='o', mfc=INK, mec=INK, ms=9, label='our models'),
         'best': dict(marker='o', mfc=INK, mec=INK, ms=13, label='our best model'),
         'ai': dict(marker='^', mfc=MID, mec=MID, ms=10, label='other LLMs, AI assistant')}


def dot_plot(rows, name, size, xmax=0.70, legend_keys=('base', 'ours', 'best', 'ai')):
    fig, ax = plt.subplots(figsize=size)
    n = len(rows)
    for i, (lab, v, k) in enumerate(rows):
        yy = n - 1 - i
        ax.plot([0.45, v], [yy, yy], color='#E2E2E2', lw=1, zorder=1)
        ax.plot([v], [yy], ls='none', zorder=3, **{a: b for a, b in STYLE[k].items() if a != 'label'})
        ax.text(v + 0.006, yy, '%.3f' % v, va='center', fontsize=13, color=INK,
                fontweight='bold' if k == 'best' else 'normal')
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1])
    for t, r in zip(ax.get_yticklabels(), rows[::-1]):
        if r[2] == 'best':
            t.set_fontweight('bold')
    ax.axvline(0.5, color=MID, lw=1, ls=(0, (4, 3)), zorder=0)
    ax.text(0.503, -0.55, 'chance', fontsize=12, color='#5F6368', va='bottom')
    ax.set_xlim(0.45, xmax); ax.set_ylim(-0.6, n - 0.4)
    ax.set_xlabel('per-user ROC AUC', color='#404040')
    ax.tick_params(axis='y', length=0)
    ax.spines['left'].set_visible(False)
    hs = [Line2D([], [], ls='none', **STYLE[k]) for k in legend_keys]
    fig.legend(handles=hs, loc='upper right', bbox_to_anchor=(0.995, 0.995), ncol=len(hs), frameon=False, fontsize=12,
               handletextpad=0.2, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, name)


def gain_bars():
    rows = [('user\'s mean rating', 0.33), ('recipe popularity', 0.20), ('low ratings in history', 0.14)]
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    for i, (lab, v) in enumerate(rows):
        ax.barh(len(rows) - 1 - i, v, height=0.55, color='#4A4A4A')
        ax.text(v + 0.006, len(rows) - 1 - i, '%d%%' % round(v * 100), va='center', fontsize=14, color=INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.set_xlim(0, 0.4); ax.set_xticks([0, 0.1, 0.2, 0.3, 0.4]); ax.set_xticklabels(['0', '10%', '20%', '30%', '40%'])
    ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
    ax.set_title('Share of XGBoost\'s total gain, top three features', fontsize=14, loc='left', color=INK)
    fig.tight_layout()
    save(fig, 'slide_gain.png')


if __name__ == '__main__':
    user_strip()
    # per-user AUC on the full test set (1,947 users); values as in the report (score_main / fb_numbers macros)
    dot_plot([('B3: user\'s mean rating', 0.500, 'base'), ('M3: neural network, Milestone 3', 0.562, 'ours'),
              ('B2: recipe popularity', 0.625, 'base'), ('M1: logistic regression', 0.633, 'ours'),
              ('M2: XGBoost', 0.637, 'ours'), ('M3, improved', 0.644, 'ours'),
              ('XGBoost, improved + content risk', 0.668, 'best'), ('B6: Claude Code, one prompt', 0.673, 'ai'),
              ('average of our best and B6', 0.679, 'ours')], 'slide_results.png', (8.3, 5.0))
    # per-user AUC on M4's 600 test users
    dot_plot([('Gemini, M4\'s prompt', 0.496, 'ai'), ('M4: nanochat', 0.516, 'ours'), ('Claude, M4\'s prompt', 0.557, 'ai'),
              ('Gemini + numbers', 0.584, 'ai'), ('Claude + numbers', 0.614, 'ai'), ('M4 + numbers', 0.623, 'ours'),
              ('M2: XGBoost', 0.625, 'ours'), ('our best model', 0.660, 'best'), ('B6: Claude Code, one prompt', 0.674, 'ai')],
             'slide_llm.png', (8.3, 5.0), legend_keys=('ours', 'best', 'ai'))
    # per-user AUC on the same 600 users: Qwen3 1.7B fine-tuned like M4 (score_bigllm.py / bigllm_numbers macros)
    dot_plot([('M4: nanochat + numbers', 0.623, 'ours'), ('M2: XGBoost', 0.625, 'ours'),
              ('Qwen3 + ratings + purchases, diaries', 0.630, 'ours'), ('Qwen3, Food.com only', 0.633, 'ours'),
              ('Qwen3 + Amazon, Yelp, Allrecipes', 0.655, 'ours'), ('our best model', 0.660, 'best')],
             'slide_bigllm.png', (8.3, 4.3), xmax=0.69, legend_keys=('ours', 'best'))
    gain_bars()
