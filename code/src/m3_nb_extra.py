# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# Notebook-only M3 cells (merge_notebook.py puts the first two before m3_cells.py's code and the last two after it).
# exp_m3.py runs only m3_cells.py, so it is not affected by the settings chosen here.

# %% [markdown]
# We tested twelve versions of these settings (`src/exp_m3.py`) and chose the one with the best validation ROC AUC:
# recipe popularity and rating habits as inputs, dropout 0.3, AdamW with weight decay 0.05 and learning rate 0.0003,
# and early stopping with patience 10 (at most 60 epochs). The notebook trains that version.
# Setting `m3_settings = {}` instead reproduces the Milestone 3 model.

# %%
m3_settings = dict(popularity=True, habits=True, dropout=0.3, weight_decay=0.05, learning_rate=3e-4,
                   num_epochs=60, patience=10)

# %% [markdown]
# Training and validation loss by epoch. With these settings the two losses fall together for the first epochs, and
# the dotted line marks the epoch whose weights are kept.

# %%
import matplotlib.pyplot as plt

epochs = [c["epoch"] for c in m3_curve]
best_epoch = epochs[int(np.argmax([c["val_auc"] for c in m3_curve]))]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].plot(epochs, [c["train_loss"] for c in m3_curve], color="0.2", lw=2, label="training")
ax[0].plot(epochs, [c["val_loss"] for c in m3_curve], color="0.45", lw=2, ls="--", label="validation")
ax[0].set_ylabel("log loss")
ax[0].legend(frameon=False)
ax[1].plot(epochs, [c["val_auc"] for c in m3_curve], color="0.2", lw=2, marker="o", ms=4)
ax[1].set_ylabel("validation ROC AUC")
for a in ax:
    a.axvline(best_epoch, color="0.5", ls=":", lw=1.5)
    a.set_xlabel("epoch")
    a.xaxis.get_major_locator().set_params(integer=True)
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout()
plt.show()
