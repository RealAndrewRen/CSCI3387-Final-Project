# Group B final project: constraint-aware recipe recommendation

> This repository holds the notebook behind the Colab link, the code, the data files and the experiment results. The report, the AI chats, the slides and the saved app (`report.pdf`, `report_source/`, `notes/ai_chats/`, `notes/presentation/`, `app/`) are only in the submitted zip.

- **Colab notebook (one Run all):** https://colab.research.google.com/github/RealAndrewRen/CSCI3387-Final-Project/blob/main/notebook.ipynb
- **Repository with the notebook, code and data links:** https://github.com/RealAndrewRen/CSCI3387-Final-Project
- **Report:** `report.pdf` at the root of the submission zip.

The project predicts whether a person will like a Food.com recipe from their first ten ratings, and recommends recipes
that meet hard limits (time, budget, diet, pantry) while ranking high on predicted liking. The report explains every
part; this folder holds everything behind it.

## Running it

**The notebook.** Open the Colab link, choose *Runtime → Change runtime type → T4 GPU*, then *Runtime → Run all*. It
downloads all data and the pretrained model itself and needs no sign-in, keys or uploads. A full run takes about
two to three hours on a T4 (an estimate; our own run took 58 minutes on a faster laptop GPU). The first part (data, baselines B1-B4,
M1-M4, the model comparison and the quantity-aware evaluator) ends about an hour into the run. `notebook.ipynb` in this
folder is the same notebook with the outputs of our own complete run, made from empty caches before submitting, so it
shows what Run all produces. The evaluator at scale (the cells after the three-recipe evaluator) was added after that
run and run again inside the same notebook (581 seconds, including loading the data). Peak memory was 8.5 GB, within
the 12.7 GB of a free Colab session.

**The app.** `python app/recipe_app_bundle/recipe_app.py` starts the recipe app (Gradio) in the browser with the models
the notebook trained. It needs Python 3.10 or later with numpy, pandas, scipy, scikit-learn, xgboost, joblib and gradio
(we used gradio 6.32, xgboost 3.4, scikit-learn 1.9, pandas 3.1, numpy 2.5).

**The experiments.** The scripts in `code/src/exp_*.py` produced the report's experiment tables. They were run from the
project folder with the same packages plus PyTorch and transformers, and each one's docstring says what it tests and
which result file it writes; the result files are in `notes/experiment_results/`. The larger-language-model runs
(Qwen3 1.7B; `exp_bigllm.py`, with the prompts built by `exp_bigllm_export.py`, `ext_build.py` and `ext_choice.py`, and
the report tables by `score_bigllm.py`) ran on a laptop GPU with 8 GB and also need peft (and bitsandbytes for the
4-bit models); their results are in `notes/experiment_results/bigllm/`, and the datasets they use are at the end of
`data_links.txt`.

**The report.** `report_source/report.tex` is the report as one LaTeX file; it compiles with pdflatex (run it three
times) with `figures/` next to it.

## What is where

```
project_folder/
  notebook.ipynb          copy of the Colab notebook, with the outputs of a complete run
  data_links.txt          direct download links for every dataset and the pretrained model
  code/
    FILES.md              one line on every code file
    src/                  notebook sections (*_cells.py), the app (recipe_app.py), the experiments (exp_*.py), helpers
    build_notebook.py     assembles our sections into a notebook; src/merge_notebook.py adds the team's cells
    report_scripts/       turn the results into the report's tables and numbers
    b6_claude_single_prompt/   baseline B6: what Claude Code built on its own from one prompt
    team_notebooks/       the team's Milestone 2 and Milestone 3 notebooks
  data/                   the small data files we made (evaluator requests, audit labels, parsed Reddit requests)
  notes/
    ai_chats/             the complete Claude Code chats of the project
    experiment_results/   the result file of every experiment
    presentation/         the video's slides and speaking script
  report_source/          the report's LaTeX source and figures
  app/recipe_app_bundle/  the saved app with its trained models
```

## Who wrote what, and the use of AI

| Part | Where | Written by |
|---|---|---|
| Data loading, the shared split and features; M2 XGBoost | first notebook sections; `code/team_notebooks/` | the team (Milestone 2 code; M2 by Armand Koochekzadeh), with Colab Gemini for data-cleaning bug fixes |
| Baselines B1-B4, M1 logistic regression and the comparison of all models | notebook sections *Baseline Models*, *M1 - Logistic Regression* and *Model Evaluation and Comparison* | Rou Jing Chan, with ChatGPT for checking dependencies and style |
| M3 neural network (the Milestone 3 network) | notebook section *M3 - Neural Network* | Ethan Soroko |
| The quantity-aware evaluator, the three-recipe pilot and the evaluator on 17,200 recipes with parsed units | notebook section *Quantity-Aware Evaluator* | Armand Koochekzadeh, with ChatGPT for developing and troubleshooting; Claude was the comparison system in the pilot |
| Free-text search (report Section 3.3.12) | Ethan Soroko's own search and labeling notebooks; they are separate from `notebook.ipynb` and not in this folder | Ethan Soroko; Claude generated the two labeling notebooks and drafted the report section; Qwen2.5-7B-Instruct wrote the training queries and the relevance labels as part of the method |
| M4, the improved M3, the improved XGBoost and content risk, the recommender and its evaluation, the further experiments, choice prediction, the app, the Reddit test, baselines B5 and B6, the evaluator on 1,000 requests, the larger-language-model experiments (Qwen3), the merged notebook and this package | notebook sections *M4* and *M3, Improved* and every section after *Quantity-Aware Evaluator*; everything in `code/src/`, `code/build_notebook.py`, `code/report_scripts/` | Claude Code (Anthropic, Opus 5.5) at Andrew Ren's direction: he chose what to build and test and checked the results, and Claude Code wrote the code (the improved M3 rewrites Ethan Soroko's network). Each of these files says so at its top. |
| Baseline B6 | `code/b6_claude_single_prompt/` | Claude Code on its own, from the single prompt in `PROMPT.md`; nobody edited it |

The complete Claude Code chats (every prompt and every reply, with tool output left out) are in `notes/ai_chats/`; its
README lists the sessions and what was removed (anything shaped like an API key, e-mail addresses, the home-folder
path). The report's Appendix B lists every use of AI by every member, with the shared chat links that exist. Large language models were also part of some
methods being tested, not assistants: Gemini and Claude in baseline B5, Claude in the evaluator comparison, Gemini as
the recipe critic and as the teacher of M4's explanations.
