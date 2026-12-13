# Code files

Every file below except the team notebooks was written by Claude Code at Andrew Ren's direction (see the note at the top of each file). `src/*_cells.py` are the notebook sections, split into cells by `# %%` lines; `build_notebook.py` and `src/merge_notebook.py` assemble them with the team's cells into `notebook.ipynb`. The `exp_*.py` scripts are the experiments behind the report's tables; each writes a result file that is in `notes/experiment_results/`.

| file | what it does |
|---|---|
| `src/app_cells.py` | Recommendations for a New Person, and an App (Andrew) |
| `src/bench_m4.py` | training step timing |
| `src/build_submission.py` | Assemble the final submission in the layout the professor asked for: |
| `src/choice_cells.py` | Predicting Choice: Which Recipe Will a Person Cook Next? (Andrew) |
| `src/choice_lab.py` | A choice model: which recipe will a person choose to cook next? |
| `src/claude_ablation.py` | B6 ablation: the single-prompt Claude model (claude_single_prompt/) without the features built from the user's own |
| `src/count_unrated.py` |  |
| `src/data_cells.py` | How much data is needed, and why a binary label? (Andrew; Milestone 2 feedback) |
| `src/dev_app.py` | SUPERSEDED by dev_bundle.py (the app now lives in recipe_app.py); kept for reference, no longer runs as is. |
| `src/dev_bundle.py` | Dev only: check the saved app (recipe_app.py + bundle) against the notebook's previous app code, test that ratings |
| `src/dev_dbg.py` |  |
| `src/dev_env.py` | Dev-only harness: run the Milestone 2 notebook cells (shared preprocessing + |
| `src/dev_learning.py` | Dev only: does the app learn the right weights from ratings? Two simulated groups of people rate the app's top 6 |
| `src/dev_new.py` | Dev test of the new sections (limits, choice, app) on top of the earlier ones (skips M4 training) |
| `src/dev_new_cells.py` | Check the notebook cells added after the Milestone 2 feedback before the 2-hour rebuild (development script): |
| `src/dev_patch_bundle.py` | Dev: add Food.com's ingredient dictionary, readable ingredient names and the original ingredient strings that the |
| `src/dev_picky.py` | Dev test of the picky-users / MovieLens cell of limits_cells.py |
| `src/dev_pref.py` | Dev run of the recommender + preference sections (no M4 training): checks the new cells and times them |
| `src/dev_rec.py` |  |
| `src/dev_risk_dish_cells.py` | Check the 2026-12-03 notebook changes before the rebuild (development script; writes nothing into the notebook): |
| `src/dev_shot.py` | SUPERSEDED by dev_bundle.py (the app now lives in recipe_app.py); kept for reference, no longer runs as is. |
| `src/exp_app_like.py` | Can the XGBoost improvements help the app's recommendations? The app's like model (more_cells.py: pref_lab's like |
| `src/exp_bigllm.py` | Bigger language model, same task as M4. Fine-tunes an open model (Qwen3 1.7B / 4B / 8B) with LoRA on M4's exact |
| `src/exp_bigllm_export.py` | Export M4's exact examples as plain question text, so larger open models can be fine-tuned on the same data |
| `src/exp_blend_b6.py` | Does averaging our best like model (XGBoost, all features + content risk) with B6 (Claude Code's own model, |
| `src/exp_budget_fix.py` | Dev experiment (improving the evaluator's budget result). 8% of our recommended recipes failed the evaluator's |
| `src/exp_cf.py` | Collaborative signal: among other users who liked (or disliked) the recipes in my first 10 ratings and also |
| `src/exp_choice.py` | Dev test of choice_lab on Food.com (+ HUMMUS interactions), then Allrecipes: run time, memory and results. |
| `src/exp_choice_c1.py` | Task C1 for the choice model (the robust classifier of the choice section, same context, features and tests): |
| `src/exp_choice_rank.py` | Dev experiment (improving the choice model): a ranking objective, and a test against the whole catalog. |
| `src/exp_context.py` | Task C4 (does the setting change what people expect?), within Food.com since we have no restaurant data. Context |
| `src/exp_data.py` | Idea 3 (light users as training examples) and extra scraped interactions (HUMMUS), same test users and targets |
| `src/exp_dish_embed.py` | A dish model that generalizes across dishes, tested on real requests (Reddit posts; see reddit_eval.py). |
| `src/exp_distill.py` | Learning using privileged information: the review a user wrote after the meal, distilled into the pre-meal model. |
| `src/exp_elicit.py` | Task C3 (which recipes should the app ask a new person about?), offline, after Rashid et al. (2002): of the up to 10 |
| `src/exp_embed.py` | Pretrained sentence embeddings of each recipe (name + description + tags) as taste features for the cook model |
| `src/exp_examples.py` | Success and failure examples for the report's improvement tasks: |
| `src/exp_feasible_rank.py` | A new preference term for the recommender: learn to rank WITHIN feasible sets, where the app is used. |
| `src/exp_foodon.py` | Task B1: diet rules from the FoodOn food ontology (Dooley et al. 2018), next to the recommender's word lists. |
| `src/exp_headroom.py` | Where is the headroom for per-user ROC AUC? Single-score per-user ROC AUC on TRAINING users with both a like and a |
| `src/exp_implicit.py` | Can our personalization features tell which recipes a user CHOSE to cook (their hidden later recipes) from |
| `src/exp_implicit2.py` | Train XGBoost to predict "chosen to cook" (hidden later recipe) vs popularity-matched unrated recipes. |
| `src/exp_kitchen_rank.py` | The recommender, learned and tested on requests that do NOT give the answer away (follows exp_feasible_rank.py). |
| `src/exp_later.py` | A later test period from another crawl: HUMMUS (Bolz et al. 2023) holds star ratings from 2019-2022, after our |
| `src/exp_learning_curve.py` | Dev experiment (Milestone 2 feedback): how much data do we need, and why a binary label? |
| `src/exp_llm_baseline.py` | Dev experiment (Milestone 2 feedback): "Task X", an evaluator for constraint-aware recommendations, and Claude |
| `src/exp_llm_critic.py` | Go/no-go pilot: can an LLM that reads a recipe the way a cook would predict how often it disappoints, better than the |
| `src/exp_llm_rate.py` | Milestone 3 feedback: can a large language model, asked directly, predict a person's ratings in M4's set-up? |
| `src/exp_m3.py` | Milestone 3 feedback on M3 (the curves showed overfitting): train longer, regularize, shrink the model, and add the |
| `src/exp_m4.py` | Dev experiments with M4 (same fine-tuning set-up, seeds and test users as the notebook; only what is listed changes): |
| `src/exp_m4_choice.py` | Dev experiment (task A6): M4 retrained on the choice target ("would this user choose to cook this recipe?") |
| `src/exp_m4_rationales.py` | Teacher explanations for M4 with reasoning (Milestone 3 feedback: "require the model to explain its justification"). |
| `src/exp_m4_reason.py` | M4 with reasoning (Milestone 3 feedback: "if you require the model to explain its justification in the output, |
| `src/exp_matched_rank.py` | The feasible-set ranker of exp_feasible_rank.py on MATCHED candidate sets, so the request construction gives nothing away. |
| `src/exp_more.py` | Four more ideas on Food.com (history = first 10 ratings, no review features for speed) |
| `src/exp_nutrition.py` | Task B3: implausible nutrition. Food.com divides a recipe's nutrition by its servings; where the author gave none, |
| `src/exp_peruser.py` | Per-user ROC AUC, step 2: which methods rank one person's recipes better? Same rows, split, validation users and |
| `src/exp_peruser_cv.py` | Per-user ROC AUC, step 3: the methods of exp_peruser.py compared by 5-fold cross-validation over all training users |
| `src/exp_peruser_feats.py` | Per-user ROC AUC, step 1: new feature groups for every Milestone 2 row (train rows, then test rows, as exp_xgb.py). |
| `src/exp_peruser_final.py` | Per-user ROC AUC, step 4: the main methods of exp_peruser_cv.py refit on EVERY training user (as the notebook does), |
| `src/exp_picky.py` | Dev test: (1) does the like model do better for users who give more low ratings ("picky" users), and does a |
| `src/exp_pref_feasible.py` | Task C1 (two parts) for the app's preference term: |
| `src/exp_pref_term.py` | Dev experiment (improving the app's preference term). In the evaluator's taste test the app's preference term put |
| `src/exp_prompt.py` | Dev experiment (task A2): does M4 close the gap to XGBoost when the prompt also states XGBoost's three strongest |
| `src/exp_push.py` | Push the numbers: liked-vs-disliked (pooled and per-user ROC AUC) and cook HR@10, Food.com. |
| `src/exp_push2.py` | Second push, ROLLING setting (before each target the model knows all of the user's earlier ratings and the date). |
| `src/exp_push3.py` | Second push, ROLLING setting (before each target the model knows all of the user's earlier ratings and the date). |
| `src/exp_ranker.py` | Does a within-user ranking objective improve per-user AUC? Same features, same splits as Armand's XGBoost. |
| `src/exp_rec_xgb.py` | Does the improved XGBoost make better recipe recommendations? The recommender's ground-truth test (rec_eval_cells.py: |
| `src/exp_risk.py` | A new method for per-user ROC AUC: a recipe's risk of disappointing, learned from its content, used as the prior for |
| `src/exp_risk_centred.py` | Per-user ROC AUC: a generosity-corrected version of exp_risk.py's empirical-Bayes recipe score. |
| `src/exp_risk_headroom.py` | How much better can the content risk prior of exp_risk.py get? Recipe level only (no user model): out-of-fold over |
| `src/exp_seq.py` | Dev experiment (tasks C1/E1): three additions to the choice model, each fitted only on data from BEFORE a cutoff |
| `src/exp_taster.py` | A 'taster' that reads reviews without stars and rates them, to create more labeled data. |
| `src/exp_validate.py` | Do the improved-XGBoost features hold up on other datasets? External validation of src/exp_xgb.py on Food.com, |
| `src/exp_weights_check.py` | Before the app takes the weights learned on Reddit requests (reddit_eval.py): do they hurt people WITH a history? |
| `src/exp_xgb.py` | Can XGBoost (our best liked-vs-disliked model) be improved? Same rows, split and validation users as Milestone 2. |
| `src/export_chat_log.py` | Export the Claude Code chats used for this project (Milestones 2 and 3) as readable Markdown, for the professor's |
| `src/ext_build.py` | The Food.com liked-vs-disliked task, rebuilt on another rating dataset (Yelp restaurants or Amazon grocery). |
| `src/ext_choice.py` | Extra fine-tuning examples from choice data (no star ratings): Instacart orders or MyFitnessPal food diaries. |
| `src/fig_m3_curves.py` | Figure: M3 training and validation loss, and validation ROC AUC, by epoch (from results/exp_m3.json). |
| `src/foodon_lib.py` | FoodOn (Dooley et al. 2018) as {class id: (label, synonyms, named parents)}, parsed from foodon.owl. |
| `src/inspect_allrecipes.py` |  |
| `src/keep_awake.py` | Keep Windows awake (system and screen) until the stop file exists or max_hours pass; nothing in the power |
| `src/limits_cells.py` | What Limits Performance (Andrew) |
| `src/m3_cells.py` | M3 - Neural Network |
| `src/m3_nb_extra.py` | Notebook-only M3 cells (merge_notebook.py puts the first two before m3_cells.py's code and the last two after it). |
| `src/m4_cells.py` | M4: Fine-Tuned nanochat Language Model (Andrew) |
| `src/m4_reason_examples.py` | Table of explanations M4 wrote at test time (exp_m4_reason.py): the first two liked and the first two disliked test |
| `src/make_claude_task.py` | Data folder for the single-prompt Claude baseline (Milestone 3 feedback): the shared split as plain CSV files, test |
| `src/make_slides.ps1` | Builds the video slide deck from slides_spec.json with PowerPoint (COM), and saves it as .pptx and .pdf. |
| `src/merge_notebook.py` | Builds GroupB_Milestone3_merged.ipynb from the team's final notebook and Andrew's current cells. |
| `src/more_cells.py` | More Data and Other Ideas (Andrew) |
| `src/nb_intro.md` | markdown text of the notebook's first cell (how to run) |
| `src/oracle_bound.py` | How high could pooled ROC AUC go with perfect knowledge of each test user's dislike rate? (a leaky upper bound) |
| `src/pref_cells.py` | Improving the Preference Term (Andrew) |
| `src/pref_data.py` | Dataset adapters for pref_lab: Food.com (from the Milestone 2 variables) and Allrecipes (Gao et al.). |
| `src/pref_lab.py` | Preference experiments shared by both datasets (Food.com, Allrecipes). |
| `src/probe_fp16.py` |  |
| `src/probe_nan.py` |  |
| `src/probe_nanochat.py` | largest MLP pre-activation, which relu^2 squares (fp16 overflow check) |
| `src/rec_cells.py` | Constraint-Aware Recommender (Andrew) |
| `src/rec_eval_cells.py` | Toy-problem scenarios |
| `src/recipe_app.py` | What should I cook? The recipe app. Run: python recipe_app_bundle/recipe_app.py |
| `src/reddit_data.py` | Reddit "what can I make with ..." requests (2,364 posts, 2019-2024), parsed by src/reddit_eval.py: split, date, the |
| `src/reddit_eval.py` | The recommender on REAL requests: Reddit posts asking what to make with the ingredients someone has (reddit_fetch.py). |
| `src/reddit_fetch.py` | Real "what can I make with ..." requests from Reddit, through the Arctic Shift archive API (no Reddit login). |
| `src/refresh_reddit_cell.py` | Re-run only the notebook's Reddit test cell (after its kitchen-only tie-break was fixed) against the app bundle that |
| `src/run_allrecipes.py` |  |
| `src/run_bigllm_queue.sh` | Bigger-LLM runs (exp_bigllm.py), one after another. Each run resumes if restarted. |
| `src/run_bigllm_queue2.sh` | Bigger-LLM queue, reordered (replaces run_bigllm_queue.sh): Food.com size ladder, the other datasets, Food.com with |
| `src/run_bigllm_queue3.sh` | Bigger-LLM queue, version 3 (replaces run_bigllm_queue2.sh): every usable dataset. |
| `src/run_bigllm_queue4.sh` | Bigger-LLM queue, version 4 (replaces run_bigllm_queue3.sh): every usable dataset. |
| `src/run_bigllm_queue5.sh` | Bigger-LLM queue, version 5 (replaces run_bigllm_queue4.sh): same runs minus the second-seed repeats, which a helper runs elsewhere (share/bigllm_seeds). |
| `src/run_bigllm_queue6.sh` | Bigger-LLM queue, version 6 (replaces run_bigllm_queue5.sh): the second-seed repeats are back (the helper could not run them). |
| `src/run_bigllm_queue7.sh` | Bigger-LLM queue, version 7 (replaces run_bigllm_queue6.sh): report due tonight, so only the running |
| `src/run_bigllm_queue8.sh` | Bigger-LLM queue, version 8 (replaces run_bigllm_queue7.sh), for the report due at midnight on 12/13: |
| `src/run_final.py` | Final check before submission: run GroupB_Milestone3_merged.ipynb top to bottom the way Colab would (an empty |
| `src/run_foodcom.py` |  |
| `src/run_nb_sections.py` | Executes the notebook sections added after the Milestone 3 feedback, each after a setup cell that recreates the |
| `src/run_queue.sh` | Remaining experiments, one GPU job at a time, then the notebook rebuild. Paused on 2026-11-23 (laptop low on |
| `src/run_queue_a1.sh` | Task A1: stage 1 on RecipeNLG (smoke test first, then the full run). Logs in results/. |
| `src/run_queue_dec3.sh` | Rebuild of 2026-12-03: content risk in the XGBoost section (the recommender uses it) and the dish-matching fix in |
| `src/run_queue_final.sh` | After the Milestone 2 feedback runs: test the new notebook cells, rebuild the notebook with them, and refresh the |
| `src/run_queue_final2.sh` | Second rebuild (2026-11-30 evening): the improved XGBoost in its own section and in the recommender, and the word-list |
| `src/run_queue_more.sh` | Milestone 2 feedback experiments (2026-11-23). Waits until run_queue_rest.sh has finished (its "end rebuild" line in |
| `src/run_queue_rest.sh` | REMAINING experiments + notebook rebuild (paused 2026-11-23). Restart from project_milestone3 with:  bash src/run_queue_rest.sh |
| `src/score_bigllm.py` | Report tables for the bigger-language-model and other-dataset experiments (exp_bigllm.py, ext_build.py, |
| `src/score_main.py` | Main results tables after the Milestone 3 feedback: every method on the full test set and on M4's 600-user subset. |
| `src/slides_figs.py` | Figures for the video slides (read by make_slides.ps1 through slides_spec.json): one real test user's ratings, the |
| `src/slides_script.py` | Write the speaking script for the video (video_script.md) from slides_spec.json, with each slide's speaker, words and |
| `src/slides_spec.json` | content of the video slides and the speaking script (read by make_slides.ps1, slides_script.py) |
| `src/submission_data_links.txt` | template of data_links.txt |
| `src/submission_data_readme.md` | template of data/README.md |
| `src/submission_readme.md` | template of project_folder/README.md |
| `src/sweep_m4.py` | quick learning-rate sweep on a small fine-tuning set (runs only the cells up to and including training) |
| `src/taskx.py` | Task X: an evaluator for constraint-aware recommendations, and the same requests put to Claude |
| `src/taskx1000_cells.py` | Notebook cells after the Task X cell (Milestone 3 feedback: the evaluator was shown on too few requests). |
| `src/taskx_claude_numbers.py` | Claude against our system on the 100 evaluator requests (Task X): per-request feasibility and taste-test hits, with |
| `src/taskx_n1000_numbers.py` | Macros for the 1,000-request run of the evaluator (Task X): summary shares and HR@10 of the preference term against |
| `src/xgb_cells.py` | Improving XGBoost, our best like model (Andrew) |
| `build_notebook.py` | Build GroupB_Milestone3.ipynb = Milestone 2 notebook (verbatim, outputs cleared) + Andrew's M4 and |
| `report_scripts/extract_results.py` | Read the executed GroupB_Milestone3.ipynb and write the numbers, tables and figure that |
| `report_scripts/extract_dev.py` | Tables and numbers for the report from the development scripts (src/exp_*.py), which are not in the notebook: |
| `b6_claude_single_prompt/` | baseline B6: Claude Code's own code, its description of the method (method.md), its test predictions, and the prompt it was given (PROMPT.md) |
| `team_notebooks/` | the team's Milestone 2 and Milestone 3 notebooks, written by the team members as the report's work division says; their own cells are in `notebook.ipynb` (the final team notebook ends with older copies of the AI-written sections, which the merge replaces with the current ones) |
