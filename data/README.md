# Data we made

The public datasets are downloaded by the notebook (links in `../data_links.txt`). This folder holds the small files we
made ourselves.

| file | what it is |
|---|---|
| `evaluator/` | The Task X evaluator's simulated requests and results. `requests.json` is the 100 requests of the main comparison, `n1000_requests.json` the 1,000-request run, `val_requests.json` the 1,000 validation requests used to choose the preference mix; `ours.json` / `n1000_ours.json` are our system's lists, `claude_free.jsonl` and `claude_rank.jsonl` are Claude's answers (free-form lists and the taste test), and `summary.json` / `n1000_summary.json` are the scores. The `dev_*` and `before_fixes_*` files are earlier runs that the report compares against. The `*manual_study_prompts.md` files are the prompts prepared for the manual Claude study. |
| `foodon_audit_labels.txt` | The 200 recipes used to audit the diet rules, with the diet labels Claude assigned from their original ingredient strings (labeled by Claude, not by a person, as the report says). |
| `reddit_requests_min.b64` | The 2,364 Reddit requests of the real-request test (gzip + base64 JSON): ingredients, limits, the dishes commenters suggested, and the time split. No post text or user names. The notebook contains the same data. |
| `zenodo_price_comparison.csv` | Our comparison of the app's BLS-based ingredient prices with Whole Foods package prices from Zenodo (10.5281/zenodo.21358168, CC-BY-4.0). |
