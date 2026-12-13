# The one prompt given to Claude Code (Opus 5.5) for baseline B6, Dec. 8, 2026

You are building a prediction model for a class project, from this one message only: nobody will answer questions or give feedback, so make your own decisions. Work only inside the folder ~/Classes/ML_Projects/claude_single_prompt/. Do not read, list or search any other file or folder on this computer, and do not download any data or look up this dataset online.

Data (Food.com recipes and ratings, stars 1 to 5), all CSV files in that folder:
- recipes.csv: one row per recipe (id, name, minutes, contributor_id, submitted, tags, nutrition, n_steps, steps, description, ingredients, n_ingredients).
- histories.csv: for every user in the task, training and test users alike, their first 10 ratings in time order (user_id, recipe_id, date, stars). These are known for the test users too.
- train.csv: later ratings by 7,791 training users (user_id, recipe_id, date, stars), up to 50 per user.
- other_ratings.csv: other ratings by users who are not test users (user_id, recipe_id, date, stars). You may use them, for example for recipe statistics. They do not include the rows of train.csv.
- test.csv: 39,029 later (user, recipe) pairs of 1,947 other users (row_id, user_id, recipe_id, date). Their stars are withheld.

Task: for each test row, predict the probability that the user liked the recipe, where liked means 4 or 5 stars and disliked means 1 to 3 stars.
Metric: mainly per-user ROC AUC, that is, for each test user with at least one liked and one disliked rating, the ROC AUC of your scores over that user's rows, averaged over those users. Pooled ROC AUC over all test rows is reported too.
Any validation or tuning must use the training users only. You may test and iterate on your own as much as you like within the budget.

Deliverables in the same folder: predictions.csv with columns row_id, p_liked for all 39,029 test rows; your code as .py files; and method.md, a few paragraphs on what you built, your validation results and your main choices.
Constraints: CPU only (the GPU is busy with other jobs); at most about one hour of total compute. Python with pandas, numpy, scikit-learn, xgboost, lightgbm and torch: ~/Classes/ML_Projects/.venv/Scripts/python.exe

When you finish, reply with your validation numbers and the list of files you wrote.
