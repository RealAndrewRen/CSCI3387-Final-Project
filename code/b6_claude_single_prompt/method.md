# Predicting liked recipes (4-5 stars) for the test users

## What I built

The model is a LightGBM binary classifier (liked = 4 or 5 stars) trained on the 158,242 training rows, with about 100 hand-built features per (user, recipe, date) row. The final predictions average three seeds. Since the main metric ranks recipes within each user, most of the work went into recipe-side signals that change from row to row within a user. The strongest of these is a debiased recipe quality: I fit a baseline model, stars = mu + b_user + b_recipe, by alternating ridge updates on every known rating. The recipe term b_recipe is then the recipe's rating once its raters' leniency is removed. On its own it gives a per-user AUC of 0.636, against 0.603 for the plain mean star rating. Around it are raw recipe statistics: count, mean, liked rate, smoothed liked rate, standard deviation, counts of 1, 2 and 3 star ratings, b_recipe under weak and strong shrinkage, the mean residual from strict raters, and the average leniency of the recipe's raters. There are also time-aware recipe statistics: how many ratings and what liked rate the recipe had before, on and after the rating date, within plus or minus 3 days and within plus or minus 90 days, plus days since the recipe was submitted and since its first rating. Contributor statistics cover the contributor's other recipes and the contributor's own behaviour as a rater. Static recipe content comes from recipes.csv: minutes, steps, ingredients, the seven nutrition values, text lengths, and a 16-component SVD of a TF-IDF matrix over tags and ingredients.

User-side features come only from what is known for a test user: the 10 history ratings (mean, liked rate, low ratings, the user's offset from the recipe means, and b_user) and the dates and recipe ids of the user's own target rows, never their stars. From those I take the number of target rows, the row's position in time, gaps to the previous and next target ratings, how many ratings the user made on the same day or week, and how often the user rated the same contributor. Further features cover authorship and reciprocity (is the user the contributor, and how did the contributor rate the user's own recipes) and the cosine similarity of the recipe's tag and ingredient vector to the user's liked history, disliked history, whole history and other target recipes.

## Validation design

All validation uses training users only. I split the 7,791 training users into 5 folds. The rows of fold k get their features from a rating pool that drops everything those users rated after their history: their train.csv rows and their later rows in other_ratings.csv. Their 10 history ratings stay in. This copies the test situation, where a test user's later ratings are missing from every table. These out-of-fold features train the model, and the CV scores come from training on four folds and scoring the fifth. At test time I build the test features 5 times, each time from exactly the pool fold k used. The test features then follow the same distribution as the training features: for example, the mean recipe rating count is 59.8 in training and 60.2 in test. The final probability averages the 5 predictions.

## Validation results (5-fold, grouped by user, 3,313 users with both classes)

| Model | Per-user AUC | Pooled AUC |
|---|---|---|
| Recipe mean stars only | 0.603 | 0.594 |
| Debiased recipe effect b_recipe only | 0.636 | 0.626 |
| LightGBM binary, first feature set (92 features) | 0.6823 | 0.7580 |
| LightGBM binary, final feature set (100 features) | 0.6823 (fold sd 0.008) | 0.7590 |
| XGBoost rank:pairwise, one query per user | 0.6551 | 0.6787 |
| LightGBM lambdarank, one query per user | 0.6771 | 0.6784 |
| Binary + 0.25 x within-user z-score of lambdarank | 0.6850 | 0.7546 |
| Binary with rows weighted by n_user^-0.5 | 0.6798 | 0.7565 |

The per-fold per-user AUCs of the final model are 0.695, 0.676, 0.673, 0.681 and 0.687. The submitted model is the final binary LightGBM (learning rate 0.05, 300 trees, 31 leaves, at least 200 rows per leaf, L2 10, feature and row subsampling), with three seeds averaged. The CV numbers above are for one seed.

## Main choices

I kept the plain binary objective. Pure ranking objectives were worse, since they learn only from the 42% of users who have both classes. Blending in lambdarank gained about 0.003 per-user AUC, which is within fold noise. It cost about 0.003 pooled AUC and more than four minutes of CPU per CV run on a machine shared with other jobs, so I dropped it. Weighting users equally in the loss also hurt. I started a matrix-factorization (ALS) feature, but it was too slow on the shared CPU to fit five times within the one-hour budget, so it is not in the final model. The extra features in the second set (shrinkage variants, star counts, strict-rater residual) changed per-user AUC by less than 0.001. Overall, others' debiased opinion of the recipe carries most of the within-user signal. Ten mostly-5-star history ratings say little about which later recipes a user will dislike, so the user-level features mainly help the pooled AUC.

## Files

prep_recipes.py parses recipes.csv into cached numeric and TF-IDF features. features.py loads the data, defines the fold-specific rating pools and builds all row features. build_train_features.py writes the out-of-fold training features. cv.py runs the grouped 5-fold validation of the binary model. cv_rank.py holds the ranking-objective and blend experiments. models.py and predict.py train the final seeds and write predictions.csv. Run them in the order prep_recipes.py, build_train_features.py, cv.py, predict.py. Intermediate files are in cache/, logs and the first data exploration script are in scratch/, and the whole pipeline runs in about seven minutes on this shared CPU.
