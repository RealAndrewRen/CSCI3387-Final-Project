# AUTHORSHIP: AI-generated code. Written by Claude Code (Anthropic, model claude-opus-5-5) at the direction of
# Andrew Ren, who decided what to build and test and checked the results. The chats are in
# notes/ai_chats/ of the submission (its README.md lists them).
# %% [markdown]
# # Constraint-Aware Recommender (Andrew)
#
# This section puts the pieces together into the system from the toy problem. Given a user, their pantry
# (with days until each item expires), a budget for extra groceries, dietary restrictions, a time limit and
# nutrition targets, it returns a ranked list of recipes with what to use and what to buy.
#
# 1. **Hard filter (no ML).** Diet and allergy rules are never broken. Budget, time and nutrition limits are
#    also enforced, but if nothing passes, the system says which limit to relax and by how little. A recipe with
#    over 2,000 kcal or 120 g of protein "per serving" has nutrition for the whole recipe (its author gave no
#    servings), so it fails protein and calorie limits.
# 2. **Score (ML + objectives).** Each feasible recipe gets a weighted sum of: the user's predicted chance of
#    liking it (the improved XGBoost of the previous section), how much of the pantry it uses, how much of the
#    soon-to-expire food it uses, and the cost of what must be bought.

# %%
import re
import difflib
import itertools

# canonical ingredient names
ingr_map = pd.read_pickle(os.path.join(path, 'ingr_map.pkl'))
ingr_cols = np.unique(np.concatenate(ingredient_lists))
col_name = ingr_map.groupby('id')['replaced'].first().loc[ingr_cols].values
# repair names mangled by the preprocessing
name_fixes = {'flmy': 'flour', 'pastum': 'pasta', 'spaghettus': 'spaghetti', 'olife': 'olive', 'chily': 'chili',
              'asparagu': 'asparagus', 'couscou': 'couscous', 'molass': 'molasses', 'hummu': 'hummus'}
col_name = np.array([re.sub(r'\b(' + '|'.join(name_fixes) + r')\b', lambda m: name_fixes[m.group(1)], n) for n in col_name])
col_of_name = {n: j for j, n in enumerate(col_name)}

# staples every kitchen has
staples = ['salt', 'pepper', 'black pepper', 'salt and pepper', 'salt & pepper', 'salt & ground black pepper',
           'fresh ground black pepper', 'ground black pepper', 'fresh ground pepper', 'water', 'boiling water',
           'cold water', 'hot water', 'warm water', 'ice', 'ice cube', 'oil', 'vegetable oil', 'olive oil',
           'canola oil', 'cooking oil', 'cooking spray', 'kosher salt', 'sea salt']
is_staple = np.isin(col_name, staples)
print('ingredients:', len(col_name), ' staples:', is_staple.sum())

# %%
# diet and allergy rules
diet_words = {
    'meat': r'chicken|beef|pork|bacon|ham|sausages?|turkey|lamb|veal|venison|duck|goose|steaks?|meat|meatballs?|'
            r'pepperoni|salami|prosciutto|pancetta|chorizo|hot dogs?|frankfurters?|bologna|liver|gelatin|lard|suet|'
            r'marshmallows?|jell-o|fish|salmon|tuna|cod|tilapia|halibut|trout|catfish|snapper|haddock|swordfish|'
            r'sardines?|anchov(y|ies)|shrimp|prawns?|crab|crabmeat|lobster|clams?|mussels?|oysters?|scallops?|squid|'
            r'calamari|worcestershire|bouillon|broth|stock|drippings|mincemeat|chuck|ground round|sirloin|kielbasa|'
            r'bratwursts?|brats?|wursts?|andouille|pastrami|jerky|spam|spareribs?|giblets?|gizzards?|cornish hens?|'
            r'quail|pheasant|rabbit|bison|elk|boar|mutton|oxtail|tripe|gravy|schmaltz|pate|foie gras|marrow|consomme|'
            r'dashi|bonito|bass|sole|flounder|mahi|mackerel|perch|grouper|pollock|herring|eel|octopus|roe|caviar|lox|'
            r'surimi|escargots?|crawfish|crayfish|langostinos?|abalone|cockles?|ahi|yellowtail|scampi|seafood|'
            r'hamburgers?|burgers?|meatloaf|mince|tenderloin|carne|carnitas|barbacoa',
    'dairy': r'milk|butter|buttermilk|cheese|cheddar|parmesan|mozzarella|ricotta|feta|provolone|gruyere|romano|'
             r'asiago|colby|gorgonzola|mascarpone|velveeta|havarti|brie|camembert|monterey jack|cream|creme|'
             r'yogh?urt|ghee|whey|casein|half-and-half|custard|ice cream|kefir|sherbet|cool whip|whipped topping|margarine|'
             r'pesto|alfredo|bechamel|ranch|caesar|tzatziki|paneer|queso|cotija|neufchatel|manchego|pecorino|emmental|'
             r'jarlsberg|fontina|muenster|edam|gouda|pepper jack|parmigiano|reggiano|burrata|labneh|skyr|curds?|'
             r'caramels?|toffee|fudge|white chocolate|eggnog|gelato|frosting|hot cocoa|cocoa mix|hot chocolate',
    'egg': r'eggs?|egg whites?|egg yolks?|eggnog|mayonnaise|mayo|meringue|egg noodles?|egg substitute|aioli|'
           r'hollandaise|custard|caesar|tartar sauce|challah|brioche|ladyfingers?|angel food|nougat|frittata|quiche|'
           r'pound ?cakes?|tortellini|ranch',
    'honey': r'honey',
    'gluten': r'flour|wheat|bread|breadcrumbs?|cornbread|shortbread|gingerbread|buns?|rolls?|pasta|spaghetti|'
              r'macaroni|noodles?|linguine|fettuccine|penne|lasagna|couscous|barley|rye|bulgur|semolina|farro|spelt|'
              r'seitan|soy sauce|teriyaki|beer|ale|crackers?|tortillas?|pie crust|pie shell|pastry|phyllo|cake mix|'
              r'biscuits?|croutons?|pretzels?|graham|cookies?|oats?|oatmeal|malt|stuffing|cereal|corn flakes?|bisquick|'
              r'pancake mix|dumplings?|wonton|panko|orzo|ramen|udon|gnocchi|dough|brownie mix|cream of \w+ soup|'
              r'kamut|triticale|einkorn|durum|matzo|pitas?|naan|bagels?|croissants?|muffins?|cakes?|brownies?|waffles?|'
              r'pancakes?|pizza|pies?|crepes?|flatbreads?|baguettes?|ciabatta|challah|brioche|focaccia|tortellini|'
              r'ravioli|vermicelli|rigatoni|ziti|rotini|farfalle|fusilli|manicotti|cannelloni|wrappers?|gyoza|'
              r'breadsticks?|wafers?|cones?|ladyfingers?|cheerios|rice krispies|licorice|surimi|hoisin|miso|hoagies?|shells?|'
              r'guinness|stout|porter|lager|chapatis?|chapattis?|rotis?|oyster sauce|tomato soup',
    'nut': r'nuts?|peanuts?|almonds?|walnuts?|pecans?|cashews?|pistachios?|hazelnuts?|filberts?|macadamia|'
           r'chestnuts?|praline|nutella|marzipan|coconut|pecan half|walnut half|pesto|nougat|frangipane|gianduja|'
           r'baklava|amaretto|amaretti|trail mix|granola|satay',
}
safe_words = {
    'meat': r'vegetable broth|vegetable stock|vegetable bouillon|vegetarian \w+|veggie \w+|coconut meat|'
            r'vegetable gravy|mushroom gravy|oyster mushrooms?|jell-o \w+ pudding|jell-o pudding',
    'dairy': r'coconut milk|almond milk|soy ?milk|rice milk|oat milk|peanut butter|almond butter|cashew butter|'
             r'apple butter|cocoa butter|butternut|butter beans?|cream of tartar|coconut cream|soy yogh?urt|'
             r'coconut yogh?urt|vegan \w+|dairy-free \w+|non-dairy \w+|soy cheese|tofu \w+',
    'egg': r'eggplant',
    'honey': r'honeydew',
    'gluten': r'rice flour|almond flour|coconut flour|corn flour|potato flour|tapioca flour|chickpea flour|'
              r'bean flour|garbanzo flour|besan flour|sorghum flour|millet flour|quinoa flour|teff flour|buckwheat flour|'
              r'rice noodles?|corn tortillas?|gluten-free \w+|rice cakes?|rice paper|rice paper wrappers?|'
              r'taco shells?|corn taco shells?|tortilla chips?|corn chips?|ginger ale|root beer',
    'nut': r'nutmeg|butternut|water chestnuts?|doughnuts?',
}
diets = {'vegetarian': ['meat'], 'vegan': ['meat', 'dairy', 'egg', 'honey'], 'gluten-free': ['gluten'],
         'nut-free': ['nut'], 'dairy-free': ['dairy'], 'egg-free': ['egg']}

def breaks_rule(name, group):
    name = re.sub(r'\b(' + safe_words[group] + r')\b', ' ', name)
    return re.search(r'\b(' + diet_words[group] + r')\b', name) is not None

# check both the cleaned names and the original strings
raw_ingredients = [[x.lower() for x in ast.literal_eval(s)] for s in recipe_text['ingredients']]
raw_unique = sorted({x for lst in raw_ingredients for x in lst})
raw_index = {x: i for i, x in enumerate(raw_unique)}
raw_01 = sparse.csr_matrix((np.ones(sum(map(len, raw_ingredients))),
                            (np.repeat(np.arange(n_recipes), [len(l) for l in raw_ingredients]),
                             [raw_index[x] for l in raw_ingredients for x in l])), shape=(n_recipes, len(raw_unique)))
group_cols = {g: np.array([breaks_rule(n, g) for n in col_name]) for g in diet_words}
# the cleaning turns "corn tortillas" into "tortilla": for gluten, the original strings decide
group_cols['gluten'] &= ~np.isin(col_name, ['tortilla', 'tortilla chip'])
group_raw = {g: np.array([breaks_rule(x, g) for x in raw_unique]) for g in diet_words}
banned_by_diet, caught_only_by_raw = {}, {}
for d, groups in diets.items():
    by_clean = ingredients_01[:, np.any([group_cols[g] for g in groups], axis=0)].sum(axis=1).A.ravel() > 0
    by_raw = raw_01[:, np.any([group_raw[g] for g in groups], axis=0)].sum(axis=1).A.ravel() > 0
    banned_by_diet[d] = by_clean | by_raw
    caught_only_by_raw[d] = by_raw & ~by_clean
    print('%-11s excludes %5.1f%% of recipes (%d caught only by the original strings)' % (
        d, 100 * banned_by_diet[d].mean(), caught_only_by_raw[d].sum()))
shorter = np.mean([len(set(a)) < len(b) for a, b in zip(ingredient_lists, raw_ingredients)])
print('recipes whose cleaned ingredient list is shorter than the original: %.1f%%' % (100 * shorter))

# %%
# grocery prices (BLS)
import kagglehub
bls_path = kagglehub.dataset_download('robertritz/average-price-data-bls')
bls = pd.read_csv(os.path.join(bls_path, 'average_prices.csv'))
bls['value'] = pd.to_numeric(bls['value'], errors='coerce')
bls = bls[(bls['area_name'] == 'U.S. city average') & bls['value'].notna()].sort_values(['year', 'period'])
bls_latest = bls.groupby('item_name').tail(1)
bls_latest = bls_latest[bls_latest['year'] >= 2015].set_index('item_name')

def bls_price(prefix):
    match = bls_latest[bls_latest.index.str.startswith(prefix)]
    return match.sort_values(['year', 'period'])['value'].iloc[-1]

# (name pattern, BLS item); the first match wins
price_rules = [
    (r'vinegar|broth|stock|bouillon|sauce|soup|paste|powder|extract|seasoning|juice of|zest|rind|peel|syrup|flake', None),
    (r'ice cream', 'Ice cream'), (r'cream cheese|cottage cheese|ricotta|goat cheese|cream', None),
    (r'chicken (breast|tender)', 'Chicken breast, boneless'), (r'chicken (thigh|leg|drumstick|wing)', 'Chicken legs, bone-in'),
    (r'chicken', 'Chicken, fresh, whole'), (r'ground (beef|chuck|round)|hamburger', 'Ground beef, 100% beef'),
    (r'steak|sirloin', 'Steak, sirloin, USDA Choice, boneless'), (r'stew meat|stewing beef', 'Beef for stew, boneless'),
    (r'roast|brisket', 'All Uncooked Beef Roasts'), (r'beef', 'All Uncooked Other Beef'),
    (r'pork chop', 'All Pork Chops'), (r'bacon', 'Bacon, sliced'), (r'\bham\b', 'Ham, boneless, excluding canned'),
    (r'pork|sausage', 'All Other Pork'), (r'turkey', 'Turkey, frozen, whole'), (r'frankfurter|hot dog', 'Frankfurters'),
    (r'tuna', 'Tuna, light, chunk'), (r'\beggs?\b|egg white|egg yolk', 'Eggs, grade A, large'),
    (r'peanut butter', 'Peanut butter, creamy'), (r'margarine', 'Margarine, soft, tubs'), (r'butter\b', 'Butter, stick'),
    (r'american cheese', 'American processed cheese'), (r'cheese|cheddar|mozzarella|parmesan|monterey jack', 'Cheddar cheese, natural'),
    (r'yogh?urt', 'Yogurt, per 8 oz'), (r'\bmilk\b', 'Milk, fresh, whole, fortified, per gal'),
    (r'flour', 'Flour, white, all purpose'), (r'sugar', 'Sugar, white, all sizes'), (r'\brice\b', 'Rice, white, long grain'),
    (r'pasta|spaghetti|macaroni|noodle|penne|linguine|fettuccine', 'Spaghetti and macaroni'),
    (r'whole wheat bread', 'Bread, whole wheat, pan'), (r'bread', 'Bread, white, pan'),
    (r'(black|kidney|pinto|navy|white|cannellini|great northern) beans?|lentil|chickpea', 'Beans, dried, any type'),
    (r'potato chip', 'Potato chips'), (r'potato', 'Potatoes, white'), (r'tomato', 'Tomatoes, field grown'),
    (r'lettuce|romaine', 'Lettuce, romaine'), (r'banana', 'Bananas'), (r'lemon', 'Lemons'), (r'orange juice', 'Orange juice'),
    (r'orange', 'Oranges, Navel'), (r'grapefruit', 'Grapefruit'), (r'\bapples?\b', 'Apples, Red Delicious'),
    (r'strawberr', 'Strawberries'), (r'broccoli', 'Broccoli'), (r'bell pepper|green pepper|red pepper|sweet pepper', 'Peppers, sweet'),
    (r'grape', 'Grapes'), (r'peach', 'Peaches, per lb'), (r'cherr', 'Cherries'), (r'\bpears?\b', 'Pears, Anjou'),
    (r'\bcorn\b', 'Corn, canned'), (r'coffee', 'Coffee, 100%, ground roast'), (r'\bwine\b', 'Wine, red and white'),
    (r'\bbeer\b', 'Malt beverages'), (r'cookie', 'Cookies, chocolate chip'), (r'\bcola\b', 'All soft drinks, per 2 liters'),
]
col_bls_item = []
for n in col_name:
    item = next((it for pattern, it in price_rules if re.search(pattern, n)), None)
    col_bls_item.append(item)
priced = np.array([it is not None for it in col_bls_item])
fallback_price = np.median([bls_price(it) for it in set(it for _, it in price_rules) - {None}])
col_price = np.array([bls_price(it) if it is not None else fallback_price for it in col_bls_item])
col_price[is_staple] = 0.0
uses = np.asarray(ingredients_01.sum(axis=0)).ravel()
print('BLS items used: %d   fallback price for unmatched ingredients: $%.2f' % (len(set(col_bls_item) - {None}), fallback_price))
print('share of (non-staple) ingredient uses with a BLS price: %.1f%%' % (100 * uses[priced & ~is_staple].sum() / uses[~is_staple].sum()))

# %%
recipe_minutes = recipes['minutes'].values
recipe_calories = nutrition[:, 0]
recipe_protein_g = nutrition[:, 4] / 100 * 50
# whole-recipe nutrition counts as unknown
recipe_nutr_ok = ~((recipe_calories > 2000) | (recipe_protein_g > 120))
print('recipes whose nutrition looks like the whole recipe: %d (%.1f%%)' % ((~recipe_nutr_ok).sum(), 100 * (~recipe_nutr_ok).mean()))
recipe_n_ingr = np.asarray(ingredients_01.sum(axis=1)).ravel()
recipe_cols = [ingredients_01.indices[ingredients_01.indptr[r]:ingredients_01.indptr[r + 1]] for r in range(n_recipes)]

# the improved XGBoost at "now": the date of the request (default: the end of the user's history)
now_date = history.groupby('u')['date'].max().reindex(np.arange(n_users)).values

def preference(u, r, date=None, rank=None):
    pairs = pd.DataFrame({'u': np.full(len(r), u), 'r': r, 'y': 0, 'date': now_date[u] if date is None else date,
                          'rank': k if rank is None else rank})
    X = pd.concat([make_features(pairs[['u', 'r', 'y']], leave_one_out=False)[feature_cols].reset_index(drop=True),
                   xg_features(pairs)], axis=1)[xg_cols]
    return np.mean([m.predict_proba(X)[:, 1] for m in xg_models], axis=0)

# a pantry item matches the names that end with it
part_words = r'(clove|white|yolk|half|leaf|floret|rib|stalk|fillet|heart|wedge|piece|chunk|kernel)s?'
other_product = (r'\b(peanut|almond|apple|cocoa|coconut|cashew|hazelnut|nut|pumpkin|sesame|soy|rice|oat|hemp|'
                 r'chocolate|condensed|evaporated|powdered|dried|cream of)\b')
match_cache = {}

def pantry_matches(term):
    if term not in match_cache:
        pattern = r'(^|\s)' + re.escape(term) + r'(\s' + part_words + r')?$'
        match_cache[term] = np.array([j for j, n in enumerate(col_name) if re.search(pattern, n)
                                      and not re.search(other_product, n.replace(term, ''))], dtype=int)
    return match_cache[term]

def to_terms(pantry):
    terms = []
    for item, days in pantry.items():
        cols = pantry_matches(item)
        if len(cols) == 0:
            print('  (no ingredient called "%s"; closest names: %s)' % (item, difflib.get_close_matches(item, col_name, 3)))
        else:
            terms.append((item, cols, days))
    return terms

print('"butter" matches:', ', '.join(col_name[pantry_matches('butter')][:12]), '...')

# %%
relax_step = {'budget': 5.0, 'max_minutes': 30.0, 'min_protein_g': 20.0, 'max_calories': 200.0, 'min_servings': 2.0}
recipe_servings = np.full(n_recipes, np.nan)

def check_limits(cost, budget, max_minutes, min_protein_g, max_calories, min_servings=None):
    return {'min_servings': ~(recipe_servings < min_servings) if min_servings is not None else np.ones(n_recipes, bool),
            'budget': cost <= budget + 1e-9 if budget is not None else np.ones(n_recipes, bool),
            'max_minutes': recipe_minutes <= max_minutes if max_minutes is not None else np.ones(n_recipes, bool),
            'min_protein_g': (recipe_protein_g >= min_protein_g) & recipe_nutr_ok if min_protein_g is not None else np.ones(n_recipes, bool),
            'max_calories': (recipe_calories <= max_calories) & recipe_nutr_ok if max_calories is not None else np.ones(n_recipes, bool)}

def needed_value(limit, cost):
    return {'budget': cost, 'max_minutes': recipe_minutes, 'min_protein_g': np.where(recipe_nutr_ok, recipe_protein_g, -np.inf),
            'max_calories': np.where(recipe_nutr_ok, recipe_calories, np.inf),
            'min_servings': np.nan_to_num(recipe_servings, nan=np.inf)}[limit]

def suggest_relaxations(allowed, cost, request):
    limits = check_limits(cost, *(request[k] for k in ['budget', 'max_minutes', 'min_protein_g', 'max_calories', 'min_servings']))
    active = [k for k in limits if request[k] is not None]
    out = []
    for size in [1, 2]:
        for relax in itertools.combinations(active, size):
            ok = allowed.copy()
            for k in active:
                if k not in relax:
                    ok &= limits[k]
            if not ok.any():
                continue
            change = np.zeros(n_recipes)
            for k in relax:
                change += np.abs(needed_value(k, cost) - request[k]) * ~limits[k] / relax_step[k]
            best = np.flatnonzero(ok)[np.argmin(change[ok])]
            new = {k: needed_value(k, cost)[best] for k in relax}
            out.append((change[best], new, recipe_name[best]))
        if out:
            break
    return sorted(out, key=lambda t: t[0])

# %%
def rank_recipes(u, pantry, budget=None, diet=(), max_minutes=None, min_protein_g=None, max_calories=None,
                 w_like=1.0, w_pantry=1.0, w_expiring=1.0, w_cost=0.5, max_candidates=3000, min_servings=None, pref_fn=None):
    terms = to_terms(pantry)
    have = is_staple.copy()
    used = np.zeros((n_recipes, len(terms)), bool)
    for t, (item, cols, days) in enumerate(terms):
        have[cols] = True
        used[:, t] = ingredients_01[:, cols].sum(axis=1).A.ravel() > 0
    cost = ingredients_01 @ (col_price * ~have)
    allowed = used.any(axis=1)
    for d in diet:
        allowed &= ~banned_by_diet[d]
    request = dict(budget=budget, max_minutes=max_minutes, min_protein_g=min_protein_g, max_calories=max_calories,
                   min_servings=min_servings)
    feasible = allowed.copy()
    for ok in check_limits(cost, budget, max_minutes, min_protein_g, max_calories, min_servings).values():
        feasible &= ok
    cand = np.flatnonzero(feasible)
    if len(cand) == 0:
        return {'feasible': 0, 'suggestions': suggest_relaxations(allowed, cost, request), 'request': request}
    # the four objectives, each in [0, 1]
    pantry_use = used[cand].sum(axis=1) / len(terms)
    if len(cand) > max_candidates:
        cand = cand[np.argsort(-pantry_use, kind='stable')[:max_candidates]]
        pantry_use = used[cand].sum(axis=1) / len(terms)
    urgency = np.array([1 / (1 + days) if days is not None else 0.0 for _, _, days in terms])
    expiring = used[cand] @ urgency / urgency.sum() if urgency.sum() > 0 else np.zeros(len(cand))
    like = (pref_fn or preference)(u, cand)
    like_rank = pd.Series(like).rank(pct=True).values
    cost_share = cost[cand] / budget if budget else np.zeros(len(cand))
    score = w_like * like_rank + w_pantry * pantry_use + w_expiring * expiring - w_cost * cost_share
    order = np.argsort(-score, kind='stable')
    cand = cand[order]
    return {'feasible': int(feasible.sum()), 'recipes': cand, 'score': score[order], 'like': like[order],
            'cost': cost[cand], 'have': have, 'terms': terms, 'used': used[cand],
            'uses_expiring': (used[cand] & (urgency >= 0.25)).any(axis=1), 'request': request}

def recommend(u, pantry, top_n=5, **kw):
    res = rank_recipes(u, pantry, **kw)
    if res['feasible'] == 0:
        print('No recipe meets every limit. Smallest changes that would make one possible:')
        for _, new, example in res['suggestions'][:3]:
            print('  ' + ', '.join('%s %s -> %.1f' % (k, res['request'][k], v) for k, v in new.items()) + '   (e.g. "%s")' % example)
        return res
    top = res['recipes'][:top_n]
    print('%d feasible recipes; top %d:' % (res['feasible'], len(top)))
    display(pd.DataFrame({
        'recipe': recipe_name[top],
        'preference': res['like'][:top_n].round(3),
        'minutes': recipe_minutes[top],
        'protein_g': recipe_protein_g[top].round(0),
        'uses': [', '.join(item for (item, _, _), on in zip(res['terms'], row) if on) for row in res['used'][:top_n]],
        'buy': [', '.join(col_name[j] for j in recipe_cols[r] if not res['have'][j]) for r in top],
        'cost_$': res['cost'][:top_n].round(2),
    }, index=top))
    return res
