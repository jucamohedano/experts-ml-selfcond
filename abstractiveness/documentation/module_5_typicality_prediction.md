# Module 5: Typicality Prediction, Human Pair Similarity and Concept Structure

## Research question

Sections 2.1 and 2.2 of module 2 describe a word pair in two ways. The Jaccard index asks which neurons the two words share, and the layer-profile agreement asks whether the two words spread their experts over depth in the same proportions. Module 2's section 2.4 establishes that the first of those tracks human typicality within categories, at $\rho_W$ 0.43 in Qwen3 and 0.23 in GPT-2 at AP 0.6, and between 0.41 and 0.46 and between 0.22 and 0.24 from AP 0.5 to 0.8.

Does the layer-profile agreement add predictive signal over the Jaccard index?

The module asks that one question in one study of human judgments with three references, rather than asking four loosely related questions in four subchapters. With the pairs as reference the target is the rated similarity of two members of a category (Study B, folder `5.2_pair_similarity/`). With the other members or with the category name as reference it is typicality, and the model predicts which of two members of a category humans rate as the more typical (Study A, folder `5.1_typicality_ranking/`). The letters A and B and the two folders are kept for the output layout and the code. Every reference is fitted on one generated feature grid whose cells carry the same names and the same meaning, by linear models on within-category rank scores with one category held out at a time, so a reader can confirm that the same model was asked the same question of every reference (*One study, three references* below). The grid asks the question of three kinds of depth information, the profile agreement $S$, its count-matched $z$ and the Jaccard index resolved into quarters of depth, against the text similarity of the probing sentences as a positive control, and `added_value.png` at the scope root draws every gain over $J$ with its interval. The module is deliberately small, with at most five predictors over a couple of hundred concepts, because the question is whether a second feature carries signal the first lacks rather than how well typicality can be predicted in general.

Study C then drops the target entirely and asks the **unsupervised** question, which every other module of this pipeline leaves unasked:

> Given nothing but the pairwise distances between the words' expert representations, what grouping falls out on its own, and is it the category structure the dataset is built on?

Study E asks the question Studies A and B leave open. The depth profile does not help to order the members of a category, by typicality or by pair similarity, but it may still tell the categories apart. Study E decodes each member's category from its block profile alone, with the expert count, the token count and the corpus frequency regressed out, first on the whole model and then on each sub-layer type, to see whether a single sub-layer decodes better than the whole model and how the sub-layers compare.

That question is not a variant of the first one. Studies A and B start from a grouping we already believe in and measure how well the representations honour it, so they can only ever report how much of an expected structure is present. Study C starts from nothing, so it can report a structure nobody asked for, and it does. It answers in exactly two views, a **dendrogram** of the layer profiles and a **node-link graph** in the style of Figure 4 of Fedzechkina's ExpertLens paper, one folder each under `5.3_concept_structure/`.

## Analysis

Notation. For a word $w$, let $E_w$ be its expert set and $n_w = |E_w|$ its expert count, and let $p_w$ be its layer profile, the row-normalized vector of expert counts per bin defined in module 2, section 2.1. For a concept $c$ with parent category $k$, write $t_c$ for the human typicality rating, $J = J(c,k)$ for the Jaccard index of module 2, section 2.1, $S = S(c,k)$ for the layer-profile agreement and $z = z(c,k)$ for its count-matched null score. The same three symbols apply to a concept pair $(a,b)$ in Study B and to a concept against its category centroid in Study A's second reference, and the resolution table below is the only place they mean anything different.

**Analysis scopes.** The module runs once per scope, whole model first and then once per sublayer type, and a cross-scope summary lands in `sublayer_comparison.csv` and `sublayer_comparison.png`. The sublayer scopes run only at the thresholds in the executor's `DETAILED_AP_THRESHOLDS` (currently 0.5, 0.6 and 0.7), elsewhere the module runs the whole model alone and writes no comparison. It computes every profile feature itself from `scope.expert_df`, calling the same helpers over the same item list, `concept_metadata['concept'].unique()`, so the default metric's label-word columns are identical to section 2.1's CSV by construction while a new profile metric needs no section 2.1 schema change. Module 2 does not have to be enabled for module 5 to run.

### The feature grid

One dictionary, nine cells, generated per registered profile metric by `build_feature_grid(metrics)` rather than written out by hand.

| Cell | Features |
|---|---|
| `jaccard` | $J$ |
| `profile` | $S$ |
| `profile_z` | $z$ |
| `jaccard_profile` | $J$, $S$ |
| `jaccard_profile_z` | $J$, $z$ |
| `jaccard_profile_both` | $J$, $S$, $z$ |
| `jaccard_bands` | $J$, $J_1$, $J_2$, $J_3$, $J_4$ |
| `text` | $s$ |
| `jaccard_text` | $J$, $s$ |

The grid is a nested design rather than a list. The single-feature cells establish standalone power, without which a gain over Jaccard is uninterpretable. The two-feature cells and `jaccard_bands` test each addition to Jaccard separately, and `jaccard_profile_both` tests $S$ and $z$ together. Every comparison in the module is therefore a well-defined nested comparison between two rows of one table. The cells without a profile metric, `jaccard`, `jaccard_bands`, `text` and `jaccard_text`, come first and once, the profile cells after them once per metric.

**Depth-resolved overlap, the role $B$.** The blocks are split into four equal quarters, blocks 0 to 6, 7 to 13, 14 to 20 and 21 to 27 in Qwen3-1.7B-Base and 0 to 2, 3 to 5, 6 to 8 and 9 to 11 in GPT-2, the finest split that divides both models into equal bands, since 28 and 12 share only the divisors 1, 2 and 4. With $E_a^{(b)}$ the units of $E_a$ that lie in quarter $b$,

$$J_b(a, c) = \frac{|E_a^{(b)} \cap E_c^{(b)}|}{|E_a^{(b)} \cup E_c^{(b)}|},$$

set to 0 when neither word holds a unit in the quarter, and the four values decompose the Jaccard index exactly,

$$J(a, c) = \sum_{b=1}^{4} w_b\, J_b(a, c), \qquad w_b = \frac{|E_a^{(b)} \cup E_c^{(b)}|}{|E_a \cup E_c|},$$

where $w_b$ is the share of the union that lies in quarter $b$. $J_b$ asks whether two words share units at a given depth, which $S$ cannot ask, since $S$ compares where two expert sets sit without asking whether they hold the same units. The block count is the architecture's, 12 or 28 (`n_blocks` of `LAYER_ARCHITECTURES`, recognised from the sublayer names), so a word whose experts all sit early, or a sublayer scope whose last blocks hold no expert at a strict threshold, keeps the model's quarters. The columns hold $100 J_b$, and `check_module5_depth_bands.py` rebuilds $J$ from the four quarters.

**Text similarity, the role $s$.** The TF-IDF cosine of the two words' probing sentences, the text control of module 2, section 2.3, computed by `modules/shared_text_measures.py`. It is not a depth feature. It enters as the positive control, a feature known to carry information the expert sets lack, so a comparison that cannot detect a gain of $\{J, s\}$ over $\{J\}$ could not detect a gain of a depth feature either. The two text cells exist only when the configuration names a probing-sentence folder, and the axis sensitivity line runs without them.

The three symbols resolve to concrete columns per study and per reference as follows.

| Symbol | Study A, `label_word` | Study A, `member_centroid` | Study B |
|---|---|---|---|
| $J$ | `jaccard_pct` | `mean_jaccard_to_members` | `jaccard_pct` of the pair |
| $S$ | `profile_js_distance` | `centroid_profile_js_distance` | `profile_js_distance` of the pair |
| $z$ | `profile_js_distance_z` | `centroid_profile_js_distance_z` | `profile_js_distance_z` of the pair |
| $J_b$ | `jaccard_band_<b>_pct` | `mean_jaccard_band_<b>_to_members` | `jaccard_band_<b>_pct` of the pair |
| $s$ | `text_to_label` | `mean_text_to_members` | `text_similarity` of the pair |

The `js_distance` segment names the profile metric, see the metric registry below, and `<b>` runs from 1 to 4. The member columns of $J_b$ and $s$ average over the same other members as `mean_jaccard_to_members`. Every comparison CSV carries a `metric` column naming the metric a row was built on, and the cells that use no profile metric carry `metric = "none"` and appear once rather than once per metric. With one registered metric this reduces exactly to the tables above, and with the eight registered today the same table repeats once per metric under one vocabulary.

**The identical-rows rule.** All cells within a study are fitted on identical rows, through a single `dropna` over every candidate feature of that study performed once before any model is fitted. This exists because $z$ is undefined for words below `MIN_PROFILE_EXPERTS = 2`, so a per-cell `dropna` would train the Jaccard cell on more concepts than the others and the accuracies would no longer be comparable. The scope of the rule is the study rather than the module. Study A drops over both references' columns including the centroid ones, because its two arms are compared against each other inside one figure. Study B does its real dropna somewhere else entirely, and this is easy to misread. It takes only `concept` and `category` off the design frame and recomputes every feature it fits as a symmetric PAIR quantity, so the frame-level `study_b_columns` list is `["jaccard_pct"]` alone and is a DEFENSIVE NO-OP, since the presence gate already guarantees a surviving row has a defined `jaccard_pct`. The identical-rows guarantee for Study B is enforced inside `run_pair_similarity`, by one shared dropna over the union of every PAIR column its cells use, applied to the pair table before any cell is fitted. The list must not be "fixed" by adding the profile columns back. Those are concept-against-LABEL-WORD quantities Study B never reads, and gating on them would delete whole categories at strict thresholds. In GPT-2 at AP 0.9 three label words hold a single expert, which costs Study A those categories, while Study B keeps all eight. The source carries the same warning at length. The two studies are never compared numerically against each other, so nothing is lost by letting their row sets differ. `check_module5_pair_similarity_identical_rows.py` verifies the rule by counting the rows each cell actually sees.

### One study, three references

Studies A and B are one study of depth and human judgments with three references, the pairs, the other members and the category name, and one kind of model, every feature turned into within-category rank scores (`rank_scores`) and every model fitted with one category held out, its gains over $\{J\}$ read as the mean of the eight per-category differences with its 95% $t$ interval.

The references are not independent evidence. Typicality is a member's mean rating with the other members, the row mean of the pair ratings, and the features of the members reference are the row means of the pair features, so the members reference is the member part of the pairs reference. Module 2's section 2.3 splits the agreement of $J$ with the ratings exactly into the two parts, $\rho_W = 0.538$ / $0.342$ into a member part of 0.151 / 0.082 and a pair part of 0.387 / 0.260 at AP 0.6 (Qwen3-1.7B-Base / GPT-2), and the Spearman of typicality with each member's mean $J$ to the other members, 0.468 / 0.237, is what the $\{J\}$ cell of the members reference ranks on. The pairs are therefore the main test, the members repeat their member part in the typicality format, and the category name is the typicality test proper, since the name never enters a pair. The two scores differ only in form: the ranking accuracy over the member pairs of a category is $(1 + \tau)/2$, with $\tau$ Kendall's coefficient between the predicted and the rated order of the members when no two predictions tie, while the pairs reference reports Spearman's $\rho_W$.

### Study A, typicality by pairwise ranking

**Target and unit.** `typicality_HSJ_pairwise`, a derived quantity. Richie and Bhatia elicited pairwise similarity, and this column was produced by averaging each word's row of the resulting matrix. The unit is the ordered within-category pair. Summing $\binom{n_k}{2}$ over the eight categories gives 2,418 pairs from 198 concepts. Cross-category pairs are excluded, since typicality is undefined between them, and exact ties are excluded, since they carry no direction to predict.

**Model.** For concepts $a$ and $b$ sharing category $k$, with per-concept feature vector $\varphi(\cdot)$,

$$f(a, b) = \sigma\big(w^{\top}(\varphi(a) - \varphi(b))\big),$$

where $\sigma(x) = 1/(1 + e^{-x})$ is the logistic function and $w$ the fitted weight vector, a logistic model on the feature difference, fitted with no intercept, predicting $\mathbb{1}[t_a > t_b]$. Each pair enters twice, as $(a,b)$ labelled 1 and as $(b,a)$ labelled 0. Scaling uses `StandardScaler(with_mean=False)`.

$\varphi$ holds the within-category rank scores of the features, the average ranks inside each category standardised to mean 0 and standard deviation 1, the scores Study B fits, so the ranker reads only the order of the members inside each category, as its evaluation does. On raw values a feature whose spread differs between categories would set its weight by those spreads. `check_module5_within_category_fit.py` checks that a strictly increasing transformation of the features, different in every category, leaves the ranker unchanged.

Both the missing intercept and the uncentred scaling are required for the exact antisymmetry $f(b,a) = 1 - f(a,b)$, since either a constant term or a subtracted feature mean would let the model express a preference that does not flip when the pair is presented the other way round. `check_module5_ranker_antisymmetry.py` pins this to numerical tolerance for every grid cell. One warning belongs with it, because it cost a round to find. A test fitted on the mirrored training set alone cannot see a violation, since that set is invariant under $(x, y) \mapsto (-x, 1-y)$, which forces the fitted intercept to exactly zero and the column means to exactly zero, so an intercept-bearing model passes at machine epsilon. The check therefore carries a second arm fitted on unmirrored imbalanced data, where an intercept moves the residual by seven to nine orders of magnitude above the tolerance.

**Why this form.** Any component of $\varphi$ shared by all members of a category disappears from $\varphi(a) - \varphi(b)$. Category identity alone explains $R^2 = 0.70$ of the typicality variance on this dataset, since the rating scale also carries how alike the members of a category are, so a per-concept model can score well by recovering the category and never learning anything about typicality. In the differenced form that shortcut is unavailable by construction rather than merely controlled for. The form also matches how the ratings were collected.

**The reference factor.** Every cell is fitted twice, once against the category label word and once against the leave-one-out member centroid, and each arm carries its own Jaccard baseline so no gain from a profile feature is ever credited to a change of reference. Scoring a concept against the mean of the other category members is the classic family-resemblance operationalization of typicality and is the one the psychological literature is built on, while scoring it against the category label word is the model-specific convenience. Carrying both as a factor of one study makes the comparison a main effect of the design rather than a separate chapter.

**The regression baseline column.** Every cell additionally reports `regression_accuracy`, a per-concept CROSS-VALIDATED RIDGE regression on the same features, applied to exactly the same held-out pairs and ranking each pair by its two predicted ratings. The estimator is `make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 30)))`, so the penalty strength is chosen inside the training fold rather than fixed, and the baseline is a penalised fit and not an unpenalised least squares one. This puts the two formulations on one scale, accuracy against accuracy rather than accuracy against $R^2$, and it is why the per-concept regression that used to be a subchapter of its own is no longer one.

The ridge is fitted and applied on within-category rank scores of the features and of the ratings, as Study B's cells are (below). The ranker only ever sees differences inside one category, and the ridge on raw values pooled over categories could lean on the category means of a feature, which tell nothing about which of two members is the more typical.

For the Jaccard cell alone the two columns are identical, and the ridge penalty does not disturb that. Standardizing a single feature and shrinking its coefficient towards zero leaves the sign of the coefficient unchanged, so a single monotone feature induces the same ordering of predicted ratings under either fit. The table below shows the identity holding on both Jaccard rows, and it holds exactly in all sixteen per-category rows of `ranker_per_category.csv`, the eight held-out categories under each of the two references, not only in the pooled mean. Where several features are present the two formulations can diverge, and the divergence has two sources rather than one. The ranker optimizes the ordering of pairs directly while the regression optimizes squared error on the rating, and the ridge penalty additionally shrinks the regression's coefficients towards each other. In the Results neither formulation is consistently ahead on the cells with more than one feature.

**Evaluation.** `GroupKFold` over categories, holding out one whole category at a time, eight folds. Because every pair lies inside a single category, holding out a category removes every pair containing any of its concepts, so no concept ever appears in both halves. Three accuracies are reported per cell, `accuracy` over all held-out pairs, `accuracy_clear` over pairs whose ratings differ by at least `RANK_MARGIN = 0.10` rating points, and `regression_accuracy` as above. The bins of `ranker_accuracy_by_gap.png` (`GAP_BINS`) end at 1.50 rating points, the largest gap being 1.28.

**Significance.** A paired $t$ test against the `jaccard` cell of the same reference, taken over the eight per-category accuracies rather than over pairs. `delta_ci_low` and `delta_ci_high` bound `delta_accuracy_vs_jaccard` by the 95% $t$ interval of the same differences, $\bar d \pm t_{0.975,\,K-1}\, s_d / \sqrt{K}$, with $\bar d$ and $s_d$ the mean and standard deviation of the $K$ per-category differences and $t_{0.975,\,K-1}$ the 97.5th percentile of Student's $t$ with $K - 1$ degrees of freedom (`mean_difference_interval` in `utils/statistics.py`). Thousands of pairs built from a couple of hundred concepts are not independent observations, so a test treating them as independent would badly overstate significance. The eight held-out categories are close to independent replicates and are the honest unit of analysis. The comparison is keyed on the triple of reference, metric and cell, so registering a second metric cannot pool two metrics' per-category accuracies into one delta.

**Fold weights.** `ranker_fold_weights.csv` gives the ranker's weight of every feature in every fold, on standardised differences of the rank scores, with the reference, the cell and the metric. A weight whose sign holds in all eight folds is a stable part of the model, a sign that flips is noise, and the comparison of the two cells alone cannot tell them apart.

**Guard.** Fewer than `MIN_RANK_PAIRS = 200` usable pairs skips the study for that scope.

### Study B, human pair similarity by regression

**Target.** The elicited ratings themselves, Richie and Bhatia Study 1, on a 1 to 7 scale with higher meaning more similar, 2,418 within-category pairs over eight categories with 19 to 39 raters each, loaded by `core/human_similarity_ratings.py`. This is external validation rather than a proxy, since the target is a number humans produced for that specific pair, and category is constant within every pair, so category identity alone scores at chance and the shortcut that haunts a per-concept target is closed by construction.

**Why the model differs from Study A.** The ranker predicts a direction and is built from the antisymmetric difference $\varphi(a) - \varphi(b)$. Human pair similarity is a value attached to the pair and is symmetric in its two members, so the features must be symmetric too. They are the pair quantities $J(a,b)$, $S(a,b)$ and $z(a,b)$, which are section 2.2's matrices rather than section 2.1's concept-to-parent table. Predicting a symmetric target from antisymmetric features would be incoherent, so this is a regression and not a ranking. A pair has no parent either, so the reference factor of Study A does not arise here.

**Fitted within categories.** Every cell is fitted on within-category rank scores, the average ranks of each feature and of the ratings inside each category, standardised to mean 0 and standard deviation 1, by `within_category_predictions`. The cells are evaluated by a within-category Spearman, so only the order of the pairs inside a category counts, while a least squares fit on raw values pooled over categories also learns how the category means of a feature relate to the category means of the ratings. For the profile agreement that relation runs the other way, the Spearman over the eight category means of $S$ and of the ratings being $-0.57$ / $-0.60$ (Qwen3-1.7B-Base / GPT-2, `js_distance`) at AP 0.6, so a pooled fit would give $S$ a weight partly set by eight category means rather than by the pairs. The rank fit removes every category mean by construction and leaves the single-feature cells as they were, since one feature with a positive weight keeps its order inside each category. `group_cv_r2` is read on the rank scores of the ratings. `check_module5_within_category_fit.py` builds categories whose means run against the ratings and checks that the weight keeps its within-category sign in every fold.

**Evaluation and the headline column.** `GroupKFold` over categories. The headline is `mean_category_spearman`, the pair-weighted mean $\rho_W$ of the per-category Spearman correlations between the out-of-fold predictions and the ratings, over the categories with at least 10 pairs, computed by one grouped `spearman_test` (the within-category modality of the README's *Correlations and permutation tests*). For the Jaccard cell it is therefore the $\rho_W$ of section 2.3, 0.5379 / 0.3419 (Qwen3 / GPT-2) at AP 0.6. A correlation pooled over all pairs would be the wrong reading. Out-of-fold predictions for a held-out category are miscalibrated in level relative to the categories the model trained on, so pooling them introduces a between-category component that can be strongly negative while every within-category ordering remains correct. `group_cv_r2`, the out-of-fold $R^2$ over all pairs, is kept as a description of fit.

**Noise ceilings.** Each per-category correlation is also divided by that category's noise ceiling, the square root of its split-half Spearman-Brown reliability (README, *Noise ceiling*), which runs from 0.914 for birds to 0.967 for vehicles. `noise_ceiling_mean` is the pair-weighted mean ceiling over the same categories, and `rho_over_ceiling` divides $\rho_W$ by it.

**Nested tests.** Each cell is compared with every cell it extends by exactly one feature within the same metric by a paired $t$ test over the held-out categories, the per-category $\rho_k$ of the fuller cell against those of the reduced one, as Study A compares its cells, written into the column pair `paired_t_vs_<reduced>` and `paired_t_p_vs_<reduced>`, NaN when fewer than three categories carry both values. The test weights every category equally, while the headline $\rho_W$ and `delta_mean_rho_vs_jaccard` weight them by their rated pairs, 190 to 435, so the two can disagree in sign when the gain is small. `delta_vs_<reduced>` with `delta_ci_low_vs_<reduced>` and `delta_ci_high_vs_<reduced>` give the mean of the per-category differences that test compares, with the 95% $t$ interval of Study A, the unweighted counterpart of `delta_mean_rho_vs_jaccard`. `pair_similarity_fold_weights.csv` gives the weight of every feature in every fold, and `pair_similarity_table.csv` the pair table every cell was fitted on, after the shared dropna. Several cells have more than one reduced model, which is why the reduced cell's name is carried in the column name. The test is taken over categories because the 2,418 pairs share 198 members and are not independent observations.

**Guards.** The study needs at least `MIN_PAIR_CONCEPTS = 3` concepts to form a within-category pair at all, and fewer than `MIN_PAIR_ROWS = 200` rated pairs after the shared dropna skips the study.

### Within-category fits, new pairs and new words

Holding out a whole category asks whether one set of weights serves every category. A feature that helps in every category, but with different weights, fails that test. The within-category fits therefore let every category have its own weights and test them on data of the same category that the model did not see. They run on the whole model only, for four cells, $\{J\}$, $\{J, J_1..J_4\}$, $\{J, s\}$ and $\{J, s, J_1..J_4\}$, each cell with the quarters being compared with the same cell without them.

**Study B, two splits.** `within_pair_fold_rho` splits the rated pairs of a category into five folds, ten seeds, so a test pair may share a word with the training pairs. `within_word_fold_rho` splits the words into three folds, twenty seeds, trains on the pairs whose two words are both in the training folds and tests on the pairs whose two words are both in the test fold, leaving out the mixed pairs. The second is the stricter test. Pairs that share a word also share what is particular to that word, so weights can fit the words of the category and still score on new pairs. The check shows the size of this effect, five random features of the words reaching $\rho = 0.35$ on new pairs and 0.03 on new words.

**Study A.** `within_member_fold_accuracy` splits the members into five folds, ten seeds, and fits the ranker on the pairs of training members and tests it on the pairs of test members, so its test members are always new.

**Scores.** The score of a category is the mean over its test folds, since the predictions of different fits are not on one scale, and `within_fit_summary` weights the categories by their pairs. Gains carry the 95% $t$ interval and the paired $p$ over categories of the grouped design. A training or test fold with fewer than `MIN_FOLD_PAIRS = 10` pairs gives no score, and a category where a feature is constant or that is too small to split is NaN and leaves the mean. The features enter as rank scores over the whole category, which uses no rating, and the ratings are ranked over the training pairs only in the new-words split.

The tables are `pair_similarity_within_fit.csv` (column `split`, `pairs` or `words`) and `ranking_within_fit.csv` (column `reference`), each with a `_per_category` companion. `check_module5_within_fit_cv.py` covers both splits, the ranker and the summary.

### Triplets, which of two words is closer to a third

The triplet test puts the question of the ratings in the form used for triadic comparisons. For an anchor $a$ and two other members $b$ and $c$ of its category, the raters order the pairs $(a, b)$ and $(a, c)$ by their mean ratings, and a predictor agrees when it orders them alike. `triplet_agreement` gives the share of agreements per category over every anchor and every two other members, 57,811 triplets in all. Triplets tied in the ratings are left out, a tie of the predictor counts one half, and chance is 0.5. A second column keeps the triplets whose two ratings differ by at least `CLEAR_TRIPLET_MARGIN = 1.0`. The predictions are the held-out ones of the grid cells $\{J\}$, $\{J, J_1..J_4\}$, $\{J, s\}$ and $\{J, s, J_1..J_4\}$, refitted by `held_out_cell_predictions`, with the single features $J_1$ to $J_4$ and $s$ beside them.

Triplets share pairs, so they are not independent observations. The mean over categories is weighted by their triplets, and the interval and $p$ of a gain run over the eight categories, never over the triplets. `rater_split_triplets` orders the triplets by one random half of the raters and scores them against the other half, over 20 splits (`rater_halves`). It is a reference and not an upper bound, since each half is noisier than the mean of all raters. The tables are `pair_similarity_triplets.csv` and its `_per_category` companion, checked by `check_module5_triplets.py`.

### Word-level bootstrap of the gains

The $t$ interval of a gain treats the eight categories as the sample. `word_bootstrap_gain` asks instead how much a gain depends on which words the categories contain. It draws the words of each category with replacement, 1,000 times, repeats every rated pair as often as its two words were drawn together, and recomputes the difference of the two Spearman coefficients per category and in the pair-weighted mean. With `resample_categories` the eight categories are drawn too, the wider interval that also covers new categories. `pair_similarity_bootstrap.csv` holds both (column `resampled`) for every gain over $\{J\}$ and for the quarters beside the text.

Two limits belong beside every interval. The predictions stay fixed while the words are drawn, so the intervals leave out the variation of the fitted weights. The per-category intervals are exploratory, eight per model and comparison, of which some exclude 0 by chance. `check_module5_word_bootstrap.py` compares the weighted coefficient with Spearman's rho of the repeated rows.

### Pooled agreement, and intact against masked sentences

$\rho_W$ compares pairs inside each category. `pair_similarity_pooled.csv` gives beside it, for $J$, the quarters, $S$ and $s$, the Spearman coefficient over all 2,418 pairs at once and the same after subtracting each category's mean rank from both variables (`pooled_agreement`). The plain pooled value also rewards or punishes how a category's mean similarity lines up with its mean rating, which is a statement about eight category means and not about pairs. It is a robustness line, and $\rho_W$ stays the main value.

The runs on the masked sentences keep fewer words, 1,486 of the 2,418 pairs in GPT-2, so their values are not comparable with the intact ones over all pairs. `common_pair_cells` takes the pairs that both runs have, leaves out a category that keeps fewer than ten of them, and refits every cell on both conditions over exactly those pairs, under each of the three representative metrics. On the intact sentences it also gives the pooled agreement of every cell and the pooled agreement after removing the category means (`pooled` and `pooled_centred` in the column `condition`). A cell with several features needs one score per pair on a scale common to all categories, which `pooled_cell_scores` builds from the features ranked over all pairs and the weights that the within-category model learned without the pair's category, divided by the sum of their absolute values. For a cell with one feature this is the pooled agreement of the feature itself. The function needs two trees, so `core/thesis_figures.py` calls it, writes `common_pair_cells.csv` beside the figures and draws the values in the pair panel of the selected-metric figure. In GPT-2 the filled markers of that panel therefore rest on 1,486 pairs and differ from the $\rho_W$ over all 2,418 pairs in the tables, 0.443 against 0.342 for $\{J\}$. `check_module5_masked_pooled.py` covers both.

### Reliability of the profile similarity and the per-category figure

$S$ covers a narrow range, so its weak agreement with the ratings could come from noise. `profile_split_half_reliability` divides the expert units of every word at random into two halves, 50 times, computes $S$ for every rated pair in each half, and correlates the two orders within each category, corrected by Spearman-Brown to the full set size. It also gives the mean $S$ of the two halves of one word and of halves of two different words. A small expert set gives a rough profile and lowers $S$ in both halves alike, so a difference in set size alone already makes the two halves agree. `profile_reliability.csv` therefore repeats the measure with every larger set cut at random to the lower quartile of the set sizes (`expert_sets` = `equal size`), where identical true profiles give a reliability near 0. Only the units are resampled, not the probing sentences.

`per_category_agreement.csv` and `.png` give per category $\rho_k$ of the held-out $\{J\}$, $\{J, J_1..J_4\}$ and $\{S\}$, the partial $\rho_k$ of $S$ given $J$, the noise ceiling, and the pair-weighted mean in the last row. `check_module5_profile_reliability.py` checks the reliability on simulated profiles and every drawn point against its table value and row.

### Partial correlations of every feature

`ranker_partials.csv` and `pair_similarity_partials.csv` give the unique association of each feature with its target, the within-category partial Spearman of the README's *Correlations and permutation tests*. Every $J$, quarter, text and profile column, the raw and the count-matched profile of every metric, is tested under four control sets, none, $J$, $s$, and $J$ with $s$, leaving out a set that holds the feature's own role, so $J$ is read alone and given $s$, $s$ alone and given $J$, and every other feature under all four. Study A tests the columns of each reference against typicality with 9,999 draws within categories, and Study B tests the pair columns against the ratings with 9,999 Mantel draws, which permute the words inside each category (`pairs` the positions of the two words in the sorted list of the table's concepts). The partial measures what a feature holds beyond its controls without refitting a model, so it complements the cross-validated gain of the grid, and given $s$ it answers the text-controlled question for every metric without a cell per metric. The text control sets appear only with the text cells. `check_module5_inference.py` compares a row with `spearman_test` under the same draws.

### Study C, concept structure

**Target.** None. This study is fitted to nothing and predicts nothing, so it has no train and test split, no held-out category and no accuracy. Everything it reports describes the representation itself, scored against groupings it never saw. It has exactly two deliverables, one folder each.

**Input.** The scope's expert frame, re-keyed onto the block axis for the whole-model scope and left on its own axis otherwise, giving each item $c$ its layer profile $p_c$ over $B$ depth bins ($B = 12$ on GPT-2, $B = 28$ on Qwen3). Every word with a usable profile enters, category labels included. The study is self-sufficient from `scope.expert_df` and independent of the design frame studies A and B share, so it runs even at strict thresholds where those two have no rows left.

#### The dendrogram, and where its divisions appear

**How the tree is built.** Agglomerative, bottom up. Every word starts as its own cluster, and at each step the two closest clusters are merged, so a tree over $n$ words makes exactly $n - 1$ merges. The **height** of a merge is the distance between the two clusters at the moment they joined, under the linkage rule in use, and it is the only quantity the horizontal axis of the figure shows. Under `average` linkage, the winner on both architectures, that distance is

$$ d(A, B) = \frac{1}{|A|\,|B|} \sum_{a \in A} \sum_{b \in B} d(a, b), $$

the mean distance between every member of one cluster and every member of the other. Merges are made in non-decreasing height order, so the tree is drawn narrow near the leaves and wide near the root.

**When a division appears.** A division is a merge read backwards. Cutting the tree at height $h$ severs every link drawn beyond $h$, and what remains are the clusters that existed just before the first merge above $h$. Cutting for $k$ clusters is the same operation stated differently, since undoing the last $k - 1$ merges leaves $k$ groups, so the cut height sits just below the $(k-1)$-th largest merge height. The dendrogram figure draws that height as a dashed line and colors the branches by it.

That says where a division can be **taken**, not where one **exists**. For the second question the quantity is the gap between consecutive merge heights, written to `merge_heights.csv` as `height_gap`. A large gap means the next thing the algorithm had to join was much further away than anything it had joined so far, which is the signature of a division the data actually carries. A run of small gaps means the merges there cost nothing, so the groups they produce are an artefact of having to keep merging rather than a boundary. A tree whose gaps are all small has no natural number of clusters at all, and the honest reading of it is that the words form a gradient. The final merge is excluded from every "largest gap" statement, because it joins everything into one cluster and cutting there is not a division. Since `height_gap` is the rise of a merge over the one before it, a large gap on the row that leaves $k$ clusters marks a division into the $k + 1$ groups that existed before that merge, and `largest_height_gap_at_k` of `dendrogram_summary.csv` names the $k$ of that row.

**One dissimilarity per registered metric.** Study C sweeps `PROFILE_METRICS` exactly as sections 2.1 and 2.2 do, so every registered way of comparing two layer profiles gets its own tree and its own graph, and the choice of metric becomes visible rather than assumed. Every metric reports an agreement on a 0 to 100 scale with 100 meaning identical profiles, so one conversion serves all of them,

$$ d(a, b) = \frac{100 - S(a, b)}{100}. $$

For `js_distance` that is exactly $\sqrt{\mathrm{JSD}(p_a, p_b)}$, the Jensen-Shannon distance and a true metric on the simplex, so the default metric's numbers are unchanged by the sweep. The two signed metrics, `pearson` and `spearman`, run to -100 rather than 0, so theirs lands in $[0, 2]$. That is a scale difference rather than a problem, since average linkage and every rank statistic reported here are invariant to it, but it is the reason raw distances must never be compared across metrics. All eight are built in one pass by `layer_profile_metric_matrices`, which shares the profile build and the Jensen-Shannon tensor rather than recomputing them eight times.

One further space, `expert_set_jaccard`, is not a profile metric at all. Its dissimilarity is $1 - J(a,b)$ on the two words' expert SETS, the same Jaccard index sections 2.1 and 2.2 use, and it is the one space here that describes a word by **which** neurons it recruits rather than by **where along depth** it puts them. Clustering it with the identical machinery is what turns the set-versus-profile comparison into a controlled one: same words, same linkage, same cut, same scoring, only the description of a word changes. It also places more words than the profile spaces at strict thresholds, since a Jaccard is defined for a word holding a single expert while a layer profile needs `MIN_PROFILE_EXPERTS`.

One extra space, `js_distance_z`, carries the **count-matched null** of the default metric. It exists because of the confound stated in `helpers.layer_profile_matrices`: raw profile agreement is very largely a readout of expert-set **size**, correlating with the pair's smaller expert count at Spearman 0.965 on synthetic data carrying no true signal, so a tree built on the raw distance alone would recover "small-set words against large-set words" and present it as a discovery. One metric carries the control because the null is metric-agnostic by construction, so running it eight times would repeat the same check on eight monotone rescalings of the same profiles. Its scale is ordinal, the shift that makes it non-negative gives its zero no meaning, so it is read by average linkage and rank statistics only.

**Three candidate trees**, ranked by cophenetic correlation, which measures how faithfully a tree reproduces the distances it was built from and is therefore the criterion for which tree to read rather than a result. `average` and `complete` run on the distance matrix directly. Ward is **not** run on the distance matrix, because Ward's criterion is defined through Euclidean variance and a Jensen-Shannon matrix is not Euclidean. It runs instead on the square-rooted profiles $\sqrt{p_c}$, whose Euclidean distance is $\sqrt{2}$ times the Hellinger distance, which is the Euclidean space this problem legitimately has.

**One figure per deliverable.** Each metric produces exactly one dendrogram and one link graph. Every candidate tree is still scored, so the cophenetic ranking that picks one is evidenced, but only the winner is drawn, since three dendrograms per metric across eight metrics would be twenty-four near-identical figures answering a question the ranking CSV answers in one line. The drawn file is named after the winning linkage, `dendrogram_average.png`, `dendrogram_complete.png` or `dendrogram_ward_hellinger.png`, and average linkage wins in 98 of the 100 whole-model spaces of the two trees over the five thresholds, Ward and complete linkage once each. The merge-height curve and the cluster quality curve are likewise kept as CSVs, `merge_heights.csv` and `cluster_quality_by_k.csv`, and not drawn: they are diagnostics behind the numbers quoted in the Results section rather than things to display, and each can be redrawn from its own table without rerunning anything.

**Scoring the cut.** For every $k$ from 2 to 20, the cut is scored against the structure we expect (adjusted Rand and normalized mutual information against the categories, adjusted Rand against the abstraction level), against internal quality (silhouette, with the largest cluster's share beside it so a cut isolating four outliers is not read as a two-way structure), and against the confounds we do not want, through
$$ \eta^2 = \frac{\sum_j n_j (\bar{x}_j - \bar{x})^2}{\sum_i (x_i - \bar{x})^2} $$
for $x$ in turn the log expert count, the peak bin, the depth centre of mass, the profile entropy and Geary's C. A cut with $\eta^2 = 0.8$ on entropy and an adjusted Rand of 0.1 on the categories has grouped the words by shape, not by meaning.

**How to read the three numbers.** Each answers a different question about the same tree, and each one alone misleads.

- **Cophenetic correlation** asks *is the tree lying about the distances?* A dendrogram is a lossy summary: it claims two words are as far apart as the height where their branches first join, and this correlates that claim against the real distance over all pairs. 1 means nothing was lost in the squashing, 0 means the picture is unrelated to the data. It measures faithfulness to the input distances and **not** whether those distances carry anything, so a perfectly accurate map of an empty field still scores high. That is not hypothetical here: in GPT-2 `pearson` and `spearman` build the two most faithful profile trees and the two emptiest.
- **Adjusted Rand index against the categories** asks *did the tree rediscover the categories on its own?* It cuts the tree into as many groups as there are categories, then for every pair of words asks whether the tree and the category agree about putting them together. "Adjusted" means the agreement that random grouping would produce by luck has been subtracted off, so 0 is chance and 1 is an exact match.
- **$\eta^2$ on a descriptor** asks *what did the tree group by instead?* It is the share of that descriptor's variation across words that knowing a word's cluster lets you predict: 0 means the clusters are unrelated to it, 1 means the clusters simply are that descriptor. Read on the depth centre of mass, it says how much of "where in the network this word's experts sit" the clustering has captured.

Read together they are the finding of this study in one line: an adjusted Rand of 0.073 beside an $\eta^2$ of 0.694 on depth (GPT-2 at AP 0.6) says the clusters carry almost nothing about what a word means and a great deal about where in the network it lives.

**The tree's diagnostic.** `category_separation.csv` and `level_separation.csv` ask how well the groups we already believe in survive in the same distance space, so a low agreement between tree and categories can be attributed either to the tree or to the groups. For each group the separation is the mean distance from a member to a non-member minus the mean distance among its own members, with a two-sided $p$ value from 9,999 reassignments of the labels over the words, drawn from a generator of its own, $p = (1 + \#\{|\Delta_b| \ge |\Delta|\})/(1 + 9{,}999)$, centred at zero, the separation any group has in expectation under random labels, with floor 0.0001. The `ALL GROUPS` row averages the separation over the groups of at least two words and tests that mean on the same reassignments. A group of one word has NaN. `CLUSTER_SEED` seeds the MDS layouts of the link graphs alone. The permutation null is mandatory rather than optional here, since the groups are very unequal in size (8 label words against 198 members, categories of 20 to 32) and a plain comparison of means would reward the small groups by construction.

**Guards at strict thresholds.** A word enters the study only if `layer_profile_matrices` could build a profile for it, which needs `MIN_PROFILE_EXPERTS = 2` experts. That helper marks a word it could not place by filling its whole row **and column** with NaN, so usability must be read off the DIAGONAL: a usable word sits at distance 0 from itself, an unusable one at NaN. Testing whether a whole row is finite would be wrong, because one unusable word puts a NaN in every other word's row and collapses the usable set to nothing.

How much this matters grows quickly with the threshold. Every scope keeps all 206 words at AP 0.5. In GPT-2 the `attn.c_proj` scope keeps 205 at AP 0.6 and 181 usable profiles among 190 words with experts at AP 0.7, and `mlp.c_proj` 188 among 199 at AP 0.7, while every Qwen3 scope still keeps all 206. The sublayer scopes do not run at AP 0.8 and 0.9, which `DETAILED_AP_THRESHOLDS` leaves out, and at AP 0.9 the whole model keeps 172 usable profiles among 195 words in GPT-2 and all 206 in Qwen3. Two consequences are handled rather than assumed away. A dissimilarity space with no more usable words than the $k = 8$ cut asks for is skipped with a warning, since the cut height it would draw is not defined, and the rest of the study proceeds. A labelling with fewer than two distinct groups among the survivors, which is what the abstraction level becomes once every category-label word has dropped out, yields NaN for its separation and agreement columns rather than an exception. Every scope therefore contributes the same columns to `sublayer_comparison.csv`, with NaN where a deliverable could not run.

#### The link graphs

Figure 4 of Fedzechkina's ExpertLens paper (`temp_docs/thesis/cited_papers/fedzechkina2025expertlens.pdf`) draws the concept structure of the expert space as a node-link diagram, one node per concept with edge thickness carrying the Jaccard similarity of the two concepts' expert **sets**, and reads three things off it: that within-domain concepts are densely connected, that cross-domain edges are sparser, and that the cross-domain edges which do survive are meaningful, its examples being "driver" reaching "bus" and "vehicle" and "racing" joining sports to vehicles. Note that this figure is a node-link diagram and not an MDS, which is easy to misremember.

**Modules.** `graph_modules` divides each link graph into modules by Louvain modularity maximization on the edge weights, resolution 1, keeping the partition of highest modularity over 100 seeds. Words and edges are sorted before each run, since the algorithm visits them in the order given. The modules are compared with the categories over the 198 members, the eight category names taking part in the graph but not in the scores. Purity is the share of members whose module's most frequent category is their own, with its mean and one-sided $p$ over 1,000 reassignments of the categories. It rises by itself with the number of modules, so the two graphs are compared on the adjusted Rand index, which corrects for chance and for the number and size of the modules. `concept_graph_modules.csv` lists the words of every module, and `linkgraph_summary.csv` holds the scores (`n_modules`, `modularity`, `module_purity`, `module_null_purity`, `module_p`, `module_adjusted_rand`, and the mean and standard deviation of the index over the partitions of all the seeds). `check_module5_graph_modules.py` covers them. The partition uses networkx, which comes with torch.

**The print version.** `plot_link_graph`, called by `core/thesis_figures.py`, draws the stored edges without the words at half the print width. It takes the positions from the links themselves (a spring layout with a fixed seed) and not from the MDS described below, so linked concepts lie close to each other. Links across categories are dark, the link between a category name and one of its own members counts as within, and a stronger link is a thicker line.

The figure is drawn here twice, on the two similarities this pipeline has, so the geometries can be read side by side:

- `expert_set_jaccard`, the quantity the paper uses, which asks **which** neurons two words share
- `layer_profile_agreement`, the quantity every profile-based module here uses, which asks **where** along depth two words put their experts

Three adaptations are needed and each is deliberate. First, the paper draws 40 concepts in 10 domains and can afford every edge, while this dataset has 206 words and 21,115 pairs, which at any global threshold is either a hairball or an empty canvas, so each node keeps its `GRAPH_NEIGHBORS = 3` strongest partners and an edge kept by either endpoint is kept once. That asymmetry is intended, since dropping an edge one concept counts among its strongest because the other does not would hide exactly the hub structure the figure exists to show. Second, node positions come from a 2-D metric MDS rather than from a force layout, which with 206 words would be unreadable and would change with the seed. Each graph is laid out by the same quantity its own edges carry, since a layout from another quantity would place strongly connected words far apart. MDS appears in this module for that one purpose, and nothing about stress or dimensionality is written out because the embedding is furniture here rather than a result. Third, the expert-set Jaccard is computed on the scope frame and not the depth-aggregated one, since a set is unordered and block aggregation would merge distinct units of one block into one bin and inflate every overlap.

The paper's qualitative claims are then made countable. `concept_graph_domain_structure.csv` compares the observed share of edges joining two words of one category against the share obtained when the category labels are reassigned over the words, 9,999 times from a generator of its own, which preserves the graph and the category sizes and destroys only the assignment, mirroring the resampled-domain baseline the paper uses for the same question. `null_within_category_pct` and `null_sd_pct` are the mean and standard deviation of the reassigned shares. The p is two-sided, centred at the share expected under random labels, $\sum_k n_k(n_k-1)/(N(N-1))$ with $n_k$ the words of category $k$ and $N$ their total, and floored at 0.0001. It is reported over all edges and over the strongest quartile separately, since the figure draws attention to the thick edges and a structure carried only by the weak ones would be a different claim. The edge list additionally carries `same_first_token`, whether the two words open with the same token of the model's tokenizer, read from `assets/concept_tokens.csv` (`dataset_and_metadata.md`, section 12), because a neuron that is an expert for a written FORM rather than for a meaning would join words like tuxedo and trolley across domains, and the column makes that alternative countable instead of leaving it to be assumed away. One word in two categories, squash, is never flagged, and the column is empty when the table lacks the architecture. `linkgraph_summary.csv` counts the flagged edges across categories in `cross_category_same_first_token`.

### Study D, depth-resolved overlap

Whole-model scope only, in `5.4_depth_resolved_overlap/`, run after Study B on the pairs Study B fitted and on Study A's design frame. It locates along depth, one block at a time, the overlap that follows the ratings and the overlap that follows the written form, and it predicts nothing.

`overlap_by_block.csv` has one row per block, with `quarter` counted from 1 as in the band columns, `pair_rho`, the within-category Spearman of the pairs' Jaccard index inside the block with the rated similarity, `pair_rho_given_text`, the same partial on the text similarity, empty without text, `typicality_rho`, the within-category Spearman of each member's Jaccard index with its category name inside the block with typicality, and the shared and union units of the rated pairs in the block, each with its share of the total. The coefficients are descriptive and carry no p.

The same file also holds a size-matched null for each block, because a block holds a small part of the expert units and a small set lowers any rank correlation by itself. `zero_share` is the share of rated pairs that share no unit inside the block. A random set takes units from the whole model in random order until it holds as many expert rows over the rated pair words as the block, and Study D draws 200 such sets per block with seed 0 (`DEPTH_NULL_DRAWS`, `DEPTH_NULL_SEED`). `random_pair_rho_mean`, `random_pair_rho_low` and `random_pair_rho_high` give the mean and the 2.5th and 97.5th percentiles of their within-category Spearman with the ratings, the `random_pair_rho_given_text_*` columns the same for the text partial, empty without text, and `random_zero_share` the mean share of rated pairs that share no unit in a random set. A block above `random_pair_rho_high` follows the ratings more than any set of its size from every depth, so the comparison reads depth apart from size. A second set of 200 draws with the units in another order (`temp_docs/depth_gap_2026-11-11/`) moves the random means by up to 0.005 and the bounds by up to 0.011, the Monte Carlo error of 200 sets, so a block is read as outside the range only beyond that margin.

`shared_unit_depth.csv`, `same_token_pairs.csv` and `same_token_summary.csv` locate the units shared by member pairs. The pairs fall into four groups, pairs within one category, pairs across categories whose words open with the same token, pairs across categories that share only the first letter, and the other pairs across categories, the last group holding every pair across categories without a shared first token, the first-letter pairs included. One word in two categories belongs to no group. `shared_unit_depth.csv` counts per block the shared units of each group and every unit of the members, each with its share of the group's total. `same_token_pairs.csv` gives per same-token pair its Jaccard percentage, its percentile among the member pairs across categories, its shared units, their mean depth $\ell / (L - 1)$ for a unit in block $\ell$ of $L$, and their share in the last quarter. `same_token_summary.csv` gives per group its pairs, the pairs in which at least one word holds an expert (`n_pairs_with_experts`, the pairs the mean reads, fewer than all only where words lack experts, as on the context-only trees), the mean Jaccard percentage, its ratio to the other pairs across categories and the depth of the shared units. The three files need the token table and are skipped with one warning without it.

`overlap_by_depth.png` draws, on the top panel, `pair_rho` and its text partial per block ("This block's units", "This block's units, text partialled out") against the whole-model $\rho_W$ of $J$ and its text partial as dashed lines ("All units (whole model)", "All units, text partialled out"), which equal the `jaccard_pct` rows of `pair_similarity_partials.csv` with the controls none and text. A shaded band gives the 95% range of the random sets ("Random units of the block's size, 95% range") where the file holds it. The bottom panel draws per block the share of each group's shared units, with the members' own expert units as the reference, and the quarter boundaries are light rules, named in the x label. A block holds 4.6% to 16% of the expert units in GPT-2, so the dashed lines compare a block with a set six to twenty-two times larger, see *What depth adds to the Jaccard index* for why they sit above every GPT-2 block and below some Qwen3-1.7B-Base blocks. `check_module5_depth_resolved_overlap.py` covers both tables on a synthetic model, the random sets (each reaches the block's count and loses it without its last unit, the same seed gives the same range) and the figure's labels, band and width.

### Study E, category decoding

Whole-model scope only, in `5.5_category_decoding/`, after the design of `temp_docs/category_decoding_pilot_2026-11-12/design.md`. Studies A and B find that the depth profile adds little to the Jaccard index against typicality or pair similarity, which are orderings inside a category. Study E asks the question between categories: does the block profile of a member carry the category it belongs to? It reads `scope.expert_df` directly, like Study C, so it runs even when the design frame is empty.

**Members and representation.** The members are the level-2 words with a category, 198 on the current dataset. A member enters when it holds at least `MIN_PROFILE_EXPERTS` experts and has a token count and a frequency. Its block profile is

$$p_{c\ell} = \frac{N_{c\ell}}{n_c}, \qquad n_c = \sum_{\ell=1}^{L} N_{c\ell},$$

where $N_{c\ell}$ is the number of experts of member $c$ in block $\ell$, the sub-layers summed within each block, and $L$ is 12 for GPT-2 and 28 for Qwen3-1.7B-Base. The whole model is the primary representation because it pools every expert of the member, so its profile is the most precise estimate on the same $L$ bins that a single sub-layer has.

**Decoder.** An L2-penalized multinomial logistic regression with $C = 1$ (`DECODING_C`), standardized features and class weights inversely proportional to category size, so every category counts equally. The penalty is fixed rather than tuned, since the default is near optimal for a non-sparse decoder on a few hundred samples (Varoquaux et al. 2017) and tuning would need a nested loop for no gain in the question asked.

**Confounds.** Three properties of a word could separate categories without being depth structure: the expert count $n_c$, the number of tokens $t_c$ of the word in its mid-sentence form (`assets/concept_tokens.csv`) and the Zipf frequency $f_c$ in the model's training corpus (`frequency_zipf_openwebtext_lemma` for GPT-2, `frequency_zipf_fineweb_lemma` for Qwen3-1.7B-Base, the configuration's `frequency_corpus`). Within each training fold every profile column is regressed on them and replaced by its residual,

$$\tilde{p}_{c\ell} = p_{c\ell} - \hat{\beta}_{\ell 0} - \sum_{j=1}^{J} \hat{\beta}_{\ell j}\, B_j(\log n_c) - \hat{\gamma}_{\ell}\, t_c - \hat{\delta}_{\ell}\, f_c,$$

where $B_1, \dots, B_J$ is a cubic B-spline basis of the log expert count with 5 knots at the training quantiles (`CONFOUND_KNOTS`), and the coefficients $\hat{\beta}$, $\hat{\gamma}$ and $\hat{\delta}$ are least-squares estimates on the training rows only. The test rows are corrected with the training coefficients, so no information about them enters the fit (cross-validated confound regression, Snoek et al. 2019). The spline is needed because the profile depends on the count nonlinearly: with a linear term, synthetic profiles driven by the count alone still decoded well above chance in the pilot. A single sub-layer uses its own expert count.

**Validation.** Stratified five-fold cross-validation (`DECODING_FOLDS`) repeated with ten split seeds, 0 to 9 (`DECODING_REPEATS`), the same seeds for every feature set and representation, so their accuracies are paired. Each repetition pools the out-of-fold predictions of its five folds and scores them by balanced accuracy,

$$\mathrm{BA} = \frac{1}{K}\sum_{k=1}^{K} \frac{\#\{c \in k : \hat{y}_c = k\}}{n_k},$$

the mean recall over the $K = 8$ categories, where $n_k$ is the number of members of category $k$ and $\hat{y}_c$ the predicted category of member $c$. Chance is $1/K = 0.125$ for any decoder. The reported value is the mean over the ten repetitions, with their standard deviation, minimum and maximum.

**The count-stratified permutation null.** Confound regression removes the part of the profile that the confounds predict on average, but not a dependence of the spread of the profile on the count. Since categories differ in expert count, that leftover can still be decoded: on synthetic profiles driven by the count alone, the balanced accuracy is 0.375 with the confounds kept and still 0.18 after the regression, above the 0.125 of freely permuted labels. The null therefore reassigns the categories only among members of similar expert count. The members are sorted by expert count, cut into consecutive strata of five (`COUNT_STRATUM`), and the labels are permuted within each stratum, which keeps the association of category with count and destroys any other (a conditional permutation test, Berrett et al. 2020). Each of the $B = 1{,}000$ reassignments (`DECODING_PERMUTATIONS`, seed 0) reruns the whole procedure, confound regression, ten repetitions of five folds and the decoder, and the p is

$$p = \frac{1 + \#\{b \le B : \mathrm{BA}_b \ge \mathrm{BA}\}}{1 + B},$$

one-sided since only accuracy above the null is evidence (`upper_permutation_p` in `utils/statistics.py`). The table gives the mean and 95th percentile of the null, and the selectivity $\mathrm{BA} - \overline{\mathrm{BA}}_{\text{null}}$, the accuracy above what the count leaks. On the count-only synthetic data this null has p 0.40, while a category signal planted in one quarter of depth keeps the smallest p (`check_module5_category_decoding.py`). The permutations run in parallel over every core (`DECODING_JOBS`).

**Feature sets of the whole model.** `decoding_accuracy.csv` has one row per feature set: the profile with the confounds regressed out (`profile`, the headline), the profile with every other combination of the three confounds regressed out (`removed_size_tokens`, `removed_size_frequency`, `removed_tokens_frequency`, `removed_size`, `removed_tokens`, `removed_frequency`), the profile with none regressed out (`profile_raw`), the confounds alone, the spline basis of the log count with the other two (`confounds`), the centre of mass $\sum_\ell p_{c\ell}\,(\ell - 1)/(L - 1)$ and the entropy $-\sum_\ell p_{c\ell} \log p_{c\ell} / \log L$ with the confounds regressed out (`descriptors`), and each quarter of depth with the confounds regressed out (`quarter_1` to `quarter_4`, the blocks of `depth_bands`, the quarter's proportions not renormalized). The profile, the descriptors and the quarters are tested against the count-stratified null, the quarters also against the maximum over the four quarters on each reassignment (`null_max_p95`, `p_max`), which controls the family of four (Nichols and Holmes 2002). Every row other than the profile carries its paired comparison with the profile on the same splits (`mean_difference_vs_profile`, `t_vs_profile`, `p_vs_profile`), so the table answers whether the whole profile carries more than its centre of mass and entropy, and more than any one quarter.

**Paired comparisons.** Two decoders scored on the same splits are compared on the 50 fold-level differences $d_i$ of their balanced accuracies by the corrected resampled $t$ (Nadeau and Bengio 2003, Bouckaert and Frank 2004),

$$t = \frac{\bar{d}}{\sqrt{\left(\frac{1}{kr} + \frac{n_{\text{test}}}{n_{\text{train}}}\right)\hat{\sigma}^2_d}}, \qquad \text{df} = kr - 1,$$

with $k = 5$ folds, $r = 10$ repetitions, $\bar{d}$ and $\hat{\sigma}^2_d$ the mean and sample variance of the differences and $n_{\text{test}}/n_{\text{train}} = 1/4$. The correction term accounts for the overlap of training sets across folds, which makes the plain paired $t$ far too liberal (`corrected_resampled_t` in `utils/statistics.py`).

**The sub-layer comparison.** At the thresholds in `DETAILED_AP_THRESHOLDS`, every sub-layer type is decoded on its own block profile, with its own expert count as a confound and its own count strata. A sub-layer enters only when it keeps at least 90% of the whole model's usable members (`MIN_SUBLAYER_COVERAGE`), so one sparse sub-layer cannot shrink the comparison, and all entering representations, the whole model included, are decoded on the members usable in every one of them and on the same splits. `sublayer_decoding.csv` gives per representation the balanced accuracy, the null, the p and its Holm adjustment over the representations, the accuracy with the confounds kept and of the confounds alone, and the median expert count. `sublayer_decoding_tests.csv` holds two families of paired comparisons, each sub-layer against the whole model (`representation_b` minus `representation_a`, so a positive difference means the sub-layer decodes better) and every two sub-layers, with the Holm adjustment inside each family. The whole model and a sub-layer have the same $L$ bins on the block axis, so a whole-model advantage is the precision of more experts, not a finer resolution.

**Every combination of the confounds, and what the expert count leaves in the shape.** Two checks accompany the headline row. The rows `removed_*` regress out only the confounds they name, `size` being the expert count, so that with `profile` (all three) and `profile_raw` (none) the table holds all eight combinations. Without the expert count the regression is linear, since the spline applies to the count alone (`adjusted_linear`). They are sensitivity rows without a permutation null, and their paired p against the headline is not adjusted over the combinations. On the v3 trees at AP 0.6 (Qwen3-1.7B-Base / GPT-2) the accuracy is 0.507 / 0.290 with all three removed, 0.528 / 0.284 with size and tokens, 0.507 / 0.312 with size and frequency, 0.526 / 0.359 with tokens and frequency, 0.517 / 0.333 with size, 0.523 / 0.362 with tokens, 0.548 / 0.360 with frequency and 0.559 / 0.367 with none. In GPT-2 only the expert count matters, 0.284 to 0.333 whenever it is removed and 0.359 to 0.367 whenever it is not. In Qwen3-1.7B-Base no combination differs from the headline (every p at least 0.20). `decoding_count_shape.csv` (`count_shape_correlations`) correlates the expert count with four descriptions of the profile's shape, its entropy, its largest block share, its empty blocks and its center of mass, within the categories and pooled over the members. The proportions of a small set are rougher, which lowers their entropy by itself, so the same correlations are repeated with every set cut at random to the smallest one, the mean over 50 draws (`_equal_size`).

**Patterns and confusions.** `decoding_patterns.csv` gives the activation pattern of every category over the blocks, from the headline decoder fitted on all members, $A = \hat{\Sigma}_x W^\top \hat{\Sigma}_s^{-1}$ (Haufe et al. 2014), where $\hat{\Sigma}_x$ is the covariance of the standardized residual profiles, $W$ the $K \times L$ weight matrix and $\hat{\Sigma}_s$ the covariance of the decoder scores, taken as a pseudo-inverse since the scores sum to zero. A pattern, unlike a weight, reads as where a category's profile departs from the others. `decoding_confusion.csv` counts the held-out predictions of the headline decoder pooled over the ten repetitions, with each true category's row as proportions.

**Figures.** `category_decoding.png` draws per feature set and per representation the ten repetitions as light dots and their mean as a large one, the null up to its 95th percentile as a shaded bar and chance as a dashed line, the whole-model feature sets and the sub-layers in two panels. `decoding_patterns.png` draws the balanced accuracy of each quarter over its blocks, with the 95th percentile of the maximum over quarters under the null, above the activation patterns as a heatmap of categories by blocks. `decoding_confusion.png` draws the confusion proportions as percentages.

The tables of every repetition (`decoding_repetitions.csv`, per feature set and representation) and of every fold (`decoding_folds.csv`) and the null of every tested feature set (`decoding_null.csv`, with `quarter_max`) are kept so that any number above can be recomputed. A full run with the sub-layer comparison takes about three minutes on GPT-2 and five on Qwen3-1.7B-Base per threshold with all CPU cores, most of it in the permutations, and loading the experts adds under a minute. `check_module5_category_decoding.py` checks the corrected $t$ and Holm against hand computations, that the confound regression is fitted on the training rows only, the counts per block, chance on unrelated labels, the count-only and planted synthetic cases and the whole study end to end.

### What each feature adds, the added-value figure

At the scope root, `added_value_deltas.csv` holds per held-out category the gain of $\{J, S\}$, $\{J, z\}$, $\{J, J_1..J_4\}$ and $\{J, s\}$ over the $\{J\}$ cell of the same arm, the accuracy difference under each reference of Study A and the $\rho$ difference of Study B, with $S$ and $z$ on `SUMMARY_METRIC`. `added_value.csv` gives per arm and cell the mean difference with its 95% $t$ interval, the categories improved and tested and the paired $p$, and `added_value.png` draws them, one panel per reference of the one study, the mean as a dot on its interval and the categories as light dots, $\{J, s\}$ in grey as the positive control. It is the module's headline figure. A depth feature adds value where its interval clears zero, and $\{J, s\}$ shows that the comparison can see a gain when there is one. `check_module5_added_value.py` checks the table against its per-category differences and the panels.

### Every cell under one metric per group, the selected-metric figure

`typicality_ranker_comparison.png` and `pair_similarity_comparison.png` draw every cell under every registered metric, 44 rows per arm, which is the full record but too much for a page. The eight metrics fall in three groups by what they compare (`PROFILE_METRIC_GROUPS`, see the module 2 page): the overlap of proportions block by block (Jensen-Shannon divergence and distance, Hellinger, weighted Jaccard), the pattern across blocks (cosine, Pearson, Spearman) and the distance along the network (Wasserstein, the only metric reading block order). Inside a group the metrics give close values, so one metric per group carries the comparison. Each group's representative (`REPRESENTATIVE_PROFILE_METRICS`) is its best metric by mean rank inside the group over nine results of modules 2 and 5 on the two trees at AP 0.6 (`temp_docs/profile_metric_groups_2026-11-11/`, a one-off, the ranks below recomputed on the current trees): the Jensen-Shannon divergence at 2.36 against 2.44 for the distance, 2.50 for the weighted Jaccard index and 2.69 for Hellinger, cosine at 1.50 against 2.17 for Pearson and 2.33 for Spearman, and Wasserstein alone. The weighted Jaccard index leads its group in Qwen3 (2.22 against 2.61) and the divergence in GPT-2 (2.11 against 2.78), and cosine ties with Pearson in Qwen3 (1.89), so both choices are close.

At the scope root, `selected_metric_comparison.csv` holds every cell of Studies A and B that carries no profile feature or carries one of the three representatives, with the columns `study`, `reference`, `model`, `metric`, `metric_group` and `value`, the value being the ranking accuracy on the held-out categories for Study A (`accuracy` of `ranker_comparison.csv`) and $\rho_W$ for Study B (`mean_category_spearman` of `pair_similarity_comparison.csv`), 19 rows per arm. `selected_metric_comparison.png` draws it in two panels, the typicality ranking with its two references (filled for the category name, hollow for the other members) beside the pair similarity, one row per cell in the thesis notation, from $\{J\}$ to $\{J, s\}$, one marker per metric (circle for the divergence, square for cosine, triangle for Wasserstein), a diamond for the cells without $S$ or $z$, the value of $\{J\}$ as a dashed line (for the ranking, with the category name), chance as a dotted line (0.5 and 0), the noise ceilings as solid lines (for the ranking 0.93, `ranking_ceiling` of the typicality's reliability over 100 random halves of the raters, $0.5 + \arcsin(\sqrt{R})/\pi$ under normality, against 0.86 between two halves), chance as a dotted line in Study A, the noise ceiling as a solid line in Study B and a rule above the two text cells, the legend under the panels. In the thesis figure the pair panel holds the pairs that the intact and the masked runs share, with four values per cell and metric told apart by the fill of the marker: filled within categories, hollow on the masked sentences, tinted pooled, and hollow with a dot pooled after removing the category means. The two thesis figures share one legend, drawn under the last. `check_module5_metric_groups.py` checks the groups, the table against its inputs and the figure.

### The block axis

$S$ and $z$ are computed on the block-aggregated layer profile, 28 bins on Qwen3 and 12 on GPT-2, in place of the flat 196 and 48. Mechanically this wraps the expert frame at the call sites in modules 2 and 5 as `layer_profile_matrices(to_block_axis(df), items)`. Note that only the profile helper sees the aggregated frame. The Jaccard helpers keep the raw frame, because Jaccard reads neuron identity and relabelling blocks would collide units across sublayers and inflate every intersection.

Two arguments motivate the change, and neither is about depth ordering. The Jensen-Shannon divergence

$$\mathrm{JSD}(p, q) = H\!\left(\tfrac{p+q}{2}\right) - \tfrac{1}{2}\big(H(p) + H(q)\big)$$

with $H(p) = -\sum_\ell p[\ell] \log_2 p[\ell]$ the Shannon entropy in bits, sums over bins independently and never touches bin adjacency, so it is permutation invariant and neither axis measures depth in the ordered sense.

What changes is what a bin means. On the block axis a bin is a transformer block and nothing else, so $S$ reads as agreement in depth allocation. On the flat axis a bin is a block crossed with a sublayer, since `build_layer_mapping_from_layers` numbers layers as `block * n_sublayers + sublayer_position + 1` and indices 1 to 7 are all block 0 on Qwen3, so $S$ there confounds allocating deep with allocating to a particular projection type.

What also changes is estimation noise. Plug-in entropy bias on a $K$-bin histogram estimated from $n$ samples is approximately $(K-1)/(2 n \ln 2)$ bits. Moving from $K = 196$ to $K = 28$ reduces it sevenfold, and because it scales as $1/n$ it falls hardest on small expert sets, which is exactly the confound $z$ exists to remove. The flat axis is the more contaminated of the two estimators.

**Blast radius.** Applying `to_block_axis` to a single-sublayer frame is an identity relabel, since such a frame already holds exactly one layer per block. Every `sublayers/` scope is therefore numerically unchanged, which is verified empirically rather than only argued, and block aggregation preserves each word's total expert count, so `MIN_PROFILE_EXPERTS` gating and the resulting row sets are unchanged as well.

**Sensitivity.** One line re-runs `jaccard_profile` on the flat axis in both studies, at `REFERENCE_AP` and in the whole-model scope only, written to `axis_sensitivity.csv` in each study folder. Its purpose is to show that the axis choice is not load bearing, not to characterize the flat axis, so it is not swept across thresholds or scopes and it is not a grid cell.

### Centroid construction

For concept $c$ in category $k$ with members $M_k$, every reference quantity is built from $M_k \setminus \{c\}$. Leaving the concept out is not optional. In a twenty-member category a concept otherwise supplies five percent of the object it is scored against, the inflation is larger in smaller categories, and the feature becomes part self-similarity. Members below `MIN_PROFILE_EXPERTS` are excluded from the member list, so a one-expert word neither receives a profile score nor contaminates its category's centroid.

The Jaccard counterpart is the mean Jaccard to the other members,

$$J_{\text{mem}}(c) = \frac{100}{|M_k| - 1} \sum_{m \in M_k \setminus \{c\}} \frac{|E_c \cap E_m|}{|E_c \cup E_m|},$$

which is also the model counterpart of how the human typicality proxy was built, since that averaged each word's row of the human similarity matrix.

The profile counterpart is the agreement with the leave-one-out centroid $\bar{p}_{-c} = \frac{1}{|M_k| - 1}\sum_{m \neq c} p_m$, using the same transform so it lands on the same scale as $S$,

$$S_{\text{cen}}(c) = 100\left(1 - \sqrt{\mathrm{JSD}(p_c,\ \bar{p}_{-c})}\right).$$

**The count-matched score $z_{\text{cen}}$.** This is the same construction as the label-word $z$, applied to the concept-by-category agreement matrix. Build $S_{\text{cen}}[c, j]$ for every concept and every category, leave-one-out on the diagonal only. Place each entry at the coordinate $(\log n_c,\ \log N_j)$ where $N_j$ is the pooled expert count of centroid $j$, then standardize each entry against its $k$ nearest entries in that space with itself excluded, reusing the pair null's neighbourhood rule of `NULL_NEIGHBOR_FRACTION = 0.01` clipped to $[40, 300]$. The reference set is dominated by foreign entries, exactly as the label-word $z$'s reference set is dominated by unrelated word pairs, and

$$z_{\text{cen}}(c) = \frac{S_{\text{cen}}[c, k] - \mu(\text{reference})}{\sigma(\text{reference})}.$$

The coordinate is in FIXED ORDER, which is the one place this departs from the pair null. That function places a pair at $(\log \min(n_a, n_b),\ \log \max(n_a, n_b))$ because the two words of a pair are exchangeable and the coordinate has to be invariant to their order. A concept and a centroid are different kinds of object and are never exchanged, so the two counts enter in a fixed order and that order carries meaning. The coordinate construction is therefore a parameter of the shared `count_matched_z` helper rather than duplicated neighbourhood logic, and `check_module5_centroid_features.py` pins per-row equality against a fixed-order rebuild on a fixture where the concept outweighs its centroid, so a symmetrized implementation fails visibly.

**Why not a margin.** An own-centroid agreement minus the mean of the seven foreign ones was considered in place of $z_{\text{cen}}$. It asks whether a concept is closer to its own centroid than to the alternatives, while $z_{\text{cen}}$ asks how close it is to its own centroid given the counts, the question the label-word $z$ asks of the label. The count-matched construction transfers to a centroid because the binding sample size of the comparison is $n_c$ alone, since the centroid pools the experts of every other member and is never the noisier side. In the output tables it is the `centroid_profile_<metric>_z` column, and $z_{\text{cen}}$ is the name of the construction rather than of a column.

### The metric registry

`PROFILE_METRICS` in `modules/shared_layer_profile_measures.py` maps a metric name to a function taking a row-normalized profile matrix $P$ of shape $(n, K)$ and an optional second matrix $Q$ of shape $(m, K)$, returning the $(n, m)$ cross agreement matrix, or the square $(n, n)$ case when $Q$ is omitted, oriented so that higher always means more similar. The cross form is what lets the centroid features run through the same registry function instead of a private similarity helper.

Orientation is the entire contract. Scale is deliberately not part of it, because every consumer either standardizes the feature or ranks it, and forcing each metric onto a percentage scale would manufacture false comparability between quantities with different geometry. `check_profile_metric_registry.py` iterates the registry and asserts the orientation on a fixture, so future metrics are covered without new test code.

The registry holds eight entries, `js_distance`, `wasserstein`, `cosine`, `pearson`, `spearman`, `js_divergence`, `hellinger` and `profile_jaccard`, all defined in module 2's profile metric registry, which also groups them into the divergence, correlation, order-reading and L1 families and explains why their raw scales are not comparable. `DEFAULT_PROFILE_METRIC` names `js_distance`, defined as $100(1 - \sqrt{\mathrm{JSD}})$ exactly as section 2.1 defines it, and `ACTIVE_PROFILE_METRICS` keeps it first. Module 5's summary row and its one-metric figures report `SUMMARY_METRIC`, the Jensen-Shannon divergence `js_divergence` of Chapter 4. `layer_profile_matrices` takes a `metric` parameter defaulting to that name and dispatches through the registry. `ACTIVE_METRICS` in module 5 lists the metrics the grid is instantiated on and is `ACTIVE_PROFILE_METRICS`, shared with sections 2.1 and 2.2, so one edit changes what the whole pipeline computes. Registering a metric and listing it there instantiates every cell of both studies on it and touches nothing else. The grid generates five cells per metric plus four metric-free cells, the Jaccard index, its quarters, the text and the Jaccard index with the text, the last two only where probing sentences exist, so at eight metrics each study fits 44 cells (42 without text) per reference, against 9 with one metric. The GPT-2 v3 run of module 5 at AP 0.6, every scope with the permutation tests of the partial tables, took 4 min 28 s. The count-matched null is already metric-agnostic, since it standardizes whatever agreement matrix it is handed against count-matched reference entries, so every registered metric gets its $z$ column and its $z_{\text{cen}}$ column for free.

Wasserstein is the only registered metric that reads the ORDER of the bins, every other one being permutation invariant like the Jensen-Shannon distance. It is therefore meaningful only on the block axis, where adjacent bins are adjacent depths, and would be meaningless on the flat axis, where adjacent bins are different sublayer types of the same block. The block-axis decision above is what makes the metric extension coherent at all.

The metric a figure describes is never left implicit. `_display_metric` returns `SUMMARY_METRIC` whenever that metric is active, so the three diagnostic figures that can only draw one metric at a time, the per-category dumbbell, the accuracy-by-gap curve and the pair-error grid, draw exactly the metric the cross-scope summary row reports, whether a new metric is appended to `ACTIVE_METRICS` or prepended to it. The two cells those figures compare are `HEADLINE_CELLS`, $\{J\}$ and $\{J, S\}$. The pair-similarity figure selects its rich cell on the `(model, metric)` pair for the same reason, rather than on whichever row of the grid order carries the model name first. Each of those titles or legends names the metric as soon as more than one is active, so a single-metric figure reads as it does today and a multi-metric one is unambiguous.

### Design rationale, why the grid has no raw distribution

Four raw-distribution feature sets and two subchapters were removed by the restructure of the module, and their findings are the reason the design has the shape it has. They were measured on an early run whose values these pages do not report, so only their direction is kept here, and the features are **not generated by the current code**.

**The category-identity shortcut, which is why Study A is a ranker.** A per-concept regression on the profile difference from the parent appeared to help substantially, its cross-validated $R^2$ almost tripling. Pair differencing cancels the parent term algebraically, and in the differenced form that same distribution scored near chance alone and dragged the Jaccard ranking down by several points. A distribution that fails there cannot have been carrying depth information when it appeared to help the per-concept form. The general lesson, that any per-concept feature carrying a category-level component is suspect until it is tested with whole categories held out, is why the surviving typicality study is a ranker and why the per-concept regression is kept only as a baseline column beside it.

**Resolution degrades the raw distribution rather than rescuing it, which is why no raw distribution is carried.** Raising the profile from 28 bins to 196 moved the standalone feature to chance and lowered the Jaccard combination further, significantly below Jaccard alone. Since the finer axis is the one retaining sublayer identity, where module 1 locates the categorical signal, this is evidence that a concept's typicality is not written in where its experts sit even though category membership clearly is. Seven times the parameters on the same rated pairs converted what little the coarse profile held into variance, so the grid carries the two scalar agreement measures and no raw distribution at all.

### The whitened profile, considered and declined

A defensible alternative confound control is the whitened profile, per-bin standardization of the layer distribution across words, which is standard in the representational similarity literature. It is recorded here as considered and DECLINED, with its reasoning, rather than silently omitted, and it is **not generated by the current code**.

Per-bin standardization across words targets the SHARED-BACKGROUND confound, that every word inherits the model's global density profile so two arbitrary words already agree substantially before any word-specific structure enters. The count-matched $z$ targets the COUNT confound, that a small expert set yields a spuriously spiky profile through plug-in entropy bias. Those are different nuisances, but they compete for the same slot in the design, since each is a normalization of the same agreement quantity intended to make it interpretable on its own. Carrying both would put two normalizations of one quantity in the grid, which is exactly the sprawl of near-duplicate feature sets this restructure removed. Adopting whitening instead of $z$ would additionally mean removing $z$ from module 2, a far larger change than this module. The declined option is therefore recorded rather than built.

### Ideas considered and declined on 10 November 2026

The plan behind the depth features, the within-category fit and the intervals (`docs/superpowers/plans/2026-11-10-module5-depth-added-value.md`, its pilots in `temp_docs/module5_plan_pilots_2026-11-10/`) weighed and declined the following.

| Idea | Why it was declined |
|---|---|
| An equivalence test of the gain | Its margin would be arbitrary, and the interval already bounds the gain |
| A sign-flip permutation of the category differences | The module keeps the paired $t$ over the categories, and the interval uses the same $t$ |
| A bootstrap over concepts | Categories are the unit of replication, and a concept bootstrap ignores their clustering |
| Non-negative or ridge weights for the quarters | Five predictors on about 2,000 pairs, with fold signs stable in 8 of 8 in the pilot |
| Finer bands or smooth depth weights | Quarters are the finest equal split of both models, and the per-block curve of Study D shows full resolution |
| A fixed $J$ without the last quarter | It was chosen after seeing the data, while $\{J, J_1..J_4\}$ learns its weights out of sample |
| $\{J, S, s\}$ per metric | The partial of $S$ given $J$ and $s$ answers the same question without eight more cells per reference |
| A $J$ by $S$ interaction, boosting or additive models | No sign of signal, and the linear rank model is easier to read |
| Mixed models with category intercepts | The within-category rank fit removes the category intercepts |
| Weights fitted inside each category | About 25 members and 300 rated pairs per category make them unstable, and the category dots of `added_value.png` show the spread |
| A permutation null for the gain | The partials measure the unique association without a refit, and the interval bounds the gain |
| A correction over metrics and quarters | The headline comparisons, $\{J, S\}$ on one metric and $\{J, J_1..J_4\}$, were fixed in advance, and the other rows are descriptive |
| Variance partitioning, reweighted RSA, RankSVM, Bradley-Terry | Equivalent to the partials and the nested comparison, and the ranker already is a Bradley-Terry model on feature differences |
| Depth against concreteness or WordNet depth | The pilot found the within-category coefficient near 0, so the norms enter no code |
| Pruning the eight profile metrics | Left open, the CSVs keep all eight and the figures show the Jensen-Shannon divergence |

### Output layout

```
<scope>/
├── typicality_model_design.csv          shared design frame, both studies
├── added_value_deltas.csv               per category, each cell's gain over {J}
├── added_value.csv                      mean gain, 95% interval, paired p
├── added_value.png                      the headline figure
├── selected_metric_comparison.csv       every cell, one profile metric per group
├── selected_metric_comparison.png
├── 5.1_typicality_ranking/
│   ├── study_a_design.csv               the rows Study A actually fitted
│   ├── ranker_comparison.csv            88 rows, 44 cells x 2 references
│   ├── ranker_per_category.csv
│   ├── ranker_fold_weights.csv          ranker weight per feature and fold
│   ├── ranker_partials.csv              partial Spearman per feature and control set
│   ├── ranking_within_fit.csv           cells fitted inside each category, new members, whole model only
│   ├── ranking_within_fit_per_category.csv
│   ├── axis_sensitivity.csv             whole-model scope at REFERENCE_AP only
│   ├── typicality_ranker_comparison.png
│   ├── ranker_category_dumbbell.png
│   ├── ranker_accuracy_by_gap.png
│   └── ranker_pair_errors.png
├── 5.2_pair_similarity/
│   ├── study_b_design.csv               the rows Study B actually fitted
│   ├── pair_similarity_comparison.csv   44 rows
│   ├── pair_similarity_per_category.csv
│   ├── pair_similarity_fold_weights.csv weight per feature and fold
│   ├── pair_similarity_partials.csv     partial Spearman per feature and control set, Mantel p
│   ├── pair_similarity_table.csv        the rated pairs every cell was fitted on
│   ├── pair_similarity_within_fit.csv   cells fitted inside each category, new pairs and new words, whole model only
│   ├── pair_similarity_within_fit_per_category.csv
│   ├── pair_similarity_triplets.csv     triplet agreement per cell and single feature, whole model only
│   ├── pair_similarity_triplets_per_category.csv
│   ├── pair_similarity_bootstrap.csv    word-level interval of every gain, whole model only
│   ├── pair_similarity_pooled.csv       within categories, pooled and pooled without category means, whole model only
│   ├── profile_reliability.csv          split-half reliability of S, whole and equal-size sets, whole model only
│   ├── per_category_agreement.csv       rho_k of {J}, {J, J_1..J_4}, {S} and S given J, whole model only
│   ├── per_category_agreement.png
│   ├── axis_sensitivity.csv
│   └── pair_similarity_comparison.png
├── 5.3_concept_structure/
│   ├── word_profile_descriptors.csv      per word, the vocabulary the clusters are read in
│   ├── depth_band_by_group.csv           early/middle/late shares per category and level
│   ├── dendrograms/
│   │   ├── dendrogram_summary.csv        one row per space, the whole comparison
│   │   ├── expert_set_jaccard/           WHICH neurons, the set geometry
│   │   │   ├── dendrogram_<linkage>.png  THE deliverable, leaves coloured by category
│   │   │   ├── linkage_cophenetic.csv    the three candidate trees ranked
│   │   │   ├── merge_heights.csv         every merge, its height and its gap
│   │   │   ├── cluster_quality_by_k.csv
│   │   │   ├── cluster_composition_k8.csv
│   │   │   ├── cluster_category_enrichment_k8.csv
│   │   │   ├── word_cluster_assignment_k8.csv
│   │   │   ├── category_separation.csv   within, between, separation, permutation p
│   │   │   └── level_separation.csv      the same for abstraction level
│   │   ├── <metric>/                     WHERE along depth, one per registered metric
│   │   └── js_distance_z/                the count-matched control
│   └── linkgraphs/
│       ├── linkgraph_summary.csv         one row per graph
│       ├── expert_set_jaccard/
│       │   ├── concept_graph.png         THE deliverable
│       │   ├── concept_graph_edges.csv   edge_type and same_first_token per edge
│       │   ├── concept_graph_domain_structure.csv
│       │   └── concept_graph_modules.csv the words of every Louvain module
│       └── <metric>/                     one per profile metric, same contents
├── 5.4_depth_resolved_overlap/           whole-model scope only
│   ├── overlap_by_block.csv              per block, rho with the ratings, the rated pairs' units and the size-matched null
│   ├── shared_unit_depth.csv             per block, the shared units of each pair group
│   ├── same_token_pairs.csv              the member pairs across categories opening with one token
│   ├── same_token_summary.csv            per pair group, Jaccard, ratio and depth of the shared units
│   └── overlap_by_depth.png
├── 5.5_category_decoding/                whole-model scope only
│   ├── decoding_accuracy.csv             per whole-model feature set, accuracy, count-stratified null, p, t against the profile
│   ├── decoding_count_shape.csv          expert count against the shape of the profile
│   ├── sublayer_decoding.csv             per representation on identical members, detailed thresholds only
│   ├── sublayer_decoding_tests.csv       corrected resampled t, sub-layers against the whole model and each other
│   ├── decoding_repetitions.csv          pooled accuracy of every repetition
│   ├── decoding_folds.csv                accuracy of every test fold
│   ├── decoding_null.csv                 every reassignment of the count-stratified null
│   ├── decoding_confusion.csv            held-out predictions pooled over the repetitions
│   ├── decoding_patterns.csv             activation pattern per block and category
│   ├── category_decoding.png
│   ├── decoding_patterns.png
│   └── decoding_confusion.png
├── sublayer_comparison.csv              cross-scope, written by the executor
└── sublayer_comparison.png
```

`typicality_model_design.csv` stays at the scope root because both studies are built from it. It holds the five fixed columns `concept`, `category`, `human_typicality`, `jaccard_pct` and `mean_jaccard_to_members`, per registered metric the label-word pair `profile_<metric>` and `profile_<metric>_z` and the centroid pair `centroid_profile_<metric>` and `centroid_profile_<metric>_z`, the quarter Jaccard indices of both references, `jaccard_band_<b>_pct` and `mean_jaccard_band_<b>_to_members`, and the text similarities `text_to_label` and `mean_text_to_members`. At eight registered metrics that is 47 columns. Each study additionally writes the post-dropna frame it fitted, so the identical-rows guarantee is inspectable rather than only asserted.

`typicality_model_design.csv` additionally carries the four `jaccard_band_<b>_pct` and the four `mean_jaccard_band_<b>_to_members` columns, and `text_to_label` and `mean_text_to_members` when the configuration names a probing-sentence folder.

`ranker_comparison.csv` carries a `reference` column taking `label_word` or `member_centroid` and a `metric` column naming the profile metric, and its `model` column takes the nine grid names. Together those three key the table, so no row is ambiguous about which model it describes. `pair_similarity_comparison.csv` carries the same `model` and `metric` columns without `reference`. Sublayer scopes carry the same structure one level down under `sublayers/<rank>_<sublayer>/`.

## Results

Every value below comes from `research_plots_gpt2_richie_hsj_v3` and `research_plots_qwen_base_richie_hsj_v3`, at AP 0.6 and whole-model scope unless another threshold or a sublayer is named. Qwen3 means Qwen3-1.7B-Base, the pre-trained checkpoint, throughout. Studies A and B fit all 198 members and the 2,418 rated within-category pairs over 8 held-out categories, and the profile metric is the Jensen-Shannon divergence, `SUMMARY_METRIC`, unless a table names another. A cell holding two values gives GPT-2 / Qwen3.

### Study A, pairwise typicality ranking

`delta` is the mean per-category accuracy difference against the `jaccard` cell of the same reference in percentage points, with its 95% $t$ interval, `cats` counts the categories that improved out of 8, and $p$ is the paired $t$ over those 8 categories.

| Reference | Cell | accuracy | accuracy, clear pairs | regression | delta, pp | cats | $p$ |
|---|---|---|---|---|---|---|---|
| category name | $\{J\}$ | 58.8 / 66.6% | 60.7 / 70.9% | 58.8 / 66.6% |  |  |  |
| category name | $\{S\}$ | 45.1 / 56.7% | 43.1 / 57.8% | 40.8 / 56.7% | $-12.5$ $[-24.3, -0.6]$ / $-9.2$ $[-14.3, -4.0]$ | 1 / 1 | 0.042 / 0.004 |
| category name | $\{z\}$ | 44.8 / 55.7% | 42.9 / 56.3% | 44.8 / 55.7% | $-11.5$ $[-26.5, 3.5]$ / $-8.8$ $[-20.0, 2.5]$ | 1 / 1 | 0.113 / 0.108 |
| category name | $\{J, S\}$ | 56.6 / 67.0% | 58.7 / 70.9% | 56.5 / 67.0% | $-1.3$ $[-6.6, 4.0]$ / $+0.3$ $[-0.5, 1.1]$ | 3 / 5 | 0.582 / 0.398 |
| category name | $\{J, z\}$ | 56.7 / 66.5% | 58.4 / 70.8% | 57.1 / 66.2% | $-1.4$ $[-5.2, 2.5]$ / $-0.0$ $[-0.4, 0.4]$ | 4 / 2 | 0.428 / 0.909 |
| category name | $\{J, S, z\}$ | 56.8 / 66.3% | 59.4 / 70.3% | 56.2 / 66.5% | $-0.5$ $[-6.6, 5.7]$ / $-0.2$ $[-3.4, 3.0]$ | 3 / 5 | 0.863 / 0.885 |
| category name | $\{J, J_1, \ldots, J_4\}$ | 56.1 / 68.0% | 57.3 / 72.7% | 57.9 / 67.9% | $-2.2$ $[-9.9, 5.5]$ / $+2.5$ $[-1.6, 6.6]$ | 2 / 4 | 0.524 / 0.187 |
| category name | $\{s\}$ | 68.0 / 68.0% | 72.4 / 72.4% | 68.0 / 68.0% | $+10.2$ $[0.4, 19.9]$ / $+2.7$ $[-4.8, 10.2]$ | 7 / 4 | 0.043 / 0.422 |
| category name | $\{J, s\}$ | 67.1 / 68.2% | 71.3 / 72.6% | 67.5 / 68.4% | $+9.4$ $[-0.2, 19.1]$ / $+2.3$ $[-1.8, 6.4]$ | 6 / 4 | 0.054 / 0.222 |
| other members | $\{J\}$ | 58.5 / 66.3% | 60.9 / 70.4% | 58.5 / 66.3% |  |  |  |
| other members | $\{S\}$ | 48.1 / 53.3% | 47.7 / 53.8% | 48.1 / 53.3% | $-10.9$ $[-24.4, 2.5]$ / $-12.3$ $[-17.9, -6.8]$ | 2 / 0 | 0.096 / 0.001 |
| other members | $\{z\}$ | 53.9 / 54.9% | 55.3 / 56.1% | 53.9 / 54.9% | $-3.2$ $[-15.0, 8.5]$ / $-10.0$ $[-20.2, 0.2]$ | 4 / 1 | 0.534 / 0.054 |
| other members | $\{J, S\}$ | 58.1 / 65.7% | 60.4 / 69.7% | 57.6 / 65.7% | $-0.7$ $[-2.9, 1.5]$ / $-0.3$ $[-2.0, 1.3]$ | 4 / 3 | 0.465 / 0.631 |
| other members | $\{J, z\}$ | 56.9 / 66.1% | 59.3 / 70.1% | 56.7 / 66.1% | $-1.4$ $[-4.6, 1.8]$ / $-0.1$ $[-0.7, 0.5]$ | 3 / 2 | 0.349 / 0.739 |
| other members | $\{J, S, z\}$ | 59.3 / 64.4% | 61.8 / 68.3% | 59.0 / 64.4% | $+1.0$ $[-4.4, 6.3]$ / $-1.2$ $[-5.6, 3.2]$ | 5 / 4 | 0.678 / 0.540 |
| other members | $\{J, J_1, \ldots, J_4\}$ | 56.4 / 70.0% | 59.3 / 74.2% | 56.7 / 70.5% | $-2.1$ $[-5.4, 1.3]$ / $+5.2$ $[-0.5, 10.8]$ | 3 / 6 | 0.186 / 0.067 |
| other members | $\{s\}$ | 74.0 / 74.0% | 80.0 / 80.0% | 74.0 / 74.0% | $+16.2$ $[2.3, 30.1]$ / $+8.2$ $[2.4, 13.9]$ | 7 / 7 | 0.028 / 0.012 |
| other members | $\{J, s\}$ | 73.4 / 73.6% | 79.4 / 79.6% | 73.7 / 73.9% | $+15.7$ $[2.2, 29.2]$ / $+7.7$ $[2.6, 12.9]$ | 7 / 7 | 0.028 / 0.009 |

No depth feature adds to the Jaccard index under either reference in either model. Every interval of a cell that extends $J$ with $S$, $z$ or the quarters contains 0. Over the eight metrics the smallest p of a cell with $S$ or $z$ is 0.11, and the closest cell is the one with the quarters in Qwen3 on the other members, $+5.2$ points with 6 of 8 categories improved at $p = 0.067$. The text similarity does add on the other members in both models, $+15.7$ and $+7.7$ points, so the comparison is able to show a gain.

Alone, the profile features fall below the Jaccard cell everywhere. In GPT-2 they sit below the chance line of 50 percent under the category name (45.1 and 44.8 percent) and near it under the other members (48.1 and 53.9). In Qwen3 they sit slightly above chance, between 53.3 and 56.7 percent. Restricting to clear pairs adds 1.2 to 4.7 points on the cells holding $J$ without the text and 4.2 to 6.0 on those holding the text. The ranker ties its regression baseline exactly on the two Jaccard cells, as the construction requires, and on the cells with more than one feature neither is consistently ahead, the ranker leading on 24 of the 52 in each model.

### Study B, human pair similarity

2,418 rated pairs over 8 categories, pair-weighted noise ceiling 0.940. `delta` is the unweighted mean per-category difference against the Jaccard cell with its 95% interval and paired $p$.

| Cell | $\rho_W$ | $\rho_W$ over ceiling | out-of-fold $R^2$ | delta against $\{J\}$ | $p$ |
|---|---|---|---|---|---|
| $\{J\}$ | 0.342 / 0.538 | 0.36 / 0.57 | 0.093 / 0.285 |  |  |
| $\{S\}$ | 0.116 / 0.130 | 0.12 / 0.14 | 0.005 / 0.014 |  |  |
| $\{z\}$ | 0.092 / 0.128 | 0.10 / 0.14 | 0.002 / 0.013 |  |  |
| $\{J, S\}$ | 0.346 / 0.546 | 0.37 / 0.58 | 0.104 / 0.295 | $+0.004$ $[-0.018, 0.026]$ / $+0.011$ $[-0.008, 0.029]$ | 0.666 / 0.221 |
| $\{J, z\}$ | 0.339 / 0.534 | 0.36 / 0.57 | 0.092 / 0.280 | $-0.003$ $[-0.012, 0.006]$ / $-0.003$ $[-0.012, 0.005]$ | 0.514 / 0.419 |
| $\{J, S, z\}$ | 0.351 / 0.563 | 0.37 / 0.60 | 0.110 / 0.321 |  |  |
| $\{J, J_1, \ldots, J_4\}$ | 0.348 / 0.586 | 0.37 / 0.62 | 0.112 / 0.345 | $+0.007$ $[-0.009, 0.024]$ / $+0.056$ $[-0.005, 0.118]$ | 0.309 / 0.067 |
| $\{s\}$ | 0.627 / 0.627 | 0.67 / 0.67 | 0.393 / 0.393 |  |  |
| $\{J, s\}$ | 0.628 / 0.642 | 0.67 / 0.68 | 0.394 / 0.413 | $+0.300$ $[0.092, 0.508]$ / $+0.111$ $[0.023, 0.198]$ | 0.011 / 0.020 |

The Jaccard cell alone reaches 36 percent of the human noise ceiling in GPT-2 and 57 percent in Qwen3 with whole categories held out, the agreement module 2's section 2.3 reports, since a single monotone feature changes no rank within a category. Adding $S$ or $z$ changes it by at most 0.01, and no interval clears 0. Adding both raises $\rho_W$ to 0.351 / 0.563. The tables hold no test of $\{J, S, z\}$ against $\{J\}$, which it extends by two features, so that comparison was computed once from `pair_similarity_per_category.csv` with the same paired $t$. In GPT-2 the gain is $+0.011$ $[-0.009, 0.031]$ ($p = 0.24$). In Qwen3 it is $+0.028$ $[0.007, 0.050]$ ($p = 0.016$), and it stays below 0.05 under seven of the eight metrics. It does not read as a depth signal. In every fold $S$ takes a negative weight and $z$, the same agreement with the expert counts matched out, a positive one, so the pair of features mainly carries the sizes of the two expert sets, and with the Ochiai index in place of $J$, which normalises by set size differently, the gain falls to $+0.012$ (a one-off of 25 November). Alone the profile features are weakly positive, between 0.09 and 0.13. Over the eight metrics the only nominally significant gain is $\{J, S\}$ under `wasserstein` in Qwen3, $+0.008$ at $p = 0.038$, which no correction over the metrics would keep.

The text similarity alone reaches 0.627 and adds 0.300 / 0.111 to the Jaccard index. With the text partialled out the Jaccard agreement falls to 0.140 / 0.217 (module 2, section 2.3).

### Metric comparison

Both studies refitted on every registered metric, showing the fullest profile cell `jaccard_profile_both`. The `jaccard` cell carries no profile metric and is one row for all of them, at 58.8 / 66.6 percent in Study A under the category name, 58.5 / 66.3 under the other members, and 0.342 / 0.538 in Study B.

| Metric | Study A, category name | Study A, other members | Study B, $\rho_W$ |
|---|---|---|---|
| `js_distance` | 56.4 / 66.1% | 58.9 / 65.1% | 0.353 / 0.567 |
| `wasserstein` | 57.5 / 65.5% | 57.8 / 65.6% | 0.338 / 0.562 |
| `cosine` | 56.6 / 65.4% | 59.1 / 64.5% | 0.352 / 0.561 |
| `pearson` | 55.7 / 66.0% | 56.7 / 65.3% | 0.341 / 0.565 |
| `spearman` | 56.8 / 66.1% | 58.1 / 65.6% | 0.340 / 0.567 |
| `js_divergence` | 56.8 / 66.3% | 59.3 / 64.4% | 0.351 / 0.563 |
| `hellinger` | 56.8 / 66.2% | 59.1 / 65.2% | 0.352 / 0.567 |
| `profile_jaccard` | 55.8 / 66.7% | 59.9 / 65.5% | 0.353 / 0.569 |

The choice of metric does not change a conclusion of the module. The metrics lie within 1.7 points of each other under the category name and 3.2 under the other members, and within 0.015 in Study B. No fullest cell of Study A differs significantly from its Jaccard cell in either model (p at least 0.22). The three divergence measures agree within 0.8 points and 0.004. `js_distance` and `js_divergence` are monotone transforms of one another, so their single-feature cells coincide and only the cells with $z$ differ, since the count-matched null is computed on the raw scale.

`selected_metric_comparison.png` draws the same reading for the three representatives. Under them a cell holding $J$ and a profile feature moves by at most 0.026 in Study B and 2.5 points in Study A.

### Axis sensitivity

The whole-model scope at AP 0.5 refits `jaccard_profile` on the flat layer axis, 48 layers on GPT-2 and 196 on Qwen3, for every registered metric, writing `axis_sensitivity.csv`. Across the eight metrics the axis moves Study A under the category name by at most 1.0 points and Study B by at most 0.009. These moves are far inside the spread across categories, a standard deviation of 13 to 15 points in Study A and of 0.13 to 0.27 in Study B, which is what the sensitivity line exists to show.

### Studies A and B across AP thresholds

Where the two studies differ, members, pairs and categories are given as Study A / Study B.

| Model | AP | members | pairs | categories | A, name, $J$ | A, name, $\{J, S\}$ | A, name, quarters | A, members, $J$ | A, members, $\{J, S\}$ | A, members, quarters | B, $J$ | B, $\{J, S\}$ | B, quarters |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | 2,418 | 8 | 59.0% | 57.2% | 54.3% | 58.6% | 58.2% | 59.4% | 0.376 | 0.379 | 0.395 |
| GPT-2 | 0.6 | 198 | 2,418 | 8 | 58.8% | 56.6% | 56.1% | 58.5% | 58.1% | 56.4% | 0.342 | 0.346 | 0.348 |
| GPT-2 | 0.7 | 198 | 2,418 | 8 | 59.0% | 57.0% | 61.6% | 57.7% | 56.9% | 58.6% | 0.312 | 0.319 | 0.318 |
| GPT-2 | 0.8 | 198 | 2,418 | 8 | 56.9% | 58.1% | 56.3% | 56.7% | 56.8% | 53.8% | 0.291 | 0.285 | 0.292 |
| GPT-2 | 0.9 | 106 / 167 | 1,138 / 1,742 | 5 / 8 | 57.7% | 49.5% | 57.7% | 64.4% | 62.9% | 62.7% | 0.193 | 0.131 | 0.194 |
| Qwen3 | 0.5 | 198 | 2,418 | 8 | 66.0% | 65.5% | 66.3% | 66.6% | 66.5% | 68.4% | 0.549 | 0.561 | 0.584 |
| Qwen3 | 0.6 | 198 | 2,418 | 8 | 66.6% | 67.0% | 68.0% | 66.3% | 65.7% | 70.0% | 0.538 | 0.546 | 0.586 |
| Qwen3 | 0.7 | 198 | 2,418 | 8 | 67.4% | 68.2% | 67.0% | 65.6% | 66.0% | 69.5% | 0.552 | 0.559 | 0.593 |
| Qwen3 | 0.8 | 198 | 2,418 | 8 | 66.8% | 66.3% | 66.0% | 63.9% | 65.3% | 65.5% | 0.531 | 0.539 | 0.539 |
| Qwen3 | 0.9 | 198 | 2,418 | 8 | 57.4% | 59.5% | 56.0% | 62.6% | 61.8% | 60.5% | 0.411 | 0.332 | 0.404 |

No threshold turns the profile agreement $S$ into a reliable addition. The one gain of $\{J, S\}$ that clears its own test is Study B in Qwen3 at AP 0.5, where $\{J, S\}$ reads 0.561 against 0.549, a mean gain of 0.013 with interval $[0.005, 0.022]$ and $p = 0.007$, with six of the eight metrics below 0.05. It is small, it falls to $+0.011$ at $p = 0.22$ at AP 0.6, and at AP 0.9 the same cell lies significantly below $J$ (0.332 against 0.411, $p = 0.004$). Under the category name the Jaccard cell of Study A holds between 66.0 and 67.4 percent through AP 0.8 in Qwen3 and between 56.9 and 59.0 in GPT-2.

At AP 0.9 three of the eight label words of GPT-2 hold a single expert, so their $z$ is undefined and Study A keeps 106 members of five categories, 103 of them with a Jaccard index of exactly 0, while Study B keeps all eight categories. In Qwen3 all members stay, but 164 of 198 share no unit with their label. Neither row of Study A is a result (see Limitations).

### What depth adds to the Jaccard index

The headline figure `added_value.png` draws every gain over the Jaccard cell of its own arm with its 95% $t$ interval, as `added_value.csv` writes it.

| Model | Cell | Study A, category name | Study A, other members | Study B |
|---|---|---|---|---|
| GPT-2 | $\{J, S\}$ | $-1.3$ pp $[-6.6, 4.0]$, p 0.582 | $-0.7$ pp $[-2.9, 1.5]$, p 0.465 | $+0.004$ $[-0.018, 0.026]$, p 0.666 |
| GPT-2 | $\{J, z\}$ | $-1.4$ pp $[-5.2, 2.5]$, p 0.428 | $-1.4$ pp $[-4.6, 1.8]$, p 0.349 | $-0.003$ $[-0.012, 0.006]$, p 0.514 |
| GPT-2 | $\{J, J_1, \ldots, J_4\}$ | $-2.2$ pp $[-9.9, 5.5]$, p 0.524 | $-2.1$ pp $[-5.4, 1.3]$, p 0.186 | $+0.007$ $[-0.009, 0.024]$, p 0.309 |
| GPT-2 | $\{J, s\}$, positive control | $+9.4$ pp $[-0.2, 19.1]$, p 0.054 | $+15.7$ pp $[2.2, 29.2]$, p 0.028 | $+0.300$ $[0.092, 0.508]$, p 0.011 |
| Qwen3 | $\{J, S\}$ | $+0.3$ pp $[-0.5, 1.1]$, p 0.398 | $-0.3$ pp $[-2.0, 1.3]$, p 0.631 | $+0.011$ $[-0.008, 0.029]$, p 0.221 |
| Qwen3 | $\{J, z\}$ | $-0.0$ pp $[-0.4, 0.4]$, p 0.909 | $-0.1$ pp $[-0.7, 0.5]$, p 0.739 | $-0.003$ $[-0.012, 0.005]$, p 0.419 |
| Qwen3 | $\{J, J_1, \ldots, J_4\}$ | $+2.5$ pp $[-1.6, 6.6]$, p 0.187 | $+5.2$ pp $[-0.5, 10.8]$, p 0.067 | $+0.056$ $[-0.005, 0.118]$, p 0.067 |
| Qwen3 | $\{J, s\}$, positive control | $+2.3$ pp $[-1.8, 6.4]$, p 0.222 | $+7.7$ pp $[2.6, 12.9]$, p 0.009 | $+0.111$ $[0.023, 0.198]$, p 0.020 |

In GPT-2 no depth feature adds to the Jaccard index, and every interval of the three depth rows contains 0. In Qwen3 neither $S$ nor $z$ adds anything by itself, their joint gain on the pairs being the one discussed under Study B, while the quarters come close, $+0.056$ on the pairs and $+5.2$ points on the other members, both at $p = 0.067$.

**With weights of its own, a category gains from the quarters on new pairs but not on new words.** The within-category fits of Study B, whole model at AP 0.6, the gain being that of adding the quarters:

| Model | Test | $\{J\}$ | $\{J, J_1..J_4\}$ | Gain | Categories improved | $p$ | Gain given $s$ |
|---|---|---|---|---|---|---|---|
| GPT-2 | new pairs | 0.335 | 0.368 | $+0.020$ $[-0.054, 0.093]$ | 6 of 8 | 0.545 | $-0.002$, p 0.090 |
| GPT-2 | new words | 0.327 | 0.314 | $-0.024$ $[-0.080, 0.033]$ | 1 of 8 | 0.354 | $-0.022$, p 0.0001 |
| Qwen3 | new pairs | 0.532 | 0.593 | $+0.067$ $[0.008, 0.126]$ | 8 of 8 | 0.032 | $+0.021$, p 0.026 |
| Qwen3 | new words | 0.525 | 0.547 | $+0.024$ $[-0.025, 0.074]$ | 4 of 8 | 0.282 | $-0.015$, p 0.050 |

The gain of Qwen3 on new pairs has $p = 0.064$ after Holm's correction over the two models. On new words it falls by almost two thirds and its interval includes 0, so the quarters help with new pairs of known words and no gain is shown for new words. The smaller training sets of the new-words split do not explain the fall. With the same numbers of training and test pairs drawn at random from the category, new pairs still gain $+0.054$ $[0.003, 0.106]$ ($p = 0.042$, a one-off in `temp_docs/within_fit_matched_size_2026-12-21/`). With the concept word masked, Qwen3 gains $+0.026$ ($p = 0.097$) on new pairs and $-0.030$ ($p = 0.069$) on new words. For typicality no gain of the quarters is significant under either reference in Qwen3, and in GPT-2 the quarters lower the accuracy against the other members ($-3.8$ pp, $p = 0.042$).

**The gain of the quarters is mostly a correction for expert-set size.** The word-level bootstrap gives Qwen3 $+0.048$ $[0.016, 0.082]$ over the words and $[-0.005, 0.123]$ once the categories are drawn too, and GPT-2 $+0.006$ $[-0.026, 0.031]$. Of the 16 per-category intervals one excludes 0, vegetables in Qwen3 with $+0.206$ $[0.037, 0.351]$. With the smaller and the larger expert-set size of each pair partialled out, that gain falls to $+0.020$ and the weighted mean from $+0.048$ to $+0.009$ (GPT-2 $+0.006$ to $-0.003$), while $\{J\}$ itself rises from 0.538 to 0.607 (0.342 to 0.374), a one-off in `temp_docs/quarters_member_effect_2026-12-21/`. The quarters let the model correct the bound that a large set puts on $J$, rather than add information on depth.

**Triplets.** Weighted by their triplets, the categories give the shares below, against 0.792 between two halves of the raters.

| Model | $\{J\}$ | $\{J, J_1..J_4\}$ | Gain | $p$ | $\{J, s\}$ | $s$ | $\{J\}$, clear triplets |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.635 | 0.632 | $-0.004$ $[-0.011, 0.003]$ | 0.256 | 0.725 | 0.724 | 0.725 |
| Qwen3 | 0.701 | 0.716 | $+0.017$ $[0.002, 0.031]$ | 0.031 | 0.732 | 0.724 | 0.850 |

The Qwen3 gain has $p = 0.062$ after Holm's correction over the two models. Given $s$ the quarters add $+0.006$ in Qwen3 ($p = 0.021$, 0.043 after Holm) and nothing in GPT-2 ($p = 0.64$).

**Pooled values and masked sentences.** Pooled over all pairs $J$ agrees with the ratings at 0.264 / 0.590, and at 0.387 / 0.579 without the category means, against $\rho_W$ of 0.342 / 0.538. $S$ falls to $-0.008$ / $-0.030$ pooled and keeps 0.116 / 0.120 without the category means. On the pairs that both runs share (1,486 of 7 categories in GPT-2, all 2,418 in Qwen3) $\{J\}$ goes from 0.443 / 0.538 intact to 0.423 / 0.481 masked, $\{J, J_1..J_4\}$ from 0.443 / 0.586 to 0.410 / 0.474 and $\{S\}$ from 0.167 / 0.130 to 0.162 / 0.179. With the concept word masked the quarters therefore add nothing in either model.

**$S$ is consistent and still disagrees with people.** Two halves of one word reach $S$ of 95.9 to 98.9 / 98.9 to 99.6 and halves of two words 89.7 to 95.7 / 94.1 to 97.7 by category. The order of the pairs by $S$ has a reliability of 0.86 / 0.96 with whole sets and of 0.73 / 0.93 with the sets cut to the lower quartile of 220 / 2,019 units. Part of the first value comes from set size, since words with one shared profile and the real set sizes already give 0.72 / 0.81. $S$ is thus reliable in Qwen3 and moderately so in GPT-2, and unreliability does not explain an agreement of 0.116 / 0.130. Given $J$ the agreement of $S$ is negative on average, $-0.096$ / $-0.151$, and in every category but clothing in Qwen3 (`per_category_agreement.csv`).

The partial Spearman coefficients of `pair_similarity_partials.csv` locate what the quarters carry. In GPT-2, given $J$, the last two quarters correlate with the ratings at $+0.060$ ($p = 0.046$) and $+0.089$ ($p = 0.004$) and the first two at $-0.037$ and $-0.023$, and given $J$ and $s$ no quarter exceeds $|\rho| = 0.036$ ($p > 0.22$). In Qwen3 the weight sits earlier. Given $J$ the second quarter correlates at $+0.221$ ($p = 0.0001$), the first and third at about $+0.06$ ($p = 0.029$ and 0.038) and the last at $-0.134$ ($p = 0.0001$), and given $J$ and $s$ the first quarter keeps $+0.143$ and the last $-0.114$ (both $p \le 0.0002$), with the second at $+0.060$ ($p = 0.042$). Overlap in the first half of Qwen3 therefore follows the ratings more than overlap in its last quarter. The same holds for typicality, the second quarter reading $+0.31$ under the category name and $+0.33$ under the other members given $J$ (both $p = 0.0001$), whereas in GPT-2 that quarter reads $-0.19$ under the category name ($p = 0.012$) and nothing under the other members. In every fold of $\{J, J_1, \ldots, J_4\}$ the four quarters take positive weights and $J$ a negative one, the weights of a collinear decomposition, $J$ being the union-weighted mean of the $J_b$, so the fold weights are not read one by one.

Study D resolves $J$ block by block (`5.4_depth_resolved_overlap/overlap_by_block.csv`). **In GPT-2 no single block reaches the agreement of the whole set**, 0.342. The per-block $\rho_W$ is 0.25 to 0.26 over blocks 0 to 2, falls to 0.178 in block 4 and rises to 0.31 to 0.33 over blocks 9 to 11, and given the text the blocks run from 0.080 to 0.143 against 0.140 for the whole set. The whole set sits above every block mostly because it is larger. A block holds 4.7% (block 6) to 16% (block 0) of the units, and inside one block 10% to 46% of the rated pairs share no unit at all, so the block's Jaccard index ties many pairs at 0. Random sets of the same size reach on average 0.26 to 0.31. Against them block 9 lies above the 95% range (0.331 against 0.256 to 0.318) and blocks 0 and 4 below it by more than the Monte Carlo margin, which is the depth signal the curve holds once size is accounted for. Given the text no block leaves the range.

**In Qwen3 the curve is a depth effect.** Its members hold about eight times more expert units, so random sets of a block's size already reach 0.36 to 0.51 against 0.538 for the whole model, and size explains little. Blocks 6 to 9 reach 0.548 to 0.569, above their range and above the whole model, and block 20 reaches 0.538, also above its range. Blocks 0 to 4, block 13 and six of the seven last blocks fall below theirs. Given the text blocks 5 and 6 lie above the range by more than the margin and blocks 4 to 7 above the whole model (0.221 to 0.257 against 0.217). The units shared around the end of the first quarter and the start of the second are thus the ones whose overlap follows human similarity best in Qwen3.

**Words that open with the same token share units whatever they mean.** Ten pairs of members from different categories open with the same GPT-2 token, car and carpenter, dress and dresser, pajamas, pheasant and pomegranate, rooster and rowing, tangerine, trolley and tuxedo, and vase and vulture (`same_token_pairs.csv`), and five pairs in Qwen3, penguin and pheasant with pomegranate, and tangerine, trolley and tuxedo.

| Model | Pairs | n | mean Jaccard | ratio | mean depth of the shared units | in the last quarter |
|---|---|---|---|---|---|---|
| GPT-2 | across categories, same first token | 10 | 16.73% | 30.14 | 0.553 | 36.3% |
| GPT-2 | across categories, same first letter only | 1,446 | 0.66% | 1.18 | 0.420 | 29.1% |
| GPT-2 | across categories, no shared first token | 17,074 | 0.55% | 1.00 | 0.439 | 30.6% |
| GPT-2 | within a category | 2,418 | 3.67% | 6.62 | 0.576 | 44.8% |
| Qwen3 | across categories, same first token | 5 | 13.26% | 21.20 | 0.742 | 71.1% |
| Qwen3 | across categories, same first letter only | 1,451 | 0.88% | 1.41 | 0.457 | 34.3% |
| Qwen3 | across categories, no shared first token | 17,079 | 0.63% | 1.00 | 0.480 | 35.5% |
| Qwen3 | within a category | 2,418 | 4.71% | 7.52 | 0.554 | 39.0% |

They share 30 times (GPT-2) and 21 times (Qwen3) the mean Jaccard index of the other pairs across categories, more than pairs of one category do, and every one of them sits at or above the 99.9th percentile among pairs across categories. Pairs sharing only their first letter share 1.18 and 1.41 times the other pairs. The units the same-token pairs share sit about as deep as those of the pairs within categories in GPT-2, while in Qwen3 71% of them lie in the last quarter. A one-off analysis with finer classes of spelling, word-bootstrap intervals and permutation p is in `temp_docs/token_similarity_2026-11-11/`, where masking the concept word removes every class. Study C's link graphs flag these pairs in `same_first_token`.

### Study C, concept structure

All 206 words carry a usable profile at AP 0.6. GPT-2 holds 132,815 expert rows over 12 blocks and Qwen3 1,052,157 over 28.

**The headline: what a word is described BY decides what the tree finds.** Ten spaces are clustered with identical machinery over the same 206 words. One describes a word by which neurons it recruits, the rest by where along depth it puts them.

| space | cophenetic | ARI vs category | $\eta^2$ depth | category silhouette |
|---|---|---|---|---|
| **expert_set_jaccard** (GPT-2) | 0.892 | 0.541 | 0.262 | $+0.024$ |
| `js_distance`, the default profile metric (GPT-2) | 0.651 | 0.073 | 0.694 | $-0.072$ |
| **expert_set_jaccard** (Qwen3) | 0.899 | 0.799 | 0.330 | $+0.033$ |
| `js_distance`, the default profile metric (Qwen3) | 0.691 | 0.106 | 0.702 | $+0.004$ |

The expert-set tree is the most faithful tree of the ten in both models and beats every layer-profile tree on category agreement, the best of them being `js_divergence` at ARI 0.077 in GPT-2 and the count-matched `js_distance_z` at 0.154 in Qwen3, by factors of 7 and 5. In GPT-2 it is the only space in which the category partition has a positive silhouette, every profile space being negative there, meaning a word sits no closer to its own category than to the rest. In Qwen3 three of the profile spaces sit at $+0.003$ to $+0.004$ and the others below 0, against $+0.033$ for the expert sets.

What the expert-set tree recovers at the $k = 8$ cut is close to the dataset's own answer key, and it never saw a category label. In Qwen3 it puts 30 birds in a cluster of 33, 27 sports in 31, 27 clothing items in 28, 26 professions in 27, 20 vehicles in 22 and 18 pieces of furniture in 19, and merges fruit with vegetables in one 45-word cluster, the mistake a person would make. GPT-2 separates birds (29 of 46), vehicles (21 of 30), clothing (26 of 28) and furniture (16 of 17), and merges fruit with vegetables (16 and 16 of 37) and professions with sports (24 and 18 of 46).

Both geometries carry real structure, and they carry different structure, as the $\eta^2$ columns show. The default profile tree explains 0.69 / 0.70 of the variance in depth and little of the categories, and the expert-set tree does the reverse, 0.26 / 0.33 on depth with an ARI of 0.54 / 0.80.

**The layer-profile trees divide the words by depth, not by category.** Average linkage wins for `js_distance` in both models. At the $k = 8$ cut:

|  | GPT-2 | Qwen3 |
|---|---|---|
| adjusted Rand vs the categories | 0.073 | 0.106 |
| adjusted Rand vs the abstraction level | -0.015 | 0.021 |
| $\eta^2$, depth centre of mass | 0.694 | 0.702 |
| $\eta^2$, profile entropy | 0.642 | 0.516 |
| $\eta^2$, log expert count | 0.557 | 0.529 |
| $\eta^2$, peak bin | 0.531 | 0.484 |

The clusters explain half to two thirds of the variance in where a word's expert mass sits, how widely it spreads and how many experts the word has, and little of the category membership. Pushing $k$ to 20 moves the adjusted Rand index to 0.072 in GPT-2 and 0.166 in Qwen3, so the shortfall is not a matter of cutting in the wrong place. The depth grouping is not the size confound under another name. In GPT-2 the count-matched space lowers the $\eta^2$ on log expert count from 0.557 to 0.463 and the one on the centre of mass only from 0.694 to 0.646. In Qwen3 the average-linkage tree of that space lowers them from 0.529 to 0.285 and from 0.702 to 0.605. The tree that wins the cophenetic ranking there is Ward's, which is built on the square-rooted profiles and not on $z$, so it controls nothing, and the $z$ row of `dendrogram_summary.csv` describes that tree.

**Where the divisions actually are, and why $k = 8$ is a convention.** The largest gaps of `merge_heights.csv` for `js_distance`, the root merge excluded:

| Model | clusters before and after | height | gap to the previous merge | sizes joined |
|---|---|---|---|---|
| GPT-2 | 3 to 2 | 0.3166 | 0.0382 | 29 and 176 |
| GPT-2 | 4 to 3 | 0.2784 | 0.0264 | 155 and 21 |
| GPT-2 | 8 to 7 | 0.2339 | 0.0172 | 8 and 81 |
| GPT-2 | 11 to 10 | 0.2131 | 0.0133 | 1 and 19 |
| Qwen3 | 3 to 2 | 0.2789 | 0.0429 | 38 and 164 |
| Qwen3 | 13 to 12 | 0.2030 | 0.0115 | 2 and 80 |
| Qwen3 | 12 to 11 | 0.2100 | 0.0070 | 1 and 36 |
| Qwen3 | 5 to 4 | 0.2351 | 0.0067 | 1 and 3 |

In both models the largest gap precedes the merge that leaves two clusters, so it marks a division into three groups, two large ones and a remnant, 176 and 29 words with `gloves` alone in GPT-2, and 164 and 38 words with a group of four in Qwen3. A cut into eight groups crosses the merge from eight to seven clusters, whose gap is 0.0172 in GPT-2, the third largest, joining 8 words to 81, and 0.0030 in Qwen3, which is essentially free. Eight is chosen so the cut is directly comparable to the eight categories of the dataset. The composition tables at $k = 8$ are therefore a fair description of what eight groups of these words look like, and not evidence that eight groups exist.

`word_profile_descriptors.csv` says what the profiles are made of. In GPT-2, of 206 words, 132 peak in the first block and 44 in the last, leaving 30 anywhere else, so nearly every word puts its peak at one end of the model. Qwen3 spreads its peaks along depth, 37 words in the first block and 22 in the last, and of its 108 words with a reliable peak 44 percent peak in the first fifth, 31 percent in the middle band and 26 percent in the last fifth.

**Which groups the depth axis divides.** Share of all words of a group that peak in the last fifth of the model (`depth_band_by_group.csv`):

| Group | GPT-2 | Qwen3 |
|---|---|---|
| professions | 71.4% | 21.4% |
| sports | 39.3% | 32.1% |
| label words | 37.5% | 0.0% |
| vehicles | 27.3% | 4.5% |
| clothing | 17.2% | 6.9% |
| birds | 16.7% | 56.7% |
| furniture | 5.0% | 25.0% |
| fruit | 4.8% | 52.4% |
| vegetables | 0.0% | 20.0% |
| all words | 25.2% | 26.7% |

The depth ordering of the categories does not carry across architectures. Professions peak late in GPT-2 (71%) and in the middle band in Qwen3 (71%), while birds and fruit peak early in GPT-2 (70% and 95%) and late in Qwen3 (57% and 52%). Absolute depth position is a property of the architecture, while the fact that categories differ in depth is shared.

The permutation test of category separation asks whether a category is tighter than an arbitrary group of its size. In GPT-2 only three of eight are in the default space, professions (separation 0.074, $p = 0.0001$), sports (0.043, 0.0001) and vehicles (0.027, 0.009), and count matching keeps professions and sports, adds fruit ($p = 0.011$) and loses vehicles (0.058). Qwen3 separates seven of eight, furniture missing at $p = 0.080$, with professions strongest (0.110), and the same seven clear the count-matched space. In both models the eight categories together clear $p = 0.0001$.

**The category names do not form a group of their own.** The 8 label words sit no closer to each other than a random 8 of the 206 words, separation 0.008 at $p = 0.66$ in GPT-2 and 0.020 at $p = 0.18$ in Qwen3, and $p = 0.82$ and 0.22 under count matching. This agrees with module 1, which finds no depth difference between names and members at this threshold.

**The same statistic on both geometries.** A sceptic could object that the gap above is an artefact of comparing two different statistics, Jaccard on one side and Jensen-Shannon on the other. `profile_jaccard` closes that hole. It is the weighted (Ruzicka) Jaccard,

$$ J(p, q) = \frac{\sum_k \min(p_k, q_k)}{\sum_k \max(p_k, q_k)}, $$

which on set indicator vectors reduces exactly to the ordinary $|A \cap B| / |A \cup B|$. Running it on layer profiles asks the Jaccard question of the depth distribution instead of the neuron set, with the functional form held fixed. It lands at ARI 0.072 in GPT-2 and 0.106 in Qwen3, within the range of the other profile metrics and nowhere near the 0.541 and 0.799 the same index reaches on expert sets. The gap is therefore a property of the representation and not of the measure.

It is also the registry's only L1 member. Profiles are normalized, so $\sum_k \max = 2 - \sum_k \min$ and $\sum_k \min(p,q) = 1 - \mathrm{TV}$, giving $J = (1 - \mathrm{TV})/(1 + \mathrm{TV})$, a strictly decreasing function of total variation distance. Being a monotone transform of TV, it ranks every pair as TV does, so rank-based statistics read the two identically while average linkage and the linear consumers do not, since a mean of transformed distances is not the transform of a mean.

**The metric sweep.** The divergence family, `profile_jaccard`, `wasserstein` and `cosine` lie between ARI 0.058 and 0.077 in GPT-2, with `pearson` and `spearman` at essentially nothing, 0.000 and 0.014. In Qwen3 all eight lie between 0.082 (`wasserstein`) and 0.119 (`spearman`). In GPT-2 `pearson` and `spearman` also build the most faithful profile trees, cophenetic 0.812 and 0.863 against 0.651 for the default, so a faithful tree is not a useful one. `wasserstein` has the highest $\eta^2$ on the depth centre of mass in both models, 0.890 and 0.917, which is what it should do, since it is the only metric in the registry that reads bin order. No metric changes the conclusion of this study, since all leave the profile trees far below the expert-set tree on category agreement.

**The link graphs are the sharpest result of the study.** The same 206 words, at the same threshold, in the same model, drawn twice:

|  | GPT-2 Jaccard | GPT-2 profile | Qwen3 Jaccard | Qwen3 profile |
|---|---|---|---|---|
| edges retained | 465 | 456 | 451 | 459 |
| within-category | 349 | 117 | 382 | 171 |
| label to member | 40 | 30 | 32 | 30 |
| cross-category | 76 | 309 | 37 | 258 |
| within-category share, categorized edges | 82.1% | 27.5% | 91.2% | 39.9% |
| the same under label permutation | 12.4% | 12.4% | 12.4% | 12.4% |
| ratio observed over null | **6.62** | **2.21** | **7.36** | **3.22** |
| $p$ | 0.0001 | 0.0001 | 0.0001 | 0.0001 |
| within-category share, strongest quartile | 83.2% | 38.3% | 90.5% | 53.7% |

Both similarities beat chance and they are not close to each other. Describing a word by WHICH neurons it recruits puts about seven times as many edges inside a category as chance allows. Describing the same word by WHERE along depth those neurons sit puts two to three times as many, so the profile geometry carries real category information and carries far less of it. Across all eight metrics the profile graphs span 23.0 to 27.5 percent within-category in GPT-2 and 31.8 to 41.1 in Qwen3. `js_distance` and `js_divergence` produce identical graphs in both models, which is correct, since they rank each word's neighbours identically.

**Modules.** The expert-set graph divides into 13 / 11 modules (GPT-2 / Qwen3) whose purity is 0.808 / 0.884 against 0.262 / 0.249 under reassigned categories ($p = 0.001$), with an adjusted Rand index of 0.506 / 0.720. The profile graph divides into 11 / 11 modules with purity 0.348 / 0.475 against 0.25 ($p = 0.001$) and an index of 0.077 / 0.187. Over the partitions of the 100 seeds the index is $0.50 \pm 0.02$ / $0.67 \pm 0.04$ for the expert sets and $0.08 \pm 0.01$ / $0.18 \pm 0.01$ for the profiles (mean and standard deviation), so the difference between the graphs does not depend on the partition chosen. In Qwen3 the modules follow the categories closely, professions and vehicles splitting into two, and the clearest mixed module holds apricot, honeydew, pomegranate, tangerine, tuxedo, artichoke and trolley, seven words that the tokenizer splits into two to four tokens, while 72% of the words are single tokens. The values of the 9 December one-off (purity 0.777 / 0.854, index 0.486 / 0.692) were lower because its script scored the eight category names as a ninth category.

The paper's other claims reproduce as well. GPT-2's heaviest edges are judge to lawyer at 0.395, educator to teacher at 0.380, basketball to hockey at 0.333, hockey to soccer at 0.317 and rugby to soccer at 0.306, and Qwen3's educator to teacher at 0.387, judge to lawyer at 0.328, parakeet to parrot at 0.278 and clerk to secretary at 0.273. Many surviving edges across categories are interpretable, airplane to pilot (0.242 and 0.180), boat to sailing (0.160 and 0.151), bicycle to cycling (0.151 and 0.144), helicopter to pilot (0.155 and 0.099), and the two homonyms of squash (0.205 and 0.154). These are the relations the paper singles out, its examples being "driver" reaching "bus" and "vehicle" and "racing" joining sports to vehicles.

The written form explains part of the rest. All ten same-token pairs of GPT-2 and all five of Qwen3 appear among the edges across categories, 10 of 76 and 5 of 37, with dress to dresser at 0.242 tied for the heaviest in GPT-2. Most edges across categories join words that do not open with the same token.

### Study C across AP thresholds

Whole-model scope. `words` counts the words each space could cluster, given as expert-set / profile where they differ, `profile ARI` and $\eta^2$ depth describe the tree of `js_distance`, and the two graph columns are the shares of link-graph edges joining two words of one category.

| Model | AP | words | expert-set ARI | profile ARI | $\eta^2$ depth | expert-set graph within | profile graph within |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 206 | **0.665** | 0.072 | 0.603 | 87.1% | 31.3% |
| GPT-2 | 0.6 | 206 | **0.541** | 0.073 | 0.694 | 82.1% | 27.5% |
| GPT-2 | 0.7 | 206 | **0.346** | 0.031 | 0.446 | 73.5% | 25.9% |
| GPT-2 | 0.8 | 206 | **0.110** | 0.022 | 0.516 | 58.9% | 21.3% |
| GPT-2 | 0.9 | 195 / 172 | **0.000** | 0.033 | 0.672 | 46.9% | 16.8% |
| Qwen3 | 0.5 | 206 | **0.796** | 0.143 | 0.539 | 93.6% | 42.6% |
| Qwen3 | 0.6 | 206 | **0.799** | 0.106 | 0.702 | 91.2% | 39.9% |
| Qwen3 | 0.7 | 206 | **0.734** | 0.102 | 0.710 | 87.9% | 38.3% |
| Qwen3 | 0.8 | 206 | **0.579** | 0.002 | 0.142 | 77.5% | 33.4% |
| Qwen3 | 0.9 | 206 | **0.251** | 0.026 | 0.396 | 62.3% | 26.2% |

First, the set-over-profile advantage holds at every threshold at which the expert sets carry category structure, which is every one but AP 0.9 in GPT-2. Second, GPT-2 loses that structure sooner. Its expert-set ARI falls from 0.665 to 0.110 between AP 0.5 and 0.8, while Qwen3 stays near 0.8 up to AP 0.6 and keeps 0.579 at AP 0.8, consistent with the smaller expert sets of GPT-2. Third, the profile tree's category agreement is small at every threshold, at most 0.143, and its $\eta^2$ on depth is mostly high but unstable, between 0.45 and 0.69 in GPT-2 and between 0.14 and 0.71 in Qwen3.

By sublayer at AP 0.6, the expert-set ARI in Qwen3 reads 0.782 for `mlp.gate_proj`, 0.724 for `self_attn.o_proj`, 0.710 for `mlp.up_proj`, 0.571, 0.549 and 0.411 for the value, query and key projections, and 0.154 for `mlp.down_proj`. In GPT-2 it reads 0.451 for `mlp.c_fc`, 0.378 for `attn.c_attn`, 0.295 for `attn.c_proj` and 0.019 for `mlp.c_proj`. The projection that writes the feed-forward output back is the weakest in both models.

### Study E, category decoding

Values are Qwen3 / GPT-2 in this section. All 198 members enter both models, and 197 enter GPT-2's sub-layer comparison, where one member holds fewer than two experts in the attention output projection.

The depth profile decodes the category at a balanced accuracy of 0.507 / 0.290 with the confounds regressed out, against a count-stratified null of mean 0.157 / 0.134 and 95th percentile 0.197 / 0.172, p 0.001 in both, the smallest attainable with 1,000 reassignments. The null mean sits above the chance of 0.125, more in Qwen3, which is the accuracy the expert count leaks after the regression. With the confounds kept the profile reaches 0.559 / 0.367, and the confounds alone 0.268 / 0.261. The centre of mass and entropy reach 0.238 / 0.186, far below the full profile ($t = -6.38$ / $-2.59$, p below 0.0001 / 0.013), so the category is not carried by how deep and how spread the experts are but by the shape of the profile.

Leaving the corpus frequency in the profile gives 0.528 / 0.284 instead of 0.507 / 0.290, a difference within the variation of the folds (p 0.33 / 0.78), so the result does not depend on whether frequency is removed. The expert count still shapes the proportions after they are divided by it. Larger sets have higher entropy within the categories (0.35 / 0.70), and at equal set size the relation holds (0.28 / 0.60, pooled over the members 0.29 / 0.69 against 0.33 / 0.78), so it is not only the roughness of small sets. This is why the count is regressed out and the null permutes labels within strata of the count.

| Model | AP 0.5 | AP 0.6 | AP 0.7 | AP 0.8 | AP 0.9 |
|---|---|---|---|---|---|
| Qwen3 | 0.599 against 0.145, p 0.001 | 0.507 against 0.157, p 0.001 | 0.404 against 0.141, p 0.001 | 0.297 against 0.135, p 0.001 | 0.238 against 0.138, p 0.001 |
| GPT-2 | 0.383 against 0.139, p 0.001 | 0.290 against 0.134, p 0.001 | 0.210 against 0.129, p 0.001 | 0.152 against 0.133, p 0.182 | 0.151 against 0.136, p 0.272 |

The profile decodes the category at every threshold in Qwen3 and up to AP 0.7 in GPT-2, with an accuracy that falls as the expert sets thin.

Every quarter of depth decodes above the maximum over quarters under the null (95th percentile 0.211 / 0.183), and none matches the whole profile. In Qwen3 the second quarter is best, 0.401, then the last, 0.355, the third, 0.328, and the first, 0.247. In GPT-2 the quarters lie between 0.188 and 0.222, the third the highest, and only the third is not significantly below the whole profile (difference $-0.071$, p 0.082). The activation patterns of Qwen3 single out professions, whose pattern peaks in blocks 15 to 19, and professions are the best recalled category, 0.82 against 0.42 to 0.54 for the others. GPT-2 recalls professions least, 0.15 with fruit, and sports most, 0.48. The largest confusions are vegetables taken for fruit (0.22) and furniture for clothing (0.18) in Qwen3, and professions for clothing (0.24) and vehicles and furniture for each other (0.23 and 0.22) in GPT-2.

No sub-layer type decodes significantly better than the whole model. On the same members and splits the whole model reaches 0.507 / 0.302. The best single types are the gate projection of Qwen3, 0.538 (difference +0.031, Holm p 0.82), and the attention output projection of GPT-2, 0.325 (+0.022, Holm p 0.82), each from far fewer experts, a median of 1,438 against 3,680 and 52 against 462 per member. The attention output projection of Qwen3 follows at 0.464 (Holm p 0.82 against the whole model). The down projection, 0.304, and in GPT-2 the contraction, 0.181, and the joint query, key and value projection, 0.193, decode significantly worse than the whole model (Holm p 0.0003, 0.0099 and 0.017), and so does the value projection of Qwen3, 0.370 (Holm p 0.043), the up, query and key projections lying between 0.388 and 0.414 with Holm p 0.056 to 0.11. Between sub-layer types, after Holm's adjustment over the 21 / 6 pairs, only the gate and the attention output projections beat the down projection (Holm p 0.0019 and 0.047), and the attention output projection beats the contraction in GPT-2 (Holm p 0.0031). Every type decodes above its own null (Holm p at most 0.012).

The two models agree where the order is significant. The projection that writes the feed-forward output back into the residual stream decodes worst, and the first feed-forward projection and the attention output projection decode as well as the whole model. Section 1.3's category separation by the Jaccard index also puts the down projection and the contraction last, but puts the attention output projection below the first feed-forward projections in both models, while here it decodes as well as they do.

## Limitations

**The concept-to-label-word count residual.** The count-matched null is defined over the full pair population, and on that population it works. Over all 21,115 pairs on the block axis, GPT-2 / Qwen3 at AP 0.6, the raw agreement $S$ correlates with the pair's smaller expert count at Spearman $+0.26$ / $+0.12$ and the standardized $z$ at $+0.03$ / $+0.03$ (one-off). It does not remove the residual on the pairs of a member and a category label, where $z$ still correlates with the member's expert count at $+0.22$ / $+0.19$ over the 1,584 pairs of the 198 members with the 8 labels, and at $+0.24$ / $+0.15$ over the 198 members with their own label. The reason is structural. Such a pair is systematically asymmetric, since the label word holds a smaller expert set than most of the members, and the pair's neighbourhood in the count coordinate is drawn from the same asymmetric family, so the null has little left to subtract.

This residual does not bias Study A's estimates. A member's expert count is itself unrelated to human typicality, $\rho_W$ 0.020 ($p = 0.78$) in GPT-2 and $-0.091$ ($p = 0.21$) in Qwen3 (module 2, section 2.4), so a feature confounded with count has no channel through which the confound could manufacture accuracy against that target. It is a limitation of describing the label-word $z$ as size-free, not a limitation of the study's conclusions.

**The calibration of $z_{\text{cen}}$ is underpowered rather than clean.** Its correlation with the member's expert count is $+0.14$ ($p = 0.054$) in GPT-2 and $+0.09$ ($p = 0.21$) in Qwen3 over the 198 members, smaller than that of the label-word $z$, but a sample of this size cannot exclude a correlation of that order.

**The centroid null matches on pooled count, not on the number of profiles averaged.** Each entry of the centroid null is placed at $(\log n_c, \log N_j)$, where $N_j$ is the centroid's POOLED expert count. A three-member category's leave-one-out centroid averages two profiles while a twenty-member one averages nineteen, so at equal pooled count those two centroids carry different amounts of averaging noise, and the coordinate does not condition that difference out. The effect is second order, but it is a stated property of the construction rather than something to discover later.

**Study B inherits a presence gate it does not strictly need.** The design frame requires the category LABEL WORD to hold at least one expert before any of that category's concepts enter, which Study A needs and Study B's concept-to-concept features do not. Every label keeps at least one expert at every threshold of both trees, so the gate removes nothing here, and it would make Study B under-report the pairs it could have fitted on a sparser run.

**`vegetables` is the weakest category in both studies, and the pooled means hide it.** On the Jaccard cell under the category name it ranks 27.9 percent of its pairs correctly in GPT-2 and 33.7 in Qwen3, so the members that share more units with the word are the less typical ones, and on the pairs its $\rho_k$ is the lowest of both models, $-0.079$ and 0.340. Module 2's section 2.1 gives the likely reason. The most typical vegetables hold the largest expert sets, and a large set caps its Jaccard index with a smaller one. The text similarity does not share this limit and ranks vegetables at 55.8 percent under the category name and 68.4 under the other members. The module draws `ranker_pair_errors.png` so that a systematically inverted category can be inspected rather than only averaged over.

**At strict thresholds Study A's numbers can be degenerate.** At AP 0.9 the Jaccard index with the label is exactly 0 for 103 of the 106 members Study A keeps in GPT-2 and for 164 of 198 in Qwen3. Those cells must not be read as a result. The guards catch the empty case but not this one, where a study runs, writes a table and reports accuracies built almost entirely on a constant feature.
