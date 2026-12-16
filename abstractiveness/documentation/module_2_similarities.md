# Module 2: Similarities

Module 2 measures how alike two words' expert sets and layer profiles are, and relates those similarities to human judgments of similarity, to typicality and to word frequency. It gathers what used to be four modules: the concept-to-category similarities (former module 3), the pairwise heatmaps and their validation against human ratings (former module 5), cosine typicality (former module 7), and every correlation panel that involves a similarity, a typicality or a frequency (former module 4). The one correlation about the layer distribution itself, entropy against expert count, is section 1.2 of module 1.

Outputs are written to `AP_<t>/2_similarities/`, one folder per section plus one folder grouping the per-metric layer-profile outputs, so the eight registered profile metrics do not flood the section folders:

| Section | Folder | Contents |
|---|---|---|
| 2.1 Category concept similarities | `2.1_category_concept_similarities/` | each concept against its category label: Jaccard, overlap, layer-profile agreement, Jaccard against layer profile on these pairs, a per-category summary with one appendix figure per category, and ExpertLens's domain statistics |
| 2.2 Pairwise similarities | `2.2_pairwise_similarities/` | every word pair: Jaccard, overlap and shared-count matrices, heatmaps, category contrast, Jaccard against layer profile over all pairs, the category-mean Jaccard matrix and one appendix heatmap per category |
| 2.3 Human similarity validation | `2.3_human_similarity_validation/` | every pairwise matrix and the probing-text baseline against Richie and Bhatia's human pair ratings |
| 2.4 Typicality | `2.4_typicality/` | cosine typicality, and every correlation with human typicality |
| 2.5 Frequency correlations | `2.5_frequency_correlations/` | the corpus frequency matched to the model, OpenWebText for GPT-2 and FineWeb for Qwen3, against the expert measures and human typicality, and Jaccard against that frequency controlling for human typicality |
| per-metric layer profiles | `layer_profile_measures/` | `hierarchy/` (section 2.1), `heatmaps/` (sections 2.2 and 2.3) and `similarity_correlation/` (section 2.3) |

Every section runs once per analysis scope. The whole model writes to the folders above, and a sublayer scope computes only its `sublayer_comparison` rows unless the executor's `WRITE_SUBLAYER_OUTPUTS` is switched on, in which case it writes the same folders under `sublayers/<rank>_<sublayer>/`. Module 1 defines the scopes, the rank prefix and the two layer axes in *Analysis scopes and the two layer axes*. Example tables below cite the run that produced them, in that run's folder layout.

## Research question

Do the expert units associated with a concept overlap strongly with those of the category that contains it, which would support a hierarchical organization where category labels capture a meaningful parent structure? Beyond that one pairing, does the expert structure form recognizable clusters, with concepts of the same category sharing more experts with each other than with concepts of other categories, and does the similarity of two words' expert sets predict how similar people judge them to be?

Two further questions concern single words. Does the expert structure of a category recover human judgments of typicality, with concepts humans rate as more typical also closer to the category's expert-allocation prototype? And are concepts that are more typical or more frequent also associated with more experts or stronger category alignment, and does the typicality-alignment relationship survive controlling for frequency?

## Analysis

Notation. For each item $c$ (concept or category label), let $E_c$ denote its set of expert units after AP filtering, where each element is a **(layer, unit) pair**:

$$E_c = \{(\ell, u) : \text{unit } u \text{ in layer } \ell \text{ is an expert for } c\} \subseteq \{1,\dots,L\} \times \mathcal{U}.$$

A neuron is identified by its (layer, unit) pair because the raw `unit` column holds only the neuron index within a layer, and these indices repeat across layers. The sets are therefore built by zipping `layer_idx` with `unit` (`set(zip(layer_idx, unit))` per concept), which gives $|E_c| = n_c$, the concept's expert count. Section 2.1 iterates over every `(concept, category)` row of the metadata with a non-null category, that is, every hierarchical pair $(c, k)$ where $k$ is the parent category of concept $c$. Pairs where either $E_c$ or $E_k$ is empty are skipped.

### Foundations, shared by the five sections

#### Analysis scopes and the layer axis

Sections 2.1 to 2.3 are *set-based* or read the layer axis only as a set of bins to normalize over, so they are permutation-invariant and each scope runs them once, with no axis variants. Section 2.4 is mixed. Its global prototype is set-based and is fed the scope's own flat expert rows, since on a block-aggregated frame units sharing an index across different projections of one block would collapse into a single feature and inflate every prototype. Its per-layer prototypes are order-based, so in the whole-model scope they are produced twice, suffixed `_by_block` and `_by_layer`, and once unsuffixed in a sublayer scope.

Each section writes one `sublayer_comparison.csv` and `.png` in its folder, one row per scope. Section 2.1 reports the pair count, the mean and median Jaccard and overlap, the mean layer-profile agreement and its $z$, and the within-category $\rho_W$ of Jaccard against layer profile. Section 2.2 reports the mean within-category and across-category Jaccard, their difference, the category-alignment ROC-AUC of the Jaccard matrix and of the default metric's agreement and $z$ matrices, and the $\rho$ of both all-pairs panels. Section 2.3 reports the pair-weighted mean $\rho_W$ of the Spearman agreement with the human ratings, for the Jaccard index, the default layer profile and the probing text, and of the Jaccard agreement with the text partialled out. Section 2.4 reports the within-category $\rho_W$ of cosine against human typicality with its p and concept count, the $\rho_W$ of human typicality against Jaccard and of Jaccard against cosine typicality, and the three rows of its partial figure. Section 2.5 reports the $\rho$ of the model's corpus frequency against expert count, its $\rho_W$ against Jaccard, overlap and human typicality, and the three rows of its partial figure. Every key reads `rho_<panel>`, where it read `r_<panel>` until 17 October 2026. The ROC-AUC columns are the density-robust ones, since they contrast pairs within a scope, and they are computed over level-2 concepts only, since category-label words have no same-category peers. With `WRITE_SUBLAYER_OUTPUTS` off, a sublayer scope computes only the default profile metric and skips the pair-level Mantel tests of sections 2.2 and 2.3, since the comparison rows report no p.

**The layer axis of the layer-profile measures.** Layer-profile agreement is measured on the BLOCK-AGGREGATED axis, sublayers summed within each transformer block, giving 28 bins on Qwen3 and 12 on GPT-2 in place of the flat 196 and 48. A bin is then a transformer block and nothing else, so $S$ and $z$ read as agreement in depth allocation, whereas on the flat axis a bin is a block crossed with a sublayer, since `build_layer_mapping_from_layers` numbers layers as `block * n_sublayers + sublayer_position + 1` and indices 1 to 7 are all block 0 on Qwen3, so the same quantity confounded allocating deep with allocating to a particular projection type. The block axis is also the less noisy estimator, since the plug-in entropy bias of about $(K-1)/(2 n \ln 2)$ bits falls sevenfold from $K = 196$ to $K = 28$ and, scaling as $1/n$, falls hardest on the small expert sets the $z$ column exists to protect against. Two things this change does NOT do. The Jensen-Shannon divergence sums over bins independently and never touches bin adjacency, so it is permutation invariant and neither axis measures depth in an ordered sense. What changes is what a bin MEANS and how noisily it is estimated, nothing about ordering. And every `sublayers/` scope is numerically unchanged, because aggregating a single-sublayer frame is an identity relabel, such a frame already holding exactly one layer per block. The set-based measures are untouched, since the Jaccard index reads neuron identity and never sees the layer axis as anything but part of a unit's key. The columns of `category_concept_similarity_metrics.csv` keep their existing names, `layer_profile_similarity_pct`, `layer_profile_jsd_bits` and `layer_profile_z`, since renaming this module's reporting surface was out of scope for the change.

#### Correlation panels and the coverage rule

Sections 2.1, 2.2, 2.4 and 2.5 carry correlation panels, and module 1's section 1.2 carries one more, all drawn through `core/correlation_reporting.py`. `regression_row` applies the coverage rule below and computes Spearman's $\rho$ with its two-sided permutation p through `spearman_test`, over all concepts or within categories and partial on any controls, `run_regression_panel` draws a single panel with its CSV, and `run_regression_grid` draws one row of panels sharing an x variable, each panel a `Panel` that names its summary row, its CSV columns, its title, its y variable, its ranks and its controls, and each dropping only its own missing rows. Every panel draws what its test compares, the raw values, the deviations from the category means or, for a partial coefficient, the standardised rank residuals, with their least-squares line and no band, titled with what it plots and with the coefficient, $p$ and $n$ on a grey line under the title, as the README's *Correlations and permutation tests* defines under *Display*.

**Mathematical formulation.** Every panel tests one variable pair $(x, y)$ for a monotone association, with the coefficient and the two-sided permutation p defined in the README's *Correlations and permutation tests*, over the $n$ complete observations of the panel (rows with a missing value in either variable are dropped per panel). A panel whose two variables are properties of the concept alone, expert count and corpus frequency, reports the pooled $\rho$ over all concepts, its p from reassigning $x$ over them. A panel with a category-relative variable, human typicality, the Jaccard index, overlap or layer-profile agreement with the category label, or cosine typicality, reports the within-category

$$\rho_W = \sum_{k} \frac{n_k}{N}\,\rho_k,$$

with $\rho_k$ the coefficient over the $n_k$ members of category $k$ holding both values and $N = \sum_k n_k$, its p from reassigning $x$ among the members of each category. A category with fewer than three members holding both values, plus one per control, is left out. The two all-pairs rows of section 2.2 take a Mantel p instead (see there).

Spearman replaced Pearson on 17 October 2026. The variables of these panels are counts, percentages capped by the sizes of two sets and averages of ratings, and their relations rise and then flatten rather than follow a line. $\rho$ reads only the order, so it is unchanged by any monotone rescaling, such as a logarithm of the expert count, and a few large values cannot steer it. On 19 October 2026 the Pearson side columns and the t-based p of `scipy.stats.spearmanr` went, and the correlations of category-relative variables moved within categories. Pooled over categories such a correlation mixes the association inside each category with differences between categories, which the variable was not built to compare, and on the concept-to-label pairs of section 2.1 the Jaccard against the layer-profile agreement reads 0.254 / 0.314 pooled against 0.373 / 0.451 within categories (nopad trees at AP 0.6, Qwen3 / GPT-2). Each panel draws the values in their own units, as deviations from the category mean for $\rho_W$, so the axes keep the scale and the distribution of the data, except a partial panel, which draws the standardised rank residuals its coefficient correlates, and the rank scores whose least-squares slope is the reported coefficient stay in the panel's CSV.

**Where the missing values come from.** The panels never generate missingness themselves, they only inherit gaps that were created upstream, and a concept can drop out of a panel for two structurally different reasons.

The first is a value that is genuinely null in the source metadata, independent of the AP threshold. `human_typicality` is null for every category-label word (`furniture`, `clothing`, and so on), since those are root nodes with no HSJ pairwise rating of their own, and it can also be null for the small number of concepts the HSJ rating procedure did not cover. `frequency` (and therefore `log_frequency`, computed only when `frequency > 0` in `expert_counts_with_metadata`) is null or non-positive for the handful of concepts absent from the Wikipedia frequency source. These gaps show up as `NaN` inside an otherwise present row, so `dropna` removes only that row from only that panel.

The second, and the dominant one as AP tightens, is a concept disappearing entirely from an upstream table because it failed a structural condition, not because a cell is `NaN`. Three such conditions feed the panels:

- `expert_count` and everything derived from it: `expert_counts_with_metadata` builds the base table with `expert_allocation_df.groupby("concept").size()` then an inner merge onto the metadata. A concept with zero expert units surviving the AP filter has no rows to group, so it is absent from the grouped table, not present with a zero. The inner merge then drops it from `merged_metadata_df` entirely, and every panel built on that table (the expert-count panels of sections 2.4 and 2.5, and module 1's `shannon_entropy_vs_expert_count`) loses it along with it.
- `jaccard_pct` and `overlap_pct`: section 2.1 only emits a row for a concept when *both* the concept's own expert set and its parent category's expert set are non-empty (`if u_concept and u_category` in `plot_hierarchy_similarities`). Root category-label words are excluded even earlier, by `concept_metadata.dropna(subset=["category"])`, since a label is never its own child. As a consequence, if the *category label itself* loses all its experts at a strict threshold, every member concept of that category loses its Jaccard and overlap value too, not just the label.
- `global_cosine_typicality`: section 2.4 skips any category with fewer than two member concepts that still have expert data (`if len(valid_members) < 2: continue`), so every concept in an under-populated category is absent from the Jaccard against cosine typicality panel.

In short, `NaN` in a retained row means a rating was never collected, while a concept's total absence from a panel means it (or its category) ran out of surviving expert units at the current AP threshold. The two are handled the same way by `dropna`, but only the second one is threshold-dependent, and it drives the coverage collapse at strict thresholds.

**When a correlation is reported.** Every panel is gated on two conditions together, both defined as module constants (`MIN_ABSOLUTE_N = 30`, `MIN_COVERAGE_FRACTION = 0.75`):

$$n \ge \texttt{MIN\_ABSOLUTE\_N} \quad \text{and} \quad \frac{n}{n_{\text{total}}} \ge \texttt{MIN\_COVERAGE\_FRACTION},$$

where $n$ is the number of complete pairs after `dropna` and $n_{\text{total}}$ is a fixed count of concepts that could in principle have contributed to that panel, read once from `concept_metadata` and independent of the AP threshold: the full metadata row count for panels that only need metadata and expert counts, or the count of concepts with a defined category for the Jaccard/overlap/Cosine-Typicality panels (root labels never appear there by construction and are excluded from the denominator). Because $n_{\text{total}}$ does not move with the AP threshold, `coverage_pct` in the summary reports how much of the concept set a given panel rests on at any threshold. The gate suppresses reporting on small or non-representative subsets, since survivors at a strict AP are systematically the higher-frequency or better-populated concepts rather than a random sample.

When a panel clears both bars, $\rho$, its p and the line are computed and drawn. When it does not, the remaining points are drawn without the line (with the coverage shortfall on the grey line under the title) and the CSV holds them, but `spearman_rho` and `spearman_p` are left empty in `correlation_summary.csv`. Every panel gets a summary row either way, with `n_points`, `n_total_relevant`, and `coverage_pct` always populated. A skipped panel is not a fault, so the log carries one line per scope counting the skipped panels with their range of $n$ and coverage, while the per-panel detail is written at DEBUG level only.

**Generated data structures.** Each panel writes a CSV with the concept, its category, its two columns, their rank scores `<column>_rank_z`, which a partial panel draws, and, for a within-category panel without controls, the drawn deviations from the category means `<column>_residual`, and a grid of panels one CSV with the rank scores of each panel as `<column>_rank_z_<key>` and those deviations as `<column>_residual_<key>`. Each section with panels writes its own `correlation_summary.csv`, one row per named panel of that section.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| plot_name | string | (none) | Identifier of the corresponding regression/plot (matches the `.png` file stem). |
| x_variable | string | $x$ | Name of the column used on the x-axis. |
| y_variable | string | $y$ | Name of the column used on the y-axis. |
| controlling_for | string | $c$ | Control variables joined by a plus sign, only populated for the partial rows of sections 2.4 and 2.5, and empty otherwise. |
| ranks | string | (none) | `pooled` or `within category`, the items over which the ranks are taken and the coefficient computed. |
| spearman_rho | float or empty | $\rho$ or $\rho_W$ | Spearman's coefficient, partial when `controlling_for` is set, the value of the panel and of `sublayer_comparison.csv`, left empty when the panel did not clear the coverage bar (see above). |
| spearman_p | float or empty | $p$ | Two-sided permutation p of spearman_rho over 9,999 reassignments, left empty under the same condition. |
| n_points | int | $n$ or $N$ | Number of concepts the coefficient used, after dropping missing values and the categories too small for a within-category coefficient. |
| n_total_relevant | int | $n_{\text{total}}$ | Fixed count of concepts that could in principle contribute to this panel (read from `concept_metadata`, independent of AP), the coverage denominator. |
| coverage_pct | float | $100 \, n / n_{\text{total}}$ | Percentage of the relevant concepts actually retained. A correlation is only computed when `n_points >= 30` and `coverage_pct >= 75`. |

The `pearson_r` and `pearson_p` columns of trees written before 19 October 2026 are **not generated by the current code**.

#### The profile metric registry

**Motivation.** Section 2.1 argues for Jensen-Shannon on grounds that rule out several alternatives, and those arguments are predictions rather than measurements. The registry turns them into measurements. "Do these two words allocate their experts to the same depths" has no single correct formalization, the candidate measures disagree by construction, and running all of them costs one extra agreement matrix each over profiles that are built once, so the choice is now reported rather than assumed.

**The eight measures.** All take the row-normalized profiles $p_c, p_k$ of section 2.1 and are oriented so that a higher value means more similar, with 100 for identical profiles. Writing $P_c[\ell] = \sum_{j \le \ell} p_c[j]$ for the cumulative profile, $\langle\cdot,\cdot\rangle$ for the inner product over bins, $\bar{p} = 1/L$ for the mean of any normalized profile, and $r(p_c)$ for the vector of average ranks of $p_c$'s own bins:

| Metric | Definition | Range |
|---|---|---|
| `js_distance` | $100\,(1 - \sqrt{\mathrm{JSD}})$ | 0 to 100 |
| `js_divergence` | $100\,(1 - \mathrm{JSD})$ | 0 to 100 |
| `hellinger` | $100\,(1 - \sqrt{1 - \sum_\ell \sqrt{p_c[\ell]\,p_k[\ell]}}\,)$ | 0 to 100 |
| `cosine` | $100\,\langle p_c, p_k\rangle / (\lVert p_c\rVert\,\lVert p_k\rVert)$ | 0 to 100 |
| `pearson` | $100\,\langle p_c - \bar{p}, p_k - \bar{p}\rangle / (\lVert p_c - \bar{p}\rVert\,\lVert p_k - \bar{p}\rVert)$ | $-100$ to 100 |
| `spearman` | the `pearson` formula applied to $r(p_c)$ and $r(p_k)$ | $-100$ to 100 |
| `wasserstein` | $100\,\big(1 - \tfrac{1}{L-1}\sum_{\ell=1}^{L-1} \lvert P_c[\ell] - P_k[\ell]\rvert\big)$ | 0 to 100 |
| `profile_jaccard` | $100\,\sum_\ell \min(p_c[\ell], p_k[\ell]) \big/ \sum_\ell \max(p_c[\ell], p_k[\ell])$ | 0 to 100 |

**Implementation.** Every kernel is a thin wrapper over a scipy primitive rather than a hand-rolled formula, so the definition a reader has to trust is the library's documented one and the pipeline cannot drift from it. `js_distance` and `js_divergence` come from `cdist`'s `jensenshannon`, divided by $\sqrt{\ln 2}$ because `cdist` does not forward a `base` argument and therefore returns nats. `cosine` and `pearson` come from `cdist`'s `cosine` and `correlation`, `spearman` from `scipy.stats.rankdata` followed by the same `correlation` kernel, `hellinger` from `cdist`'s `euclidean` over square-rooted profiles divided by $\sqrt{2}$, `profile_jaccard` from `cdist`'s `braycurtis`, and `wasserstein` from `scipy.stats.wasserstein_distance`.

Two of those substitutions are worth stating because they are not merely cosmetic. Hellinger was previously computed as $\sqrt{1 - \mathrm{BC}}$, which cancels catastrophically when two profiles are similar and $\mathrm{BC}$ approaches 1: on a pair whose true distance is $2.16 \times 10^{-9}$ it returned essentially zero, a 100 percent relative error, where the Euclidean form errs by $7 \times 10^{-18}$. Similar pairs are exactly the regime a clustering reads, so this was a real defect rather than a rounding preference. Wasserstein, by contrast, was verified correct: the library agrees with the previous cumulative-difference implementation to $1.8 \times 10^{-14}$, at a cost of about 0.6 seconds per $205 \times 205$ matrix against 2 milliseconds, which is affordable at one matrix per scope.

Every kernel marks a pair NaN when either profile carries no mass at all, since an all-zero row is the absence of a profile rather than a disagreement with one. That restates at the kernel what `MIN_PROFILE_EXPERTS` enforces upstream, and it matters because the library functions disagree about the degenerate case: `jensenshannon` divides by the row sum and returns infinity, `braycurtis` returns NaN, and `wasserstein_distance` raises.

They fall into four families. The **divergence family**, `js_distance`, `js_divergence` and `hellinger`, compares the profiles as distributions and is bounded, symmetric and finite on disjoint support. The first two are monotone transforms of one another, so they rank every pair identically and differ only in spacing, which matters solely to the linear models of module 5, where a linear function of $\sqrt{\mathrm{JSD}}$ is not a linear function of $\mathrm{JSD}$. Hellinger differs genuinely, since the square root inside its sum lifts the small bins and makes it more sensitive to agreement in a profile's thin tail.

The **correlation family**, `cosine`, `pearson` and `spearman`, compares the profiles as vectors over bins. Centring is what separates the last two from the first: it removes the shared baseline every word inherits, the model's global expert density over depth, so those two read the deviation from that baseline and can go negative, meaning one word is heavy where the other is light. No member of the divergence family can express that.

`profile_jaccard` is the **L1 family**, and it is in the registry for a specific comparison rather than for variety. It is the weighted (Ruzicka) Jaccard, and on set indicator vectors it reduces exactly to the ordinary $|A \cap B| / |A \cup B|$ that section 2.1 computes on expert sets, verified to machine precision. Registering it lets the pipeline's two geometries be contrasted under one functional form: "which neurons does a word recruit" and "where along depth does it put them" can then be compared without the statistic itself changing between them, which is the only way the difference between them can be attributed to the representation. Module 5's Study C is where that comparison is drawn.

Its relation to the rest is exact rather than approximate. Profiles are normalized, so $\sum_\ell \max = 2 - \sum_\ell \min$ and $\sum_\ell \min(p_c, p_k) = 1 - \mathrm{TV}$ with $\mathrm{TV}$ the total variation distance, giving

$$ J = \frac{1 - \mathrm{TV}}{1 + \mathrm{TV}}, $$

a strictly decreasing function of total variation, confirmed numerically at Spearman exactly $-1$. It therefore ranks every pair as $\mathrm{TV}$ does, so any rank-based statistic reads the two identically, while average linkage and the linear consumers of module 5 do not, since a mean of transformed distances is not the transform of a mean. One minus this agreement is a true metric on the simplex, which is what makes it safe to cluster on.

`wasserstein` stands alone as the only measure in the registry that reads bin **order**. Every other one is permutation invariant, so a word peaking at block 3 and a word peaking at block 4 are exactly as different to them as a word peaking at block 27, which is the wrong reading of a depth axis. Wasserstein charges the distance the mass has to travel, so near misses in depth score as near misses. The consequence is that it is meaningful only on an axis whose adjacency is real, that is on the block axis this module uses. On the flat layer axis adjacent bins are different projection types of the same block, so what it would measure there is largely sublayer alternation rather than depth.

`PROFILE_METRIC_GROUPS` sorts the eight into the three groups of Chapter 4, by what a metric compares. The **overlap of proportions** reads a profile as a probability distribution and compares it block by block, `js_divergence`, `js_distance`, `hellinger` and `profile_jaccard`, the divergence and L1 families above. The **pattern across blocks** reads it as a vector over the blocks, `cosine`, `pearson` and `spearman`, the correlation family. The **distance along the network**, `wasserstein`, alone respects the order of the blocks. The first metric of each group is its representative (`REPRESENTATIVE_PROFILE_METRICS`: `js_divergence`, `cosine`, `wasserstein`), which module 5's selected-metric figure draws, chosen as described there.

**Scale is deliberately not part of the contract.** The registry fixes orientation and nothing else, because every consumer standardizes or ranks the feature, and forcing a shared scale would manufacture a false comparability between measures that are not on one scale in the first place. The practical consequence is that raw agreement columns must not be compared across metrics. The $z$ columns can be, since each is a standard score against the same count-matched null over the same pairs, and so can any rank-based statistic computed from them.

**Generated data structures.** `profile_metric_comparison.csv` and `profile_metric_comparison.png`, one row per metric, carrying `mean_agreement` and `median_agreement` for scale, `mean_z`, and `share_z_positive`, the fraction of concepts agreeing with their category label on depth more than two arbitrary words of those expert counts do. That last column is the blunt reading, and 0.5 is where a metric is finding nothing, since $z$ is centred on the null by construction. The default metric is drawn in the figure's reference color, and the title says so.

### 2.1 Category concept similarities

Each concept against its own category label. Written to `2.1_category_concept_similarities/`, with the per-metric layer-profile files in `layer_profile_measures/hierarchy/`.

#### Expert-set similarity between a concept and its parent category

**Mathematical formulation.** Two set-similarity metrics are computed for each pair $(c, k)$, both expressed as percentages. The Jaccard index measures *global equivalence* of the two sets, the intersection over the union:

$$J(c, k) = 100 \cdot \frac{|E_c \cap E_k|}{|E_c \cup E_k|} \in [0, 100].$$

$J$ is symmetric and penalizes any mismatch in either direction: it can only be high when the two sets are close to identical, so a small concept set inside a much larger category set scores low even if the concept's experts are all shared. The overlap coefficient instead measures *subset containment*, the intersection over the smaller set:

$$O(c, k) = 100 \cdot \frac{|E_c \cap E_k|}{\min(|E_c|,\, |E_k|)} \in [0, 100],$$

which reaches 100 whenever one set is entirely contained in the other, regardless of the size difference. Read together, the two metrics separate two hypotheses. A high $J$ would mean concept and category recruit *the same* experts, whereas a high $O$ with a low $J$ would mean the smaller set (typically the concept's or the category's, whichever is smaller) is largely *inside* the other, a signature compatible with hierarchical containment rather than identity. Note that $J(c,k) \le O(c,k)$ always, since $|E_c \cup E_k| \ge \min(|E_c|, |E_k|)$.

**Generated data structures.** One CSV, `category_concept_similarity_metrics.csv`, with one row per concept-category pair. Alongside the two percentages, the raw set sizes behind them are stored, because a percentage alone hides its scale: an overlap of 20% resting on a 15-expert concept set is far less stable than the same 20% resting on a 1,500-expert set (one shared expert more or less moves the former by nearly 7 points), which is the same small-denominator caveat module 1 raises for its layer percentages.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| concept | string | $c$ | The concept being compared. |
| category | string | $k$ | The parent category label. |
| hierarchy | string | (none) | String describing the concept-category relationship ("$k$ -> $c$"). |
| jaccard_pct | float | $J(c,k)$ | Percentage similarity computed with the Jaccard index. |
| overlap_pct | float | $O(c,k)$ | Percentage similarity computed with the overlap coefficient. |
| shared_expert_units | int | $\|E_c \cap E_k\|$ | Raw number of (layer, unit) experts shared by concept and category. |
| concept_expert_units | int | $\|E_c\|$ | Size of the concept's expert set. |
| category_expert_units | int | $\|E_k\|$ | Size of the category's expert set. |
| layer_profile_similarity_pct | float | $S(c,k)$ | Layer-profile similarity, see below. |
| layer_profile_jsd_bits | float | $\mathrm{JSD}(p_c,p_k)$ | Raw Jensen-Shannon divergence between the two layer profiles, in bits. |
| layer_profile_z | float | $z(c,k)$ | Standardized excess of $S$ over the count-matched null, see below. |

Example (head, first 8 columns, of `AP_0.6/2_similarities/2.1_category_concept_similarities/category_concept_similarity_metrics.csv` in `research_plots_qwen_base_richie_hsj_FINAL`):

| concept | category | hierarchy | jaccard_pct | overlap_pct | shared_expert_units | concept_expert_units | category_expert_units |
|---|---|---|---|---|---|---|---|
| bed | furniture | furniture -> bed | 8.3248 | 20.2500 | 81 | 654 | 400 |
| bench | furniture | furniture -> bench | 2.9046 | 7.0000 | 28 | 592 | 400 |

Two **bar charts** plot the same table, one per metric, with each pair's `hierarchy` tick label colored in its category's color (matching the palette used by section 2.2's heatmaps), so the category blocks are readable directly from the axis:

- `jaccard_hierarchy.png`, `jaccard_pct` ($J(c,k)$, x-axis) plotted against `hierarchy` (y-axis, one bar per concept-category pair), showing Jaccard similarity as a percentage for each concept-category hierarchy.
- `overlap_hierarchy.png`, `overlap_pct` ($O(c,k)$, x-axis) plotted against `hierarchy` (y-axis), showing the overlap coefficient as a percentage for each concept-category hierarchy.

#### Agreement in the layer distribution of the two expert sets

**Motivation.** Both set metrics above ask *which neurons* the two words share, so a concept and its category that allocate the same proportion of their experts to the same depths, without ever recruiting the same neuron, score zero on both. That is a real form of representational agreement, and it is invisible to any set metric. The layer profile measures it directly.

**Mathematical formulation.** Let $n_{c,\ell}$ be the number of experts word $c$ holds in layer $\ell$, and $n_c = \sum_\ell n_{c,\ell}$ its total expert count. The **layer profile** of $c$ is the normalized vector

$$p_c[\ell] = \frac{n_{c,\ell}}{n_c}, \qquad \sum_{\ell=1}^{L} p_c[\ell] = 1,$$

with $L$ the number of layers in the current scope. For a pair $(c, k)$, writing $m = \tfrac{1}{2}(p_c + p_k)$ for the mixture of the two profiles and $H(p) = -\sum_\ell p[\ell]\log_2 p[\ell]$ for the Shannon entropy in bits, with the convention $0\log_2 0 = 0$, the Jensen-Shannon divergence is

$$\mathrm{JSD}(p_c, p_k) = H(m) - \tfrac{1}{2}\big(H(p_c) + H(p_k)\big) \in [0, 1].$$

It is reported as a similarity on the same scale and direction as $J$ and $O$,

$$S(c, k) = 100 \cdot \Big(1 - \sqrt{\mathrm{JSD}(p_c, p_k)}\Big) \in [0, 100].$$

The square root serves two purposes. $\sqrt{\mathrm{JSD}}$ is the Jensen-Shannon *distance*, a true metric obeying the triangle inequality, and the observed divergences bunch near zero, a region the square root expands, so the reported similarity keeps usable variance instead of saturating.

**Why Jensen-Shannon.** It is symmetric, bounded, and finite even when the two profiles have disjoint support. That last property is what rules out the alternatives: a concept holding experts in layers where its category label holds none is common, and grows more common as the AP threshold tightens, so cross-entropy and Kullback-Leibler divergence, which are infinite there and additionally asymmetric with no principled direction between a concept and a category, cannot be used. A Pearson correlation across layer bins would be dominated by the model's global density profile, which every word inherits, leaving it pinned at a high baseline with compressed range. A Spearman correlation discards magnitude and collapses into ties at strict thresholds, where most bins are empty. The histogram intersection $\sum_\ell \min(p_c[\ell], p_k[\ell])$, which is the natural distributional analogue of the overlap coefficient, carries a finite-sample bias of order $\sqrt{K/n}$ against Jensen-Shannon's $K/n$, with $K$ the number of occupied bins, because writing $\min(x,y) = \tfrac{1}{2}(x + y - |x - y|)$ shows the absolute value accumulating sampling noise rather than cancelling it. It is therefore more sensitive to expert-set size, which is the opposite of what is wanted.

These are the reasons Jensen-Shannon is the **default**, and since the multi-metric extension of the profile metric registry they are no longer only arguments. The alternatives named here are now computed alongside it, so the claims about Pearson and Spearman can be read off `profile_metric_comparison.csv` rather than taken on trust, and the Results below report that both do behave as predicted.

**The size control.** $\mathrm{JSD}$ on normalized profiles is scale-invariant algebraically, since multiplying every count of a word by a constant leaves $p_c$ unchanged. What survives is estimation bias: $p_c$ is a multinomial estimate from $n_c$ draws, and plug-in entropy is biased low by approximately $(K-1)/(2 n \ln 2)$ bits, so a word with few experts yields a spuriously spiky profile and an inflated divergence. This cannot be normalized away, because it is a property of the sample rather than of the quantity estimated.

The control is a count-matched null built from **other real pairs**. Each pair is placed at the coordinate $(\log \min(n_c, n_k),\ \log \max(n_c, n_k))$, which is symmetric in the pair by construction, and compared against the $k$ nearest other pairs in that space, itself excluded. Writing $\mathcal{N}(c,k)$ for that reference set, $\mu_{\mathcal{N}}$ and $\sigma_{\mathcal{N}}$ for the mean and standard deviation of $S$ over it, the reported control is the standardized excess

$$z(c, k) = \frac{S(c,k) - \mu_{\mathcal{N}(c,k)}}{\sigma_{\mathcal{N}(c,k)}}.$$

A positive $z$ means the two words agree in layer allocation more than two arbitrary words of those expert counts do, and a negative $z$ means less.

The choice of reference set matters more than the arithmetic. A null that instead draws both profiles from the pooled global layer profile, at the pair's own expert counts, was tried first and rejected: it models words with no word-specific layer structure whatsoever, and since real words plainly do have idiosyncratic profiles, every real pair scored far below it and no pair reached the baseline. That null is **not generated by the current code**. That is a true statement about the model, layer allocation is strongly word-specific, but it is a global one, and it left the sign of $z$ carrying no information about the individual pair. The question the metric is asked is whether *these two words* agree more than *two arbitrary words* of these sizes, so the comparison set has to be arbitrary words.

This is why $z$, not $S$, is the reading to trust. On synthetic data where every word is drawn from one shared global profile, so that no pair has any true agreement, raw $S$ still correlates with the pair's smaller expert count at Spearman 0.965, that is, it is almost purely a size readout, while $z$ cuts that dependence to 0.04 at the full 205-word population.

One caveat belongs with that 0.04, and it is established in module 5 and recorded in full in that module's Limitations section. The residual is measured over the WHOLE pair population, which is the population the null is defined on, and it does not carry over to the concept-to-parent slice this module reports. On that slice the residual against the concept's own expert count is about $+0.21$ in Spearman rank correlation on GPT-2 at AP 0.5, on the flat axis and the block axis alike, $+0.2100$ over 1,576 pairs flat against $+0.2357$ block. The cause is structural rather than a defect of the axis or of the arithmetic. A concept-to-label pair is systematically asymmetric, since a category label holds a smaller expert set than most of the members, between the 1st and the 53rd percentile of the 206 words on GPT-2 at AP 0.5, and the pair's count neighbourhood is drawn from that same asymmetric family, so the null has little left to subtract. The consequence for this module is narrow but real, the $z$ column of `category_concept_similarity_metrics.csv` should not be described as size-free on the concept-to-parent population, and the weak positive $z$ reported in the Results below is a statement about depth agreement measured with a column that retains some size information.

The reference set is drawn by $k$ nearest neighbours rather than from a fixed grid over the count space, because the count distribution is skewed enough that a grid would leave its sparse corners with too few pairs to estimate $\sigma_{\mathcal{N}}$ from. Its size scales with the pool, $k = \operatorname{clip}(0.01\,m,\ 40,\ 300)$ for $m$ available pairs, so the neighbourhood stays local rather than absorbing the count gradient as the pool shrinks.

Because $z$ is defined relative to the pairs actually present, it is a **within-run ranking**. Its mean over all pairs is near zero by construction, so it answers which pairs agree more than comparable pairs, not whether words agree on depth in absolute terms, and comparisons of $z$ across AP thresholds or across scopes are comparisons of relative structure rather than of level.

Words holding fewer than 2 experts have no usable profile, so all three quantities are left empty for them, rather than set to zero as the Jaccard index is for an empty set. Zero is a true statement for a set metric, the word shares no experts, but it would be a false one here, asserting a maximally different layer distribution about a word that has no layer distribution at all. When fewer than 80 usable pairs survive in total, $z$ is left empty throughout, since a count-matched reference set cannot be formed from so few.

**Generated data structures.** Two columns per registered metric added to `category_concept_similarity_metrics.csv` (see the profile metric registry for the list), plus the metric-independent `layer_profile_jsd_bits`, and two bar charts per metric sharing the layout and category colors of the set-metric bar charts above:

- `layer_profile_<metric>_hierarchy.png`, `layer_profile_<metric>` ($S(c,k)$, y-axis) against `hierarchy` (x-axis), the direct counterpart of `jaccard_hierarchy.png`.
- `layer_profile_<metric>_z_hierarchy.png`, `layer_profile_<metric>_z` ($z(c,k)$, y-axis) against `hierarchy` (x-axis), with a dashed reference line at $z = 0$ marking the count-matched null.

The default metric additionally keeps its original column names, `layer_profile_similarity_pct` and `layer_profile_z`, holding the same values as `layer_profile_js_distance` and `layer_profile_js_distance_z`. The panels of sections 2.1 and 2.4 read the original names, and every results tree written before the multi-metric extension carries them, so the aliases are what keep those comparisons possible.

The same quantities are computed for every pair of words, not only concept-to-parent pairs, in section 2.2's `layer_profile_<metric>_matrix.csv` and `layer_profile_<metric>_z_matrix.csv`, and sections 2.1 and 2.2 relate them to the Jaccard index over both populations. Note that the $z$ values in this module's table are drawn from the all-pairs reference set, so a concept-to-parent pair is standardized against arbitrary word pairs of comparable size rather than against other concept-to-parent pairs. A mean $z$ above zero across this table is therefore itself a finding: it would say that concept-to-parent pairs agree on depth more than arbitrary word pairs of the same sizes do.

#### Jaccard against layer-profile agreement, concept to label

Sharing neurons with the category label and allocating experts to the same depths as the label may be the same thing or two different things. The panel `jaccard_vs_layer_profile` answers this on the concept-to-label pairs, plotting $J(c,k)$ against the default metric's $S(c,k)$ as deviations from their category means with $\rho_W$, since both are measured against the category label, over the categorized concepts as the coverage denominator. Section 2.2 repeats the comparison over every word pair, which is the population a downstream model consuming both quantities would see.

**Generated data structures.** `jaccard_vs_layer_profile.csv` with the two columns, their rank scores and the drawn residuals, `jaccard_vs_layer_profile.png`, and one row in this section's `correlation_summary.csv`.

#### Per-category summary and the appendix figures

**Mathematical formulation.** The bar charts above hold 198 bars, too many for a page. For the main text each category $k$ with members $M_k$ is reduced to the median, the first and third quartiles and the mean of $\{J(c,k) : c \in M_k\}$, and the same for $O(c,k)$. Within the category, the members' $J(c,k)$ is also correlated with their human typicality $t_c$ by Spearman's $\rho_k$ with its permutation p, the components of the within-category `human_typicality_vs_jaccard` panel of section 2.4, whose $\rho_W$ is their member-weighted mean, and which a category with few members (20 to 30) reports with wide uncertainty.

**Generated data structures.** Whole model only.

- `category_concept_similarity_by_category.csv`, one row per category with `n_members`, `label_expert_units`, for `jaccard` and `overlap` the `_median_pct`, `_q1_pct`, `_q3_pct` and `_mean_pct`, and `rho_jaccard_human_typicality` with its permutation p `p_jaccard_human_typicality` and `n_with_typicality`.
- `category_concept_similarity_by_category.png`, two panels sharing one row per category, every member as a point, the median as a dot and the interquartile range as a bar, Jaccard on the left and overlap on the right.
- `by_category/jaccard_hierarchy_<category>.png`, eight appendix figures, one per category: each member's $J(c,k)$ as a bar in the category's colour, members sorted by descending human typicality, the typicality itself as diamonds on a right-hand axis in rating units (mean rating, 1 to 7), and the within-category $\rho$, $p$ and $n$ on the grey line under the title. A correlation shows as bars falling from left to right along with the diamonds.

#### Experts shared by every member, ExpertLens's domain statistics

**Mathematical formulation.** Fedzechkina et al. (ExpertLens, arXiv 2502.15090, version 4) group four specific concepts with one broader word into a domain, for instance dog, cat, cheetah and horse with animal, and report two numbers: the share of the domain's experts that are experts for all four concepts, and the share of that shared core that is also expert for the broader word, against a baseline built from concepts of other domains. Their Table 2 gives 0.97% to 2.24% for the first and 57.85% to 70.41% for the second. Our categories have 20 to 30 members, so the statistics are averaged over random four-member domains. For a draw $D \subset M_k$ with $|D| = 4$,

$$\kappa(D) = 100\,\frac{\big|\bigcap_{c \in D} E_c\big|}{\big|\bigcup_{c \in D} E_c\big|}, \qquad \lambda(D) = 100\,\frac{\big|\bigcap_{c \in D} E_c \,\cap\, E_k\big|}{\big|\bigcap_{c \in D} E_c\big|},$$

with $\lambda$ undefined when the core is empty. Two thousand draws per category (seed 0) give the mean of $\kappa$, the mean of $\lambda$ over the draws with a non-empty core, and the rate of empty cores. The baseline repeats the computation with one member from each of four other categories against the same label $E_k$, which keeps the label and the number of words fixed and removes only the shared category. The literal version takes $D = M_k$, every member holding experts, and asks whether any neuron is an expert for the whole category and whether the category word holds it too. Expert sets are held as packed bit rows built from the sparse presence matrix, so a draw costs a few bitwise operations, about a second per scope in all.

**Generated data structures.** `category_core_overlap.csv`, whole model only, one row per category with at least four members holding experts, plus a `MEAN` row over the categories, the average ExpertLens reports over its domains. Columns `n_members`, `label_experts`, `core_pct_4` (mean $\kappa$), `core_size_4` (mean core size), `label_share_of_core_pct_4` (mean $\lambda$), `empty_core_rate_4`, the same four prefixed `random_` for the baseline, and `core_pct_all_members`, `core_size_all_members` and `label_share_of_core_pct_all_members` for the literal version. `check_module2_category_core` pins the bit arithmetic against Python sets, identical sets at 100% and 100%, a core of 5 among 25 experts at 20% with a label holding 3 of the 5 at 60%, and an empty random core.

### 2.2 Pairwise similarities

Every pair of words. Written to `2.2_pairwise_similarities/`, with the per-metric matrices and heatmaps in `layer_profile_measures/heatmaps/`.

Notation. Let $\mathcal{C}$ be the full concept list from the metadata (section 2.1 compared each concept only to its own category, whereas here every concept is compared to every other concept). As in section 2.1, each concept's expert set $E_c$ contains **(layer, unit) pairs**, because the raw `unit` column holds only the neuron index within a layer. The feature axis below is therefore indexed by pairs $(\ell, u)$ rather than by bare unit indices, so that identically indexed neurons in different layers remain distinct.

#### All-pairs expert-set similarity via binary matrix products

**Mathematical formulation.** Instead of looping over pairs, the section computes all pairwise set operations at once through linear algebra on a binary presence matrix. Define

$$A \in \{0,1\}^{|\mathcal{C}| \times |\mathcal{F}|}, \qquad \mathcal{F} = \{(\ell, u)\ \text{pairs observed in the data}\}, \qquad A_{c,(\ell,u)} = \begin{cases} 1 & (\ell, u) \in E_c \\ 0 & \text{otherwise,} \end{cases}$$

built sparsely by `expert_presence_matrix` in `modules/shared_expert_set_measures.py`, which folds each (layer, unit) pair into one integer key and stores the matrix as a `scipy.sparse.csr_matrix`, reindexed over every concept in the metadata, so concepts with no retained experts appear as all-zero rows. Three derived matrices follow. The Gram matrix of $A$ counts shared (layer, unit) experts, because the inner product of two binary rows counts positions where both are 1:

$$I = A A^{\top}, \qquad I_{cd} = \sum_{(\ell,u)} A_{c,(\ell,u)} A_{d,(\ell,u)} = |E_c \cap E_d| .$$

The row sums give set sizes, $s_c = \sum_{(\ell,u)} A_{c,(\ell,u)} = |E_c| = n_c$, from which union and minimum-size matrices are assembled by broadcasting:

$$U_{cd} = s_c + s_d - I_{cd} = |E_c \cup E_d|, \qquad m_{cd} = \min(s_c, s_d).$$

The two similarity matrices are then the element-wise ratios, as percentages (with cells where the denominator is 0 set to 0):

$$J_{cd} = 100 \cdot \frac{I_{cd}}{U_{cd}} \quad \text{(Jaccard index)}, \qquad O_{cd} = 100 \cdot \frac{I_{cd}}{m_{cd}} \quad \text{(overlap coefficient)}.$$

Both are symmetric with diagonal 100 (each set is identical to itself), and $J_{cd} \le O_{cd}$ everywhere. As in section 2.1, $J$ demands near-identity of the two sets while $O$ rewards containment of the smaller set in the larger. Computed here for *all* $\binom{|\mathcal{C}|}{2}$ pairs, they answer the clustering question: if categories organize the expert space, same-category pairs $(c, d)$ should show visibly higher $J_{cd}$ or $O_{cd}$ than different-category pairs, appearing as bright blocks along the diagonal when concepts are ordered by category.

**Generated data structures.** Three square CSV matrices and two heatmap images.

##### jaccard_matrix.csv

The matrix $J$: rows and columns are concepts, entries are Jaccard similarity percentages $J_{cd}$. The unnamed first column holds the row concept label, and the diagonal is always 100.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | float | $J_{cd}$ | Jaccard similarity percentage between the row concept and this column concept. |

**Legacy** example (head, first 6 columns, of `AP_0.6/5_heatmaps/jaccard_matrix.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| (index) | animal | alligator | frog | goldfish | iguana |
|---|---|---|---|---|---|
| animal | 100.0 | 4.02 | 9.78 | 4.77 | 4.21 |
| alligator | 4.02 | 100.0 | 5.75 | 4.12 | 6.38 |
| frog | 9.78 | 5.75 | 100.0 | 7.53 | 4.78 |
| goldfish | 4.77 | 4.12 | 7.53 | 100.0 | 3.96 |
| iguana | 4.21 | 6.38 | 4.78 | 3.96 | 100.0 |

##### overlap_matrix.csv

The matrix $O$: same shape and indexing as `jaccard_matrix.csv`, entries are overlap-coefficient percentages $O_{cd}$.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | float | $O_{cd}$ | Overlap coefficient percentage between the row concept and this column concept. |

**Legacy** example (head, first 6 columns, of `AP_0.6/5_heatmaps/overlap_matrix.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| (index) | animal | alligator | frog | goldfish | iguana |
|---|---|---|---|---|---|
| animal | 100.0 | 19.91 | 21.60 | 9.52 | 20.78 |
| alligator | 19.91 | 100.0 | 37.65 | 19.05 | 12.02 |
| frog | 21.60 | 37.65 | 100.0 | 17.90 | 31.48 |
| goldfish | 9.52 | 19.05 | 17.90 | 100.0 | 18.25 |
| iguana | 20.78 | 12.02 | 31.48 | 18.25 | 100.0 |

##### shared_expert_counts_matrix.csv

The intersection (Gram) matrix $I$ itself, saved as integers: the raw shared-expert counts behind both percentage matrices, with the diagonal holding each concept's own expert-set size $I_{cc} = n_c$. It is the scale reference for the percentages (the same caveat as module 1's allocation profiles and section 2.1): a given Jaccard percentage backed by hundreds of shared experts is a far more stable measurement than the same percentage backed by a handful, so any cell of $J$ or $O$ can be traced back to the integers that produced it.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | int | $I_{cd} = \|E_c \cap E_d\|$ | Raw number of shared (layer, unit) experts, with the diagonal holding the own set size $n_c$. |

Example (head, first 5 columns, of `AP_0.6/2_similarities/2.2_pairwise_similarities/shared_expert_counts_matrix.csv` in `research_plots_qwen_base_richie_hsj_FINAL`):

| (index) | furniture | bed | bench | bookcase | cabinet |
|---|---|---|---|---|---|
| furniture | 400 | 81 | 28 | 180 | 187 |
| bed | 81 | 654 | 39 | 82 | 68 |
| bench | 28 | 39 | 592 | 58 | 31 |
| bookcase | 180 | 82 | 58 | 2871 | 370 |
| cabinet | 187 | 68 | 31 | 370 | 1278 |

**Plots.** Two **heatmap** images (`seaborn`-style matrix heatmap rendered via the `_plot_heatmap_with_leaders` helper, `magma` colormap for similarities), with concept labels on both axes (colored by category) and similarity encoded by color. Concepts are ordered by category, each block led by its root label (which counts as part of its own category), and two layers of white separator lines are drawn on both axes so every cell can be traced back to its row and column concept. A faint grid line (0.3 px, 25% opacity) is drawn at every single concept boundary, and a bold, fully opaque 1 px line is drawn on top of it at every category-block boundary, so the fine per-concept grid and the coarser category structure, along with the expected bright same-category blocks along the diagonal, can both be read directly off the matrix:

- `jaccard_heatmap.png`, encodes the values $J_{cd}$ of `jaccard_matrix.csv`.
- `overlap_heatmap.png`, encodes the values $O_{cd}$ of `overlap_matrix.csv`.

The category color system behind the tick labels and the boundary lines is shared with section 2.1's bar charts, so a category reads as the same color in both modules. The palette alternates cool and warm hues across adjacent categories in the sorted order, rather than assigning colors by simple index, so that neighboring category blocks in the heatmap stay visually distinct even when the category order places similar categories next to each other.

#### All-pairs agreement in layer distribution

**Mathematical formulation.** Section 2.1 defines the layer profile $p_c$, the Jensen-Shannon similarity $S(c,d) = 100(1 - \sqrt{\mathrm{JSD}(p_c, p_d)})$, and its count-matched null z-score $z(c,d)$, along with the full rationale for choosing Jensen-Shannon and for controlling on expert-set size. Here the same two quantities are computed for every pair in $\mathcal{C}$ rather than only for concept-to-parent pairs, giving two further square matrices alongside $J$, $O$ and $I$.

The distinction being drawn is the one the set matrices cannot see. $J_{cd}$ and $O_{cd}$ ask *which neurons* two concepts share, so two concepts allocating the same fraction of their experts to the same depths, without sharing a single neuron, sit at $J_{cd} = O_{cd} = 0$. $S(c,d)$ scores that case high. Whether the categorical block structure visible in $J$ survives in $S$, and in $z$ after size is conditioned out, is what the three ROC-AUC columns of `sublayer_comparison.csv` report.

**The layer axis.** Both matrices are built on the BLOCK-AGGREGATED axis, sublayers summed within each transformer block, giving 28 bins on Qwen3 and 12 on GPT-2 rather than the flat 196 and 48. A bin is then a transformer block and nothing else, so $S(c,d)$ reads as agreement in depth allocation, whereas on the flat axis a bin is a block crossed with a sublayer and the quantity confounded allocating deep with allocating to a particular projection type. The block axis also carries roughly one seventh of the flat axis's plug-in entropy bias, which scales as $1/n$ and therefore contaminates small expert sets most, which is the confound $z(c,d)$ exists to remove. This is not a claim about ordering. The Jensen-Shannon divergence sums over bins independently and never touches bin adjacency, so it is permutation invariant and neither axis measures depth in an ordered sense, and what changed is what a bin MEANS together with how noisily it is estimated. Every `sublayers/` scope is numerically unchanged, because aggregating a single-sublayer frame is an identity relabel. The set matrices above are untouched, since they read neuron identity rather than a layer distribution, and both matrix files keep their existing names.

**One pair of matrices per registered metric.** $S(c,d)$ is not one quantity but a family, defined by whichever entry of the profile metric registry is asked for. The profile metric registry lists the eight registered measures, gives their formulas, and explains the four families they fall into and why their raw scales are deliberately not comparable. This module computes every active one over the same profiles, built once, so each gets its own agreement matrix, its own count-matched $z$ matrix, and a heatmap for each.

Note that `wasserstein` is the only registered measure that reads bin ORDER, which is exactly why the block axis above is what makes it meaningful. On the flat layer axis the transport cost it charges would be mostly sublayer alternation rather than depth.

**Generated data structures.** Two further square CSV matrices per registered metric and their heatmaps, sharing the layout and category-colored labels described above. The agreement heatmaps keep the sequential `magma` colormap, while the $z$ heatmaps use the diverging `RdBu_r` colormap centred at zero, so a positive and a negative standard score read as opposite colours, with dark rather than white category boundary lines, which a near-white centre would hide. `<metric>` below is a registry key such as `js_distance` or `wasserstein`.

##### layer_profile_&lt;metric&gt;_matrix.csv

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | float | $S(c,d)$ | Layer-profile agreement under that metric, diagonal 100, empty for words below 2 experts. |

##### layer_profile_&lt;metric&gt;_z_matrix.csv

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | float | $z(c,d)$ | Standard deviations by which $S(c,d)$ exceeds the count-matched null, diagonal empty. |

- `layer_profile_<metric>_heatmap.png`, encodes the values $S(c,d)$ of the matching matrix.
- `layer_profile_<metric>_z_heatmap.png`, encodes the values $z(c,d)$ of the matching matrix.

Every layer-profile artifact carries its metric in the name, the default included, so the folder reads as one family rather than as a privileged file plus six additions. Results trees written before the multi-metric extension name the default metric's pair `layer_profile_matrix.csv` and `layer_profile_z_matrix.csv`, names **not generated by the current code**, and those files are the same quantity as today's `layer_profile_js_distance_matrix.csv` and `layer_profile_js_distance_z_matrix.csv`, verified equal at a maximum absolute difference of exactly 0.0 on all four GPT-2 sublayer scopes at AP 0.5.

These matrices are the intended source for any downstream model consuming pairwise expert features, since together with `jaccard_matrix.csv` they cover both readings of pairwise agreement, shared identity and shared depth allocation, over the same concept ordering.

A note on coverage. Words holding fewer than 2 experts have no usable layer profile and are empty throughout both matrices. When the cross-scope summary reduces a matrix to its category-alignment ROC-AUC, such words are dropped as whole concepts rather than as scattered pairs, because the alignment statistic derives its same-category mask from the concept list and permutes labels across concepts, both of which require the pair pool to remain a complete triangle over one consistent concept set.

#### Category alignment of every matrix

**Mathematical formulation.** For a pair matrix $X$, the Jaccard matrix or one metric's agreement or $z$ matrix, over the members of the eight categories, let $s_{cd} = 1$ when $c$ and $d$ belong to one category and $0$ otherwise. The section reports the mean of $X_{cd}$ over the same-category pairs and over the other pairs, their difference, and the ROC-AUC

$$\mathrm{AUC} = P\big(X_{cd} > X_{c'd'}\big) + \tfrac{1}{2}\,P\big(X_{cd} = X_{c'd'}\big), \qquad s_{cd} = 1,\ s_{c'd'} = 0,$$

the probability that a same-category pair is more similar than a pair from two categories, ties counting half. The AUC is an affine function of Spearman's $\rho(s, X)$ over the same pairs, so it is tested by the two-sided Mantel test of that $\rho$ (the matrix modality of the README's *Correlations and permutation tests*), which reassigns the member labels of $X$, rows and columns together, 9,999 times from a generator of its own per matrix. Words with missing pairs are dropped whole first, as in every Mantel test. `shared_expert_set_measures.category_alignment_metrics` computes it for this section and for module 1's section 1.3. A constant matrix has AUC 0.5 and no p, NaN, since $\rho$ is undefined there, the rule module 4 follows. Trees written before 21 October 2026 give p 1 instead, in two rows of GPT-2's `sublayer_informativeness.csv` at AP 0.9.

**Generated data structures.** `category_alignment.csv`, written when the section writes its outputs, one row per matrix, the Jaccard and both matrices of every registered metric: `matrix`, `within_pct`, `across_pct`, `contrast_pct`, `roc_auc`, `mantel_p` and `n_pairs`. The 17 Mantel tests take about 25 seconds per scope. The Jaccard row is the `category_roc_auc` of `sublayer_comparison.csv`, and the agreement rows feed `profile_metric_comparison.csv`.

#### Jaccard against layer-profile agreement over all word pairs

**Research question.** Sections 2.1 and 2.2 describe a word pair in two ways: the Jaccard index, which asks which neurons the two words share, and the layer-profile similarity of section 2.1, which asks whether they spread their experts over the layers in the same proportions. This subchapter asks how much those two readings actually differ. If they are near-equivalent, the second carries little beyond the first. If they diverge, then two words can share neurons without agreeing on depth, or agree on depth while sharing no neuron, and the two are complementary descriptions.

Section 2.1's `jaccard_vs_layer_profile` panel answers this on the 198 concept-to-parent pairs. This panel answers it on **every unordered pair of the $|\mathcal{C}|$ words**, $\binom{206}{2} = 21{,}115$ pairs on the Richie-HSJ set, which is the population any downstream model consuming both quantities as pairwise features would see.

**Mathematical formulation.** Both quantities are read off the flat pair vectors in $\texttt{triu}(|\mathcal{C}|, k=1)$ order, the Jaccard index from `pair_similarity_vector` and the two layer-profile readings from `pair_layer_profile_vectors`. Two panels are drawn, one against the raw similarity $S$ and one against its null z-score $z$, because $S$ is largely a readout of expert-set size while $z$ is what survives conditioning on it.

Spearman's $\rho$ is the statistic here. The relation is expected to be monotone but not linear: the Jaccard index is strongly zero-inflated, with most pairs sharing no expert at all, while the layer-profile similarity saturates toward its ceiling, so a linear coefficient understates an association that the ranks capture cleanly. Writing $d_i$ for the difference in ranks of pair $i$ under the two measures, over $n$ pairs with no ties,

$$\rho = 1 - \frac{6\sum_{i=1}^{n} d_i^2}{n(n^2 - 1)} \in [-1, 1].$$

**Significance.** Each word sits in 205 of the pairs, so the pairs are not independent, and a parametric p, which assumes they are, comes out far too small. The `spearman_p` of these two rows therefore comes from a two-sided Mantel test, the matrix modality of the README's *Correlations and permutation tests*: `allpairs_row` calls `spearman_test` with the pair indices, which reassigns the word labels of the Jaccard matrix, rows and columns together, 9,999 times from a generator of its own per panel, and recomputes $\rho$ over the same pairs. Relabelling needs a complete matrix, so a word missing pairs, one holding fewer than 2 experts, is dropped whole before the test. The p is computed only when the section writes its outputs, since the summary-only scopes read just $\rho$. `check_module2_allpairs_mantel` confirms that a pair vector against a noisy copy of itself gives the floor, that two unrelated vectors give p above 0.05 and that a word with a missing pair is dropped whole.

**The layer axis.** Both layer-profile readings, here and in section 2.1's `jaccard_vs_layer_profile` panel, are computed on the BLOCK-AGGREGATED axis, sublayers summed within each transformer block, so 28 bins on Qwen3 and 12 on GPT-2 rather than the flat 196 and 48. A bin is then a transformer block and nothing else, so the agreement reads as depth allocation, whereas on the flat axis a bin is a block crossed with a sublayer and the quantity confounded allocating deep with allocating to a particular projection type. The block axis also carries roughly one seventh of the flat axis's plug-in entropy bias, which falls hardest on small expert sets and is exactly the contamination the $z$ column exists to remove. Neither axis measures depth in an ordered sense, since the Jensen-Shannon divergence sums over bins independently and is permutation invariant, so what changed is what a bin MEANS and how noisily it is estimated. Every `sublayers/` scope is numerically unchanged, because aggregating a single-sublayer frame is an identity relabel. The Jaccard axis of both panels is unaffected, since a set metric reads neuron identity rather than a layer distribution, and the column names of these CSVs are unchanged.

**Coverage.** The concept-level coverage rule above does not apply, because the population is pairs rather than concepts. Instead `n_total_relevant` holds the total number of unordered pairs and `n_points` the number finite on both axes, so `coverage_pct` keeps its meaning: the share of pairs that could in principle have contributed and did. Pairs are lost only when a word holds fewer than 2 experts, which leaves it without a usable layer profile.

**Generated data structures.** Two CSVs and two PNGs. Each CSV holds the per-pair values actually plotted, with a `same_category` flag, so the pair-level data behind the correlation is inspectable and reusable:

- `jaccard_vs_layer_profile_allpairs.csv`, columns `jaccard_pct`, `layer_profile_similarity_pct`, `same_category`.
- `jaccard_vs_layer_profile_z_allpairs.csv`, columns `jaccard_pct`, `layer_profile_z`, `same_category`.

At twenty thousand points a scatter plot is a solid block of ink, so both PNGs use the density treatment module 4 established for the same problem: a log-scaled **hexbin** split into same-category and different-category panels, each carrying a binned median and a LOWESS smooth, which show the often saturating trend that $\rho$ summarises. The straight least-squares line these panels drew before 19 October 2026 is **not generated by the current code**.

- `jaccard_vs_layer_profile_allpairs.png`, x: `jaccard_pct` ($J_{cd}$), y: `layer_profile_similarity_pct` ($S(c,d)$).
- `jaccard_vs_layer_profile_z_allpairs.png`, x: `jaccard_pct` ($J_{cd}$), y: `layer_profile_z` ($z(c,d)$).

Both add a row to this section's `correlation_summary.csv`, and each figure carries its $\rho$ with the Mantel p and the number of pairs on a grey line under the title. They are kept as a diagnostic and are not used in Chapter 3.

#### Category-mean matrix and per-category heatmaps

**Mathematical formulation.** The 206 by 206 heatmap belongs in an appendix. The main text uses its mean over every pair of categories, members only, words without experts left out and self-pairs excluded,

$$\bar J(a, b) = \frac{1}{|P_{ab}|} \sum_{(c, d) \in P_{ab}} J(c, d), \qquad P_{ab} = \{(c, d) : c \in M_a,\ d \in M_b,\ c \ne d\},$$

so the diagonal holds the mean within-category Jaccard and the off-diagonal cells the bridges between categories, such as fruit and vegetables.

**Generated data structures.** Whole model only. `jaccard_category_mean_matrix.csv`, 8 by 8 in percent, and `jaccard_category_mean_matrix.png`, the same matrix as an annotated heatmap. `by_category/jaccard_heatmap_<category>.png`, one appendix heatmap per category, the category word first and set off by a white line, then the members by descending human typicality, the diagonal blank, each on its own colour scale so that the structure inside a category stays visible, which also means colours are not comparable between categories.

### 2.3 Human similarity validation

Every pairwise matrix of section 2.2 against the human pair ratings. Written to `2.3_human_similarity_validation/`, with the per-metric scatter panels in `layer_profile_measures/similarity_correlation/` and the metric comparison in `layer_profile_measures/heatmaps/`.

**Research question.** Every result above compares the model against itself or against the category labels of the stimulus design. Section 2.3 asks a different and harder question: does the similarity of two words' expert sets predict how similar *people* judge those two words to be?

**The human data.** Richie and Bhatia's Study 1 collected pairwise similarity ratings on a 1 to 7 scale, higher meaning more similar, for every within-category pair of this exact word list. The files are per category under `assets/Richie_and_Bhatia-HSJ/study1_pairwise_data/data_individual_level/`, one row per subject. Both senses of `squash` are admitted, as `squash__sports` and `squash__vegetables`, and rated pairs are joined to the matrices on concept keys rather than on words, so **2,418 pairs** remain across the 8 categories, with 19 to 39 raters each. `core/human_similarity_ratings.py` loads them and is shared with module 5.

**Why this is the harder test.** Humans rated within-category pairs only, so this comparison cannot use the large across-category contrast that gives the category alignment ROC-AUC its size. Telling a `robin` from a `truck` is not on the table. The question is whether, among birds alone, the expert sets know that a `chicken` is more like a `rooster` than a `crow` is like a `penguin`.

**Mathematical formulation.** For a category $k$ with rated pairs $P_k$, let $m_{cd}$ be the model similarity of pair $(c,d)$ taken from one of the matrices above, and $h_{cd}$ the subject-averaged human rating. The agreement is the Spearman rank correlation

$$\rho_k = \operatorname{corr_{Spearman}}\big(\{m_{cd}\}_{(c,d) \in P_k},\ \{h_{cd}\}_{(c,d) \in P_k}\big),$$

and over the eight categories the pair-weighted mean $\rho_W = \sum_k (|P_k| / N)\,\rho_k$ with $N = \sum_k |P_k|$, which equals Spearman's coefficient on the model similarities and ratings ranked within each category (README, *Correlations and permutation tests*).

Ranks rather than raw values for three reasons. The layer-profile metric is compressed into a narrow high band by construction (section 2.2) so only its ordering is meaningful, the Jaccard index is bounded below at zero and heavily right-skewed, and the ratings are bounded averages of ordinal judgments. A Pearson coefficient on those scales would report how *linear* the relationship is mixed in with how strong it is, and the relationship is visibly not linear, rising steeply near zero and then saturating.

**Which coefficient and which test are independent choices.** They are easy to conflate, so both are named on every figure and in the table. Spearman against Pearson is a choice of *coefficient*, monotone association against linear association. Parametric against permutation is a choice of *null distribution*, and it applies to either coefficient. The parametric p attached to a Spearman or a Pearson coefficient alike assumes the observations are independent, which is false here, so the significance comes from the Mantel permutation instead.

**Significance.** A category's $N_k = \binom{m_k}{2}$ rated pairs are built from only $m_k$ concepts, each appearing in $m_k - 1$ of them, so the pairs are not independent and the effective information is closer to $m_k$ than to $N_k$. For birds that is 30 concepts behind 435 pairs, an overstatement of the degrees of freedom by roughly $(m_k - 1)/2 \approx 14.5$. The permutation test shuffles **concept labels within the category** and rebuilds the model vector from the same matrix, which moves every pair containing a given concept together, exactly as the dependence in the observed data does. Writing $\pi_b$ for the $b$-th random permutation of the category's concept labels, $B = 9{,}999$ draws from a generator of its own per matrix and category,

$$\hat p_k = \frac{1 + \#\{b : |\rho_k^{(\pi_b)}| \ge |\rho_k^{\mathrm{obs}}|\}}{B + 1},$$

with the $+1$ in both places making the test exact rather than anticonservative and flooring the attainable value at $1/(B+1) = 0.0001$. The test of $\rho_W$ relabels the members of every category at once, each category within itself, a stratified Mantel test, so the combined row has a p of its own. Until 19 October 2026 the test drew 999 relabellings from one generator consumed in turn by every matrix and category, with floor 0.001. When either vector is constant, as at strict thresholds on thin sublayers where every rated pair of a category has Jaccard 0, $\rho_k$ is undefined and the row carries NaN for both $\rho_k$ and $\hat p_k$ (see `fixes.md`). Measured on Qwen3 at AP 0.6 for the layer profile, the parametric Pearson p calls 2 of the 8 categories significant and this test calls 1, with vegetables at parametric $p = 0.045$ against Mantel $p = 0.330$. The parametric column is therefore not reported anywhere.

**Which pairs enter.** A rated pair is dropped for three reasons, all of which appear only at strict thresholds. Either concept can be missing from the concept list, the matrix cell can be NaN, which happens for the layer-profile matrices when a word holds fewer than 2 experts and so has no usable profile, or a word can hold **no experts at all**. The third case needs explicit handling because it does not produce a NaN: `expert_set_overlap_matrices` defines the Jaccard index as 0 when the union is empty, deliberately, so that an empty-set concept does not fill the heatmap with NaNs. Read as data, though, that 0 asserts that two expert sets share nothing when one of them does not exist, and feeding it to the correlation scores a missing measurement as maximal dissimilarity. Those pairs are therefore excluded by name.

Consequently $n$ is metric-dependent at strict thresholds. On Qwen3 at AP 0.9, where 5 of the 206 words retain no experts and 5 more hold exactly one, the Jaccard vectors keep 2,370 of the 2,418 rated pairs while the layer-profile vectors keep 2,335. Excluding the empty-set pairs moves the per-category $\rho$ by at most 0.016 on Qwen3 at AP 0.9 (in vegetables, where 171 of the 190 rated pairs remain) and leaves every lower threshold untouched, so it is a correctness fix rather than a result change. In GPT-2 it also applies at AP 0.8, where 2,114 rated pairs remain.

The genuine zeros are kept, since two words that both hold experts and share none is a real measurement. They do dominate at AP 0.9, where 2,030 of the rated pairs are tied at exactly 0, which is the honest explanation for the Jaccard correlation falling there: Spearman has almost no ordering left to read. That is a reason to treat AP 0.9 as past the useful range for this test rather than a reason to prune further.

**Noise ceiling.** Subjects are split into halves, each half averaged per pair, the two pair vectors correlated, and the result Spearman-Brown corrected to the full-sample reliability $R$. Its square root is the largest correlation any model could achieve against ratings this noisy (README, *Noise ceiling*), and every $\rho_k$ is also reported divided by it. The measured ceilings run from 0.914 (birds) to 0.967 (vehicles), the square roots of reliabilities from 0.836 to 0.935, and until 26 November 2026 the ceiling was the reliability itself (`fixes.md`). This is also what makes the uneven rater counts harmless: unequal $n$ attenuates a correlation rather than inflating it, so it biases toward missing an effect, and whatever attenuation remains is absorbed into the ceiling.

**One combined figure.** The `WEIGHTED_MEAN` row of each matrix holds $\rho_W$ with the p of the stratified test and the pair-weighted mean noise ceiling, and $\rho_W$ is the value carried into `sublayer_comparison.csv`. It weights each category by its rated pairs, so it equals the slope of the within-category rank scores pooled over all categories, and like the per-category values it lets no difference in mean similarity between categories contribute. The `POOLED` row, the rank correlation over all rated pairs at once, which does let those differences contribute, and the `POOLED_MEAN` row, the unweighted mean of the eight $\rho_k$, are **not generated by the current code**. For the Jaccard index on the nopad trees at AP 0.6 they read 0.556 / 0.246 and 0.525 / 0.342 (Qwen3 / GPT-2), against $\rho_W$ 0.527 / 0.351.

**Which matrices are validated.** The Jaccard index, plus the agreement and the $z$ matrix of every registered profile metric, so the list grows with the registry rather than being written out, and the probing-text baseline described below when the config names its sentences. At the eight metrics active today that is 17 series against the 3 of the single-metric era. The cost is linear in the list, one stratified Mantel test of 9,999 relabellings per series. Narrowing `ACTIVE_PROFILE_METRICS` in `modules/shared_layer_profile_measures.py` narrows this along with everything else.

**Generated data structures.** `human_similarity_validation.csv`, one row per (metric, category) plus the `WEIGHTED_MEAN` row per metric, with columns `metric`, `metric_label`, `category`, `n_pairs`, `rho`, `mantel_p`, `noise_ceiling`, `rho_over_ceiling`, unrounded. The `metric` key of a layer-profile row is the matrix name, such as `layer_profile_wasserstein` or `layer_profile_wasserstein_z`. The `coefficient` and `test` columns, which stated `spearman` and `mantel` on every row, are **not generated by the current code**, since every row now carries the one coefficient and the one test of the README. The column keeps the bare name `rho` because `scripts/tests/check_module2_human_validation.py` reads it.

Two figures.

`similarity_vs_<metric>.png`, one panel per category, drawn for every validated matrix, the Jaccard index and the text baseline in this section's folder and the layer-profile matrices in `layer_profile_measures/similarity_correlation/`. Each panel draws the raw pair values, the model similarity on x, labelled with the matrix, and the mean human rating on y, labelled "Mean similarity rating (1 to 7)", with their least-squares line and no band, like every panel (README, *Display*). A concept sits in every rated pair of its category, so a band from resampling the pairs as independent units would be narrower than the data allow, and the Mantel p carries the uncertainty instead. Each panel's grey lines read `Spearman ρ_k = 0.42` and `p = 0.0001`, the Mantel p of the same test that fills the table, so the two can never disagree, and one legend under the panels names the line. The figure is drawn at print size, see the README's *Thesis figures*. Pairs that share no experts sit at a Jaccard of zero and stack into a vertical column at the left of a panel. The pair-level data of each figure is written beside it as `similarity_vs_<metric>.csv`, with `category`, `concept_a`, `concept_b`, `expert_similarity`, `human_rating`, `expert_rank_z` and `human_rank_z`, the last two the average ranks of the pair values within the category shifted to mean zero and scaled to unit variance, $z(x)$ for the model similarity and $z(y)$ for the human rating. The least-squares slope through two z-scored variables is

$$\hat\beta = \frac{\operatorname{Cov}\big(z(x), z(y)\big)}{\operatorname{Var}\big(z(x)\big)} = \operatorname{corr}\big(z(x), z(y)\big) = \rho,$$

the Pearson correlation of the ranks, which is Spearman's $\rho$, so the CSV reproduces every reported $\rho_k$. `check_module2_human_validation` confirms that every rated pair is present with its raw values, that each slope of the rank z-scores equals the reported $\rho$, and that each panel draws the raw pairs with the line and without a band.

From 17 to 19 October 2026 the section drew the same panels on the rank z-scores, with the line through the origin of slope $\rho$ and axes labelled `rank (z-score)`, as `similarity_vs_<metric>_ranked.png` and `.csv`, files the nopad trees hold and the current code does not write (**Not generated by the current code**). The FINAL trees hold `similarity_vs_<metric>.png` from before 17 October, the raw panels with an isotonic fit in place of the line, and a ranked version for the Jaccard index only. The older name `human_vs_expert_similarity_<metric>.png` is not generated either.

`human_similarity_by_category.png`, grouped bars, one x group per category and one bar per metric. The height is $\rho_k$ divided by that category's noise ceiling, not raw $\rho_k$, so a category whose raters disagreed with each other is not charged for the model's inability to predict their noise. A bar reaching 1.0 would mean the metric agrees with the ratings as well as their noise-free means would. A `*` marks each bar whose Mantel p clears 0.05. The stars are uncorrected across the tests a scope runs, 8 categories by one series per validated matrix, which is the Jaccard index plus an agreement and a $z$ matrix for each registered metric, so 136 tests at the eight metrics active today against 24 when only the default was registered. A single starred category is therefore weaker evidence than the mark suggests, and more so now than before. The `WEIGHTED_MEAN` rows are excluded from this figure.

#### The probing-text baseline

**Research question.** The expert sets are selected from the probing sentences, 400 positive sentences per concept written by the generator model. Two words described with similar sentences can share units because their inputs look alike, and people may judge the same two words similar for the same reason. How much of the agreement between expert sets and human ratings is already in the text?

**Mathematical formulation.** Each concept's positive sentences are joined into one document and turned into a TF-IDF vector (English stop words removed, sublinear term frequency $1 + \log \mathrm{tf}$, only terms occurring in at least two documents, rows normalised to unit length). The text similarity of a pair is the cosine of the two vectors, $T(c, d) = v_c \cdot v_d$. TF-IDF involves no trained model, so whatever it captures lies in the words of the sentences themselves. The matrix enters the human validation like every other matrix, as the metric `text_tfidf`, with its per-category $\rho$, Mantel p and noise ceiling, and `similarity_vs_text_tfidf.png`. Within each category the expert Jaccard is then compared with the human ratings once the text is partialled out, by the partial Spearman correlation

$$\rho_{JH \cdot T} = \frac{\rho_{JH} - \rho_{JT}\,\rho_{TH}}{\sqrt{\big(1 - \rho_{JT}^2\big)\big(1 - \rho_{TH}^2\big)}},$$

the correlation of the ranks of $J$ and $H$ after both are regressed on the ranks of $T$ within the category, so each category has its own slope for the text. A partial near the plain $\rho_{JH}$ means the experts agree with people for reasons the text does not carry, a partial near zero means the agreement is inherited from the sentences. The same pairs enter all three correlations, the rated pairs whose words both hold experts and have a text similarity, so the per-category $n$ equals that of the Jaccard rows. The categories combine into the pair-weighted $\rho_W$ of the partial, and each category and the combination get a two-sided p from the stratified Mantel test, which relabels the members of the Jaccard matrix within each category while the ratings and the text stay in place. Until 19 October 2026 the partial came from the closed form above with no p, and its combination was the unweighted mean.

The dataset is named by the config field `probing_sentences_dir`, the same generated set for GPT-2 and Qwen3, and read by `core/probing_sentences.py`. When the dataset carries deleted spans, as the context-only copy does (dataset page, section 9), the spans are cut from the sentences first, so the baseline reads the text the model read. The TF-IDF matrix depends on neither the threshold nor the scope, so it is built once per run. A config without the field, such as `gpt2_150`, skips the baseline.

**Generated data structures.** `human_similarity_text_baseline.csv`, one row per category plus `WEIGHTED_MEAN`, the pair-weighted mean over categories, with `n_pairs`, `rho_text_human`, `rho_jaccard_human`, `rho_jaccard_text`, `partial_rho_jaccard_human_given_text` and its permutation p `partial_p_jaccard_human_given_text`. The `POOLED_MEAN` row of earlier trees, the unweighted mean, is **not generated by the current code**. `human_similarity_text_baseline.png`, grouped bars per category and for the mean, the text against humans, the expert Jaccard against humans, and the same with the text partialled out. The validation table gains the `text_tfidf` rows, and `sublayer_comparison.csv` the columns `human_rho_text_tfidf` and `human_partial_rho_jaccard_given_text`. `check_module2_text_baseline` pins identical documents at cosine 1, documents without a shared term at 0, a missing file at NaN, the partial against the residual computation, and a text equal to the expert matrix leaving no partial.

#### Member and pair-specific parts of the agreement

**Research question.** Human typicality (section 2.4) is each member's mean rating with the other members of its category, so it is built from the same ratings this section validates against. How much of the agreement between expert sets and human ratings is carried by typicality, a property of single members, and how much by the similarity of particular pairs, which typicality cannot see?

**Mathematical formulation.** Within a category of $m$ members, every pair value $x_{cd}$, here the within-category rank of the Jaccard index, of the mean rating or of the text cosine, splits exactly as

$$x_{cd} = \bar{x} + \alpha_c + \alpha_d + \varepsilon_{cd}, \qquad \alpha_c = \frac{m-1}{m-2}\,\big(\bar{x}_c - \bar{x}\big),$$

where $\bar{x}$ is the mean over the category's pairs and $\bar{x}_c$ the mean over the $m-1$ pairs that contain member $c$. For the ratings $\bar{x}_c$ is the member's typicality (on ranks), for the Jaccard index its centrality, its mean overlap with the other members. The residuals $\varepsilon_{cd}$ sum to zero over the pairs of every member, so the member part $\alpha_c + \alpha_d$ and the pair part $\varepsilon_{cd}$ are orthogonal, and the within-category Spearman correlation of section 2.3 splits exactly into two contributions,

$$\rho_k = \sqrt{V_J V_H}\; r\big(\alpha^J, \alpha^H\big) + \sqrt{(1 - V_J)(1 - V_H)}\; r\big(\varepsilon^J, \varepsilon^H\big),$$

where $V_J$ and $V_H$ are the shares of the variance of the ranked Jaccard index and of the ranked ratings that their member parts carry. The first term is the member part, the agreement that typicality carries, and the second the pair part. The member correlation $r(\alpha^J, \alpha^H)$ is computed over members and the pair correlation $r(\varepsilon^J, \varepsilon^H)$ over pairs, and each is also reported with the text's own member or pair component partialled out. Per category, Spearman correlations relate raw typicality, Jaccard centrality and the Jaccard index between each member and its category label, which shows how closely the label's overlap stands in for centrality. The split needs a complete design, every pair among the category's members present, which the rated data satisfy because a word without experts drops out together with all its pairs. Categories with fewer than four such members are skipped, and a label without experts leaves its typicality columns NaN.

**Generated data structures.** `human_similarity_decomposition.csv`, one row per category plus `WEIGHTED_MEAN`, the mean over categories weighted by pairs for the pair columns and by members for the four member columns, `rho_members`, `rho_members_given_text`, `rho_typicality_centrality` and `rho_centrality_label_jaccard`, with `n_members`, `n_pairs`, `rho`, `member_part` and `pair_part` (which add up to `rho`), `member_share_jaccard`, `member_share_human`, `rho_members`, `rho_pair_specific`, `rho_members_given_text`, `rho_pair_specific_given_text`, `rho_typicality_centrality` and `rho_centrality_label_jaccard`, both Spearman. The Pearson `r_typicality_label_jaccard`, `r_typicality_centrality` and `r_centrality_label_jaccard` are **not generated by the current code**, the first because it repeated section 2.1's `rho_jaccard_human_typicality`, typicality being each member's mean rating with the other members. `human_similarity_decomposition.png`, grouped bars per category and for the mean, the two parts with the total rho as a diamond. Both are written with the text baseline, so only for a config with `probing_sentences_dir`. `check_module2_decomposition` pins the zero residual sums, the orthogonality of the two parts, the parts adding up to rho, the match with the text baseline's rho, and a label column equal to typicality correlating with centrality exactly as typicality does.

#### Ranking the profile metrics, profile_metric_comparison.csv

One row per registered metric, reducing its two matrices to the two questions this module can answer about them, so the metrics can be compared inside a scope the way `sublayer_comparison.csv` compares scopes inside a module.

| Column | Type | Description |
|--------|------|-------------|
| `metric`, `metric_label` | string | Registry key and its display name. |
| `within_pct`, `across_pct`, `contrast_pct` | float | Mean agreement over within-category pairs, over across-category pairs, and their difference. Comparable across scopes for one metric, NOT across metrics, since the registry fixes orientation and not scale. |
| `category_roc_auc` | float | Category alignment ROC-AUC of the agreement matrix. Rank based, so it IS comparable across metrics. |
| `category_roc_auc_z` | float | The same statistic on the $z$ matrix. |
| `human_rho` | float | Pair-weighted mean $\rho_W$ over categories of the section 2.3 correlation against the human ratings. |
| `human_rho_z` | float | The same, on the $z$ matrix. |

The two readings sit side by side on purpose, and module 4 already showed they can disagree, since the sublayer best at recovering the category partition was not the one best at reproducing human similarity. `category_roc_auc` asks whether the metric separates within-category pairs from across-category ones, a partition question with a large contrast behind it. `human_rho` asks whether it orders *within-category* pairs the way people do, which is the harder and more externally valid test. The accompanying `profile_metric_comparison.png` draws the same four columns, with the default metric in the figure's reference color.

### 2.4 Typicality

Cosine typicality and every correlation with human typicality. Written to `2.4_typicality/`, one subfolder per category for the per-category reports.

Notation. For a category $k$, let $M_k$ be its member concepts that appear in the current scope's expert data. Only categories with $|M_k| \ge 2$ are processed (a centroid of one member is just that member). The model-derived score computed here is called **Cosine Typicality**, to distinguish it from the metadata-sourced **Human Typicality** $t_c$ it is compared against.

#### Global prototype cosine typicality

**Mathematical formulation.** Within category $k$, each member concept $c \in M_k$ is encoded as a binary allocation vector over the *(layer, unit)* feature space observed among the category's members. Let $\mathcal{F}_k = \{(\ell, u) : \text{some } m \in M_k \text{ has expert } u \text{ in layer } \ell\}$ with $d_k = |\mathcal{F}_k|$. Then

$$\mathbf{x}_c \in \{0,1\}^{d_k}, \qquad (\mathbf{x}_c)_{(\ell,u)} = \begin{cases} 1 & \text{concept } c \text{ has expert unit } u \text{ in layer } \ell \\ 0 & \text{otherwise.} \end{cases}$$

(Restricting the feature space to pairs observed within the category is harmless: coordinates that are 0 for every member would change no inner product or norm.) The category's *global prototype* is the centroid, the element-wise mean of the member vectors,

$$\boldsymbol{\mu}_k = \frac{1}{|M_k|} \sum_{m \in M_k} \mathbf{x}_m \in [0,1]^{d_k},$$

whose $(\ell, u)$ coordinate is the fraction of members that use that expert. The Cosine Typicality of member $c$ is its cosine similarity to the centroid (via `sklearn.metrics.pairwise.cosine_similarity`):

$$T^{\cos}_c = \frac{\mathbf{x}_c \cdot \boldsymbol{\mu}_k}{\lVert \mathbf{x}_c \rVert \, \lVert \boldsymbol{\mu}_k \rVert} \in [0, 1],$$

which is 1 when the concept's expert pattern points in exactly the same direction as the category average and 0 when the concept shares no experts with any other member (an all-zero $\mathbf{x}_c$ is assigned similarity 0 by convention). This is the geometric analogue of prototype theory: the centroid plays the role of the category prototype, and $T^{\cos}_c$ ranks members by how well they instantiate it. Note that $c$ itself contributes $1/|M_k|$ of the centroid, so scores are inflated for tiny categories.

**Generated data structures.** One CSV, `global_prototype_typicality.csv`, with one row per concept-category pair:

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| category | string | $k$ | Category label. |
| concept | string | $c$ | Concept identifier. |
| human_typicality | float | $t_c$ | Human-judged typicality score for the concept, read from the metadata. |
| global_cosine_typicality | float | $T^{\cos}_c$ | Cosine Typicality: cosine similarity between the concept vector and the global prototype vector for the category. |

**Legacy** example (head of `AP_0.6/7_typicality_analysis/global_prototype_typicality.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| category | concept | human_typicality | global_cosine_typicality |
|---|---|---|---|
| animal | alligator | 0.459 | 0.5333 |
| animal | frog | 0.575 | 0.4424 |
| animal | goldfish | 0.506 | 0.3512 |
| animal | iguana | 0.377 | 0.5413 |
| animal | leech | 0.065 | 0.4161 |

#### Per-layer prototype cosine typicality and the most-typical evolution

**Mathematical formulation.** The global prototype averages over the whole network at once, so it cannot say *where* in the network a concept is or isn't prototypical. The per-layer version repeats the construction of 7.1 within each layer $\ell$: the feature space is the set of units the category's members use at that layer, each member gets a binary vector $\mathbf{x}^{(\ell)}_c$ over those units, the layer prototype is the centroid

$$\boldsymbol{\mu}^{(\ell)}_k = \frac{1}{|M_k|} \sum_{m \in M_k} \mathbf{x}^{(\ell)}_m,$$

and the layer-wise Cosine Typicality is

$$T^{\cos}_{c,\ell} = \frac{\mathbf{x}^{(\ell)}_c \cdot \boldsymbol{\mu}^{(\ell)}_k}{\lVert \mathbf{x}^{(\ell)}_c \rVert \, \lVert \boldsymbol{\mu}^{(\ell)}_k \rVert},$$

set to 0 for every member when the category has no expert units at all in layer $\ell$ (empty feature space), and 0 for any member with no experts there. From these scores, each layer's *most typical member* is extracted:

$$c^{\ast}_{k,\ell} = \arg\max_{c \in M_k} T^{\cos}_{c,\ell},$$

so tracking $c^{\ast}_{k,\ell}$ across $\ell = 1, \dots, L$ shows whether the same concept anchors the category at every depth or the "best exemplar" rotates layer by layer.

**Generated data structures.** One module-level CSV and, per category, one CSV and one plot:

- `layer_prototype_typicality{suffix}.csv`, one row per concept-category-layer combination, where `{suffix}` is `_by_block` or `_by_layer` in the whole-model scope and empty in a sublayer scope:

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| category | string | $k$ | Category label. |
| concept | string | $c$ | Concept identifier. |
| layer_idx | int | $\ell$ | Numeric layer index. |
| layer_name | string | $\ell$ (label) | Formatted layer label. |
| human_typicality | float | $t_c$ | Human-judged typicality score for the concept, read from the metadata. |
| layer_cosine_typicality | float | $T^{\cos}_{c,\ell}$ | Cosine Typicality: cosine similarity between the concept vector and the prototype vector at that layer. |

**Legacy** example (head of `AP_0.6/7_typicality_analysis/layer_prototype_typicality.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| category | concept | layer_idx | layer_name | human_typicality | layer_cosine_typicality |
|---|---|---|---|---|---|
| animal | alligator | 1 | 1.L.0.attn.c_attn | 0.459 | 0.2577 |
| animal | frog | 1 | 1.L.0.attn.c_attn | 0.575 | 0.3266 |
| animal | goldfish | 1 | 1.L.0.attn.c_attn | 0.506 | 0.4092 |
| animal | iguana | 1 | 1.L.0.attn.c_attn | 0.377 | 0.5324 |
| animal | leech | 1 | 1.L.0.attn.c_attn | 0.065 | 0.3314 |

- `<category>_most_typical_per_layer{suffix}.csv` (per-category folder, e.g. `2.4_typicality/birds/birds_most_typical_per_layer_by_block.csv`): `layer_prototype_typicality{suffix}.csv` filtered to the category, with the row of maximum `layer_cosine_typicality` selected per `layer_idx` (`groupby('layer_idx')['layer_cosine_typicality'].idxmax()`, i.e. $c^{\ast}_{k,\ell}$), renamed and sorted by layer. One row per model layer:

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| layer_idx | int | $\ell$ | Numeric layer index. |
| layer_name | string | $\ell$ (label) | Formatted layer label. |
| most_typical_model_concept | string | $c^{\ast}_{k,\ell}$ | Concept with the highest Cosine Typicality to the layer prototype. |
| cosine_similarity_score | float | $T^{\cos}_{c^{\ast},\ell}$ | Cosine Typicality of that concept to the layer prototype. |
| hardcoded_human_score | float | $t_{c^{\ast}}$ | Human Typicality score of that same concept. |

**Legacy** example (head of `AP_0.6/7_typicality_analysis/animal/animal_most_typical_per_layer.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| layer_idx | layer_name | most_typical_model_concept | cosine_similarity_score | hardcoded_human_score |
|---|---|---|---|---|
| 1 | 1.L.0.attn.c_attn | iguana | 0.5324 | 0.377 |
| 2 | 2.L.0.attn.c_proj | iguana | 0.5687 | 0.377 |
| 3 | 3.L.0.mlp.c_fc | iguana | 0.5706 | 0.377 |
| 4 | 4.L.0.mlp.c_proj | iguana | 0.6686 | 0.377 |
| 5 | 5.L.1.attn.c_attn | iguana | 0.5887 | 0.377 |

- `<category>_most_typical_evolution{suffix}.png`, a **lollipop/stem plot**: x-axis is the model layer (`layer_name`, $\ell$), y-axis is `cosine_similarity_score` ($T^{\cos}_{c^{\ast},\ell}$, "Cosine Typicality (Layer Prototype)"), with each point labeled by `most_typical_model_concept` ($c^{\ast}_{k,\ell}$).

#### Comparison with human typicality

**Mathematical formulation.** The research question is answered by correlating the model-derived and human scores within each category. Over the $n_k$ members of category $k$ with both scores defined,

$$\rho_k = \operatorname{corr}\big(R(t_c),\; R(T^{\cos}_c)\big)_{c \in M_k},$$

the Spearman coefficient on ranks taken within the category, left out when either score is constant there, and over the categories the member-weighted $\rho_W = \sum_k (n_k / N)\,\rho_k$ (README, *Correlations and permutation tests*). Both scores are category-relative, so $\rho_W$ is the statistic, reported in `sublayer_comparison.csv` as `typicality_spearman_rho` with its p `typicality_spearman_p` and its concept count. The p reassigns the human typicality among the members of each category, every category at once, and gives each $\rho_k$ its own p from the same draws. A positive, significant $\rho_k$ means members humans call typical also sit close to the category centroid in expert space. Note that the per-category sample sizes are small ($n_k$ of 20 to 30 on the Richie-HSJ set), so individual $\rho_k$ values carry wide uncertainty. Until 19 October 2026 the per-category p came from the t distribution and the Results also reported the pooled coefficient over all concept-category rows, which ignores category identity.

**Generated data structures.** Two plots per category (no new CSV, both read `global_prototype_typicality.csv`):

- `<category>_typicality_comparison_bar.png`, a vertical grouped **bar chart** of each member's rank within the category under each measure (y-axis, the highest rank the most typical) versus `concept` ($c$, x-axis, ordered by descending $t_c$), with bars colored by `Metric`, either "Human Typicality" ($t_c$) or "Cosine Typicality" ($T^{\cos}_c$), and titled "<Category>, human typicality and cosine typicality". It draws ranks because the two measures are on different scales, human typicality in rating units and cosine typicality from 0 to 1, and until 18 November 2026, when human typicality was min-max scaled, it drew both values on one axis. Visual agreement would show both bar heights declining together left to right.
- `<category>_typicality_correlation_scatter.png`, the raw $t_c$ (x, "Human typicality (mean rating, 1 to 7)") and $T^{\cos}_c$ (y, "Cosine typicality (global prototype)") of the category's members, one point per concept annotated with the concept name, with their least-squares line, a legend naming it, and $\rho_k$, its permutation p and $n_k$ on the grey line under the title. A single category needs no adjustment, so these are the raw values.

#### Human typicality against expert count, Jaccard, overlap and frequency

**Mathematical formulation.** One grouped figure of four panels sharing the x variable, human typicality $t_c$, against expert count $n_c$, Jaccard $J_c$ and overlap $O_c$ with the category label, and the training-exposure frequency $f_c$ of the model being run on the Zipf scale, `frequency_zipf_openwebtext_lemma` for GPT-2 and `frequency_zipf_fineweb_lemma` for Qwen3, chosen by the config's `frequency_corpus` field. Human typicality is category-relative, so every panel reports the within-category $\rho_W$ of the coverage rule above, with its permutation p, and draws both variables as deviations from their category means. The question per panel is whether, inside a category, more typical concepts recruit more experts, share more experts with their category label under either set measure, or are more frequent words. The Jaccard and overlap panels use the categorized concepts as their coverage denominator, the other two the full metadata count.

**Generated data structures.** `human_typicality_correlations.png`, one row of four panels, and `human_typicality_correlations.csv`, one wide table with `concept`, `category`, `human_typicality`, the four y columns and, for both variables of each panel, the rank scores `<column>_rank_z_vs_<y>` and the drawn residuals `<column>_residual_vs_<y>`. Each panel adds a row named `human_typicality_vs_<y>` to this section's `correlation_summary.csv`, with `<y>` one of `expert_count`, `jaccard`, `overlap` and `frequency_<corpus>`, where `<corpus>` is `openwebtext` or `fineweb`.

#### Partial correlations: Jaccard against human typicality within categories

**Mathematical formulation.** If frequency were correlated with both typicality and Jaccard similarity, their correlation could be partly a frequency artifact rather than a direct typicality-alignment association. To isolate the direct component, the partial Spearman coefficient of the README's *Correlations and permutation tests* removes from the rank scores of human typicality $t_c$ and of the Jaccard $J_c$ their least-squares projection on an intercept and the rank score of the frequency $f_c$, the Zipf frequency of the corpus matched to the model, OpenWebText for GPT-2 and FineWeb for Qwen3, and correlates the residuals,

$$\rho_{Jt \cdot f} = \operatorname{corr}\big(e(J), e(t)\big).$$

With one control this equals the closed form $(\rho_{Jt} - \rho_{Jf}\,\rho_{tf}) / \sqrt{(1 - \rho_{Jf}^2)(1 - \rho_{tf}^2)}$. A non-zero $\rho_{Jt \cdot f}$ indicates a typicality-alignment association not attributable to frequency. Until 1 October 2026 the control was $\log_{10}$ of the raw Wikipedia count of the listed surface form, the old `log_frequency` column.

Human typicality is compared only within a category, since its level also carries how cohesive the category is (dataset and metadata page, section 5.1), and the Jaccard with the label is measured against a different label in each category. The figure therefore shows the association within categories only, without control and given frequency. The ranks and the control are taken and fitted inside each category, so each category has its own slope for frequency, and the eight coefficients combine into the member-weighted $\rho_W$. Every p is the two-sided permutation p, reassigning $t$ among the members of each category while $J$ and $f$ stay in place.

Missingness here is the union of the sources listed under the coverage rule for `jaccard_pct` and `human_typicality`, plus the frequency column, and the same coverage rule applies, against the categorized-concepts denominator, since every panel needs a defined category. Both panels use the same members, those complete in all four variables.

**Generated data structures.** One figure and one CSV, and one `correlation_summary.csv` row per named panel, written by `plot_human_typicality_partial_correlations` through `_partial_correlation_grid`, which section 2.5's mirror shares:

- `human_typicality_partial_correlations.csv`, one row per member complete in all four variables:

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| concept | string | $c$ | Concept identifier. |
| category | string | $k$ | Parent category. |
| human_typicality | float | $t_c$ | Human typicality, the mean rating with the other members, 1 to 7. |
| jaccard_pct | float | $J_c$ | Jaccard with the category label in percent (section 2.1). |
| frequency_zipf_<corpus>_lemma | float | $f_c$ | The model's corpus frequency on the Zipf scale. |
| human_typicality_rank_z_<key>, jaccard_pct_rank_z_<key> | float | $z(t)_c$, $z(J)_c$ or $e(t)_c$, $e(J)_c$ | The pair of rank scores or standardised rank residuals behind a panel's coefficient, which is their least-squares slope, and the values the two partial panels draw, with `<key>` one of `within` and `within_given_frequency`. |
| human_typicality_residual_within, jaccard_pct_residual_within | float | | The deviations from the category mean that the `within` panel draws. The partial panel draws its rank residuals. |

- `human_typicality_partial_correlations.png`, one row of two panels: "Within category" ($\rho_W$) and "Within category, given <corpus> frequency" (the within-category partial $\rho_W$). "Within category" draws the deviations from the category means, and the partial panel the standardised rank residuals behind its coefficient, whose least-squares line passes through the origin with slope equal to it. Each panel draws its least-squares line without a band, the axis labels name on a second line what is drawn, and its title names the panel, with the coefficient on the first grey line under it and $p$ and $n$ on the second. The legend naming the line sits in the first panel. The panels are ordered by increasing $\rho$, so their order can differ between models, thresholds and scopes.

The summary row is `partial_correlation_jaccard_human_typicality_within_given_frequency`. The within-category panel without control adds no row, since the Jaccard row of the grouped figure, `human_typicality_vs_jaccard`, reports the same coefficient.

Until 18 November 2026 the figure also drew two pooled panels, "No control" and "Given <corpus> frequency", with the ranks and the control taken over the 198 members at once as the uncontrolled reference, rows `partial_correlation_jaccard_human_typicality_no_control` and `partial_correlation_jaccard_human_typicality`, CSV keys `no_control` and `given_frequency`. They are **not generated by the current code**. Pooling ranks typicality across categories, where the min-max scaling of that time mixed in the shape of each category's distribution and rating units would mix in its cohesion, so neither version answers the member-level question. On the v3 trees at AP 0.6, Qwen3-1.7B-Base / GPT-2, they read 0.431 / 0.207 and 0.474 / 0.250, against 0.431 / 0.227 and 0.490 / 0.262 within categories, and trees written before that date still hold them.

The panels given category and given frequency and category, which regressed both variables on one indicator column per category, their rows `partial_correlation_jaccard_human_typicality_category_only` and `partial_correlation_jaccard_human_typicality_category`, their CSV columns `_rank_resid_z_given_category` and `_rank_resid_z_given_frequency_and_category`, the value partial in the `pearson_r` column, the panels on rank scores with the line through the origin of slope $\rho$ that the nopad trees hold from 18 October 2026, and until that date the separate CSV and scatter of each partial, `partial_correlation_jaccard_human_typicality.csv` and `.png` with `jaccard_resid` and `human_typicality_resid`, are **not generated by the current code**.

**Legacy** example (head of `AP_0.6/4_correlations/partial_correlation_jaccard_typicality.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout and file format of that run, with value residuals and the old `log_frequency` control):

| concept | category | log_frequency | jaccard_pct | human_typicality | jaccard_resid | typicality_resid |
|---|---|---|---|---|---|---|
| airplane | vehicle | 4.2468 | 8.3994 | 0.58 | 3.7112 | 0.0335 |
| alligator | animal | 3.7168 | 4.0175 | 0.459 | 0.2522 | -0.0336 |
| anklet | jewelry | 2.4362 | 1.0776 | 0.378 | -0.4574 | 0.0156 |
| anvil | tool | 3.4951 | 0.4454 | 0.347 | -2.9337 | -0.1231 |
| bag | container | 4.4427 | 2.2727 | 0.696 | -2.7566 | 0.1296 |

#### Jaccard against cosine typicality

**Mathematical formulation.** This panel reuses the global cosine typicality $T^{\cos}_c$ defined above, the cosine similarity between concept $c$'s binary expert-allocation vector and its category's centroid vector (see *Global prototype cosine typicality*), and asks whether it tracks a concept's set-based category alignment the way human typicality does in the human typicality against Jaccard panel. Both variables are category-relative, so it reports the within-category $\rho_W$ on the pair

$$x = T^{\cos}_c, \qquad y = J_c,$$

over the inner join of section 2.1's similarity table with this section's `global_prototype_typicality.csv` on (`concept`, `category`). It runs after the cosine typicality within this section and its row joins the same `correlation_summary.csv` as the human typicality panels, so the two "typicality vs. Jaccard" rows (human-based and model-based) can be compared directly in one file. Beyond the Jaccard-side missingness already described under the coverage rule, this panel loses a concept whenever the cosine typicality drops its entire category for having fewer than two members with expert data, and it is judged against the same categorized-concepts denominator (the cosine typicality's extra per-category minimum is not itself subtracted from that denominator, so the reported coverage is, if anything, a slight underestimate of the true eligible set, never an overestimate).

**Generated data structures.** One CSV, one PNG, and one appended summary row:

- `jaccard_vs_cosine_typicality.csv`, columns `concept`, `category`, `global_cosine_typicality` ($T^{\cos}_c$), `jaccard_pct` ($J_c$), their within-category rank scores `global_cosine_typicality_rank_z` and `jaccard_pct_rank_z`, and their deviations from the category means `global_cosine_typicality_residual` and `jaccard_pct_residual`, the drawn values.

**Legacy** example (head of `AP_0.6/4_correlations/jaccard_vs_cosine_typicality.csv` in `research_plots_150_revised_executor_again`, the 150-concept run, in the folder layout of that run):

| global_cosine_typicality | jaccard_pct |
|---|---|
| 0.5333 | 4.0175 |
| 0.4424 | 9.7765 |
| 0.3512 | 4.7722 |
| 0.5413 | 4.2105 |
| 0.4161 | 3.4924 |

- `jaccard_vs_cosine_typicality.png`, the deviations of `global_cosine_typicality` (x) and `jaccard_pct` (y) from their category means with their least-squares line, and $\rho_W$, its permutation p and $n$ on the grey line under the title.

### 2.5 Frequency correlations

Whether word frequency relates to the expert measures. Written to `2.5_frequency_correlations/`.

**Mathematical formulation.** One grouped figure of four panels, the training-exposure frequency $f_c$ of the model being run on x, `frequency_zipf_openwebtext_lemma` for GPT-2 and `frequency_zipf_fineweb_lemma` for Qwen3, against expert count, Jaccard and overlap with the category label, and human typicality. Frequency and expert count are properties of the concept alone, so that panel reports the pooled $\rho$ over all 206 words, labels included, and draws their raw values, while the other three involve a category-relative variable, report the within-category $\rho_W$ over the members and draw the deviations from the category means. The corpus is the config's `frequency_corpus` field, a key of `FREQUENCY_CORPORA`, and the reasons for each corpus are in the dataset and metadata page, section 6.1. The frequency against human typicality panel reads no expert data, so it is identical in every scope, and it is drawn in every scope's figure so each figure reads as a complete row. It reports the same coefficient as the frequency panel of section 2.4. Until 1 October 2026 this section drew two figures, SUBTLEX-US and Wikipedia, for every model.

**Generated data structures.** `frequency_<corpus>_correlations.png` with its wide table `frequency_<corpus>_correlations.csv`, which holds the rank scores of each panel as `<column>_rank_z_vs_<y>` and the drawn residuals of the three within-category panels as `<column>_residual_vs_<y>`, and one `correlation_summary.csv` row per panel named `frequency_<corpus>_vs_<y>`.

#### Partial correlations: Jaccard against frequency, without and within categories

**Mathematical formulation.** The mirror image of the section 2.4 figure. There the question is whether Jaccard tracks typicality beyond what frequency explains, here it is whether Jaccard tracks frequency beyond what typicality explains. The rank scores of the Jaccard $J_c$ and of the frequency $f_c$ are residualised on the rank score of human typicality $t_c$, and

$$\rho_{Jf \cdot t} = \operatorname{corr}\big(e(J), e(f)\big) = \dfrac{\rho_{Jf} - \rho_{Jt}\, \rho_{ft}}{\sqrt{(1 - \rho_{Jt}^2)(1 - \rho_{ft}^2)}}.$$

The two partials share the three pairwise coefficients but not their numerators, $\rho_{Jt} - \rho_{Jf}\,\rho_{tf}$ against $\rho_{Jf} - \rho_{Jt}\,\rho_{ft}$, so they coincide only when $\rho_{Jt} = \rho_{Jf}$. Read together they apportion the Jaccard signal. If both survive, typicality and frequency each carry their own share. If one vanishes once the other is held fixed, the other accounts for it. The figure shows Jaccard against frequency over all members without control, the uncontrolled reference, and within categories without control and given typicality, with the coverage rule, denominator and permutation p of section 2.4, the frequency being the reassigned variable. No pooled panel involves typicality, which is compared only within a category.

**Generated data structures.** `frequency_<corpus>_partial_correlations.png` and `.csv`, the figure and table of the section 2.4 partials with $t$ and $f$ swapped, written by `plot_frequency_partial_correlations`. The CSV holds `concept`, `category`, `frequency_zipf_<corpus>_lemma`, `jaccard_pct` and `human_typicality`, then the pair `frequency_zipf_<corpus>_lemma_rank_z_<key>` and `jaccard_pct_rank_z_<key>` for each `<key>` of `no_control`, `within` and `within_given_human_typicality`, and the deviations `<column>_residual_within` that the `within` panel draws, the two partial panels drawing their rank residuals. The panels are ordered by increasing $\rho$, and two `correlation_summary.csv` rows carry them, `partial_correlation_jaccard_frequency_no_control` and `partial_correlation_jaccard_frequency_within_given_human_typicality`, while the within-category panel without control is the row `frequency_<corpus>_vs_jaccard` of the grouped figure. The category-indicator rows `partial_correlation_jaccard_frequency_category_only` and `partial_correlation_jaccard_frequency_category`, their CSV columns, the value partial in `pearson_r`, the rank-score panels of 18 October 2026, and until that date the separate `partial_correlation_jaccard_frequency.csv` and `.png`, are **not generated by the current code**, and neither, since 18 November 2026, is the pooled partial given typicality, row `partial_correlation_jaccard_frequency` and CSV key `given_human_typicality`, 0.405 / 0.414 on the v3 trees at AP 0.6, for the reason given in section 2.4.

#### Category in the partial correlations

**Mathematical formulation.** Until 19 October 2026 category entered both partial figures as a control, one indicator column per category but the first added to the regression of the rank scores taken over all members. That removes each category's mean rank from both variables and fits one common slope for all eight categories, with every category weighted by its spread around its own mean. The current code takes the ranks inside each category instead and fits any control there, so each category has its own slope, and combines the per-category coefficients with weights proportional to the members, which equals the correlation of the rank scores standardised within each category. The two readings agree when the categories share one slope and one spread, and differ by up to 0.09 on these data (`temp_docs/correlation_methods_inventory.md`, Section 3.2). `check_module2_within_category` and `check_module2_frequency` pin the within-category coefficients against per-category computations and the closed form.

**What it changes.** On the nopad trees at AP 0.6, Qwen3 / GPT-2, Jaccard against human typicality reads 0.448 / 0.258 without control and 0.469 / 0.285 given frequency over all members, unchanged, and 0.432 / 0.306 within categories and 0.525 / 0.347 within categories given frequency, where the indicator version read 0.465 / 0.310 given category and 0.458 / 0.303 given category and frequency. Jaccard against frequency reads 0.227 / 0.272 and 0.273 / 0.297 over all members, unchanged, and 0.403 / 0.385 within categories and 0.328 / 0.312 given typicality within categories, where the indicator version read 0.337 / 0.328 and 0.326 / 0.320. Every within-category value has p 0.0001. Neither association therefore depends on differences between categories.

## Results

The concept-level correlations below were read before the switch to Spearman on 17 October 2026, so they are Pearson's $r$ unless marked $\rho$, and the 2.3 figures they mention are the raw versions of that date. They also predate the consolidation of 19 October 2026, so a value whose coefficient or test it redefined is marked **Earlier definition**, followed where known by the current value on the nopad trees at AP 0.6, Qwen3 / GPT-2. All Richie-HSJ figures below come from `research_plots_gpt2_richie_hsj_restructured_final`, whose module 2 was rerun on 7 October 2026, and `research_plots_qwen_base_richie_hsj_FINAL`, written on 8 October 2026, both with the code of that date: 206 words, that is 198 members with both `squash` homonyms and the 8 category labels, layer profiles on the block axis, the 2,418 rated pairs of section 2.3, and the model-matched corpus frequency. Qwen3 means Qwen3-1.7B-Base, the pre-trained checkpoint, throughout, and its comparison with the post-trained Qwen3-1.7B is kept in `fixes.md`, the only page that reports post-trained values. Paragraphs about the 150-concept dataset are marked **Legacy** and describe the analysis sublayer of `research_plots_150_revised_executor_again`, a run of an earlier version of the code that is no longer kept.

### Concept-to-label similarity (section 2.1)

**Legacy.** At AP=0.6, across the 147 concept-category pairs of the 150-concept run, Jaccard similarity is consistently low: mean 4.0%, median 2.5%, and 90% of pairs fall below 10%. By the more forgiving overlap-coefficient measure (which ignores how much larger the category's expert set is), the picture improves but is still modest: mean 15.2%, median 10.0%.

So a concept's expert set is, on average, far from identical to its category's expert set (low Jaccard), and even by the containment reading only a limited minority of the smaller set's experts are shared with the other. The bar charts make the pair-to-pair variation visible, but on their own they do not establish whether this is more than chance. Section 2.2's pairwise heatmaps test whether within-category pairs are systematically higher than across-category pairs, which is the sharper version of this question and the place where the categorical signal is clearest.

#### Across AP thresholds

Both metrics decline steadily as the AP threshold tightens, whole model, Richie-HSJ:

| Model | AP | n pairs | Jaccard mean / median | Overlap mean / median | % pairs with jaccard < 10% |
|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | 7.8% / 7.0% | 23.0% / 22.6% | 69% |
| GPT-2 | 0.6 | 198 | 5.0% / 3.8% | 20.3% / 17.0% | 85% |
| GPT-2 | 0.7 | 198 | 3.0% / 0.5% | 14.4% / 4.8% | 90% |
| GPT-2 | 0.8 | 70 | 2.4% / 0.0% | 11.4% / 0.0% | 90% |
| GPT-2 | 0.9 | 0 | no output, no category label keeps an expert | | |
| Qwen3 | 0.5 | 198 | 8.6% / 7.7% | 29.3% / 30.5% | 65% |
| Qwen3 | 0.6 | 198 | 7.0% / 5.5% | 30.0% / 29.3% | 74% |
| Qwen3 | 0.7 | 198 | 4.5% / 2.2% | 22.9% / 18.9% | 88% |
| Qwen3 | 0.8 | 198 | 1.5% / 0.1% | 11.7% / 2.8% | 97% |
| Qwen3 | 0.9 | 118 | 0.2% / 0.0% | 2.3% / 0.0% | 99% |

Concept-to-own-category identity overlap is low at *every* threshold: even at the most lenient AP=0.5, the median pair shares only 7.0% (GPT-2) or 7.7% (Qwen3) Jaccard, and roughly two thirds of pairs sit below 10%. By AP=0.8 the median concept-category pair shares essentially nothing (median 0.0% GPT-2, 0.1% Qwen3), and at AP=0.9 GPT-2 has no pair left, since none of its category labels keeps an expert. Part of the decline is mechanical, since stricter AP keeps fewer experts per concept overall, shrinking every set and therefore every intersection, and $n$ also shrinks at AP 0.8 and 0.9, mostly because the labels, which hold the smallest expert sets, lose their experts first. The overall conclusion is that a concept and its category-label word recruit largely *different* specific neurons at every threshold tested. The hierarchical relationship, to the extent sections 2.2 to 2.4 detect one, is carried by a modest shared minority of experts rather than by set identity.

#### Layer-profile agreement

Whole-model scope on the block axis, the default metric `js_distance`. $z$ is undefined for a word holding fewer than 2 experts, so at GPT-2 AP 0.8 it covers 69 of 70 pairs, and at Qwen3 AP 0.8 and 0.9 it covers 170 of 198 and 50 of 118, the first because the label `professions` holds a single expert there.

| Model | AP | n | mean Jaccard | mean $S$ | median $S$ | mean $z$ | % of pairs with $z > 0$ |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | 7.8% | 82.2% | 83.7% | +0.35 | 68% |
| GPT-2 | 0.6 | 198 | 5.0% | 70.9% | 71.7% | +0.42 | 68% |
| GPT-2 | 0.7 | 198 | 3.0% | 47.4% | 46.9% | +0.26 | 60% |
| GPT-2 | 0.8 | 70 | 2.4% | 34.6% | 36.6% | +0.30 | 61% |
| Qwen3 | 0.5 | 198 | 8.6% | 81.4% | 81.7% | +0.58 | 74% |
| Qwen3 | 0.6 | 198 | 7.0% | 74.8% | 75.7% | +0.41 | 67% |
| Qwen3 | 0.7 | 198 | 4.5% | 63.4% | 64.5% | +0.20 | 65% |
| Qwen3 | 0.8 | 198 | 1.5% | 40.1% | 45.0% | +0.17 | 63% |
| Qwen3 | 0.9 | 118 | 0.2% | 22.7% | 20.3% | +0.59 | 78% |

Raw $S$ looks far more encouraging than the Jaccard index, 74.8% against 7.0% for Qwen3 at AP=0.6, but that comparison is exactly the one the subchapter warns against, since $S$ is measured against a ceiling every pair approaches for reasons that have nothing to do with the pair. The interpretable column is $z$.

On the block axis both architectures show a modest positive agreement. Mean $z$ lies between $+0.17$ and $+0.58$ and between 60 and 74 percent of pairs sit above zero at AP 0.5 to 0.8, so **a concept places its experts at depths somewhat closer to its own category label's than two arbitrary words of the same expert counts do**, but the effect is small, strongest in Qwen3 at AP 0.5 and weakening there steadily to AP 0.8. The strictest rows rest on few pairs, and the surviving words are those with the most experts, whose profiles are the best estimated, so the higher mean at Qwen3 AP 0.9, over 50 pairs, reads as selection rather than as a strengthening. Earlier flat-axis runs, **not generated by the current code**, had read this pairing as a null, a reading the block axis does not support.

Section 2.2 computes the same quantity over all word pairs and finds that same-category member pairs agree on depth more clearly, with a category alignment ROC-AUC of about 0.73 in Qwen3 and 0.60 in GPT-2.

#### Metric comparison

`layer_profile_measures/hierarchy/profile_metric_comparison.csv`, AP 0.5, 198 concept-to-parent pairs, GPT-2 / Qwen3:

| Metric | mean $S$ | median $S$ | mean $z$ | % of pairs with $z > 0$ |
|---|---|---|---|---|
| `js_distance` | 82.2 / 81.4 | 83.7 / 81.7 | +0.347 / +0.583 | 68% / 74% |
| `wasserstein` | 92.4 / 94.4 | 93.6 / 95.4 | +0.246 / +0.377 | 66% / 75% |
| `cosine` | 91.9 / 91.9 | 93.9 / 93.3 | +0.276 / +0.528 | 73% / 76% |
| `pearson` | 69.6 / 77.0 | 79.6 / 80.7 | +0.133 / +0.407 | 67% / 73% |
| `spearman` | 69.9 / 82.7 | 81.2 / 85.7 | +0.115 / +0.217 | 70% / 66% |
| `js_divergence` | 96.3 / 96.3 | 97.3 / 96.6 | +0.304 / +0.532 | 72% / 77% |
| `hellinger` | 85.1 / 84.3 | 86.4 / 84.6 | +0.347 / +0.579 | 68% / 74% |
| `profile_jaccard` | 71.0 / 71.5 | 72.8 / 71.6 | +0.300 / +0.661 | 63% / 75% |

Three readings, and the mean $S$ column supports none of them, which is the point of reporting scale separately from orientation. `js_divergence` leads it at 96.3 in both models purely because dropping the square root compresses everything toward the ceiling, and that is a property of the transform rather than of the data.

First, the qualitative conclusion on layer-profile agreement does not depend on the metric. Every metric gives a positive mean $z$, between $+0.12$ and $+0.66$, with the share of pairs above zero between 63 and 77 percent. No measure turns the modest positive into a strong effect and none reverses it.

Second, the centred measures are among the weakest on this pairing, $+0.133$ and $+0.115$ for `pearson` and `spearman` in GPT-2 against $+0.347$ for `js_distance`, and $+0.217$ for `spearman` in Qwen3 against $+0.583$, which is what section 2.1's metric argument predicted for them. Removing the global density baseline removes much of what a concept and its category label share.

Third, `js_distance` and `hellinger` agree within 0.004 on mean $z$ in both models, $+0.347$ against $+0.347$ and $+0.583$ against $+0.579$, despite being different functions. They order the pairs almost identically, so registering both buys very little on this target, and the same near-duplication shows up in section 2.2.

#### Jaccard against layer profile, concept to label

The concept-to-parent panel of section 2.1 is positive at every threshold the coverage rule admits. **Earlier definition.** Qwen3 gives Pearson $r$ of 0.273, 0.287, 0.368 and 0.261 at AP 0.5 through 0.8 (198 pairs, 170 at AP 0.8), and GPT-2 gives 0.477, 0.314 and 0.517 at AP 0.5 through 0.7 before its coverage falls to 35% at AP 0.8 and the correlation is withheld. Both variables are set relative to the category, so the current panel reports the within-category $\rho_W$, 0.373 / 0.451, where the pooled $\rho$ reads 0.254 / 0.314. At AP 0.9 Qwen3 keeps 25% coverage, below the 75% floor, so its scatter is drawn unfitted, as designed, and GPT-2 has no pair.

#### Per category, and the core shared by a whole category

From the final trees. Per category at AP 0.5, the members' median Jaccard with their label runs from 4.6% (professions) to 17.1% (vegetables) in Qwen3 and from 3.5% (furniture) to 13.8% (vegetables) in GPT-2. Within a category the Jaccard follows human typicality clearly in clothing, furniture, professions and vehicles, **Earlier definition**, Pearson $r$ from 0.70 to 0.75 in Qwen3 with $p \le 0.001$, now Spearman's $\rho_k$ from 0.57 to 0.76 in Qwen3 with a permutation p, weakly in birds and sports, not at all in fruit, and slightly in the opposite direction in vegetables ($-0.08$ in Qwen3, $-0.26$ in GPT-2, now $\rho_k$ of $-0.28$ and $-0.43$), where the AP 0.6 appendix figure shows the most typical members, cabbage, turnip and artichoke, sharing fewer experts with the word than spinach, tomato and beans.

ExpertLens's domain statistics, the `MEAN` rows of `category_core_overlap.csv`:

| Model | AP | shared by four members, $\bar\kappa$ | of which also the label's, $\bar\lambda$ | empty cores | random four, $\bar\kappa$ | categories with a core shared by every member |
|---|---|---|---|---|---|---|
| Qwen3 | 0.5 | 1.03% | 73.0% | 1% | < 0.001% | 6: birds 29, clothing 31, fruit 38, professions 1, vegetables 128, vehicles 5 |
| Qwen3 | 0.6 | 0.50% | 68.9% | 9% | < 0.001% | 2: fruit 1, vegetables 2 |
| Qwen3 | 0.7 | 0.14% | 55.8% | 45% | < 0.001% | none |
| GPT-2 | 0.5 | 0.50% | 67.9% | 10% | < 0.001% | 1: clothing 2 |
| GPT-2 | 0.6 | 0.16% | 65.3% | 55% | < 0.001% | none |
| GPT-2 | 0.7 | 0.04% | 37.6% | 95% | < 0.001% | none |

At AP 0.5 Qwen3 sits near the bottom of ExpertLens's range for the shared core (0.97% to 2.24% in their Table 2) and above it for the label's share (57.85% to 70.41%), and GPT-2 has half the core with a label share inside their range. Four random members from four other categories share practically nothing, as in their baseline. The core empties out quickly as the threshold tightens, nearly half of the Qwen3 draws and almost all GPT-2 draws having no shared neuron at AP 0.7, so this is a lenient-threshold result. The literal version is sharper than anything ExpertLens could report: at AP 0.5 in Qwen3, six categories have neurons that are experts for every single member, 128 of them in vegetables, and the category word holds all of them.

### Pairwise similarity (section 2.2)

At AP=0.6, the same-category effect is strong in relative terms. Within-category pairs average **5.15%** Jaccard against **0.48%** across categories in Qwen3, a factor of **10.8**, and **3.42%** against **0.36%** in GPT-2, a factor of **9.6**. Same-category concepts share disproportionately many specific (layer, unit) experts, whereas a random different-category pair shares almost none. In absolute terms even within-category similarity is small.

This absolute smallness is the reason the effect is clearer in the tabulated ratio than in the rendered heatmaps. On a 0 to 100 color scale the diagonal, which is 100 by construction, occupies the top of the color range, and nearly every off-diagonal cell, including the elevated same-category ones, falls in the bottom few percent of the scale and appears near-black. The relative signal is therefore evident in the numbers but faint in the image, which is what the category-mean matrix below addresses.

#### Across AP thresholds

| Model | AP | experts | Jaccard within / across | Jaccard ratio |
|---|---|---|---|---|
| GPT-2 | 0.5 | 217,149 | 5.86% / 0.91% | 6.4x |
| GPT-2 | 0.6 | 76,492 | 3.42% / 0.36% | 9.6x |
| GPT-2 | 0.7 | 29,175 | 1.91% / 0.14% | 13.6x |
| GPT-2 | 0.8 | 9,278 | 0.88% / 0.04% | 20.0x |
| GPT-2 | 0.9 | 1,391 | 0.15% / 0.002% | 85.4x |
| Qwen3 | 0.5 | 1,573,600 | 7.48% / 1.12% | 6.7x |
| Qwen3 | 0.6 | 569,820 | 5.15% / 0.48% | 10.8x |
| Qwen3 | 0.7 | 227,691 | 3.27% / 0.20% | 16.4x |
| Qwen3 | 0.8 | 82,110 | 1.68% / 0.08% | 19.9x |
| Qwen3 | 0.9 | 16,740 | 0.42% / 0.02% | 18.5x |

The pattern is consistent and monotone in both architectures. The *relative* within-versus-across-category effect strengthens markedly as AP tightens, from about 6x to 20x, while the *absolute* similarities shrink toward zero. The experts that survive strict AP filtering are increasingly *category-specific*. The GPT-2 AP=0.9 figure of 85x should not be read as a stronger effect than Qwen3's 18.5x, since its denominator is an across-category mean of 0.002% computed over only 1,391 surviving experts, so the ratio is dominated by how close to zero the denominator has fallen rather than by any gain within categories.

This is the strongest evidence in the analysis suite that the expert space is organized along category lines.

#### Layer-profile agreement

The ratio table above is expressed in absolute percentages, which the layer-profile metric cannot be compared against directly, so all three matrices are reduced here to the rank-based category alignment ROC-AUC, which is on one scale and where 0.5 is chance:

| Model | AP | Jaccard AUC | layer-profile AUC | layer-profile $z$ AUC |
|---|---|---|---|---|
| GPT-2 | 0.5 | 0.934 | 0.610 | 0.595 |
| GPT-2 | 0.6 | 0.882 | 0.602 | 0.605 |
| GPT-2 | 0.7 | 0.734 | 0.577 | 0.596 |
| GPT-2 | 0.8 | 0.575 | 0.580 | 0.590 |
| GPT-2 | 0.9 | 0.506 | 0.576 | 0.573 |
| Qwen3 | 0.5 | 0.959 | 0.734 | 0.723 |
| Qwen3 | 0.6 | 0.955 | 0.725 | 0.718 |
| Qwen3 | 0.7 | 0.927 | 0.720 | 0.715 |
| Qwen3 | 0.8 | 0.795 | 0.696 | 0.695 |
| Qwen3 | 0.9 | 0.558 | 0.656 | 0.696 |

Two readings, and the second is the important one.

At lenient thresholds the Jaccard index is the far better category detector, 0.959 against 0.734 for Qwen3 at AP=0.5. Which specific neurons two concepts share is simply more diagnostic of category membership than how they distribute those neurons over depth, and this is the expected result.

**The ordering reverses at strict thresholds, in both architectures.** Jaccard's AUC collapses to 0.506 (GPT-2) and 0.558 (Qwen3) by AP=0.9, both essentially chance: the expert sets are so thinned that shared-neuron identity carries almost no category information, which is the mirror image of the ratio table above, where the surviving relative effect rests on a handful of pairs sharing anything at all. Layer-profile agreement is nearly flat over the same range, 0.610 to 0.576 in GPT-2 and 0.734 to 0.656 in Qwen3, and its $z$ form is flatter still. The two cross earlier in GPT-2, where they tie at AP 0.8 (0.580 profile against 0.575 Jaccard) and separate at AP 0.9, than in Qwen3, where the profile overtakes only at AP 0.9 (0.656 against 0.558), consistent with GPT-2's expert sets thinning faster at every threshold.

The interpretation is that depth allocation is the more robust carrier of category structure. Two same-category concepts continue to place their experts at similar depths even once the AP filter has stripped away nearly every shared neuron, so the categorical organization of the expert space survives in the layer profile after it has effectively vanished from set identity.

#### Metric comparison

`layer_profile_measures/heatmaps/profile_metric_comparison.csv`, AP 0.5, GPT-2 / Qwen3. The two human $\rho$ columns are **Earlier definition**, the unweighted mean of the eight per-category $\rho_k$, where the current code reports the pair-weighted $\rho_W$:

| Metric | category AUC | category AUC, $z$ | human $\rho$ | human $\rho$, $z$ |
|---|---|---|---|---|
| `js_distance` | 0.6098 / 0.7342 | 0.5955 / 0.7226 | 0.0779 / 0.1109 | 0.0708 / 0.1170 |
| `wasserstein` | 0.5793 / 0.6324 | 0.5700 / 0.6265 | 0.0396 / 0.0580 | 0.0325 / 0.0530 |
| `cosine` | 0.6041 / 0.7015 | 0.5875 / 0.6888 | 0.0830 / 0.0890 | 0.0695 / 0.0938 |
| `pearson` | 0.5733 / 0.6736 | 0.5687 / 0.6694 | 0.0652 / 0.1040 | 0.0548 / 0.1115 |
| `spearman` | 0.5504 / 0.6688 | 0.5522 / 0.6701 | 0.0312 / 0.1172 | 0.0299 / 0.1230 |
| `js_divergence` | 0.6098 / 0.7342 | 0.5936 / 0.7232 | 0.0779 / 0.1109 | 0.0743 / 0.1144 |
| `hellinger` | 0.6099 / 0.7345 | 0.5955 / 0.7228 | 0.0779 / 0.1108 | 0.0707 / 0.1176 |
| `profile_jaccard` | 0.6059 / 0.7273 | 0.5921 / 0.7150 | 0.0828 / 0.1166 | 0.0710 / 0.1221 |

Four readings.

First, and as a correctness check rather than a finding, `js_distance` and `js_divergence` agree to four decimal places on `category_roc_auc` and exactly on `human_rho` in both models. They must, since one is a monotone transform of the other and both statistics are rank based, so this is the arithmetic confirming itself. Their $z$ columns differ slightly, 0.5955 against 0.5936 in GPT-2, which is also correct: the count-matched null is computed on the raw scale, so a monotone transform changes the local standard deviation it divides by.

Second, `hellinger` joins them, 0.6099 and 0.7345 on category AUC, despite being a different function. The divergence family is close to interchangeable on this target, so registering all three buys resolution only for the linear models of module 5.

Third, the spread across the whole registry is modest, 0.550 to 0.610 in GPT-2 and 0.632 to 0.735 in Qwen3 on category AUC, and every metric sits far below the Jaccard index's 0.934 and 0.959 on the same scope. The conclusion on layer-profile agreement is a property of the layer profile rather than of any particular way of comparing profiles.

Fourth, the two orderings do not agree, which is the reason both columns are reported. The divergence family leads on category AUC, while human agreement is led by `cosine` and `profile_jaccard` in GPT-2 (0.083) and by `spearman` and `profile_jaccard` in Qwen3 (0.117, and 0.123 and 0.122 in their $z$ form). `wasserstein` sits in the bottom three on both questions in both models and last on both in Qwen3, so the one measure that reads depth ORDER gains nothing here, and the natural reading is that what distinguishes two concepts' profiles is which blocks they occupy rather than how far apart those blocks are. Every human $\rho$ stays at or below 0.12, far below the Jaccard index (section 2.3).

That the raw and $z$ columns track each other so closely, never differing by more than 0.02 on category AUC, is itself a useful check. It says the categorical signal in the layer profile is not an artifact of expert-set size, since conditioning on size leaves it intact. The $z$ form overtakes the raw reading at AP 0.8 in GPT-2, ties it there in Qwen3 and leads it by 0.04 at AP 0.9, consistent with size noise diluting the raw reading where expert sets are smallest. GPT-2 at AP 0.9, with 1,391 experts left, is the exception.

**Per sublayer at AP=0.6**, Qwen3, the two metrics agree on the ends of the ranking but differ in spread. The last column is **Earlier definition**, the unweighted mean of the per-category $\rho_k$, and the whole-model $\rho_W$ reads 0.527:

| Scope | experts | Jaccard AUC | layer-profile AUC | human $\rho$, Jaccard (section 2.3) |
|---|---|---|---|---|
| whole model | 569,820 | 0.955 | 0.725 | 0.503 |
| mlp.gate_proj | 246,860 | 0.951 | 0.719 | 0.485 |
| mlp.up_proj | 154,275 | 0.947 | 0.700 | 0.529 |
| self_attn.o_proj | 62,659 | 0.920 | 0.713 | 0.522 |
| mlp.down_proj | 44,336 | 0.691 | 0.596 | 0.279 |
| self_attn.q_proj | 24,348 | 0.786 | 0.642 | 0.349 |
| self_attn.v_proj | 21,930 | 0.863 | 0.660 | 0.368 |
| self_attn.k_proj | 15,412 | 0.797 | 0.640 | 0.315 |

Both put `mlp.gate_proj` at the top and `mlp.down_proj` at the bottom, consistent with the sublayer informativeness ranking of module 1's section 1.3. The layer-profile AUC has a much narrower range, 0.596 to 0.719 against 0.691 to 0.951, and the reason is sample size rather than resolution. Both scopes bin on the same 28 blocks, since a sublayer scope holds one layer per block, so a sublayer profile has exactly the resolution of the whole-model profile. What separates them is that a sublayer profile is estimated from that sublayer's expert rows alone, a fraction of the word's experts, so it is the noisier estimate of the same quantity and its category alignment compresses toward chance accordingly.

#### Jaccard against layer-profile agreement over all word pairs

Whole-model scope, over all 21,115 pairs of the 206 words. The Pearson column is **not generated by the current code**.

| Model | AP | pairs used | Spearman $\rho$, $J$ vs $S$ | Pearson $r$, $J$ vs $S$ | Spearman $\rho$, $J$ vs $z$ |
|---|---|---|---|---|---|
| GPT-2 | 0.5 | 21,115 | 0.31 | 0.265 | 0.24 |
| GPT-2 | 0.6 | 21,115 | 0.32 | 0.232 | 0.22 |
| GPT-2 | 0.7 | 21,115 | 0.32 | 0.161 | 0.16 |
| GPT-2 | 0.8 | 16,653 | 0.22 | 0.116 | 0.11 |
| GPT-2 | 0.9 | 3,403 | 0.09 | 0.093 | 0.05 |
| Qwen3 | 0.5 | 21,115 | 0.40 | 0.336 | 0.43 |
| Qwen3 | 0.6 | 21,115 | 0.36 | 0.273 | 0.36 |
| Qwen3 | 0.7 | 21,115 | 0.35 | 0.208 | 0.31 |
| Qwen3 | 0.8 | 20,910 | 0.34 | 0.147 | 0.24 |
| Qwen3 | 0.9 | 19,110 | 0.17 | 0.082 | 0.12 |

The two metrics are **positively but weakly related, and they diverge further at the strictest threshold**, from $\rho$ between 0.31 and 0.40 at AP 0.5 down to 0.09 and 0.17 at AP 0.9. Sharing neurons and allocating experts to the same depths are therefore largely different things, which is precisely what makes the layer-profile reading worth computing rather than a restatement of the Jaccard index. At the loosest threshold the shared rank variance is about 10 to 16 percent, at the strictest about 1 to 3 percent. The pair count itself is worth noting: GPT-2 drops from 21,115 usable pairs to 3,403 by AP 0.9 while Qwen3 still has 19,110, the same thinning documented in module 1.

Pearson sat below Spearman at every threshold, by up to 0.19, the gap widest at AP 0.7 in GPT-2 and at AP 0.8 in Qwen3, which is the expected signature of the non-linearity that motivated reporting the rank statistic alone. The hexbin panels show its source directly. The Jaccard axis is heavily zero-inflated, so a dense column of pairs sits at $J = 0$ spanning most of the range of layer-profile similarity, at AP=0.6 from about 50 to 83% in GPT-2 and 57 to 81% in Qwen3 between its 5th and 95th percentiles. Those are pairs that share no expert at all, which the Jaccard index cannot tell apart, and which the layer-profile metric separates across nearly its whole range. Above $J = 0$ the LOWESS smooth flattened below the least-squares line those figures drew, a line **not generated by the current code**, so a linear fit overstates the association at high Jaccard.

**Earlier definition.** The Mantel test of the method section, computed from 17 October 2026 and so present only in the nopad trees, puts every p there at the 0.001 floor of its 999 draws except GPT-2 at AP 0.9, where the z panel's Spearman p is 0.005, so even the weakest association is above chance. The current test takes 9,999 draws, so its floor is 0.0001.

The same-category and different-category panels differ sharply. At AP=0.6 the within-panel least-squares fit, **not generated by the current code**, gave $r = 0.40$ in GPT-2 and 0.28 in Qwen3, while the across-panel gave 0.18 and 0.19. For pairs drawn from different categories the two metrics are close to unrelated.

Substituting $z$ for $S$ lowers the correlation in GPT-2 by 0.04 to 0.16 and in Qwen3 from AP 0.7 by up to 0.10, while raising it slightly in Qwen3 at AP 0.5 and 0.6, so at the stricter thresholds the small shared component between the Jaccard index and the layer profile is partly a common dependence on expert-set size, and removing that dependence makes the two readings more nearly independent still.

#### Category-mean matrix

From the final trees. At AP 0.6 the diagonal of `jaccard_category_mean_matrix.csv` runs from 2.66% (furniture) to 7.47% (sports) in Qwen3 and from 1.46% (birds) to 6.22% (sports) in GPT-2, while the median off-diagonal cell is 0.37% and 0.28%. The strongest bridge between categories is fruit and vegetables in both models, 2.85% and 1.53%, followed in Qwen3 by sports and vehicles (0.96%), the link ExpertLens reports through "racing", and in GPT-2 by professions and vehicles (0.74%).

### Agreement with human similarity (section 2.3)

Whole-model scope, both models, over the 2,418 rated within-category pairs, the two `squash` homonyms joined on their concept keys. A pair drops out when one of its words holds no expert, so 2,114 and 861 pairs enter GPT-2 at AP 0.8 and 0.9 and 2,370 enter Qwen3 at AP 0.9. `mean` is the unweighted average of the eight per-category Spearman correlations, which is the conservative reading, and `pooled` is the correlation over all pairs at once. The `significant` column counts categories whose within-category Mantel test clears p < 0.05, and `layer profile, mean` is the same average for the default metric on the block axis.

**Earlier definition.** The current code writes neither `pooled` nor `mean`. It combines the categories into the pair-weighted $\rho_W$ with a stratified permutation p, 0.527 / 0.351 with p 0.0001 in both, where `pooled` and `mean` read 0.556 / 0.246 and 0.525 / 0.342 on the same trees, and `mean / ceiling` becomes $\rho_W$ over the pair-weighted ceiling, 0.596 / 0.397. The per-category Mantel test now takes 9,999 draws. GPT-2 birds (p 0.38), fruit (0.0595) and vegetables (0.6565) miss p < 0.05, and every other category of both models clears it, Qwen3 vegetables at 0.0077 and the rest at 0.0001.

| Model | AP | pooled | mean | mean / ceiling | layer profile, mean | significant |
|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.322 | 0.360 | 0.404 | 0.078 | 5/8 |
| GPT-2 | 0.6 | 0.244 | 0.339 | 0.381 | 0.090 | 5/8 |
| GPT-2 | 0.7 | 0.186 | 0.312 | 0.350 | 0.081 | 6/8 |
| GPT-2 | 0.8 | 0.240 | 0.287 | 0.322 | 0.105 | 5/8 |
| GPT-2 | 0.9 | 0.185 | 0.192 | 0.216 | 0.046 | 2/8 |
| Qwen3 | 0.5 | 0.620 | 0.532 | 0.597 | 0.111 | 8/8 |
| Qwen3 | 0.6 | 0.546 | 0.503 | 0.564 | 0.096 | 8/8 |
| Qwen3 | 0.7 | 0.499 | 0.532 | 0.597 | 0.100 | 8/8 |
| Qwen3 | 0.8 | 0.476 | 0.529 | 0.594 | 0.100 | 8/8 |
| Qwen3 | 0.9 | 0.326 | 0.333 | 0.374 | 0.139 | 8/8 |

**Expert-set overlap does predict human similarity judgments.** On Qwen3 the agreement reaches 0.532 at AP 0.5, which is 60 percent of what the raters themselves achieve, and every one of the eight categories is individually significant at every threshold. Per category at AP 0.5 it runs from 0.35 for `vegetables` to 0.72 for `vehicles`, and in GPT-2 from 0.00 for `vegetables` to 0.65 for `professions`. This is a within-category result, so none of it rests on the easy across-category contrast. How much of it the probing text already carries is measured below, and that reading changes its interpretation.

**The agreement is far more robust to thresholding than category alignment is.** The category alignment ROC-AUC of section 2.2 collapses to near chance by AP 0.9, 0.558 on Qwen3 and 0.506 on GPT-2, while human agreement over the same expert sets is still 0.333 and 0.192. Whatever survives strict filtering continues to carry graded similarity information after it has stopped carrying the category partition.

**Layer-profile agreement does not transfer to human judgments.** On the block axis it sits between 0.10 and 0.14 in Qwen3 and between 0.05 and 0.11 in GPT-2, far below the Jaccard column, and it is the weaker reading at every threshold in both models. This is consistent with module 5's finding that the layer profile carries no ordering information on its own.

**The two architectures differ by more than a constant.** Qwen3's mean agreement is 1.5 to 1.8 times GPT-2's at every threshold. Since both were run on identical sentences and identical human ratings, the gap is a property of the models, and it goes the same way as the expert counts: the larger model has more units clearing the AP bar, so its expert sets are better estimated.

#### How much of the agreement the probing text carries

From the final trees, `POOLED_MEAN` rows of `human_similarity_text_baseline.csv`, each a mean of eight within-category Spearman correlations. The text column changes only at AP 0.9, where pairs whose words lost every expert drop out.

**Earlier definition.** The current code writes a `WEIGHTED_MEAN` row in place of `POOLED_MEAN`, the pair-weighted $\rho_W$, and gives the text partial a stratified permutation p. It reads 0.631 for the text against humans, 0.527 / 0.351 for the Jaccard against humans, 0.682 / 0.466 for the Jaccard against the text, and 0.186 / 0.111 for the partial, with p 0.0001 / 0.0003. The per-category partials keep their values.

| Model | AP | text against humans | Jaccard against humans | Jaccard against text | Jaccard against humans, text partialled out |
|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.643 | 0.360 | 0.488 | 0.097 |
| GPT-2 | 0.6 | 0.643 | 0.339 | 0.444 | 0.103 |
| GPT-2 | 0.7 | 0.643 | 0.312 | 0.362 | 0.131 |
| GPT-2 | 0.8 | 0.643 | 0.287 | 0.297 | 0.148 |
| GPT-2 | 0.9 | 0.591 | 0.192 | 0.143 | 0.131 |
| Qwen3 | 0.5 | 0.643 | 0.532 | 0.710 | 0.147 |
| Qwen3 | 0.6 | 0.643 | 0.503 | 0.676 | 0.139 |
| Qwen3 | 0.7 | 0.643 | 0.532 | 0.671 | 0.194 |
| Qwen3 | 0.8 | 0.643 | 0.529 | 0.578 | 0.266 |
| Qwen3 | 0.9 | 0.639 | 0.333 | 0.316 | 0.191 |

The text alone matches the human ratings better than any expert measure, and the expert Jaccard follows the text closely, at 0.71 in Qwen3 and 0.49 in GPT-2 at AP 0.5. Once the text is partialled out, the experts' agreement with people falls to 0.15 in Qwen3 and 0.10 in GPT-2, so most of the agreement reported above is inherited from the sentences the experts were selected with. What remains sits mostly in professions and vehicles (0.36 and 0.39 in Qwen3 at AP 0.6, 0.45 and 0.12 in GPT-2), with smaller amounts in furniture and sports and essentially none in fruit and vegetables. The per-category permutation p of the current code, on the nopad trees at AP 0.6, confirms it: professions and vehicles reach 0.0001 in Qwen3 and professions in GPT-2, furniture 0.017 and 0.014, and every other category stays above 0.08. These p reassign the Jaccard among the members while the text stays in place, a scheme that runs slightly liberal when the two predictors are correlated (Legendre 2000), about 0.06 to 0.08 for a nominal 0.05 in simulations at Jaccard-text correlations of 0.5 to 0.8, against per-category correlations of 0.48 to 0.87 on Qwen3 and 0.06 to 0.80 on GPT-2, so only the categories at the floor carry a firm result, and furniture's 0.017 and 0.014 read as suggestive. The partial grows at stricter thresholds, to 0.27 in Qwen3 at AP 0.8, because the experts' correlation with the text falls faster than their correlation with people, so the most selective experts are also the least text-like. Every human-alignment statement of this section should be read next to these columns.

#### Member and pair-specific parts

From the final trees, `POOLED_MEAN` rows of `human_similarity_decomposition.csv`, means over the eight categories. The two parts add up to the `mean` column of the first table. **Earlier definition.** The current code writes a `WEIGHTED_MEAN` row in place of `POOLED_MEAN`, weighted by pairs, or by members for the member-level columns, so the two parts add up to $\rho_W$, 0.527 = 0.158 + 0.369 in Qwen3 and 0.351 = 0.106 + 0.245 in GPT-2 on the nopad trees at AP 0.6. At strict thresholds the typicality columns average only the categories in which some members still share units with the label, two of the eight in Qwen3 at AP 0.9 and in GPT-2 at AP 0.8, and none in GPT-2 at AP 0.9.

| Model | AP | rho | member part | pair part | member share, Jaccard | member share, ratings | member r | pair r | member r, text out | pair r, text out | typicality vs label Jaccard | centrality vs label Jaccard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.360 | 0.096 | 0.264 | 0.583 | 0.279 | 0.286 | 0.469 | 0.078 | 0.159 | 0.350 | 0.818 |
| GPT-2 | 0.6 | 0.339 | 0.094 | 0.245 | 0.542 | 0.279 | 0.285 | 0.421 | 0.080 | 0.156 | 0.346 | 0.787 |
| GPT-2 | 0.7 | 0.312 | 0.077 | 0.235 | 0.369 | 0.279 | 0.250 | 0.350 | 0.111 | 0.124 | 0.281 | 0.551 |
| GPT-2 | 0.8 | 0.287 | 0.081 | 0.206 | 0.270 | 0.294 | 0.269 | 0.285 | 0.193 | 0.101 | 0.470 | 0.642 |
| GPT-2 | 0.9 | 0.192 | 0.043 | 0.149 | 0.205 | 0.324 | 0.092 | 0.206 | 0.103 | 0.070 | n/a | n/a |
| Qwen3 | 0.5 | 0.532 | 0.167 | 0.365 | 0.496 | 0.279 | 0.478 | 0.607 | 0.094 | 0.220 | 0.468 | 0.746 |
| Qwen3 | 0.6 | 0.503 | 0.152 | 0.350 | 0.509 | 0.279 | 0.439 | 0.590 | 0.078 | 0.229 | 0.460 | 0.800 |
| Qwen3 | 0.7 | 0.532 | 0.158 | 0.374 | 0.438 | 0.279 | 0.470 | 0.590 | 0.134 | 0.246 | 0.500 | 0.773 |
| Qwen3 | 0.8 | 0.529 | 0.121 | 0.408 | 0.284 | 0.279 | 0.438 | 0.570 | 0.164 | 0.276 | 0.472 | 0.686 |
| Qwen3 | 0.9 | 0.333 | 0.034 | 0.299 | 0.133 | 0.281 | 0.193 | 0.376 | 0.148 | 0.163 | 0.113 | 0.156 |

**Typicality carries about a quarter to a third of the agreement.** From AP 0.5 to 0.8 the member part is 23 to 31 percent of rho in both models, so most of the expert-human agreement concerns which members go together rather than which members are typical. Only 28 percent of the variance of the ranked ratings is of the typicality kind, while about half of the Jaccard variance is member centrality at AP 0.5 and 0.6, a share that falls at strict thresholds as the expert sets shrink. The pair correlation also exceeds the member correlation at every threshold in both models.

**What survives the text is mostly pair-specific.** With the text's own components partialled out, the member correlation falls from 0.44 to 0.08 in Qwen3 and from 0.29 to 0.08 in GPT-2 at AP 0.6, the pair correlation from 0.59 to 0.23 and from 0.42 to 0.16. The residual agreement of the text-baseline table therefore lies in the similarity of particular pairs and hardly at all in typicality.

**The label's overlap stands in for centrality.** Within categories, a member's Jaccard index with its category label correlates at 0.80 and 0.79 with its mean Jaccard index with the other members at AP 0.6, so the label's expert set sits near the centre of its members' expert sets. Typicality against the label's Jaccard (0.46 and 0.35) therefore reads the member part of this table rather than an independent result, and across the eight categories the per-category rho and the per-category typicality correlation agree at 0.92 in Qwen3 and 0.94 in GPT-2.

**A caution for reading the sublayer table of section 2.2.** The sublayer with the best category alignment is not the one that best matches human judgment. In the unweighted means of the reference tree (**Earlier definition**), at AP 0.5 on Qwen3, `mlp.gate_proj` leads on category alignment (AUC 0.958) but reaches only 0.488 against the human ratings, while `self_attn.o_proj` scores 0.949 and 0.608 respectively, and at AP 0.6 `mlp.up_proj` reaches 0.529 against 0.485 for `mlp.gate_proj`. Recovering a partition and reproducing graded similarity are different tasks and the same sublayer need not win both.

### Cosine typicality (section 2.4)

*Scope note.* The 150-concept figures below are **legacy** and use 17 categories and the analysis sublayer only. The Richie-HSJ table is whole-model scope, 198 members across 8 categories, with `typicality_HSJ_pairwise` as the human measure.

**The two datasets give opposite answers, and this is the most consequential disagreement in the analysis suite.** Both are reported here rather than reconciling them, since the difference is real and its cause is not isolated to one factor.

#### The 150-concept run, 17 categories, analysis sublayer (legacy)

At AP=0.6, pooled across all 147 concept-category rows, the correlation between Human Typicality and global Cosine Typicality is **r=-0.001, p=0.99, no relationship at all**, and the pooled value moves monotonically from weakly positive to significantly negative as AP tightens (0.091, -0.001, -0.101, -0.149, -0.242 across AP 0.5 to 0.9), the last being significant at p=0.011. The number of categories with any positive correlation shrinks steadily (10, 9, 7, 5, 4 of 17), and by AP=0.9 zero categories are significantly positive while 3 are significantly negative. `weapon` is positive and significant at every AP from 0.5 to 0.8 (r=0.87 to 0.79), while `container` is negative and significant at every AP (r=-0.68 to -0.96).

#### The Richie-HSJ runs, 8 categories, whole model

**Earlier definition.** The pooled $r$ below mixes the eight categories, while human typicality is set relative to its category, so the current code reports the within-category $\rho_W$ with a stratified permutation p, 0.407 / 0.284 with p 0.0001 on the nopad trees at AP 0.6. The per-category counts and the table after them rest on Pearson's $r$, which the current code replaces by Spearman's $\rho_k$ with a permutation p.

| Model | AP | n | Pooled r | p | Positive / 8 | Sig. positive | Sig. negative |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | +0.220 | 0.002 | 6 | 3 | 0 |
| GPT-2 | 0.6 | 198 | +0.180 | 0.011 | 7 | 4 | 0 |
| GPT-2 | 0.7 | 198 | +0.124 | 0.082 | 7 | 2 | 0 |
| GPT-2 | 0.8 | 186 | +0.137 | 0.063 | 6 | 2 | 0 |
| GPT-2 | 0.9 | 115 | +0.105 | 0.26 | 4 | 0 | 1 |
| Qwen3 | 0.5 | 198 | +0.452 | <0.001 | 8 | 4 | 0 |
| Qwen3 | 0.6 | 198 | +0.386 | <0.001 | 8 | 5 | 0 |
| Qwen3 | 0.7 | 198 | +0.288 | <0.001 | 7 | 6 | 0 |
| Qwen3 | 0.8 | 198 | +0.194 | 0.006 | 6 | 3 | 0 |
| Qwen3 | 0.9 | 196 | +0.042 | 0.56 | 4 | 1 | 0 |

Here the pooled correlation is **positive in both models at every threshold**, significant from AP 0.5 to 0.8 in Qwen3 (0.45 down to 0.19) but only at AP 0.5 and 0.6 in GPT-2 (0.22 and 0.18), and there is not a single significantly negative category anywhere in the sweep except GPT-2's `vehicles` at AP 0.9. The decay toward zero at AP 0.9 is the familiar thinning effect rather than a reversal.

Per-category correlations (AP 0.5 / 0.6 / 0.7 / 0.8, asterisk marks p<0.05):

| Category | GPT-2 | Qwen3 |
|---|---|---|
| professions | +0.69* +0.66* +0.61* +0.55* | +0.62* +0.65* +0.68* +0.66* |
| sports | +0.39* +0.43* +0.48* +0.58* | +0.32 +0.36 +0.43* +0.47* |
| vegetables | +0.13 +0.27 +0.40 +0.31 | +0.61* +0.61* +0.67* +0.54* |
| fruit | +0.31 +0.43* +0.34 +0.32 | +0.70* +0.67* +0.55* +0.35 |
| clothing | +0.48* +0.40* +0.16 -0.01 | +0.60* +0.59* +0.50* +0.13 |
| vehicles | +0.25 +0.20 +0.02 +0.07 | +0.28 +0.44* +0.50* +0.39 |
| birds | -0.09 +0.00 +0.02 +0.05 | +0.28 +0.28 +0.12 -0.05 |
| furniture | -0.07 -0.20 -0.34 -0.28 | +0.25 +0.02 -0.13 -0.19 |

`professions` and `sports` are positive in both architectures from AP 0.5 to 0.8, and `furniture` is the one category that trends negative in both, from AP 0.5 in GPT-2 and from AP 0.7 in Qwen3, though never significantly.

#### Reading the disagreement

Three things differ between the legacy 150-concept run and the Richie-HSJ runs at once, so the reversal cannot be attributed to any single one: the stimulus set (150 concepts across 17 categories versus Richie-HSJ's 198 members across 8), the analysis scope (single sublayer versus whole model), and the human measure (`typicality` versus `typicality_HSJ_pairwise`). The Richie-HSJ result additionally benefits from the word-sense correction documented in `fixes.md`, which raised category alignment across the board.

The defensible statement is therefore narrower than either run alone suggests: **on the Richie-HSJ norms, with whole-model expert sets, model-derived cosine typicality recovers human typicality judgments at a modest level, reliably in Qwen3 and only at the lenient thresholds in GPT-2**, and the earlier negative result should be scoped to the 150-concept dataset and its single-sublayer view rather than treated as the general finding. A direct test of which factor drives the difference would require rerunning the 150-concept dataset at whole-model scope, which has not been done.

### Typicality and frequency correlations (sections 2.4 and 2.5)

*Scope note.* Whole-model scope, 206 words, that is 198 members plus the 8 category labels, frequency on the Zipf scale of the corpus matched to each model, OpenWebText for GPT-2 and FineWeb for Qwen3. A "gated" cell is withheld by the coverage rule. Per-sublayer replications sit in each panel's `sublayers/<rank>_<sublayer>/` folder when `WRITE_SUBLAYER_OUTPUTS` is on, and as `rho_` columns of `sublayer_comparison.csv` otherwise.

**Earlier definition.** Every coefficient of this section is Pearson's $r$ over all words, with scipy's p. The current code computes Spearman's $\rho$, over the 206 words when neither variable is set relative to the category and as the within-category $\rho_W$ otherwise, with a permutation p. On the nopad trees at AP 0.6, Qwen3 / GPT-2, it reads $-0.539$ / $-0.281$ for frequency against expert count, $-0.078$ (p 0.28) / 0.057 (p 0.43) for human typicality against expert count, 0.093 (p 0.20) / 0.059 (p 0.42) for frequency against human typicality, 0.432 / 0.306 and 0.511 / 0.356 for human typicality against Jaccard and overlap, 0.403 / 0.385 and $-0.119$ (p 0.097) / 0.134 (p 0.063) for frequency against Jaccard and overlap, and 0.333 / 0.289 for Jaccard against cosine typicality, every other p being 0.0001. The partial panels under the current definition are listed in *Category in the partial correlations*.

**Main correlations, AP=0.5.**

| Relationship | GPT-2 r, p | Qwen3 r, p |
|---|---|---|
| Frequency vs. Expert Count | -0.245, p=4e-4 | -0.358, p=1e-7 |
| Human Typicality vs. Expert Count | 0.015, p=0.84 (n.s.) | -0.001, p=0.98 (n.s.) |
| Frequency vs. Human Typicality | -0.037, p=0.60 (n.s.) | 0.002, p=0.98 (n.s.) |
| Human Typicality vs. Jaccard | 0.303, p=1e-5 | 0.480, p=8e-13 |
| Human Typicality vs. Overlap | 0.264, p=2e-4 | 0.452, p=2e-11 |
| Frequency vs. Jaccard | 0.262, p=2e-4 | 0.259, p=2e-4 |

Human-Typicality-vs-Jaccard is positive and significant in both models (r = 0.30 to 0.48), indicating that more typical concepts share more experts with their category label, and it holds under the overlap coefficient too (0.26 and 0.45). Frequency-vs-expert-count is negative and moderate (r = -0.25 to -0.36), so the words most frequent in the reference corpus recruit fewer experts. Typicality-vs-expert-count and frequency-vs-typicality are null.

**Frequency-vs-Jaccard is positive.** This panel was reported as null in the earlier sublayer-restricted runs. On whole-model expert sets it is positive and significant in GPT-2 at AP 0.5 to 0.7 (r = 0.262, 0.237, 0.157) and in Qwen3 at AP 0.5 to 0.8 (r = 0.259, 0.240, 0.200, 0.179). The effect is small, about 2 to 7 percent of variance, and it is independent of the typicality result, since frequency and typicality are themselves uncorrelated here (r = -0.04 and 0.00). The honest reading is that more frequent words share somewhat more experts with their category label, an effect the single-sublayer view did not have the resolution to detect.

The section 2.5 partial correlations confirm it. Controlling for human typicality, frequency against Jaccard is 0.287 in GPT-2 and 0.294 in Qwen3 at AP 0.5, and adding category as indicator columns, an estimator **not generated by the current code**, raises it to 0.334 and 0.340. Both decline with the threshold like the raw panel, to 0.167 and 0.161 in GPT-2 at AP 0.7 and to 0.190 and 0.120 in Qwen3 at AP 0.8, the last no longer significant (p = 0.09).

**Concept expert count vs category alignment.** Using the raw expert-set sizes stored by section 2.1 alongside each Jaccard value:

| Relationship (concept's own expert set size vs alignment) | GPT-2 AP0.5 | GPT-2 AP0.6 | Qwen3 AP0.5 | Qwen3 AP0.6 |
|---|---|---|---|---|
| concept expert count vs Jaccard | -0.269, p=1.3e-4 | -0.322, p=3.7e-6 | -0.364, p=1.4e-7 | -0.396, p=8.1e-9 |
| concept expert count vs Overlap coefficient | 0.167, p=0.02 | 0.073, p=0.30 (n.s.) | 0.098, p=0.17 (n.s.) | 0.035, p=0.63 (n.s.) |

Concept expert count and Jaccard are negatively correlated in both models (r = -0.27 to -0.40, p < 1e-3), so a larger expert set is associated with lower Jaccard.

This inverse relationship is a property of the Jaccard index rather than a semantic effect. Jaccard is $J = |A \cap B| / |A \cup B|$ with $A$ the concept's expert set and $B$ the category label's, and here the category label is the smaller and roughly fixed set (labels hold fewer experts than concepts). As the concept set $A$ grows, the union in the denominator grows with it while the intersection stays capped by the small label set $B$, so Jaccard falls by dilution. The overlap coefficient $|A \cap B| / \min(|A|, |B|)$, which normalizes the set-size disparity, shows at most a weak relationship with concept count (r = 0.035 to 0.167, significant only for GPT-2 at AP 0.5), confirming the effect is arithmetic. The diagnostic figure `count_vs_jaccard_overlap.png` (a one-off drawn on an earlier run, **not generated by the current code** and no longer on disk) showed the downward Jaccard trend in the left column flattening under the overlap coefficient in the right column, for both models.

**Typicality-alignment link and the size effect.** The Human-Typicality-vs-Jaccard result is independent of the Jaccard size effect. The partial correlation controlling for frequency is essentially unchanged (see the table below), and the relationship holds under the overlap coefficient (Qwen3 typicality-vs-overlap r=0.452 against typicality-vs-Jaccard r=0.480 at AP=0.5). The typicality-alignment association is therefore size-independent.

#### Across AP thresholds

Frequency against expert count and against Jaccard, both models:

| AP | GPT-2 Freq-ExpCount | Qwen3 Freq-ExpCount | GPT-2 Freq-Jaccard | Qwen3 Freq-Jaccard |
|---|---|---|---|---|
| 0.5 | -0.245 (4e-4) | -0.358 (1e-7) | 0.262 (2e-4) | 0.259 (2e-4) |
| 0.6 | -0.288 (3e-5) | -0.376 (3e-8) | 0.237 (8e-4) | 0.240 (7e-4) |
| 0.7 | -0.321 (3e-6) | -0.380 (2e-8) | 0.157 (3e-2) | 0.200 (5e-3) |
| 0.8 | -0.321 (7e-6) | -0.376 (3e-8) | gated, 35% coverage | 0.179 (1e-2) |
| 0.9 | gated, 56% coverage | -0.222 (2e-3) | no pair | gated, 60% coverage |

Frequency-vs-expert-count is negative in both models at every reported threshold, strongest near AP 0.7 at -0.32 and -0.38 and weakening at AP 0.9 where only the highest-count words survive. Frequency-vs-Jaccard, discussed above, is positive and significant across the mid range in both models. Frequency-vs-typicality stays at -0.037 (GPT-2) and 0.002 (Qwen3) from AP 0.5 to 0.7, since neither variable depends on the expert data and the threshold only changes which concepts survive the join.

The gated cells are the coverage rule working as intended: GPT-2 keeps a concept-to-label value for only 70 of 198 members at AP 0.8 (35%), Qwen3 for 118 at AP 0.9 (60%), and GPT-2's expert-count panels fall to 115 of 206 words at AP 0.9 (56%), all below the 75% floor, so those correlations are withheld rather than computed on a survivor-biased subset.

The typicality-alignment panels, both models, with the partial controlling frequency and, in the third column of each model, frequency and category. The category columns enter category as indicator columns, an estimator **not generated by the current code**, which takes the within-category partial instead:

| AP | GPT-2 Typ-Jaccard | GPT-2 partial (freq) | GPT-2 partial (freq + category) | GPT-2 Jaccard-CosineTyp | Qwen3 Typ-Jaccard | Qwen3 partial (freq) | Qwen3 partial (freq + category) | Qwen3 Jaccard-CosineTyp |
|---|---|---|---|---|---|---|---|---|
| 0.5 | 0.303 (1e-5) | 0.324 (3e-6) | 0.305 (1e-5) | 0.631 (2e-23) | 0.480 (8e-13) | 0.497 (1e-13) | 0.458 (1e-11) | 0.586 (1e-19) |
| 0.6 | 0.257 (3e-4) | 0.273 (1e-4) | 0.299 (2e-5) | 0.545 (1e-16) | 0.402 (5e-9) | 0.413 (1e-9) | 0.415 (1e-9) | 0.627 (5e-23) |
| 0.7 | 0.193 (6e-3) | 0.201 (4e-3) | 0.212 (3e-3) | 0.479 (9e-13) | 0.315 (6e-6) | 0.321 (4e-6) | 0.397 (7e-9) | 0.627 (5e-23) |
| 0.8 | gated (35%) | gated (35%) | gated (35%) | gated (35%) | 0.346 (6e-7) | 0.351 (4e-7) | 0.395 (9e-9) | 0.381 (3e-8) |
| 0.9 | no pair | no pair | no pair | no pair | gated (60%) | gated (60%) | gated (60%) | gated (60%) |

Typicality-vs-Jaccard is significant across AP 0.5 to 0.8 in Qwen3 and AP 0.5 to 0.7 in GPT-2, the remaining cells being withheld by the coverage rule rather than non-significant. The partial correlation controlling for frequency slightly *exceeds* the raw value at every threshold in both models, so the modest positive frequency-alignment link is a mild suppressor here rather than the driver of the typicality effect. Adding category as a control moves the partial by at most 0.08, upward from AP 0.6 in both models, so the association does not come from differences between categories, which the within-category partial of the current code confirms (0.525 / 0.347 on the nopad trees at AP 0.6). Qwen3 shows the stronger and more stable effect.

The Jaccard-vs-Cosine-Typicality panel is high in both models: GPT-2 falls from 0.631 to 0.479 across AP 0.5 to 0.7, while Qwen3 stays between 0.59 and 0.63 through AP 0.7 before dropping to 0.381 at AP 0.8. Model-derived centroid typicality therefore tracks category alignment across the usable threshold range, not only at the most lenient cut.

**Overlap panels.** Human-Typicality-vs-Overlap tracks typicality-vs-Jaccard closely in both models (GPT-2 0.264 against 0.303 at AP 0.5, Qwen3 0.452 against 0.480), consistent with the typicality-alignment link being independent of Jaccard's size sensitivity.

## Conclusions

- Expert-set overlap predicts within-category human similarity (mean Spearman 0.53 in Qwen3 and 0.36 in GPT-2 at AP 0.5, $\rho_W$ 0.527 / 0.351 on the nopad trees at AP 0.6), but the TF-IDF similarity of the probing sentences alone does better (0.64), and with the text partialled out about 0.10 to 0.15 of the agreement remains (0.186 / 0.111), concentrated in professions and vehicles.
- Human Typicality is positively associated with category alignment in both models (typicality-vs-Jaccard r = 0.30 GPT-2 and 0.48 Qwen3 at AP=0.5, within-category $\rho_W$ 0.432 / 0.306 on the nopad trees at AP 0.6), significant across the lenient-to-moderate thresholds, and this association is independent of frequency (the partial correlation slightly exceeds the raw value), of category (it holds within categories, 0.525 / 0.347 given frequency) and of Jaccard's set-size sensitivity (matched under the overlap coefficient).
- Frequency has a moderate negative association with expert count (r = -0.22 to -0.38, strongest near AP 0.7, $\rho$ $-0.539$ / $-0.281$ on the nopad trees at AP 0.6) and, on whole-model expert sets, a modest *positive* association with category alignment (r = 0.16 to 0.26, within-category $\rho_W$ 0.403 / 0.385).
- Concept expert count is negatively associated with Jaccard alignment (r = -0.27 to -0.40), but this is an arithmetic property of the Jaccard index for a fixed smaller comparison set and largely vanishes under the overlap coefficient, so it does not reflect a size-dependent tendency in category alignment.
- The model-derived Cosine Typicality tracks Jaccard alignment across the usable threshold range in both models (GPT-2 0.63 to 0.48 over AP 0.5 to 0.7, Qwen3 0.59 to 0.63 through AP 0.7), rather than only at the most lenient cut, although less strongly within categories ($\rho_W$ 0.333 / 0.289 on the nopad trees at AP 0.6).
- A concept and its own category label agree on depth only modestly (mean $z$ +0.17 to +0.58 on the block axis), while members of one category agree with each other more clearly (layer-profile ROC-AUC about 0.73 in Qwen3 and 0.60 in GPT-2).
- The Jaccard index and layer-profile agreement are only weakly related over all word pairs (Spearman 0.31 to 0.40 at AP=0.5 falling to 0.09 to 0.17 at AP=0.9), so which neurons two words share and how they distribute those neurons over depth are largely independent descriptions. The layer-profile reading is therefore a genuine addition to the pairwise feature set rather than a restatement of the Jaccard index, and the two diverge most exactly where section 2.2 shows the Jaccard index losing its category signal.
