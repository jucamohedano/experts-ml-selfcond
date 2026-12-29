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

Each section writes one `sublayer_comparison.csv` and `.png` in its folder, one row per scope. Section 2.1 reports the pair count, the mean and median Jaccard and overlap, the mean layer-profile agreement and its $z$, and the within-category $\rho_W$ of Jaccard against layer profile. Section 2.2 reports the mean within-category and across-category Jaccard, their difference, the category-alignment ROC-AUC of the Jaccard matrix and of the default metric's agreement and $z$ matrices, and the $\rho$ of both all-pairs panels. Section 2.3 reports the pair-weighted mean $\rho_W$ of the Spearman agreement with the human ratings, for the Jaccard index, the default layer profile and the probing text, and of the Jaccard agreement with the text partialled out. Section 2.4 reports the within-category $\rho_W$ of cosine against human typicality with its p and concept count, the $\rho_W$ of human typicality against Jaccard and of Jaccard against cosine typicality, and the three rows of its partial figure. Section 2.5 reports the $\rho$ of the model's corpus frequency against expert count, its $\rho_W$ against Jaccard, overlap and human typicality, and the three rows of its partial figure. Every key reads `rho_<panel>`. The ROC-AUC columns are the density-robust ones, since they contrast pairs within a scope, and they are computed over level-2 concepts only, since category-label words have no same-category peers. With `WRITE_SUBLAYER_OUTPUTS` off, a sublayer scope computes only the default profile metric and skips the pair-level Mantel tests of sections 2.2 and 2.3, since the comparison rows report no p.

**The layer axis of the layer-profile measures.** Layer-profile agreement is measured on the BLOCK-AGGREGATED axis, sublayers summed within each transformer block, giving 28 bins on Qwen3 and 12 on GPT-2 in place of the flat 196 and 48. A bin is then a transformer block and nothing else, so $S$ and $z$ read as agreement in depth allocation, whereas on the flat axis a bin is a block crossed with a sublayer, since `build_layer_mapping_from_layers` numbers layers as `block * n_sublayers + sublayer_position + 1` and indices 1 to 7 are all block 0 on Qwen3, so the same quantity confounded allocating deep with allocating to a particular projection type. The block axis is also the less noisy estimator, since the plug-in entropy bias of about $(K-1)/(2 n \ln 2)$ bits falls sevenfold from $K = 196$ to $K = 28$ and, scaling as $1/n$, falls hardest on the small expert sets the $z$ column exists to protect against. Two things this change does NOT do. The Jensen-Shannon divergence sums over bins independently and never touches bin adjacency, so it is permutation invariant and neither axis measures depth in an ordered sense. What changes is what a bin MEANS and how noisily it is estimated, nothing about ordering. And every `sublayers/` scope is numerically unchanged, because aggregating a single-sublayer frame is an identity relabel, such a frame already holding exactly one layer per block. The set-based measures are untouched, since the Jaccard index reads neuron identity and never sees the layer axis as anything but part of a unit's key. The columns of `category_concept_similarity_metrics.csv` keep their existing names, `layer_profile_similarity_pct`, `layer_profile_jsd_bits` and `layer_profile_z`, since renaming this module's reporting surface was out of scope for the change.

#### Correlation panels and the coverage rule

Sections 2.1, 2.2, 2.4 and 2.5 carry correlation panels, and module 1's section 1.2 carries one more, all drawn through `core/correlation_reporting.py`. `regression_row` applies the coverage rule below and computes Spearman's $\rho$ with its two-sided permutation p through `spearman_test`, over all concepts or within categories and partial on any controls, `run_regression_panel` draws a single panel with its CSV, and `run_regression_grid` draws one row of panels sharing an x variable, each panel a `Panel` that names its summary row, its CSV columns, its title, its y variable, its ranks and its controls, and each dropping only its own missing rows. Every panel draws what its test compares, the raw values, the deviations from the category means or, for a partial coefficient, the standardised rank residuals, with their least-squares line and no band, titled with what it plots and with the coefficient, $p$ and $n$ on a grey line under the title, as the README's *Correlations and permutation tests* defines under *Display*.

**Mathematical formulation.** Every panel tests one variable pair $(x, y)$ for a monotone association, with the coefficient and the two-sided permutation p defined in the README's *Correlations and permutation tests*, over the $n$ complete observations of the panel (rows with a missing value in either variable are dropped per panel). A panel whose two variables are properties of the concept alone, expert count and corpus frequency, reports the pooled $\rho$ over all concepts, its p from reassigning $x$ over them. A panel with a category-relative variable, human typicality, the Jaccard index, overlap or layer-profile agreement with the category label, or cosine typicality, reports the within-category

$$\rho_W = \sum_{k} \frac{n_k}{N}\,\rho_k,$$

with $\rho_k$ the coefficient over the $n_k$ members of category $k$ holding both values and $N = \sum_k n_k$, its p from reassigning $x$ among the members of each category. A category with fewer than three members holding both values, plus one per control, is left out. The two all-pairs rows of section 2.2 take a Mantel p instead (see there).

The variables of these panels are counts, percentages capped by the sizes of two sets and averages of ratings, and their relations rise and then flatten rather than follow a line. $\rho$ reads only the order, so it is unchanged by any monotone rescaling, such as a logarithm of the expert count, and a few large values cannot steer it. Pooled over categories such a correlation mixes the association inside each category with differences between categories, which the variable was not built to compare. Each panel draws the values in their own units, as deviations from the category mean for $\rho_W$, so the axes keep the scale and the distribution of the data, except a partial panel, which draws the standardised rank residuals its coefficient correlates, and the rank scores whose least-squares slope is the reported coefficient stay in the panel's CSV.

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

Example (head, first 8 columns, of `AP_0.6/2_similarities/2.1_category_concept_similarities/category_concept_similarity_metrics.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| concept | category | hierarchy | jaccard_pct | overlap_pct | shared_expert_units | concept_expert_units | category_expert_units |
|---|---|---|---|---|---|---|---|
| bed | furniture | furniture -> bed | 4.4361 | 9.0076 | 118 | 1468 | 1310 |
| bench | furniture | furniture -> bench | 2.1322 | 4.5802 | 60 | 1564 | 1310 |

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

These are the reasons Jensen-Shannon is the **default**, and they are not only arguments. The alternatives named here are computed alongside it, so the claims about Pearson and Spearman can be read off `profile_metric_comparison.csv` rather than taken on trust, and the Results below report that both do behave as predicted.

**The size control.** $\mathrm{JSD}$ on normalized profiles is scale-invariant algebraically, since multiplying every count of a word by a constant leaves $p_c$ unchanged. What survives is estimation bias: $p_c$ is a multinomial estimate from $n_c$ draws, and plug-in entropy is biased low by approximately $(K-1)/(2 n \ln 2)$ bits, so a word with few experts yields a spuriously spiky profile and an inflated divergence. This cannot be normalized away, because it is a property of the sample rather than of the quantity estimated.

The control is a count-matched null built from **other real pairs**. Each pair is placed at the coordinate $(\log \min(n_c, n_k),\ \log \max(n_c, n_k))$, which is symmetric in the pair by construction, and compared against the $k$ nearest other pairs in that space, itself excluded. Writing $\mathcal{N}(c,k)$ for that reference set, $\mu_{\mathcal{N}}$ and $\sigma_{\mathcal{N}}$ for the mean and standard deviation of $S$ over it, the reported control is the standardized excess

$$z(c, k) = \frac{S(c,k) - \mu_{\mathcal{N}(c,k)}}{\sigma_{\mathcal{N}(c,k)}}.$$

A positive $z$ means the two words agree in layer allocation more than two arbitrary words of those expert counts do, and a negative $z$ means less.

The choice of reference set matters more than the arithmetic. A null that instead draws both profiles from the pooled global layer profile, at the pair's own expert counts, was tried first and rejected: it models words with no word-specific layer structure whatsoever, and since real words plainly do have idiosyncratic profiles, every real pair scored far below it and no pair reached the baseline. That null is **not generated by the current code**. That is a true statement about the model, layer allocation is strongly word-specific, but it is a global one, and it left the sign of $z$ carrying no information about the individual pair. The question the metric is asked is whether *these two words* agree more than *two arbitrary words* of these sizes, so the comparison set has to be arbitrary words.

This is why $z$, not $S$, is the reading to trust. On synthetic data where every word is drawn from one shared global profile, so that no pair has any true agreement, raw $S$ still correlates with the pair's smaller expert count at Spearman 0.965, that is, it is almost purely a size readout, while $z$ cuts that dependence to 0.04 at the full 205-word population.

One caveat belongs with that 0.04. The residual is measured over the WHOLE pair population, which is the population the null is defined on, and it does not carry over to the concept-to-parent slice this module reports. On that slice of 198 pairs $z$ still correlates with the concept's own expert count, at $\rho$ $-0.02$ and $+0.19$ at AP 0.5 and $+0.24$ and $+0.15$ at AP 0.6 (GPT-2 and Qwen3). The cause is structural rather than a defect of the axis or of the arithmetic. A concept-to-label pair is systematically asymmetric, since a category label holds a smaller expert set than most of the members, between the 1st and the 84th percentile of the 206 words on GPT-2 at AP 0.5 and at or below the 62nd on Qwen3, and the pair's count neighbourhood is drawn from that same asymmetric family, so the null has little left to subtract. The consequence for this module is narrow but real, the $z$ column of `category_concept_similarity_metrics.csv` should not be described as size-free on the concept-to-parent population, and the weak positive $z$ reported in the Results below is a statement about depth agreement measured with a column that retains some size information.

The reference set is drawn by $k$ nearest neighbours rather than from a fixed grid over the count space, because the count distribution is skewed enough that a grid would leave its sparse corners with too few pairs to estimate $\sigma_{\mathcal{N}}$ from. Its size scales with the pool, $k = \operatorname{clip}(0.01\,m,\ 40,\ 300)$ for $m$ available pairs, so the neighbourhood stays local rather than absorbing the count gradient as the pool shrinks.

Because $z$ is defined relative to the pairs actually present, it is a **within-run ranking**. Its mean over all pairs is near zero by construction, so it answers which pairs agree more than comparable pairs, not whether words agree on depth in absolute terms, and comparisons of $z$ across AP thresholds or across scopes are comparisons of relative structure rather than of level.

Words holding fewer than 2 experts have no usable profile, so all three quantities are left empty for them, rather than set to zero as the Jaccard index is for an empty set. Zero is a true statement for a set metric, the word shares no experts, but it would be a false one here, asserting a maximally different layer distribution about a word that has no layer distribution at all. When fewer than 80 usable pairs survive in total, $z$ is left empty throughout, since a count-matched reference set cannot be formed from so few.

**Generated data structures.** Two columns per registered metric added to `category_concept_similarity_metrics.csv` (see the profile metric registry for the list), plus the metric-independent `layer_profile_jsd_bits`, and two bar charts per metric sharing the layout and category colors of the set-metric bar charts above:

- `layer_profile_<metric>_hierarchy.png`, `layer_profile_<metric>` ($S(c,k)$, y-axis) against `hierarchy` (x-axis), the direct counterpart of `jaccard_hierarchy.png`.
- `layer_profile_<metric>_z_hierarchy.png`, `layer_profile_<metric>_z` ($z(c,k)$, y-axis) against `hierarchy` (x-axis), with a dashed reference line at $z = 0$ marking the count-matched null.

The default metric additionally keeps its original column names, `layer_profile_similarity_pct` and `layer_profile_z`, holding the same values as `layer_profile_js_distance` and `layer_profile_js_distance_z`. The panels of sections 2.1 and 2.4 read the original names.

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

Example (head, first 6 columns, of `AP_0.6/2_similarities/2.2_pairwise_similarities/jaccard_matrix.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| (index) | furniture | bed | bench | bookcase | cabinet |
|---|---|---|---|---|---|
| furniture | 100.00 | 4.44 | 2.13 | 4.56 | 10.25 |
| bed | 4.44 | 100.00 | 2.40 | 1.98 | 3.32 |
| bench | 2.13 | 2.40 | 100.00 | 2.17 | 2.61 |
| bookcase | 4.56 | 1.98 | 2.17 | 100.00 | 11.85 |
| cabinet | 10.25 | 3.32 | 2.61 | 11.85 | 100.00 |

##### overlap_matrix.csv

The matrix $O$: same shape and indexing as `jaccard_matrix.csv`, entries are overlap-coefficient percentages $O_{cd}$.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | float | $O_{cd}$ | Overlap coefficient percentage between the row concept and this column concept. |

Example (head, first 6 columns, of `AP_0.6/2_similarities/2.2_pairwise_similarities/overlap_matrix.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| (index) | furniture | bed | bench | bookcase | cabinet |
|---|---|---|---|---|---|
| furniture | 100.00 | 9.01 | 4.58 | 23.59 | 25.80 |
| bed | 9.01 | 100.00 | 4.84 | 9.60 | 8.31 |
| bench | 4.58 | 4.84 | 100.00 | 9.97 | 6.33 |
| bookcase | 23.59 | 9.60 | 9.97 | 100.00 | 36.91 |
| cabinet | 25.80 | 8.31 | 6.33 | 36.91 | 100.00 |

##### shared_expert_counts_matrix.csv

The intersection (Gram) matrix $I$ itself, saved as integers: the raw shared-expert counts behind both percentage matrices, with the diagonal holding each concept's own expert-set size $I_{cc} = n_c$. It is the scale reference for the percentages (the same caveat as module 1's allocation profiles and section 2.1): a given Jaccard percentage backed by hundreds of shared experts is a far more stable measurement than the same percentage backed by a handful, so any cell of $J$ or $O$ can be traced back to the integers that produced it.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| (index) | string | $c$ | Concept label for the row. |
| `<concept>` (one column per concept) | int | $I_{cd} = \|E_c \cap E_d\|$ | Raw number of shared (layer, unit) experts, with the diagonal holding the own set size $n_c$. |

Example (head, first 6 columns, of `AP_0.6/2_similarities/2.2_pairwise_similarities/shared_expert_counts_matrix.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| (index) | furniture | bed | bench | bookcase | cabinet |
|---|---|---|---|---|---|
| furniture | 1310 | 118 | 60 | 309 | 338 |
| bed | 118 | 1468 | 71 | 141 | 122 |
| bench | 60 | 71 | 1564 | 156 | 99 |
| bookcase | 309 | 141 | 156 | 5782 | 859 |
| cabinet | 338 | 122 | 99 | 859 | 2327 |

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

Every layer-profile artifact carries its metric in the name, the default included, so the folder reads as one family rather than as a privileged file plus six additions.

These matrices are the intended source for any downstream model consuming pairwise expert features, since together with `jaccard_matrix.csv` they cover both readings of pairwise agreement, shared identity and shared depth allocation, over the same concept ordering.

A note on coverage. Words holding fewer than 2 experts have no usable layer profile and are empty throughout both matrices. When the cross-scope summary reduces a matrix to its category-alignment ROC-AUC, such words are dropped as whole concepts rather than as scattered pairs, because the alignment statistic derives its same-category mask from the concept list and permutes labels across concepts, both of which require the pair pool to remain a complete triangle over one consistent concept set.

#### Category alignment of every matrix

**Mathematical formulation.** For a pair matrix $X$, the Jaccard matrix or one metric's agreement or $z$ matrix, over the members of the eight categories, let $s_{cd} = 1$ when $c$ and $d$ belong to one category and $0$ otherwise. The section reports the mean of $X_{cd}$ over the same-category pairs and over the other pairs, their difference, and the ROC-AUC

$$\mathrm{AUC} = P\big(X_{cd} > X_{c'd'}\big) + \tfrac{1}{2}\,P\big(X_{cd} = X_{c'd'}\big), \qquad s_{cd} = 1,\ s_{c'd'} = 0,$$

the probability that a same-category pair is more similar than a pair from two categories, ties counting half. The AUC is an affine function of Spearman's $\rho(s, X)$ over the same pairs, so it is tested by the two-sided Mantel test of that $\rho$ (the matrix modality of the README's *Correlations and permutation tests*), which reassigns the member labels of $X$, rows and columns together, 9,999 times from a generator of its own per matrix. Words with missing pairs are dropped whole first, as in every Mantel test. `shared_expert_set_measures.category_alignment_metrics` computes it for this section and for module 1's section 1.3. A constant matrix has AUC 0.5 and no p, NaN, since $\rho$ is undefined there, the rule module 4 follows.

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

At twenty thousand points a scatter plot is a solid block of ink, so both PNGs use the density treatment module 4 established for the same problem: a log-scaled **hexbin** split into same-category and different-category panels, each carrying a binned median and a LOWESS smooth, which show the often saturating trend that $\rho$ summarises.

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

with the $+1$ in both places making the test exact rather than anticonservative and flooring the attainable value at $1/(B+1) = 0.0001$. The test of $\rho_W$ relabels the members of every category at once, each category within itself, a stratified Mantel test, so the combined row has a p of its own. When either vector is constant, as at strict thresholds on thin sublayers where every rated pair of a category has Jaccard 0, $\rho_k$ is undefined and the row carries NaN for both $\rho_k$ and $\hat p_k$ (see `fixes.md`). Measured on Qwen3 at AP 0.6 for the layer profile, the parametric Spearman p calls 3 of the 8 categories significant and this test calls 2, with furniture at parametric $p = 0.0097$ against Mantel $p = 0.085$. The parametric p is therefore not reported anywhere.

**Which pairs enter.** A rated pair is dropped for three reasons, all of which appear only at strict thresholds. Either concept can be missing from the concept list, the matrix cell can be NaN, which happens for the layer-profile matrices when a word holds fewer than 2 experts and so has no usable profile, or a word can hold **no experts at all**. The third case needs explicit handling because it does not produce a NaN: `expert_set_overlap_matrices` defines the Jaccard index as 0 when the union is empty, deliberately, so that an empty-set concept does not fill the heatmap with NaNs. Read as data, though, that 0 asserts that two expert sets share nothing when one of them does not exist, and feeding it to the correlation scores a missing measurement as maximal dissimilarity. Those pairs are therefore excluded by name.

Consequently $n$ is metric-dependent at the strictest threshold. On GPT-2 at AP 0.9, where 11 of the 198 members retain no experts and more hold exactly one, the Jaccard vectors keep 2,145 of the 2,418 rated pairs while the layer-profile vectors keep 1,742. Excluding the empty-set pairs moves the per-category $\rho$ there by at most 0.029 (in fruit, where 153 of the 210 rated pairs remain) and leaves every lower threshold untouched. Qwen3 keeps all 2,418 pairs at every threshold.

The genuine zeros are kept, since two words that both hold experts and share none is a real measurement. They do dominate at AP 0.9, where 1,985 of the 2,145 GPT-2 pairs and 1,351 of the 2,418 Qwen3 pairs are tied at exactly 0, which is the honest explanation for the Jaccard correlation falling there: Spearman has almost no ordering left to read. That is a reason to treat AP 0.9 as past the useful range for this test rather than a reason to prune further.

**Noise ceiling.** Subjects are split into halves, each half averaged per pair, the two pair vectors correlated, and the result Spearman-Brown corrected to the full-sample reliability $R$. Its square root is the largest correlation any model could achieve against ratings this noisy (README, *Noise ceiling*), and every $\rho_k$ is also reported divided by it. The measured ceilings run from 0.914 (birds) to 0.967 (vehicles), the square roots of reliabilities from 0.836 to 0.935. This is also what makes the uneven rater counts harmless: unequal $n$ attenuates a correlation rather than inflating it, so it biases toward missing an effect, and whatever attenuation remains is absorbed into the ceiling.

**One combined figure.** The `WEIGHTED_MEAN` row of each matrix holds $\rho_W$ with the p of the stratified test and the pair-weighted mean noise ceiling, and $\rho_W$ is the value carried into `sublayer_comparison.csv`. It weights each category by its rated pairs, so it equals the slope of the within-category rank scores pooled over all categories, and like the per-category values it lets no difference in mean similarity between categories contribute.

**Which matrices are validated.** The Jaccard index, plus the agreement and the $z$ matrix of every registered profile metric, so the list grows with the registry rather than being written out, and the probing-text baseline described below when the config names its sentences. At the eight metrics active today that is 17 series against the 3 of the single-metric era. The cost is linear in the list, one stratified Mantel test of 9,999 relabellings per series. Narrowing `ACTIVE_PROFILE_METRICS` in `modules/shared_layer_profile_measures.py` narrows this along with everything else.

**Generated data structures.** `human_similarity_validation.csv`, one row per (metric, category) plus the `WEIGHTED_MEAN` row per metric, with columns `metric`, `metric_label`, `category`, `n_pairs`, `rho`, `mantel_p`, `noise_ceiling`, `rho_over_ceiling`, unrounded. The `metric` key of a layer-profile row is the matrix name, such as `layer_profile_wasserstein` or `layer_profile_wasserstein_z`. The column keeps the bare name `rho` because `scripts/tests/check_module2_human_validation.py` reads it.

Two figures.

`similarity_vs_<metric>.png`, one panel per category, drawn for every validated matrix, the Jaccard index and the text baseline in this section's folder and the layer-profile matrices in `layer_profile_measures/similarity_correlation/`. Each panel draws the raw pair values, the model similarity on x, labelled with the matrix, and the mean human rating on y, labelled "Mean similarity rating (1 to 7)", with their least-squares line and no band, like every panel (README, *Display*). A concept sits in every rated pair of its category, so a band from resampling the pairs as independent units would be narrower than the data allow, and the Mantel p carries the uncertainty instead. Each panel's grey lines read `Spearman ρ_k = 0.42` and `p = 0.0001`, the Mantel p of the same test that fills the table, so the two can never disagree, and one legend under the panels names the line. The figure is drawn at print size, see the README's *Thesis figures*. Pairs that share no experts sit at a Jaccard of zero and stack into a vertical column at the left of a panel. The pair-level data of each figure is written beside it as `similarity_vs_<metric>.csv`, with `category`, `concept_a`, `concept_b`, `expert_similarity`, `human_rating`, `expert_rank_z` and `human_rank_z`, the last two the average ranks of the pair values within the category shifted to mean zero and scaled to unit variance, $z(x)$ for the model similarity and $z(y)$ for the human rating. The least-squares slope through two z-scored variables is

$$\hat\beta = \frac{\operatorname{Cov}\big(z(x), z(y)\big)}{\operatorname{Var}\big(z(x)\big)} = \operatorname{corr}\big(z(x), z(y)\big) = \rho,$$

the Pearson correlation of the ranks, which is Spearman's $\rho$, so the CSV reproduces every reported $\rho_k$. `check_module2_human_validation` confirms that every rated pair is present with its raw values, that each slope of the rank z-scores equals the reported $\rho$, and that each panel draws the raw pairs with the line and without a band.

`human_similarity_by_category.png`, grouped bars, one x group per category and one bar per metric. The height is $\rho_k$ divided by that category's noise ceiling, not raw $\rho_k$, so a category whose raters disagreed with each other is not charged for the model's inability to predict their noise. A bar reaching 1.0 would mean the metric agrees with the ratings as well as their noise-free means would. A `*` marks each bar whose Mantel p clears 0.05. The stars are uncorrected across the tests a scope runs, 8 categories by one series per validated matrix, which is the Jaccard index plus an agreement and a $z$ matrix for each registered metric, so 136 tests at the eight metrics active today against 24 when only the default was registered. A single starred category is therefore weaker evidence than the mark suggests, and more so now than before. The `WEIGHTED_MEAN` rows are excluded from this figure.

#### The probing-text baseline

**Research question.** The expert sets are selected from the probing sentences, 400 positive sentences per concept written by the generator model. Two words described with similar sentences can share units because their inputs look alike, and people may judge the same two words similar for the same reason. How much of the agreement between expert sets and human ratings is already in the text?

**Mathematical formulation.** Each concept's positive sentences are joined into one document and turned into a TF-IDF vector (English stop words removed, sublinear term frequency $1 + \log \mathrm{tf}$, only terms occurring in at least two documents, rows normalised to unit length). The text similarity of a pair is the cosine of the two vectors, $T(c, d) = v_c \cdot v_d$. TF-IDF involves no trained model, so whatever it captures lies in the words of the sentences themselves. The matrix enters the human validation like every other matrix, as the metric `text_tfidf`, with its per-category $\rho$, Mantel p and noise ceiling, and `similarity_vs_text_tfidf.png`. Within each category the expert Jaccard is then compared with the human ratings once the text is partialled out, by the partial Spearman correlation

$$\rho_{JH \cdot T} = \frac{\rho_{JH} - \rho_{JT}\,\rho_{TH}}{\sqrt{\big(1 - \rho_{JT}^2\big)\big(1 - \rho_{TH}^2\big)}},$$

the correlation of the ranks of $J$ and $H$ after both are regressed on the ranks of $T$ within the category, so each category has its own slope for the text. A partial near the plain $\rho_{JH}$ means the experts agree with people for reasons the text does not carry, a partial near zero means the agreement is inherited from the sentences. The same pairs enter all three correlations, the rated pairs whose words both hold experts and have a text similarity, so the per-category $n$ equals that of the Jaccard rows. The categories combine into the pair-weighted $\rho_W$ of the partial, and each category and the combination get a two-sided p from the stratified Mantel test, which relabels the members of the Jaccard matrix within each category while the ratings and the text stay in place.

The dataset is named by the config field `probing_sentences_dir`, the same generated set for GPT-2 and Qwen3, and read by `core/probing_sentences.py`. When the dataset carries deleted spans, as the context-only copy does (dataset page, section 9), the spans are cut from the sentences first, so the baseline reads the text the model read. The TF-IDF matrix depends on neither the threshold nor the scope, so it is built once per run. A config without the field, such as `gpt2_150`, skips the baseline.

**Generated data structures.** `human_similarity_text_baseline.csv`, one row per category plus `WEIGHTED_MEAN`, the pair-weighted mean over categories, with `n_pairs`, `rho_text_human`, `rho_jaccard_human`, `rho_jaccard_text`, `partial_rho_jaccard_human_given_text` and its permutation p `partial_p_jaccard_human_given_text`. `human_similarity_text_baseline.png`, grouped bars per category and for the mean, the text against humans, the expert Jaccard against humans, and the same with the text partialled out. The validation table gains the `text_tfidf` rows, and `sublayer_comparison.csv` the columns `human_rho_text_tfidf` and `human_partial_rho_jaccard_given_text`. `check_module2_text_baseline` pins identical documents at cosine 1, documents without a shared term at 0, a missing file at NaN, the partial against the residual computation, and a text equal to the expert matrix leaving no partial.

#### Shared features and sentence embeddings as further controls

**Research question.** The text similarity counts shared words. Two other readings of a pair could explain its overlap of expert units. People may list the same properties for both concepts, and a trained sentence encoder may find their sentences alike in ways that shared words miss. Does the Jaccard index still agree with the human ratings once these are partialled out?

**Two controls, one table.** `meaning_control_table` takes the rated pairs that a control covers and gives, on those pairs alone, the Spearman correlations among the control, the text similarity $s$, the Jaccard index and the ratings, and the partial correlation of the Jaccard index with the ratings given $s$, given the control and given both. Every row is computed per category and as the pair-weighted $\rho_W$, with its Mantel p.

- **Shared features.** `feature_overlap_matrix` is the cosine between the features that people list for two concepts, weighted by mentions per 100 participants (dataset page, section 15). It covers 1,387 of the 2,418 pairs, unevenly: birds 300 of 435, sports 45 of 378. The plain correlations are therefore recomputed on the covered pairs, and a category below 50 pairs is not interpreted alone.
- **Sentence embeddings.** `embedding_similarity_matrix` averages, for each concept, the embeddings that a small public encoder gives to its 400 positive sentences with the concept word cut out, and takes the cosine between concepts. The matrix is built once by `python -m core.sentence_embeddings <model folder>` and stored in `assets/`. Without that file the control is skipped.

**How to read them.** A partial that stays clear of zero means that the control does not account for the agreement. A partial near zero means that the Jaccard index adds nothing the control does not already hold. For the encoder this does not show that the sentences alone explain the overlap, because the encoder brings what it learned from its own training text.

**Results for the features** (v3 trees at AP 0.6, 1,387 pairs, Qwen3-1.7B-Base / GPT-2).

| Correlation, $\rho_W$ | Intact sentences | Masked sentences (GPT-2 on 1,128 pairs) |
|---|---|---|
| Features with the ratings | 0.449 / 0.449 | 0.449 / 0.444 |
| Jaccard index with the features | 0.353 / 0.235 | 0.346 / 0.254 |
| Jaccard index with the features, given $s$ | 0.113 (p 0.015) / 0.097 (p 0.053) | 0.084 (p 0.10) / 0.075 (p 0.18) |
| Jaccard index with the ratings | 0.550 / 0.316 | 0.478 / 0.360 |
| given the features | 0.468 / 0.251 | 0.372 / 0.283 |
| given $s$ | 0.220 / 0.113 | 0.013 (p 0.74) / 0.060 (p 0.14) |
| given both | 0.201 (p 0.0001) / 0.095 (p 0.014) | -0.012 (p 0.76) / 0.046 (p 0.26) |

Concepts that share listed features share more expert units, but the features explain little of the agreement with the ratings, and the text explains most of it. On the intact sentences a small part survives both controls in both models. On the masked sentences nothing survives the text.

**Results for the sentence embeddings** (v3 trees at AP 0.6, all 2,418 pairs, Qwen3-1.7B-Base / GPT-2, encoder `all-MiniLM-L6-v2`, revision 1110a243).

| Correlation, $\rho_W$ | Intact sentences | Masked sentences (GPT-2 on 2,030 pairs) |
|---|---|---|
| Embeddings with the ratings | 0.536 / 0.536 | 0.536 / 0.533 |
| Text similarity $s$ with the ratings | 0.627 / 0.627 | 0.622 / 0.621 |
| Embeddings with $s$ | 0.871 / 0.871 | 0.871 / 0.874 |
| Jaccard index with the embeddings | 0.607 / 0.399 | 0.775 / 0.543 |
| Jaccard index with the embeddings, given $s$ | 0.072 (p 0.033) / 0.084 (p 0.022) | 0.355 / 0.178 |
| Jaccard index with the ratings | 0.538 / 0.342 | 0.481 / 0.385 |
| given the embeddings | 0.322 / 0.180 | 0.116 (p 0.0005) / 0.117 (p 0.0004) |
| given $s$ | 0.217 / 0.140 | 0.020 (p 0.51) / 0.061 (p 0.06) |
| given both | 0.218 / 0.143 | 0.031 (p 0.32) / 0.063 (p 0.05) |

Values without a p have p 0.0001. The embeddings take away nothing beyond the shared words, so the part of the agreement that survives $s$ on the intact sentences also survives both. On the masked sentences nothing clear survives both. The encoder is not a stricter control than $s$ here, since it agrees less with the ratings.

**Generated data structures.** `human_similarity_meaning_controls.csv`, with `control` (the pair set), `x`, `y`, `controls` (what is partialled out), `category`, `n_pairs`, `rho` and `p`. `check_feature_norms` and `check_module2_embedding_control` cover the coverage, the weights, both similarities by hand, the partials, and a common cause that takes a clear correlation to about zero.

#### Member and pair-specific parts of the agreement

**Research question.** Human typicality (section 2.4) is each member's mean rating with the other members of its category, so it is built from the same ratings this section validates against. How much of the agreement between expert sets and human ratings is carried by typicality, a property of single members, and how much by the similarity of particular pairs, which typicality cannot see?

**Mathematical formulation.** Within a category of $m$ members, every pair value $x_{cd}$, here the within-category rank of the Jaccard index, of the mean rating or of the text cosine, splits exactly as

$$x_{cd} = \bar{x} + \alpha_c + \alpha_d + \varepsilon_{cd}, \qquad \alpha_c = \frac{m-1}{m-2}\,\big(\bar{x}_c - \bar{x}\big),$$

where $\bar{x}$ is the mean over the category's pairs and $\bar{x}_c$ the mean over the $m-1$ pairs that contain member $c$. For the ratings $\bar{x}_c$ is the member's typicality (on ranks), for the Jaccard index its centrality, its mean overlap with the other members. The residuals $\varepsilon_{cd}$ sum to zero over the pairs of every member, so the member part $\alpha_c + \alpha_d$ and the pair part $\varepsilon_{cd}$ are orthogonal, and the within-category Spearman correlation of section 2.3 splits exactly into two contributions,

$$\rho_k = \sqrt{V_J V_H}\; r\big(\alpha^J, \alpha^H\big) + \sqrt{(1 - V_J)(1 - V_H)}\; r\big(\varepsilon^J, \varepsilon^H\big),$$

where $V_J$ and $V_H$ are the shares of the variance of the ranked Jaccard index and of the ranked ratings that their member parts carry. The first term is the member part, the agreement that typicality carries, and the second the pair part. The member correlation $r(\alpha^J, \alpha^H)$ is computed over members and the pair correlation $r(\varepsilon^J, \varepsilon^H)$ over pairs, and each is also reported with the text's own member or pair component partialled out. Per category, Spearman correlations relate raw typicality, Jaccard centrality and the Jaccard index between each member and its category label, which shows how closely the label's overlap stands in for centrality. The split needs a complete design, every pair among the category's members present, which the rated data satisfy because a word without experts drops out together with all its pairs. Categories with fewer than four such members are skipped, and a label without experts leaves its typicality columns NaN.

**Generated data structures.** `human_similarity_decomposition.csv`, one row per category plus `WEIGHTED_MEAN`, the mean over categories weighted by pairs for the pair columns and by members for the four member columns, `rho_members`, `rho_members_given_text`, `rho_typicality_centrality` and `rho_centrality_label_jaccard`, with `n_members`, `n_pairs`, `rho`, `member_part` and `pair_part` (which add up to `rho`), `member_share_jaccard`, `member_share_human`, `rho_members`, `rho_pair_specific`, `rho_members_given_text`, `rho_pair_specific_given_text`, `rho_typicality_centrality` and `rho_centrality_label_jaccard`, both Spearman. `human_similarity_decomposition.png`, grouped bars per category and for the mean, the two parts with the total rho as a diamond. Both are written with the text baseline, so only for a config with `probing_sentences_dir`. `check_module2_decomposition` pins the zero residual sums, the orthogonality of the two parts, the parts adding up to rho, the match with the text baseline's rho, and a label column equal to typicality correlating with centrality exactly as typicality does.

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

Example (head of `AP_0.6/2_similarities/2.4_typicality/global_prototype_typicality.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| category | concept | human_typicality | global_cosine_typicality |
|---|---|---|---|
| furniture | bed | 2.3678 | 0.2630 |
| furniture | bench | 2.6606 | 0.2139 |
| furniture | bookcase | 2.1860 | 0.4222 |
| furniture | cabinet | 2.2735 | 0.4171 |
| furniture | chair | 2.6998 | 0.3032 |

#### Per-layer prototype cosine typicality and the most-typical evolution

**Mathematical formulation.** The global prototype averages over the whole network at once, so it cannot say *where* in the network a concept is or isn't prototypical. The per-layer version repeats the construction of the global prototype within each layer $\ell$: the feature space is the set of units the category's members use at that layer, each member gets a binary vector $\mathbf{x}^{(\ell)}_c$ over those units, the layer prototype is the centroid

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

Example (head of `AP_0.6/2_similarities/2.4_typicality/layer_prototype_typicality_by_block.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| category | concept | layer_idx | layer_name | human_typicality | layer_cosine_typicality |
|---|---|---|---|---|---|
| furniture | bed | 1 | 1.B.0 | 2.3678 | 0.2750 |
| furniture | bench | 1 | 1.B.0 | 2.6606 | 0.2260 |
| furniture | bookcase | 1 | 1.B.0 | 2.1860 | 0.4048 |
| furniture | cabinet | 1 | 1.B.0 | 2.2735 | 0.3320 |
| furniture | chair | 1 | 1.B.0 | 2.6998 | 0.2414 |

- `<category>_most_typical_per_layer{suffix}.csv` (per-category folder, e.g. `2.4_typicality/birds/birds_most_typical_per_layer_by_block.csv`): `layer_prototype_typicality{suffix}.csv` filtered to the category, with the row of maximum `layer_cosine_typicality` selected per `layer_idx` (`groupby('layer_idx')['layer_cosine_typicality'].idxmax()`, i.e. $c^{\ast}_{k,\ell}$), renamed and sorted by layer. One row per model layer:

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| layer_idx | int | $\ell$ | Numeric layer index. |
| layer_name | string | $\ell$ (label) | Formatted layer label. |
| most_typical_model_concept | string | $c^{\ast}_{k,\ell}$ | Concept with the highest Cosine Typicality to the layer prototype. |
| cosine_similarity_score | float | $T^{\cos}_{c^{\ast},\ell}$ | Cosine Typicality of that concept to the layer prototype. |
| hardcoded_human_score | float | $t_{c^{\ast}}$ | Human Typicality score of that same concept. |

Example (head of `AP_0.6/2_similarities/2.4_typicality/birds/birds_most_typical_per_layer_by_block.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| layer_idx | layer_name | most_typical_model_concept | cosine_similarity_score | hardcoded_human_score |
|---|---|---|---|---|
| 1 | 1.B.0 | woodpecker | 0.4912 | 3.0467 |
| 2 | 2.B.1 | parakeet | 0.5355 | 3.0138 |
| 3 | 3.B.2 | woodpecker | 0.5637 | 3.0467 |
| 4 | 4.B.3 | woodpecker | 0.5499 | 3.0467 |
| 5 | 5.B.4 | parakeet | 0.5839 | 3.0138 |

- `<category>_most_typical_evolution{suffix}.png`, a **lollipop/stem plot**: x-axis is the model layer (`layer_name`, $\ell$), y-axis is `cosine_similarity_score` ($T^{\cos}_{c^{\ast},\ell}$, "Cosine Typicality (Layer Prototype)"), with each point labeled by `most_typical_model_concept` ($c^{\ast}_{k,\ell}$).

#### Comparison with human typicality

**Mathematical formulation.** The research question is answered by correlating the model-derived and human scores within each category. Over the $n_k$ members of category $k$ with both scores defined,

$$\rho_k = \operatorname{corr}\big(R(t_c),\; R(T^{\cos}_c)\big)_{c \in M_k},$$

the Spearman coefficient on ranks taken within the category, left out when either score is constant there, and over the categories the member-weighted $\rho_W = \sum_k (n_k / N)\,\rho_k$ (README, *Correlations and permutation tests*). Both scores are category-relative, so $\rho_W$ is the statistic, reported in `sublayer_comparison.csv` as `typicality_spearman_rho` with its p `typicality_spearman_p` and its concept count. The p reassigns the human typicality among the members of each category, every category at once, and gives each $\rho_k$ its own p from the same draws. A positive, significant $\rho_k$ means members humans call typical also sit close to the category centroid in expert space. Note that the per-category sample sizes are small ($n_k$ of 20 to 30 on the Richie-HSJ set), so individual $\rho_k$ values carry wide uncertainty.

**Generated data structures.** Two plots per category (no new CSV, both read `global_prototype_typicality.csv`):

- `<category>_typicality_comparison_bar.png`, a vertical grouped **bar chart** of each member's rank within the category under each measure (y-axis, the highest rank the most typical) versus `concept` ($c$, x-axis, ordered by descending $t_c$), with bars colored by `Metric`, either "Human Typicality" ($t_c$) or "Cosine Typicality" ($T^{\cos}_c$), and titled "<Category>, human typicality and cosine typicality". It draws ranks because the two measures are on different scales, human typicality in rating units and cosine typicality from 0 to 1. Visual agreement would show both bar heights declining together left to right.
- `<category>_typicality_correlation_scatter.png`, the raw $t_c$ (x, "Human typicality (mean rating, 1 to 7)") and $T^{\cos}_c$ (y, "Cosine typicality (global prototype)") of the category's members, one point per concept annotated with the concept name, with their least-squares line, a legend naming it, and $\rho_k$, its permutation p and $n_k$ on the grey line under the title. A single category needs no adjustment, so these are the raw values.

#### Human typicality against expert count, Jaccard, overlap and frequency

**Mathematical formulation.** One grouped figure of four panels sharing the x variable, human typicality $t_c$, against expert count $n_c$, Jaccard $J_c$ and overlap $O_c$ with the category label, and the training-exposure frequency $f_c$ of the model being run on the Zipf scale, `frequency_zipf_openwebtext_lemma` for GPT-2 and `frequency_zipf_fineweb_lemma` for Qwen3, chosen by the config's `frequency_corpus` field. Human typicality is category-relative, so every panel reports the within-category $\rho_W$ of the coverage rule above, with its permutation p, and draws both variables as deviations from their category means. The question per panel is whether, inside a category, more typical concepts recruit more experts, share more experts with their category label under either set measure, or are more frequent words. The Jaccard and overlap panels use the categorized concepts as their coverage denominator, the other two the full metadata count.

**Generated data structures.** `human_typicality_correlations.png`, one row of four panels, and `human_typicality_correlations.csv`, one wide table with `concept`, `category`, `human_typicality`, the four y columns and, for both variables of each panel, the rank scores `<column>_rank_z_vs_<y>` and the drawn residuals `<column>_residual_vs_<y>`. Each panel adds a row named `human_typicality_vs_<y>` to this section's `correlation_summary.csv`, with `<y>` one of `expert_count`, `jaccard`, `overlap` and `frequency_<corpus>`, where `<corpus>` is `openwebtext` or `fineweb`.

#### Partial correlations: Jaccard against human typicality within categories

**Mathematical formulation.** If frequency were correlated with both typicality and Jaccard similarity, their correlation could be partly a frequency artifact rather than a direct typicality-alignment association. To isolate the direct component, the partial Spearman coefficient of the README's *Correlations and permutation tests* removes from the rank scores of human typicality $t_c$ and of the Jaccard $J_c$ their least-squares projection on an intercept and the rank score of the frequency $f_c$, the Zipf frequency of the corpus matched to the model, OpenWebText for GPT-2 and FineWeb for Qwen3, and correlates the residuals,

$$\rho_{Jt \cdot f} = \operatorname{corr}\big(e(J), e(t)\big).$$

With one control this equals the closed form $(\rho_{Jt} - \rho_{Jf}\,\rho_{tf}) / \sqrt{(1 - \rho_{Jf}^2)(1 - \rho_{tf}^2)}$. A non-zero $\rho_{Jt \cdot f}$ indicates a typicality-alignment association not attributable to frequency.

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

Example (head, first columns, of `AP_0.6/2_similarities/2.4_typicality/human_typicality_partial_correlations.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| concept | category | human_typicality | jaccard_pct | frequency_zipf_fineweb_lemma | human_typicality_rank_z_within | human_typicality_residual_within |
|---|---|---|---|---|---|---|
| accountant | professions | 2.1110 | 6.4738 | 4.0140 | 0.1857 | 0.0237 |
| actor | professions | 1.7718 | 4.8274 | 4.7565 | -1.5475 | -0.3155 |
| airplane | vehicles | 2.4084 | 4.9859 | 4.0354 | -0.7093 | -0.1932 |

#### Jaccard against cosine typicality

**Mathematical formulation.** This panel reuses the global cosine typicality $T^{\cos}_c$ defined above, the cosine similarity between concept $c$'s binary expert-allocation vector and its category's centroid vector (see *Global prototype cosine typicality*), and asks whether it tracks a concept's set-based category alignment the way human typicality does in the human typicality against Jaccard panel. Both variables are category-relative, so it reports the within-category $\rho_W$ on the pair

$$x = T^{\cos}_c, \qquad y = J_c,$$

over the inner join of section 2.1's similarity table with this section's `global_prototype_typicality.csv` on (`concept`, `category`). It runs after the cosine typicality within this section and its row joins the same `correlation_summary.csv` as the human typicality panels, so the two "typicality vs. Jaccard" rows (human-based and model-based) can be compared directly in one file. Beyond the Jaccard-side missingness already described under the coverage rule, this panel loses a concept whenever the cosine typicality drops its entire category for having fewer than two members with expert data, and it is judged against the same categorized-concepts denominator (the cosine typicality's extra per-category minimum is not itself subtracted from that denominator, so the reported coverage is, if anything, a slight underestimate of the true eligible set, never an overestimate).

**Generated data structures.** One CSV, one PNG, and one appended summary row:

- `jaccard_vs_cosine_typicality.csv`, columns `concept`, `category`, `global_cosine_typicality` ($T^{\cos}_c$), `jaccard_pct` ($J_c$), their within-category rank scores `global_cosine_typicality_rank_z` and `jaccard_pct_rank_z`, and their deviations from the category means `global_cosine_typicality_residual` and `jaccard_pct_residual`, the drawn values.

Example (head of `AP_0.6/2_similarities/2.4_typicality/jaccard_vs_cosine_typicality.csv` in `research_plots_qwen_base_richie_hsj_v3`):

| concept | category | global_cosine_typicality | jaccard_pct | global_cosine_typicality_rank_z | jaccard_pct_rank_z | global_cosine_typicality_residual | jaccard_pct_residual |
|---|---|---|---|---|---|---|---|
| bed | furniture | 0.2630 | 4.4361 | -0.9538 | -0.0867 | -0.0583 | -0.0688 |
| bench | furniture | 0.2139 | 2.1322 | -1.6475 | -0.6070 | -0.1075 | -2.3727 |
| bookcase | furniture | 0.4222 | 4.5555 | 1.4741 | 0.0867 | 0.1008 | 0.0506 |
| cabinet | furniture | 0.4171 | 10.2455 | 1.3007 | 1.4741 | 0.0957 | 5.7406 |
| chair | furniture | 0.3032 | 7.4540 | -0.2601 | 0.9538 | -0.0182 | 2.9491 |

- `jaccard_vs_cosine_typicality.png`, the deviations of `global_cosine_typicality` (x) and `jaccard_pct` (y) from their category means with their least-squares line, and $\rho_W$, its permutation p and $n$ on the grey line under the title.

### 2.5 Frequency correlations

Whether word frequency relates to the expert measures. Written to `2.5_frequency_correlations/`.

**Mathematical formulation.** One grouped figure of four panels, the training-exposure frequency $f_c$ of the model being run on x, `frequency_zipf_openwebtext_lemma` for GPT-2 and `frequency_zipf_fineweb_lemma` for Qwen3, against expert count, Jaccard and overlap with the category label, and human typicality. Frequency and expert count are properties of the concept alone, so that panel reports the pooled $\rho$ over all 206 words, labels included, and draws their raw values, while the other three involve a category-relative variable, report the within-category $\rho_W$ over the members and draw the deviations from the category means. The corpus is the config's `frequency_corpus` field, a key of `FREQUENCY_CORPORA`, and the reasons for each corpus are in the dataset and metadata page, section 6.1. The frequency against human typicality panel reads no expert data, so it is identical in every scope, and it is drawn in every scope's figure so each figure reads as a complete row. It reports the same coefficient as the frequency panel of section 2.4.

**Generated data structures.** `frequency_<corpus>_correlations.png` with its wide table `frequency_<corpus>_correlations.csv`, which holds the rank scores of each panel as `<column>_rank_z_vs_<y>` and the drawn residuals of the three within-category panels as `<column>_residual_vs_<y>`, and one `correlation_summary.csv` row per panel named `frequency_<corpus>_vs_<y>`.

#### Partial correlations: Jaccard against frequency, without and within categories

**Mathematical formulation.** The mirror image of the section 2.4 figure. There the question is whether Jaccard tracks typicality beyond what frequency explains, here it is whether Jaccard tracks frequency beyond what typicality explains. The rank scores of the Jaccard $J_c$ and of the frequency $f_c$ are residualised on the rank score of human typicality $t_c$, and

$$\rho_{Jf \cdot t} = \operatorname{corr}\big(e(J), e(f)\big) = \dfrac{\rho_{Jf} - \rho_{Jt}\, \rho_{ft}}{\sqrt{(1 - \rho_{Jt}^2)(1 - \rho_{ft}^2)}}.$$

The two partials share the three pairwise coefficients but not their numerators, $\rho_{Jt} - \rho_{Jf}\,\rho_{tf}$ against $\rho_{Jf} - \rho_{Jt}\,\rho_{ft}$, so they coincide only when $\rho_{Jt} = \rho_{Jf}$. Read together they apportion the Jaccard signal. If both survive, typicality and frequency each carry their own share. If one vanishes once the other is held fixed, the other accounts for it. The figure shows Jaccard against frequency over all members without control, the uncontrolled reference, and within categories without control and given typicality, with the coverage rule, denominator and permutation p of section 2.4, the frequency being the reassigned variable. No pooled panel involves typicality, which is compared only within a category.

**Generated data structures.** `frequency_<corpus>_partial_correlations.png` and `.csv`, the figure and table of the section 2.4 partials with $t$ and $f$ swapped, written by `plot_frequency_partial_correlations`. The CSV holds `concept`, `category`, `frequency_zipf_<corpus>_lemma`, `jaccard_pct` and `human_typicality`, then the pair `frequency_zipf_<corpus>_lemma_rank_z_<key>` and `jaccard_pct_rank_z_<key>` for each `<key>` of `no_control`, `within` and `within_given_human_typicality`, and the deviations `<column>_residual_within` that the `within` panel draws, the two partial panels drawing their rank residuals. The panels are ordered by increasing $\rho$, and two `correlation_summary.csv` rows carry them, `partial_correlation_jaccard_frequency_no_control` and `partial_correlation_jaccard_frequency_within_given_human_typicality`, while the within-category panel without control is the row `frequency_<corpus>_vs_jaccard` of the grouped figure.

#### Category in the partial correlations

**Mathematical formulation.** Category enters both partial figures through the ranks rather than as a control. The ranks are taken and any control is fitted inside each category, so each category has its own slope, and the per-category coefficients combine with weights proportional to the members, which equals the correlation of the rank scores standardised within each category. Adding one indicator column per category to a regression over all members would instead remove only each category's mean rank and fit one common slope for all eight categories, weighting every category by its spread around its own mean. `check_module2_within_category` and `check_module2_frequency` pin the within-category coefficients against per-category computations and the closed form.

**What it shows.** At AP 0.6, Qwen3 / GPT-2, Jaccard against human typicality reads 0.431 / 0.227 within categories and 0.490 / 0.262 within categories given frequency. Jaccard against frequency reads 0.349 / 0.393 over all members, 0.455 / 0.450 within categories and 0.397 / 0.380 within categories given typicality. Every p is at most 0.0014. Neither association therefore depends on differences between categories, and neither explains the other.

## Results

Every value below comes from `research_plots_gpt2_richie_hsj_v3` and `research_plots_qwen_base_richie_hsj_v3`, at the whole-model scope unless a sublayer is named: 206 words, that is 198 members with both `squash` homonyms and the 8 category labels, layer profiles on the block axis, the 2,418 rated pairs of section 2.3, and the corpus frequency matched to each model. Qwen3 means Qwen3-1.7B-Base, the pre-trained checkpoint, throughout. A correlation is Spearman's $\rho$ with a permutation p, whose floor is 0.0001, and $\rho_W$ is the combination of the within-category correlations. Values printed by a one-off script rather than written by the pipeline name the script.

### Concept-to-label similarity (section 2.1)

#### Across AP thresholds

| Model | AP | n pairs | Jaccard mean / median | Overlap mean / median | % pairs with Jaccard < 10% |
|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | 7.70% / 6.70% | 19.7% / 18.7% | 73% |
| GPT-2 | 0.6 | 198 | 4.63% / 3.65% | 13.4% / 11.6% | 91% |
| GPT-2 | 0.7 | 198 | 2.47% / 1.40% | 7.9% / 4.3% | 97% |
| GPT-2 | 0.8 | 198 | 1.24% / 0.00% | 4.6% / 0.0% | 98% |
| GPT-2 | 0.9 | 187 | 0.08% / 0.00% | 0.2% / 0.0% | 100% |
| Qwen3 | 0.5 | 198 | 7.24% / 6.38% | 21.5% / 20.2% | 78% |
| Qwen3 | 0.6 | 198 | 4.96% / 4.26% | 18.2% / 18.6% | 92% |
| Qwen3 | 0.7 | 198 | 2.84% / 1.94% | 12.0% / 10.0% | 97% |
| Qwen3 | 0.8 | 198 | 1.22% / 0.35% | 5.6% / 3.4% | 97% |
| Qwen3 | 0.9 | 198 | 0.25% / 0.00% | 1.5% / 0.0% | 100% |

A concept's expert set is far from identical to the set of its category label at every threshold. Even at AP 0.5 the median pair shares only 6.7% (GPT-2) or 6.4% (Qwen3) by the Jaccard index, and about three quarters of the pairs sit below 10%. The overlap coefficient, which ignores how much larger one set is, reads higher but still leaves four fifths of the smaller set unshared on average. By AP 0.8 the median pair shares nothing in GPT-2 and 0.35% in Qwen3. Part of the decline is mechanical, since a stricter threshold keeps fewer experts per word and shrinks every intersection. A concept and the word naming its category therefore recruit largely different units, and the relationship that sections 2.2 to 2.4 detect is carried by a modest shared minority of experts rather than by set identity. Whether that minority exceeds chance is the question of section 2.2, which contrasts pairs within and across categories.

Every category label keeps experts at every threshold in both models. GPT-2 loses 11 members at AP 0.9, whose pairs are the ones missing from the table.

#### Layer-profile agreement

The default metric is `js_distance`. $z$ is undefined for a word holding fewer than 2 experts, so at GPT-2 AP 0.9 it covers 106 pairs.

| Model | AP | n | mean Jaccard | mean $S$ | median $S$ | mean $z$ | % of pairs with $z > 0$ |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | 7.70% | 84.0% | 84.9% | +0.33 | 67% |
| GPT-2 | 0.6 | 198 | 4.63% | 78.4% | 79.6% | +0.41 | 72% |
| GPT-2 | 0.7 | 198 | 2.47% | 68.1% | 71.1% | +0.20 | 64% |
| GPT-2 | 0.8 | 198 | 1.24% | 55.0% | 56.5% | +0.38 | 69% |
| GPT-2 | 0.9 | 106 | 0.08% | 40.0% | 40.5% | +0.24 | 58% |
| Qwen3 | 0.5 | 198 | 7.24% | 81.8% | 82.3% | -0.07 | 51% |
| Qwen3 | 0.6 | 198 | 4.96% | 77.6% | 77.8% | +0.23 | 59% |
| Qwen3 | 0.7 | 198 | 2.84% | 71.0% | 71.7% | +0.17 | 58% |
| Qwen3 | 0.8 | 198 | 1.22% | 62.4% | 61.9% | +0.34 | 64% |
| Qwen3 | 0.9 | 198 | 0.25% | 41.7% | 41.8% | +0.01 | 53% |

Raw $S$ looks far more encouraging than the Jaccard index, 77.6% against 4.96% for Qwen3 at AP 0.6, but that comparison is exactly the one the subchapter warns against, since $S$ is measured against a ceiling every pair approaches for reasons that have nothing to do with the pair. The interpretable column is $z$.

In GPT-2 the agreement is modest and positive at every threshold, mean $z$ from $+0.20$ to $+0.41$ with 58 to 72 percent of pairs above zero, so a concept places its experts at depths somewhat closer to those of its category label than two arbitrary words of the same expert counts do. In Qwen3 it is weaker and depends on the threshold, absent at AP 0.5 and 0.9 (mean $z$ $-0.07$ and $+0.01$) and small in between ($+0.17$ to $+0.34$). **The depth profile of a category label is therefore at most slightly closer to its members' than chance**, and in Qwen3 not at every threshold. Members of one category agree with each other more clearly, with a category alignment ROC-AUC of 0.68 in Qwen3 and 0.58 in GPT-2 at AP 0.6 (section 2.2).

#### Metric comparison

`layer_profile_measures/hierarchy/profile_metric_comparison.csv`, AP 0.5, 198 concept-to-parent pairs, GPT-2 / Qwen3:

| Metric | mean $S$ | median $S$ | mean $z$ | % of pairs with $z > 0$ |
|---|---|---|---|---|
| `js_distance` | 84.0 / 81.8 | 84.9 / 82.3 | +0.33 / -0.07 | 67% / 51% |
| `wasserstein` | 92.8 / 94.6 | 93.6 / 95.3 | +0.16 / +0.27 | 63% / 67% |
| `cosine` | 93.3 / 91.3 | 94.6 / 92.4 | +0.29 / -0.06 | 74% / 52% |
| `pearson` | 72.0 / 59.8 | 81.9 / 61.7 | +0.17 / -0.31 | 72% / 41% |
| `spearman` | 69.9 / 65.3 | 82.9 / 67.6 | +0.09 / -0.24 | 69% / 46% |
| `js_divergence` | 97.1 / 96.3 | 97.7 / 96.9 | +0.31 / -0.10 | 72% / 54% |
| `hellinger` | 86.6 / 84.8 | 87.4 / 85.2 | +0.33 / -0.07 | 67% / 51% |
| `profile_jaccard` | 73.6 / 71.2 | 74.7 / 71.2 | +0.32 / -0.11 | 67% / 49% |

The mean $S$ column supports no reading on its own, which is the point of reporting scale separately from orientation. `js_divergence` leads it in both models purely because dropping the square root compresses everything toward the ceiling, a property of the transform rather than of the data.

First, no metric turns this pairing into a strong effect. In GPT-2 every metric gives a positive mean $z$, between $+0.09$ and $+0.33$. In Qwen3 the sign depends on the metric at this threshold, `wasserstein` alone being positive ($+0.27$, 67% of pairs) while the other seven lie between $-0.31$ and $-0.06$. At AP 0.6 `wasserstein` gives the highest mean $z$ in both models, $+0.43$ each. Since it is the one metric that reads how far apart two profiles lie along depth rather than whether they occupy the same blocks, this suggests that a member and its label place their experts in neighbouring blocks more than in identical ones.

Second, the centred measures `pearson` and `spearman` are among the three lowest in GPT-2 and the two lowest in Qwen3, which is what the metric argument of section 2.1 predicted for them, since removing the global density baseline removes much of what a concept and its label share.

Third, `js_distance` and `hellinger` agree within 0.002 on mean $z$ in both models despite being different functions, so registering both buys very little on this target, and the same near-duplication shows up in section 2.2.

#### Jaccard against layer profile, concept to label

Within categories, members sharing more experts with their label also allocate their experts more like it. $\rho_W$ reads 0.60, 0.62, 0.38 and 0.29 in GPT-2 and 0.52, 0.57, 0.47 and 0.30 in Qwen3 at AP 0.5 to 0.8, every p at 0.0001. At AP 0.9 the association is gone in Qwen3 (0.03, p 0.74), where most members share no unit with their label, and the panel is withheld in GPT-2, whose coverage of 54% falls below the 75% floor.

#### Per category, and the core shared by a whole category

Per category at AP 0.5, the median Jaccard index of the members with their label runs from 4.2% (clothing) to 10.9% (vegetables) in Qwen3 and from 4.5% (furniture) to 11.5% (vegetables) in GPT-2. Within a category it follows human typicality clearly in professions ($\rho_k$ 0.74 in Qwen3 and 0.71 in GPT-2), vehicles (0.75 and 0.50) and clothing (0.60 and 0.49), and in Qwen3 also in furniture (0.48) and birds (0.41), all with p below 0.05. It is not significant in fruit in either model (0.30 and $-0.13$), and in vegetables it points the other way ($-0.41$, p 0.070, and $-0.55$, p 0.013). The AP 0.6 appendix figure shows why, the most typical vegetables, cabbage, turnip and artichoke, sharing fewer experts with the word than spinach, tomato and beans. These typical members hold the larger expert sets in this category (typicality against expert count 0.70 in Qwen3 and 0.41 in GPT-2 at AP 0.6, one-off), and a large set caps the Jaccard index with a smaller label set.

ExpertLens's domain statistics, the `MEAN` rows of `category_core_overlap.csv`:

| Model | AP | shared by four members, $\bar\kappa$ | of which also the label's, $\bar\lambda$ | empty cores | random four, $\bar\kappa$ | categories with a core shared by every member |
|---|---|---|---|---|---|---|
| Qwen3 | 0.5 | 0.92% | 62.2% | 0.1% | < 0.001% | 6: birds 103, clothing 44, fruit 82, professions 1, vegetables 120, vehicles 6 |
| Qwen3 | 0.6 | 0.36% | 58.1% | 3.1% | < 0.001% | 3: birds 4, clothing 1, vegetables 2 |
| Qwen3 | 0.7 | 0.08% | 44.2% | 31.2% | < 0.001% | none |
| GPT-2 | 0.5 | 0.60% | 60.4% | 1.9% | < 0.001% | 4: clothing 2, fruit 1, vegetables 5, vehicles 1 |
| GPT-2 | 0.6 | 0.16% | 58.0% | 35.7% | < 0.001% | none |
| GPT-2 | 0.7 | 0.03% | 32.2% | 88.5% | < 0.001% | none |

At AP 0.5 the shared core of Qwen3 lies just below ExpertLens's range (0.97% to 2.24% in their Table 2) and that of GPT-2 at about two thirds of its lower end, while the label's share falls inside their range (57.85% to 70.41%) in both models. Four random members from four other categories share practically nothing, as in their baseline. The core empties out as the threshold tightens, 31% of the Qwen3 draws and 88% of the GPT-2 draws having no shared unit at AP 0.7, so this is a lenient-threshold result. The literal version is sharper. At AP 0.5 in Qwen3 six categories have units that are experts for every single member, and the category word holds most of them, from 71% of the 82 units in fruit to all 103 in birds.

### Pairwise similarity (section 2.2)

At AP 0.6 the same-category effect is strong in relative terms. Within-category pairs average **4.71%** Jaccard against **0.63%** across categories in Qwen3, a factor of **7.5**, and **3.67%** against **0.57%** in GPT-2, a factor of **6.5**. Concepts of one category share disproportionately many specific (layer, unit) experts, whereas a random pair from different categories shares almost none. In absolute terms even the within-category similarity is small.

The ratio also depends on the size of the expert sets. Larger sets overlap more even for unrelated concepts, and since the overlap between categories is close to zero, a small rise in it lowers the ratio markedly. The ratio is therefore read together with the two percentages and the ROC-AUC, and not compared alone across models or runs.

This absolute smallness is the reason the effect is clearer in the tabulated ratio than in the rendered heatmaps. On a 0 to 100 color scale the diagonal, which is 100 by construction, occupies the top of the color range, and nearly every other cell, including the elevated same-category ones, falls in the bottom few percent of the scale and appears near-black. The category-mean matrix below addresses this.

#### Across AP thresholds

| Model | AP | experts | Jaccard within / across | Jaccard ratio |
|---|---|---|---|---|
| GPT-2 | 0.5 | 323,957 | 6.67% / 1.24% | 5.4x |
| GPT-2 | 0.6 | 132,815 | 3.67% / 0.57% | 6.5x |
| GPT-2 | 0.7 | 59,950 | 1.91% / 0.27% | 7.1x |
| GPT-2 | 0.8 | 25,445 | 0.91% / 0.12% | 7.8x |
| GPT-2 | 0.9 | 7,437 | 0.23% / 0.03% | 7.3x |
| Qwen3 | 0.5 | 2,532,053 | 7.67% / 1.36% | 5.6x |
| Qwen3 | 0.6 | 1,052,157 | 4.71% / 0.63% | 7.5x |
| Qwen3 | 0.7 | 483,219 | 2.69% / 0.31% | 8.8x |
| Qwen3 | 0.8 | 214,626 | 1.35% / 0.14% | 9.5x |
| Qwen3 | 0.9 | 71,704 | 0.46% / 0.05% | 9.0x |

The relative contrast grows from about 5.5 to between 7.8 and 9.5 as AP tightens from 0.5 to 0.8, while the absolute similarities shrink toward zero, so the experts that survive a strict threshold are more category-specific. The growth stops at AP 0.9 in both models, where most pairs share nothing. This contrast is the strongest evidence in the analysis suite that the expert space is organized along category lines.

#### Layer-profile agreement

The ratio table is expressed in absolute percentages, with which the layer-profile metric cannot be compared directly, so the matrices are reduced here to the rank-based category alignment ROC-AUC, where 0.5 is chance:

| Model | AP | Jaccard AUC | layer-profile AUC | layer-profile $z$ AUC |
|---|---|---|---|---|
| GPT-2 | 0.5 | 0.945 | 0.583 | 0.572 |
| GPT-2 | 0.6 | 0.905 | 0.576 | 0.569 |
| GPT-2 | 0.7 | 0.808 | 0.574 | 0.571 |
| GPT-2 | 0.8 | 0.661 | 0.563 | 0.564 |
| GPT-2 | 0.9 | 0.523 | 0.546 | 0.539 |
| Qwen3 | 0.5 | 0.965 | 0.701 | 0.679 |
| Qwen3 | 0.6 | 0.960 | 0.680 | 0.671 |
| Qwen3 | 0.7 | 0.937 | 0.662 | 0.657 |
| Qwen3 | 0.8 | 0.858 | 0.645 | 0.641 |
| Qwen3 | 0.9 | 0.660 | 0.618 | 0.616 |

**The Jaccard index is the better category detector at almost every threshold**, 0.960 against 0.680 in Qwen3 and 0.905 against 0.576 in GPT-2 at AP 0.6. Which specific units two concepts share is more diagnostic of category membership than how they distribute their units over depth, and this is the expected result.

The layer profile loses less as the threshold tightens, 0.04 in GPT-2 and 0.08 in Qwen3 from AP 0.5 to 0.9, against 0.42 and 0.31 for the Jaccard index. The two nevertheless change places only in GPT-2 at AP 0.9, where both are close to chance (0.546 against 0.523), and in Qwen3 the Jaccard index stays ahead at every threshold (0.660 against 0.618 at AP 0.9). Depth allocation is thus a stable but weak carrier of category structure, and it does not replace set identity once the expert sets are thin.

#### Metric comparison

`layer_profile_measures/heatmaps/profile_metric_comparison.csv`, AP 0.5, GPT-2 / Qwen3:

| Metric | category AUC | category AUC, $z$ | human $\rho_W$ | human $\rho_W$, $z$ |
|---|---|---|---|---|
| `js_distance` | 0.583 / 0.701 | 0.572 / 0.679 | 0.135 / 0.124 | 0.121 / 0.118 |
| `wasserstein` | 0.569 / 0.622 | 0.561 / 0.609 | 0.136 / 0.077 | 0.128 / 0.073 |
| `cosine` | 0.578 / 0.681 | 0.563 / 0.657 | 0.130 / 0.117 | 0.110 / 0.117 |
| `pearson` | 0.560 / 0.678 | 0.552 / 0.656 | 0.095 / 0.118 | 0.085 / 0.113 |
| `spearman` | 0.548 / 0.675 | 0.556 / 0.647 | 0.068 / 0.116 | 0.087 / 0.104 |
| `js_divergence` | 0.583 / 0.701 | 0.568 / 0.677 | 0.135 / 0.124 | 0.115 / 0.115 |
| `hellinger` | 0.583 / 0.701 | 0.572 / 0.679 | 0.135 / 0.124 | 0.121 / 0.118 |
| `profile_jaccard` | 0.579 / 0.694 | 0.570 / 0.673 | 0.136 / 0.118 | 0.122 / 0.113 |

First, and as a correctness check rather than a finding, `js_distance` and `js_divergence` agree exactly on both raw columns. They must, since one is a monotone transform of the other and both statistics are rank based. Their $z$ columns differ slightly, which is also correct, because the count-matched null is computed on the raw scale and a monotone transform changes the local standard deviation it divides by.

Second, `hellinger` joins them, within 0.0002 on both raw columns, despite being a different function. The divergence family is close to interchangeable on this target, so registering all three buys resolution only for the linear models of module 5.

Third, the spread across the registry is modest, 0.548 to 0.583 in GPT-2 and 0.622 to 0.701 in Qwen3 on category AUC, and every metric sits far below the Jaccard index's 0.945 and 0.965. The conclusion on layer-profile agreement is a property of the layer profile rather than of any particular way of comparing profiles.

Fourth, no metric leads on both questions in both models by a margin worth choosing on. The divergence family leads on category AUC in both models and on human agreement in Qwen3, while in GPT-2 `wasserstein`, `profile_jaccard` and the divergence family tie at 0.135 to 0.136 on human agreement. `wasserstein` is last on both questions in Qwen3, so reading depth order gains nothing there. Every human $\rho_W$ stays at or below 0.14, far below the Jaccard index (section 2.3).

The raw and $z$ columns differ by at most 0.03 on category AUC at this threshold, and by at most 0.02 for `js_distance` at any threshold, so the categorical signal in the layer profile is not an artifact of expert-set size.

**Per sublayer at AP 0.6**, Qwen3:

| Scope | experts | Jaccard AUC | layer-profile AUC | human $\rho_W$, Jaccard (section 2.3) |
|---|---|---|---|---|
| whole model | 1,052,157 | 0.960 | 0.680 | 0.538 |
| mlp.gate_proj | 391,939 | 0.962 | 0.676 | 0.494 |
| mlp.up_proj | 319,227 | 0.955 | 0.646 | 0.560 |
| mlp.down_proj | 106,354 | 0.780 | 0.588 | 0.375 |
| self_attn.o_proj | 75,904 | 0.922 | 0.709 | 0.549 |
| self_attn.q_proj | 66,447 | 0.877 | 0.641 | 0.418 |
| self_attn.v_proj | 53,311 | 0.903 | 0.661 | 0.477 |
| self_attn.k_proj | 38,975 | 0.870 | 0.623 | 0.390 |

On the Jaccard index `mlp.gate_proj` leads and matches the whole model, while on the layer profile the attention output projection `self_attn.o_proj` leads. Both put `mlp.down_proj` last. The layer-profile AUC has a much narrower range, 0.588 to 0.709 against 0.780 to 0.962. Every scope bins on the same 28 blocks, since a sublayer scope holds one layer per block, so resolution does not separate them, and neither does sample size alone, because `self_attn.o_proj` reaches the highest layer-profile AUC with a fifth of the experts of `mlp.gate_proj`. The Jaccard ranking does depend on the expert counts, see section 1.3 of module 1.

#### Jaccard against layer-profile agreement over all word pairs

Over all 21,115 pairs of the 206 words, every p at 0.0001:

| Model | AP | pairs used | $\rho$, $J$ against $S$ | $\rho$, $J$ against $z$ |
|---|---|---|---|---|
| GPT-2 | 0.5 | 21,115 | 0.29 | 0.19 |
| GPT-2 | 0.6 | 21,115 | 0.34 | 0.22 |
| GPT-2 | 0.7 | 21,115 | 0.33 | 0.18 |
| GPT-2 | 0.8 | 21,115 | 0.31 | 0.13 |
| GPT-2 | 0.9 | 14,706 | 0.19 | 0.06 |
| Qwen3 | 0.5 | 21,115 | 0.34 | 0.31 |
| Qwen3 | 0.6 | 21,115 | 0.35 | 0.30 |
| Qwen3 | 0.7 | 21,115 | 0.34 | 0.27 |
| Qwen3 | 0.8 | 21,115 | 0.30 | 0.22 |
| Qwen3 | 0.9 | 21,115 | 0.29 | 0.13 |

The two measures are **positively but weakly related**, sharing about 8 to 12 percent of their rank variance up to AP 0.8 and 4 to 8 percent at AP 0.9. Sharing units and allocating experts to the same depths are therefore largely different things, which is what makes the layer-profile reading worth computing rather than a restatement of the Jaccard index. GPT-2 drops from 21,115 usable pairs to 14,706 at AP 0.9, where 34 words hold fewer than 2 experts, while Qwen3 keeps every pair.

The hexbin panels show why the association is weak. The Jaccard axis is zero-inflated at stricter thresholds, so a dense column of pairs sits at $J = 0$ across most of the range of layer-profile similarity. At AP 0.8 it holds 81% of the GPT-2 pairs and 41% of the Qwen3 pairs, spanning 27 to 74% and 44 to 76% between its 5th and 95th percentiles. Those pairs share no expert at all, which the Jaccard index cannot tell apart and the layer profile separates.

In GPT-2 the association is closer among pairs of one category than across categories, 0.56 against 0.33 at AP 0.6. In Qwen3 the two panels agree, 0.29 and 0.29.

Substituting $z$ for $S$ lowers the correlation at every threshold in both models, by 0.04 to 0.18, so part of the component shared by the two measures is a common dependence on expert-set size.

#### Category-mean matrix

At AP 0.6 the diagonal of `jaccard_category_mean_matrix.csv` runs from 3.13% (furniture) to 6.37% (vegetables) in Qwen3 and from 2.13% (furniture) to 5.46% (sports) in GPT-2, while the median cell off the diagonal is 0.51% and 0.44%. The strongest bridge between categories is fruit and vegetables in both models, 2.73% and 2.03%, followed in Qwen3 by birds and fruit (1.15%) and then by sports and vehicles (0.89%), the link ExpertLens reports through "racing", and in GPT-2 by professions and vehicles (0.92%) and sports and vehicles (0.90%).

### Agreement with human similarity (section 2.3)

Over the 2,418 rated within-category pairs, the two `squash` homonyms joined on their concept keys. A pair drops out when one of its words holds no expert, so 2,145 pairs enter GPT-2 at AP 0.9, and 1,742 for the layer profile. The significant categories are those whose Mantel test clears p < 0.05, and the p of the Jaccard $\rho_W$ is 0.0001 in every row.

| Model | AP | Jaccard, $\rho_W$ | $\rho_W$ over ceiling | significant categories | layer profile, $\rho_W$ | p, layer profile |
|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.376 | 0.40 | 5/8 | 0.135 | 0.0001 |
| GPT-2 | 0.6 | 0.342 | 0.36 | 5/8 | 0.116 | 0.0001 |
| GPT-2 | 0.7 | 0.312 | 0.33 | 5/8 | 0.085 | 0.0024 |
| GPT-2 | 0.8 | 0.291 | 0.31 | 6/8 | 0.061 | 0.0351 |
| GPT-2 | 0.9 | 0.168 | 0.18 | 3/8 | 0.083 | 0.0101 |
| Qwen3 | 0.5 | 0.549 | 0.58 | 8/8 | 0.124 | 0.0001 |
| Qwen3 | 0.6 | 0.538 | 0.57 | 8/8 | 0.130 | 0.0001 |
| Qwen3 | 0.7 | 0.552 | 0.59 | 8/8 | 0.123 | 0.0001 |
| Qwen3 | 0.8 | 0.531 | 0.56 | 8/8 | 0.105 | 0.0002 |
| Qwen3 | 0.9 | 0.411 | 0.44 | 8/8 | 0.112 | 0.0003 |

**Expert-set overlap does predict human similarity judgments.** In Qwen3 $\rho_W$ stays between 0.53 and 0.55 from AP 0.5 to 0.8, which is 56 to 59 percent of the noise ceiling, and every one of the eight categories is individually significant at every threshold. Per category at AP 0.6 it runs from 0.34 for `vegetables` to 0.74 for `vehicles`. In GPT-2 it runs from $-0.08$ for `vegetables` to 0.66 for `professions`, and birds (p 0.87), fruit (0.19) and vegetables (0.52) are not significant. This is a within-category result, so none of it rests on the easy contrast across categories. How much of it the probing text already carries is measured below, and that reading changes its interpretation.

**The agreement resists thresholding better than category alignment does.** In Qwen3 $\rho_W$ changes by 0.02 from AP 0.5 to 0.8 while the Jaccard AUC of section 2.2 falls from 0.965 to 0.859, and at AP 0.9 it is still 0.41. In GPT-2 at AP 0.9 the AUC is close to chance (0.523), while $\rho_W$ is 0.17 and significant. Whatever survives strict filtering continues to carry graded similarity information.

**Layer-profile agreement transfers to human judgments only weakly.** Its $\rho_W$ lies between 0.10 and 0.13 in Qwen3 and between 0.06 and 0.14 in GPT-2, significant at every threshold but far below the Jaccard column, and at AP 0.6 only two categories in Qwen3 and three in GPT-2 are significant on their own. Module 5 finds that it adds nothing to the Jaccard index.

**The two architectures differ by more than a constant.** The agreement of Qwen3 is 1.5 to 1.8 times that of GPT-2 up to AP 0.8 and 2.4 times at AP 0.9. Both models read identical sentences and are compared with identical ratings, so the gap is a property of the models, and it goes the same way as the expert counts, the larger model having more units that clear the AP bar.

#### How much of the agreement the probing text carries

The `WEIGHTED_MEAN` rows of `human_similarity_text_baseline.csv`. The text column changes only at GPT-2 AP 0.9, where the pairs of words without experts drop out.

| Model | AP | text against humans | Jaccard against humans | Jaccard against text | Jaccard against humans, text partialled out | p of the partial |
|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.627 | 0.376 | 0.503 | 0.117 | 0.0001 |
| GPT-2 | 0.6 | 0.627 | 0.342 | 0.417 | 0.140 | 0.0001 |
| GPT-2 | 0.7 | 0.627 | 0.312 | 0.349 | 0.147 | 0.0001 |
| GPT-2 | 0.8 | 0.627 | 0.291 | 0.289 | 0.160 | 0.0001 |
| GPT-2 | 0.9 | 0.617 | 0.168 | 0.203 | 0.058 | 0.0192 |
| Qwen3 | 0.5 | 0.627 | 0.549 | 0.723 | 0.193 | 0.0001 |
| Qwen3 | 0.6 | 0.627 | 0.538 | 0.678 | 0.217 | 0.0001 |
| Qwen3 | 0.7 | 0.627 | 0.552 | 0.634 | 0.276 | 0.0001 |
| Qwen3 | 0.8 | 0.627 | 0.531 | 0.556 | 0.297 | 0.0001 |
| Qwen3 | 0.9 | 0.627 | 0.411 | 0.377 | 0.249 | 0.0001 |

The text alone matches the human ratings better than any expert measure, and the expert Jaccard index follows the text closely, at 0.72 in Qwen3 and 0.50 in GPT-2 at AP 0.5. With the text partialled out, the agreement of the experts with people falls at AP 0.6 from 0.54 to 0.22 in Qwen3 and from 0.34 to 0.14 in GPT-2, so most of the agreement reported above is inherited from the sentences the experts were selected with. The remainder is significant in every row.

Per category at AP 0.6, what remains is largest in professions (0.41 in Qwen3 and 0.43 in GPT-2, both p 0.0001). In Qwen3 vehicles follow (0.40, p 0.0001), then fruit (0.26, p 0.0035), clothing (0.19, p 0.0029) and birds (0.13, p 0.040), while furniture (p 0.062), sports (p 0.14) and vegetables (p 0.81) are not significant. In GPT-2 only furniture joins professions (0.31, p 0.0025). These p relabel the members in the Jaccard matrix while the text stays in place. Permuting the residuals instead, the scheme Legendre (2000) recommends in general, gives a smaller or similar p in every category on these data and adds furniture and sports in Qwen3 and sports and vehicles in GPT-2 (one-off, `temp_docs/partial_test_2026-11-23/`), so the reported test is the stricter of the two here.

The partial grows at stricter thresholds, to 0.30 in Qwen3 and 0.16 in GPT-2 at AP 0.8, because the experts' correlation with the text falls faster than their correlation with people, so the more selective experts are also the less text-like. Every human-alignment statement of this section should be read next to these columns.

#### Member and pair-specific parts

The `WEIGHTED_MEAN` rows of `human_similarity_decomposition.csv`, weighted by pairs, or by members for the two last columns. The two parts add up to $\rho_W$. At AP 0.9 the last column averages only the categories in which some members still share units with the label.

| Model | AP | $\rho_W$ | member part | pair part | member share, Jaccard | member share, ratings | member r | pair r | member r, text out | pair r, text out | typicality against centrality | centrality against label Jaccard |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 0.376 | 0.097 | 0.279 | 0.563 | 0.254 | 0.289 | 0.481 | 0.094 | 0.173 | 0.246 | 0.804 |
| GPT-2 | 0.6 | 0.342 | 0.082 | 0.260 | 0.530 | 0.254 | 0.250 | 0.434 | 0.109 | 0.188 | 0.237 | 0.772 |
| GPT-2 | 0.7 | 0.312 | 0.061 | 0.252 | 0.423 | 0.254 | 0.213 | 0.381 | 0.118 | 0.158 | 0.201 | 0.699 |
| GPT-2 | 0.8 | 0.291 | 0.048 | 0.244 | 0.281 | 0.254 | 0.199 | 0.324 | 0.111 | 0.151 | 0.168 | 0.462 |
| GPT-2 | 0.9 | 0.168 | 0.038 | 0.130 | 0.184 | 0.247 | 0.152 | 0.164 | 0.094 | 0.026 | 0.171 | 0.282 |
| Qwen3 | 0.5 | 0.549 | 0.154 | 0.395 | 0.446 | 0.254 | 0.478 | 0.614 | 0.111 | 0.254 | 0.479 | 0.705 |
| Qwen3 | 0.6 | 0.538 | 0.151 | 0.387 | 0.437 | 0.254 | 0.474 | 0.601 | 0.153 | 0.277 | 0.468 | 0.715 |
| Qwen3 | 0.7 | 0.552 | 0.141 | 0.411 | 0.382 | 0.254 | 0.469 | 0.610 | 0.204 | 0.315 | 0.450 | 0.667 |
| Qwen3 | 0.8 | 0.531 | 0.101 | 0.429 | 0.276 | 0.254 | 0.393 | 0.586 | 0.195 | 0.299 | 0.409 | 0.534 |
| Qwen3 | 0.9 | 0.411 | 0.047 | 0.364 | 0.203 | 0.254 | 0.199 | 0.472 | 0.098 | 0.249 | 0.340 | 0.305 |

**Typicality carries about a quarter of the agreement at most thresholds, and less at strict ones.** From AP 0.5 to 0.8 the member part is 16 to 28 percent of $\rho_W$ in both models, so most of the agreement concerns which members go together rather than which members are typical. Only 25 percent of the variance of the ranked ratings is of the member kind, while about half of the Jaccard variance is member centrality at AP 0.5 and 0.6, a share that falls at strict thresholds as the expert sets shrink. The pair correlation also exceeds the member correlation at every threshold in both models.

**What survives the text is mostly pair-specific.** With the text's own components partialled out, the member correlation falls at AP 0.6 from 0.47 to 0.15 in Qwen3 and from 0.25 to 0.11 in GPT-2, and the pair correlation from 0.60 to 0.28 and from 0.43 to 0.19. The agreement that remains lies more in the similarity of particular pairs than in typicality, except in GPT-2 at AP 0.9.

**The label's overlap stands in for centrality.** Within categories, a member's Jaccard index with its category label correlates at 0.71 in Qwen3 and 0.77 in GPT-2 with its mean Jaccard index with the other members at AP 0.6, so the label's expert set sits near the centre of its members' expert sets. Typicality against the label's Jaccard index (0.43 and 0.23) is therefore mostly a second reading of the member part. With the centrality partialled out it falls to 0.18 (p 0.013) and 0.05 (p 0.46, one-off, `temp_docs/chapter3_v3_values_2026-11-07/typicality_centrality_partial.py`), and across the eight categories $\rho_k$ and the typicality correlation of the category agree at $\rho$ 0.90 in Qwen3 and 0.93 in GPT-2.

**A caution for reading the sublayer table of section 2.2.** The sublayer with the best category alignment is not the one that best matches human judgment. In Qwen3 `mlp.gate_proj` leads on category alignment at AP 0.5 (AUC 0.967) but reaches only 0.495 against the human ratings, while `self_attn.o_proj` scores 0.960 and 0.619, and at AP 0.6 `mlp.up_proj` reaches 0.560 against 0.494 for `mlp.gate_proj`. Recovering a partition and reproducing graded similarity are different tasks, and the same sublayer need not win both.

### Cosine typicality (section 2.4)

Global cosine typicality against human typicality, $\rho_W$ over the members and the number of categories by sign:

| Model | AP | n | $\rho_W$ | p | Positive | Sig. positive | Sig. negative |
|---|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 198 | +0.26 | 0.0005 | 6/8 | 4 | 0 |
| GPT-2 | 0.6 | 198 | +0.22 | 0.0025 | 6/8 | 3 | 0 |
| GPT-2 | 0.7 | 198 | +0.18 | 0.0110 | 5/8 | 2 | 0 |
| GPT-2 | 0.8 | 198 | +0.08 | 0.2387 | 4/8 | 1 | 0 |
| GPT-2 | 0.9 | 187 | +0.07 | 0.3457 | 5/8 | 0 | 0 |
| Qwen3 | 0.5 | 198 | +0.44 | 0.0001 | 8/8 | 4 | 0 |
| Qwen3 | 0.6 | 198 | +0.41 | 0.0001 | 7/8 | 5 | 0 |
| Qwen3 | 0.7 | 198 | +0.30 | 0.0002 | 6/8 | 4 | 0 |
| Qwen3 | 0.8 | 198 | +0.19 | 0.0110 | 5/8 | 2 | 0 |
| Qwen3 | 0.9 | 198 | +0.03 | 0.6550 | 4/8 | 2 | 1 |

The association is **positive in both models at every threshold**, significant from AP 0.5 to 0.8 in Qwen3 (0.44 down to 0.19) and from AP 0.5 to 0.7 in GPT-2 (0.26 down to 0.18). The decay toward zero at AP 0.9 is the thinning of the expert sets.

Per category, $\rho_k$ at AP 0.5, 0.6, 0.7 and 0.8, an asterisk marking p < 0.05:

| Category | GPT-2 | Qwen3 |
|---|---|---|
| professions | +0.72* +0.70* +0.67* +0.52* | +0.74* +0.71* +0.65* +0.64* |
| sports | +0.43* +0.42* +0.44* +0.26 | +0.44* +0.45* +0.41* +0.37 |
| fruit | +0.22 +0.42 +0.26 +0.14 | +0.82* +0.69* +0.58* +0.36 |
| clothing | +0.49* +0.39* +0.15 -0.03 | +0.51* +0.45* +0.26 -0.07 |
| vehicles | +0.27 +0.05 -0.04 -0.07 | +0.26 +0.38 +0.32 +0.19 |
| furniture | +0.51* +0.00 -0.12 -0.37 | +0.42 +0.25 -0.11 -0.31 |
| vegetables | -0.36 -0.12 +0.20 +0.30 | +0.29 +0.56* +0.63* +0.68* |
| birds | -0.27 -0.23 -0.17 -0.14 | +0.10 -0.11 -0.24 -0.28 |

Professions and sports are positive in both models at all four thresholds, and so is fruit, significantly so only in Qwen3. Birds are negative in GPT-2 and in Qwen3 from AP 0.6, and furniture turns negative at AP 0.7 and above in both, though none of these values is significant up to AP 0.8. The only significantly negative category in the sweep is furniture in Qwen3 at AP 0.9 ($-0.52$).

On the Richie-HSJ norms, cosine typicality thus recovers human typicality at a modest level, at the lenient thresholds and more strongly in Qwen3.

### Typicality and frequency correlations (sections 2.4 and 2.5)

The 198 members, and the 206 words where neither variable is set relative to the category. Frequency is on the Zipf scale of the corpus matched to each model, OpenWebText for GPT-2 and FineWeb for Qwen3. Each cell gives $\rho_W$, or $\rho$ where stated, with its permutation p in parentheses. The sublayer replications sit in each panel's `sublayers/<rank>_<sublayer>/` folder when `WRITE_SUBLAYER_OUTPUTS` is on, and as `rho_` columns of `sublayer_comparison.csv` otherwise.

| GPT-2, relationship | AP 0.5 | AP 0.6 | AP 0.7 | AP 0.8 | AP 0.9 |
|---|---|---|---|---|---|
| Frequency against expert count, $\rho$ over 206 words | -0.43 (0.0001) | -0.45 (0.0001) | -0.46 (0.0001) | -0.44 (0.0001) | -0.43 (0.0001) |
| Human typicality against expert count | +0.03 (0.65) | +0.02 (0.78) | -0.04 (0.62) | -0.07 (0.36) | -0.02 (0.77) |
| Frequency against human typicality | +0.06 (0.42) | +0.06 (0.42) | +0.06 (0.42) | +0.06 (0.42) | +0.05 (0.51) |
| Human typicality against Jaccard | +0.23 (0.0015) | +0.23 (0.0014) | +0.24 (0.0008) | +0.22 (0.0026) | +0.24 (0.11) |
| Human typicality against Jaccard, given frequency | +0.27 (0.0003) | +0.26 (0.0002) | +0.25 (0.0007) | +0.19 (0.0096) | +0.26 (0.095) |
| Human typicality against overlap | +0.24 (0.0008) | +0.25 (0.0007) | +0.27 (0.0004) | +0.24 (0.001) | +0.24 (0.11) |
| Frequency against Jaccard | +0.45 (0.0001) | +0.45 (0.0001) | +0.35 (0.0001) | +0.16 (0.024) | -0.06 (0.71) |
| Frequency against Jaccard, given typicality | +0.37 (0.0001) | +0.38 (0.0001) | +0.27 (0.0007) | +0.11 (0.14) | -0.11 (0.5) |
| Frequency against overlap | +0.18 (0.014) | +0.18 (0.012) | +0.16 (0.028) | +0.11 (0.14) | -0.06 (0.71) |
| Jaccard against cosine typicality | +0.52 (0.0001) | +0.29 (0.0002) | +0.20 (0.0063) | +0.23 (0.0016) | +0.06 (0.71) |

| Qwen3, relationship | AP 0.5 | AP 0.6 | AP 0.7 | AP 0.8 | AP 0.9 |
|---|---|---|---|---|---|
| Frequency against expert count, $\rho$ over 206 words | -0.64 (0.0001) | -0.68 (0.0001) | -0.70 (0.0001) | -0.69 (0.0001) | -0.67 (0.0001) |
| Human typicality against expert count | -0.09 (0.21) | -0.09 (0.21) | -0.12 (0.092) | -0.13 (0.074) | -0.13 (0.084) |
| Frequency against human typicality | +0.09 (0.2) | +0.09 (0.2) | +0.09 (0.2) | +0.09 (0.2) | +0.09 (0.2) |
| Human typicality against Jaccard | +0.41 (0.0001) | +0.43 (0.0001) | +0.46 (0.0001) | +0.46 (0.0001) | +0.26 (0.0007) |
| Human typicality against Jaccard, given frequency | +0.45 (0.0001) | +0.49 (0.0001) | +0.50 (0.0001) | +0.48 (0.0001) | +0.24 (0.002) |
| Human typicality against overlap | +0.43 (0.0001) | +0.48 (0.0001) | +0.54 (0.0001) | +0.47 (0.0001) | +0.26 (0.0006) |
| Frequency against Jaccard | +0.42 (0.0001) | +0.45 (0.0001) | +0.38 (0.0001) | +0.28 (0.0005) | +0.05 (0.53) |
| Frequency against Jaccard, given typicality | +0.39 (0.0001) | +0.40 (0.0001) | +0.32 (0.0001) | +0.21 (0.0038) | -0.01 (0.89) |
| Frequency against overlap | -0.09 (0.22) | -0.12 (0.11) | -0.12 (0.086) | -0.09 (0.22) | +0.00 (0.97) |
| Jaccard against cosine typicality | +0.37 (0.0001) | +0.23 (0.0016) | +0.13 (0.071) | +0.10 (0.16) | +0.11 (0.14) |

At AP 0.9 only the categories whose members still differ in their overlap with the label enter the Jaccard and overlap rows, 48 members in GPT-2 and 170 in Qwen3, so these cells rest on few non-zero values.

**More typical members share more experts with their category label.** The association is positive and significant in both models from AP 0.5 to 0.8, 0.41 to 0.46 in Qwen3 and 0.22 to 0.24 in GPT-2. Controlling for frequency raises it slightly at most thresholds, so frequency does not drive it. It does not come from expert-set size either. Typicality is unrelated to the expert count, the association holds under the overlap coefficient, and with the member's expert count partialled out it reads 0.49 (p 0.0001) in Qwen3 and 0.21 (p 0.0033) in GPT-2 at AP 0.6 (one-off, `temp_docs/chapter3_v3_values_2026-11-07/typicality_size_partial.py`). The sentences do account for a large part. With the text similarity of member and label partialled out it falls to 0.19 (p 0.011) in Qwen3 and to $-0.04$ (p 0.61) in GPT-2 at AP 0.6 (one-off, `typicality_text_control.py` in the same folder).

**Frequent words recruit fewer experts.** The correlation lies between $-0.64$ and $-0.70$ in Qwen3 and between $-0.43$ and $-0.46$ in GPT-2, stable over the thresholds.

**Frequent words share more experts with their label by the Jaccard index**, 0.45 in both models at AP 0.6, fading at stricter thresholds. It is independent of typicality, which frequency does not predict, and the partial given typicality stays close to the raw value. In Qwen3 it is largely a matter of set size, since under the overlap coefficient it disappears ($-0.12$, p 0.11) and with the expert count partialled out it falls to 0.10 (p 0.18). In GPT-2 part of it remains, 0.18 (p 0.012) under the overlap coefficient and 0.32 (p 0.0001) given the expert count (one-off, `frequency_size_partial.py` in the same folder).

**Larger expert sets have a lower Jaccard index with their label.** The concept's own expert count against each measure, $\rho_W$ over the members (one-off, from `category_concept_similarity_metrics.csv`):

| Model | Expert count against | AP 0.5 | AP 0.6 | AP 0.7 | AP 0.8 |
|---|---|---|---|---|---|
| GPT-2 | Jaccard index | -0.22 (0.0022) | -0.24 (0.0008) | -0.18 (0.014) | +0.08 (0.27) |
| GPT-2 | overlap coefficient | +0.19 (0.0076) | +0.17 (0.017) | +0.12 (0.086) | +0.17 (0.018) |
| Qwen3 | Jaccard index | -0.47 (0.0001) | -0.50 (0.0001) | -0.43 (0.0001) | -0.27 (0.0001) |
| Qwen3 | overlap coefficient | +0.21 (0.0032) | +0.22 (0.0032) | +0.18 (0.015) | +0.17 (0.02) |

The inverse relationship is a property of the Jaccard index rather than a semantic effect. The label holds the smaller set in 72 to 76% of the GPT-2 pairs and in 87 to 97% of the Qwen3 pairs. As the concept's set grows, the union in the denominator grows with it while the intersection stays capped by the label's set, so the index falls by dilution. The overlap coefficient, which divides by the smaller set, turns the relationship into a weak positive one.

**Cosine typicality and the Jaccard index agree mainly at lenient thresholds.** $\rho_W$ falls from 0.52 to 0.20 in GPT-2 between AP 0.5 and 0.7 and from 0.37 to 0.13 in Qwen3, where it is no longer significant from AP 0.7. The two typicality scores of the model are therefore related but distinct. Vegetables in Qwen3 show the difference, their cosine typicality following the human scores (0.56 at AP 0.6) while their Jaccard index with the label runs against them ($-0.47$).

## Conclusions

- Expert-set overlap predicts within-category human similarity ($\rho_W$ 0.54 in Qwen3 and 0.34 in GPT-2 at AP 0.6, 57 and 36 percent of the noise ceiling), but the TF-IDF similarity of the probing sentences alone does better (0.63). With the text partialled out 0.22 and 0.14 remain, strongest in professions.
- Most of that agreement concerns particular pairs. The part carried by typical members is 16 to 28 percent of it from AP 0.5 to 0.8.
- More typical members share more experts with their category label ($\rho_W$ 0.43 in Qwen3 and 0.23 in GPT-2 at AP 0.6), significantly from AP 0.5 to 0.8. Neither frequency nor expert-set size explains this, whereas the similarity of the sentences explains much of it, and all of it in GPT-2.
- The mean Jaccard index is 5.4 to 9.5 times higher within categories than across them, and it separates same-category pairs from the others with an AUC of 0.96 and 0.90 at AP 0.6.
- Frequency is negatively associated with the expert count ($\rho$ about $-0.68$ and $-0.45$) and positively with the Jaccard index with the label (0.45 in both models), the latter largely through set size in Qwen3.
- The expert count of a concept is negatively associated with its Jaccard index with the label (about $-0.50$ and $-0.24$ at AP 0.6), an arithmetic property of the index for a smaller comparison set, and weakly positively with the overlap coefficient.
- Cosine typicality recovers human typicality modestly ($\rho_W$ 0.41 and 0.22 at AP 0.6) and agrees with the Jaccard index mainly at lenient thresholds.
- A concept and its category label agree on depth at most slightly more than chance (mean $z$ $+0.20$ to $+0.41$ in GPT-2, $-0.07$ to $+0.34$ in Qwen3), while members of one category agree with each other more clearly, though still weakly (layer-profile AUC 0.68 in Qwen3 and 0.58 in GPT-2 at AP 0.6).
- The Jaccard index and layer-profile agreement are only weakly related over all word pairs ($\rho$ 0.29 to 0.35 up to AP 0.8), so which units two words share and how they distribute their units over depth are largely different descriptions. The Jaccard index is the stronger one for categories and for human similarity.
