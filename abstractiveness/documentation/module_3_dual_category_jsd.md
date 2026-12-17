# Module 3: Category Prototype vs. Exemplar Divergence (JSD)

## Research question

Are categories better described as a single prototype distribution (the category-label word's own layer profile) or as the average of their member concepts' layer profiles, and does that choice matter more for some categories than others?

## Analysis

Notation. As in module 1's layer descriptors, each item $c$ has a layer probability distribution $p_c \in [0,1]^L$ over the $L = 48$ layers, built from the shared `build_layer_probability_matrix` helper. For a category $k$ with valid members $M_k$ (members present in the matrix), the two competing representations are

$$P = p_k \;\; \text{(the label's own distribution, the \emph{prototype})}, \qquad Q = \bar{q}_k, \;\; \bar{q}_{k\ell} = \frac{1}{|M_k|}\sum_{m \in M_k} p_{m\ell} \;\; \text{(the member average, the \emph{exemplars})} .$$

Only categories whose label appears in the matrix *and* that have at least one valid member are processed. A word, category labels included, can retain zero experts at a strict threshold (module 1, Results, "Zero-expert words"), which would shrink this module's category count. On the v3 trees all eight labels keep experts at every threshold, so every category enters at every threshold in both models. The module guards the degenerate cases explicitly all the same. When *no* category qualifies it saves the (empty) CSV and skips all visualizations. The two scatter plots are also skipped when no row has both of their metrics, and the micro-distribution plot requires at least two categories with a valid JSD to contrast. This keeps a full AP sweep runnable end to end instead of crashing at the strict end.

**Analysis scopes.** This module is *order-based*, meaning it reads the layer index as a depth coordinate, so it is sensitive to which layer axis it is given. It runs on the whole model first, writing into `AP_<t>/3_dual_category_jsd/`, then once per sublayer type, where by default it computes only its `sublayer_comparison` row and writes its full outputs into `sublayers/<rank>_<sublayer>/` only when the executor's `WRITE_SUBLAYER_OUTPUTS` is on. In the whole-model scope every output is produced twice, suffixed `_by_block` (the sublayers of each block summed into one depth bin, the canonical variant and the one downstream modules consume) and `_by_layer` (the flat interleaved axis at full resolution). A sublayer scope holds one layer per block, so block aggregation is an identity relabel there and only one unsuffixed variant is written. Module 1's *Analysis scopes and the two layer axes* defines the scopes, the rank prefix, and why the flat whole-model axis is not a depth axis. A cross-scope summary lands in `sublayer_comparison.csv` and `sublayer_comparison.png` at the module's top level. Its columns are the mean label-versus-member-average divergence, the mean within-category member diversity, and the correlation between them. Read the divergence columns against `n_experts` on the same row: a sparse sublayer gives each word a thin layer distribution, which inflates JSD for reasons unrelated to prototype structure, so the sparsest scopes score highest. Module 1's *Analysis scopes and the two layer axes* sets out that confound. Filenames listed below are given in their unsuffixed form, which is what a sublayer scope writes, and the whole-model scope inserts the axis suffix before the extension.

### 3.1 Prototype vs. exemplar divergence

**Mathematical formulation.** The dissimilarity between the two representations is measured with the Jensen–Shannon divergence. With the mixture $M = \tfrac{1}{2}(P + Q)$ and the Kullback–Leibler divergence in base 2,

$$D_{\mathrm{KL}}(P \,\|\, M) = \sum_{\ell=1}^{L} P_\ell \log_2 \frac{P_\ell}{M_\ell},$$

the Jensen–Shannon divergence is the symmetrized average

$$\mathrm{JSD}(P \,\|\, Q) = \tfrac{1}{2} D_{\mathrm{KL}}(P \,\|\, M) + \tfrac{1}{2} D_{\mathrm{KL}}(Q \,\|\, M) \; \in [0, 1] \; \text{(bits, base 2)} .$$

`scipy.spatial.distance.jensenshannon` returns the JS *distance* $\sqrt{\mathrm{JSD}}$, so the code squares it to store the divergence itself. Unlike KL, JSD is symmetric and always finite (a layer where only one of $P, Q$ has mass contributes finitely through $M$), and with base 2 it is bounded in $[0,1]$: 0 means the label's layer profile *is* the member average, 1 means they live on disjoint layers. Each category also carries the Shannon entropy of its label distribution, $H(P) = -\sum_\ell P_\ell \log_2 P_\ell$ (Definition A of module 1's dual category definitions), and the mean Human Typicality of its valid members, $\bar{t}_k = \frac{1}{|M_k|}\sum_{m \in M_k} t_m$.

**Generated data structures.** One CSV (shared with subchapter 3.2) and one plot, each written once per axis variant in the whole-model scope, suffixed `_by_block` and `_by_layer` (written `{suffix}` below), and once without a suffix in a sublayer scope:

- `dual_category_jsd{suffix}.csv`, one row per category, sorted ascending by `jensen_shannon_divergence`. The raw $P$/$Q$ arrays are kept in memory for the micro plot but dropped before saving.

| Column | Type | Symbol | Description |
|--------|------|--------|-------------|
| category | string | $k$ | Category label. |
| member_count | int | $\lvert M_k \rvert$ | Number of member concepts used in the average distribution. |
| avg_human_typicality | float | $\bar{t}_k$ | Mean human typicality of the category members holding experts, in rating units since 18 November 2026, so close to the category's mean pair rating, its cohesion. The v3 trees were written before that date and hold the mean of min-max scaled values, which reflects the shape of the category's distribution rather than its level. |
| shannon_entropy_label | float | $H(P)$ | Entropy of the category-label distribution. |
| jensen_shannon_divergence | float | $\mathrm{JSD}(P \| Q)$ | Divergence between the label distribution and the member-average distribution. |
| avg_member_diversity_jsd | float | $\bar{D}_k$ (see 3.2) | Mean pairwise divergence among the category's own member concepts (internal diversity). |

Example (head of `AP_0.6/3_dual_category_jsd/dual_category_jsd_by_block.csv` in `research_plots_gpt2_richie_hsj_v3`):

| category | member_count | avg_human_typicality | shannon_entropy_label | jensen_shannon_divergence | avg_member_diversity_jsd |
|---|---|---|---|---|---|
| sports | 28 | 0.5936 | 3.3597 | 0.0081 | 0.0443 |
| vehicles | 22 | 0.4730 | 3.0547 | 0.0168 | 0.0522 |
| vegetables | 20 | 0.7322 | 3.0615 | 0.0202 | 0.0789 |
| birds | 30 | 0.7480 | 3.2538 | 0.0253 | 0.0812 |
| professions | 28 | 0.4000 | 3.4196 | 0.0262 | 0.0373 |

- `micro_jsd_distributions{suffix}.png`, two stacked **overlaid area charts** inspecting the extremes $\arg\min_k \mathrm{JSD}$ (top) and $\arg\max_k \mathrm{JSD}$ (bottom): the x-axis is the model layer $\ell$, the y-axis is probability, with one filled curve for the prototype $P_\ell$ (category label) and one for the exemplar average $Q_\ell$ (members). This shows the actual layer-wise allocations behind the smallest and largest divergence values.

### 3.2 Internal member diversity

**Mathematical formulation.** To test whether categories whose members are internally scattered also diverge more from their own label, each category's internal diversity is defined as the average pairwise JSD among its members (computed with `scipy.spatial.distance.pdist`, then squaring the returned distances):

$$\bar{D}_k = \binom{|M_k|}{2}^{-1} \sum_{\substack{m_i, m_j \in M_k \\ i < j}} \mathrm{JSD}\!\left(p_{m_i} \,\|\, p_{m_j}\right),$$

undefined (NaN) when $|M_k| < 2$. High $\bar{D}_k$ means the members themselves disagree about which layers matter, and the hypothesis under test is a positive relationship between $\bar{D}_k$ and $\mathrm{JSD}(P\|Q)$, since internally dispersed categories should be harder for a single label profile to represent. The test statistic is the Spearman correlation across categories, $\rho = \operatorname{corr}\big(R(\mathrm{JSD}(P\|Q)),\, R(\bar{D})\big)$ with $R$ the average ranks over the categories, annotated on the plot with an exact permutation p.

**The exact permutation p.** With 8 categories a parametric p would rest on a normality that 8 points cannot show, so the p comes from permutations, through `jsd_correlation`, which calls `utils/statistics.spearman_test`, the one test of the README's *Correlations and permutation tests*. With $K$ categories it pairs the first variable with every one of the $K!$ orderings of the second and reports

$$p = \frac{\#\{\pi : |\rho^{(\pi)}| \ge |\rho|\}}{K!},$$

two-sided and exact, 40,320 orderings at $K = 8$, with the identity among them, so the smallest attainable p is $2/8! \approx 5 \times 10^{-5}$ when the categories are perfectly ordered. Above $9! = 362{,}880$ orderings it draws 9,999 random orderings from a generator of its own instead and reports $(1 + \text{hits})/(9{,}999 + 1)$. On GPT-2 at AP 0.6, block axis, the entropy panel gives $\rho = -0.31$ with $p = 0.46$ over 8 categories. `check_spearman_panels` confirms the $2/8!$ floor and that on unrelated data the exact p stays close to scipy's approximation.

**Generated data structures.** The `avg_member_diversity_jsd` column ($\bar{D}_k$) of `dual_category_jsd{suffix}.csv` above, and one plot:

- `scatter_jsd_vs_member_diversity{suffix}.png`, a scatter of the raw values, x: `jensen_shannon_divergence` ($\mathrm{JSD}(P\|Q)$), labelled "Jensen-Shannon divergence, label against member average (bits)" over the direction line "high overlap (exemplar) to low overlap (prototype)", y: `avg_member_diversity_jsd` ($\bar{D}_k$), labelled "Average pairwise member divergence (bits)" over "high cohesion to high internal diversity", one point per category (annotated with the category name), the least-squares line over the eight categories, a legend naming it, and Spearman $\rho$ with its permutation p on the grey line under the title. The line is a visual guide, and the exact p over all $8!$ orderings carries the uncertainty, since a bootstrap band over eight points would cover the true line only about 88% of the time.

### 3.3 Label concentration vs. divergence

**Mathematical formulation.** The second explanatory hypothesis is that how *concentrated* a label's own allocation is predicts how far it sits from its members' average: a label with a sharp, low-entropy profile (small $H(P)$) has all its mass in few layers, so unless the members peak in exactly those layers, the mixture comparison will find large gaps. The test is the Spearman correlation across categories between the two scalars defined in 3.1, with the exact permutation p of section 3.2:

$$\rho = \operatorname{corr}\big(R(\mathrm{JSD}(P \,\|\, Q)),\; R(H(P))\big),$$

with a *negative* $\rho$ meaning more concentrated labels (lower entropy) diverge more from their member average.

**Generated data structures.** No new CSV columns (both variables already live in `dual_category_jsd{suffix}.csv`), only one plot:

- `scatter_jsd_vs_entropy{suffix}.png`, the same scatter with y `shannon_entropy_label` ($H(P)$), labelled "Shannon entropy of the category label (bits)" over "concentrated to uniform".

Both figures come from one function, `plot_category_scatter`, called once per entry of `CATEGORY_PANELS`, the file stem, y column, y label and title of each panel.

## Results

*Scope note.* Every value is whole-model scope on the block axis from the v3 trees, GPT-2 in `research_plots_gpt2_richie_hsj_v3` and Qwen3-1.7B-Base, called Qwen3 below, in `research_plots_qwen_base_richie_hsj_v3`. There are only **8 categories**, so every correlation in this module rests on n=8 and none of it should be read as more than suggestive. The coefficients are Spearman's $\rho$ with the exact permutation p of section 3.2, computed by `spearman_test` from each threshold's `dual_category_jsd_by_block.csv`. The p-values are not corrected for the twenty tests of the table.

### Across AP thresholds

| Model | AP | n cat. | JSD range | JSD mean | Entropy-vs-JSD ($\rho$, p) | Diversity-vs-JSD ($\rho$, p) |
|---|---|---|---|---|---|---|
| GPT-2 | 0.5 | 8 | 0.004 to 0.026 | 0.013 | +0.12 (0.79) | 0.00 (1.00) |
| GPT-2 | 0.6 | 8 | 0.008 to 0.032 | 0.024 | -0.31 (0.46) | +0.29 (0.50) |
| GPT-2 | 0.7 | 8 | 0.020 to 0.222 | 0.067 | -0.81 (0.022) | +0.45 (0.27) |
| GPT-2 | 0.8 | 8 | 0.037 to 0.296 | 0.141 | -0.81 (0.022) | +0.90 (0.005) |
| GPT-2 | 0.9 | 8 | 0.182 to 0.934 | 0.401 | -0.73 (0.051) | +0.55 (0.17) |
| Qwen3 | 0.5 | 8 | 0.006 to 0.056 | 0.025 | -0.71 (0.058) | +0.21 (0.62) |
| Qwen3 | 0.6 | 8 | 0.012 to 0.067 | 0.036 | -0.55 (0.17) | +0.40 (0.33) |
| Qwen3 | 0.7 | 8 | 0.020 to 0.150 | 0.061 | -0.79 (0.028) | +0.29 (0.50) |
| Qwen3 | 0.8 | 8 | 0.028 to 0.216 | 0.104 | -0.79 (0.028) | +0.57 (0.15) |
| Qwen3 | 0.9 | 8 | 0.087 to 0.481 | 0.292 | -0.90 (0.005) | 0.00 (1.00) |

**A label's profile is close to the average of its members.** At AP 0.6 the divergence stays below 0.07 bits in every category of both models, on a scale that runs from 0 to 1. The choice between label and member average therefore matters little at permissive thresholds. The categories also differ between the models. Sports is the closest to its label in GPT-2 and professions in Qwen3, while fruit is the furthest in both.

**Label entropy and divergence are negatively related at strict thresholds, and not reliably at permissive ones.** The coefficient is negative in nine of the ten rows. It reaches p below 0.05 at AP 0.7 and 0.8 in GPT-2 and from AP 0.7 to 0.9 in Qwen3, but not at AP 0.5 or 0.6 in either model, and in GPT-2 it is absent at AP 0.5 (+0.12). A category whose label word spreads its experts widely over depth tends to diverge less from its member average, and this shows mostly once the threshold leaves the labels with few experts. The relation cannot be separated from expert count. From AP 0.7 on, the label's expert count correlates with the divergence about as strongly as its entropy does ($\rho$ from -0.67 to -0.81 across the two models) and correlates with the entropy itself (0.61 to 0.95), so a label with few experts has both a low entropy and a noisy profile (a one-off check on the v3 trees, not generated by the current code).

**Internal member diversity does not reliably predict divergence.** The coefficient is zero or positive in every row, the direction of the hypothesis, but only one of the ten, GPT-2 at AP 0.8 ($\rho = 0.90$, p = 0.005), reaches p below 0.05, and it would not survive a correction for the twenty tests. The hypothesis that internally scattered categories diverge further from their own label is therefore neither established nor excluded.

JSD grows with the threshold, from a mean of 0.013 to 0.401 in GPT-2 and from 0.025 to 0.292 in Qwen3, tracking the same "fewer experts, noisier and more divergent per-concept distributions" pattern seen in modules 1 and 2. All eight categories remain at AP 0.9 in both models.
