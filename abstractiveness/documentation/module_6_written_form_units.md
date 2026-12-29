# Module 6: written-form units

## The question

Two words of different categories that open with the same token share many more expert units than two unrelated words, about 21 times more in Qwen3-1.7B-Base and 30 times more in GPT-2. Once the concept word is masked they share no unit in Qwen3-1.7B-Base and three in GPT-2 (module 5, *Study D*). Part of an expert set therefore answers to how the word is written. This module finds units that recognize a written form and tests whether the results of modules 2 and 5 depend on them.

| Section | Question | What is changed | What is measured | Control |
|---|---|---|---|---|
| **6.1 Main study, modality A** | Do the results hold without the units? | units deleted from the expert sets | five results of modules 2 and 5 | 1,000 random deletions |
| **6.2 Main study, modality B** | The same | units switched off inside the model, expert sets found again | the same five results | four random sets |
| 6.3 Check 1, reading | Does the model use a form's units to read that form? | units of one letter or prefix switched off | next-token loss on the rest of the word | units of other forms, random units |
| 6.4 Check 2, steering | Do the units carry the topic of a word? | the best units of a concept forced on | how often the word and related words are written | sets that skip as many other units |

Section 6.2 is needed because a deleted unit is still in the model, where other expert units may depend on it. The checks do not test a result of the thesis. They are there because a high AP does not show that the model uses a unit. Without them, a result that does not change could mean that the wrong units were taken away.

The module runs on the whole model, and only on request. Values are given as Qwen3-1.7B-Base / GPT-2, on the v3 trees at AP 0.6, the only threshold of sections 6.2 to 6.4.

## 6.1 The units, and their deletion from the expert sets

### The probe words

`core/data_preparation/build_form_probe_dataset.py` writes one dataset per model, described in section 14 of [dataset_and_metadata](dataset_and_metadata.md). A **group** holds words that share a written form, for instance the words whose first token is the single letter *t*. Each group is split into a **discovery** and a **confirmation** half that share no word, so that a unit found in both responds to the form and not to a particular word.

| Kind | Groups | Removed from the expert sets |
|---|---|---|
| `letter` | first token of one letter, at least 50 words | yes |
| `prefix` | first token of two letters, at least 50 words | yes, except *co*, *de*, *ex*, *in* and *re* |
| `opening` | words that begin with a vowel, words that begin with a consonant | yes |
| `split` | words split into several tokens, words of a single token | yes |
| `affix` | *un*, *non*, *ly*, *ness*, forms that carry meaning | no |
| `control` | single-token words that begin with *t*, which separate the token from the letter | no |

Five of the two-letter openings, *co*, *de*, *ex*, *in* and *re*, are also English prefixes with a meaning, for instance *re* in *reoffer*. The list was made by hand. Their units may respond to that meaning, so they are measured and never removed (`MEANINGFUL_PREFIXES`), like the affixes. A unit that is also stable for a removable group, for instance `split`, is still removed through that group.

### Units that are stable

A unit belongs to a group when its Average Precision reaches the threshold in both halves (`stable_form_units`). A group **passes** under two conditions.

1. More units are confirmed than chance gives. The chance count comes from 10,000 lists of random units, each with as many units in every layer as the discovery half holds (`chance_confirmation`), and the p values are Holm-corrected over the groups of a model.
2. The group's units are confirmed more often in its own second half than in the second half of any other group of its kind. Without this condition a unit that responds to any rare or split word would count as a unit of the letter *t*. The control is compared with the single letters.

`form_unit_stability.csv` also gives the share of the stable units in each quarter of depth.

### The removal test

The stable units of all the passing removable groups are removed together from every expert set, and five measures are computed before and after. One form at a time would say little, since at most three of the 206 words open with the same one, and it changes `category_auc` by at most 0.0009 / 0.0017 (`single_form_removal.csv`).

| Measure | What it is | Where it is defined |
|---|---|---|
| `category_auc` | ROC-AUC of the Jaccard index for pairs of the same category | module 2, section 2.2 |
| `human_rho` | $\rho_W$ of the Jaccard index with the human similarity ratings | module 2, section 2.3 |
| `human_rho_given_text` | the same $\rho_W$ with the TF-IDF similarity of the probing sentences partialled out | module 2, section 2.3 |
| `typicality_rho` | $\rho_W$ of human typicality with the Jaccard index of the member and its category name | module 2, section 2.4 |
| `decoding_accuracy` | balanced accuracy of the category decoded from the depth profile | module 5, Study E |

On the intact expert sets the five equal the stored values of those modules exactly.

The list changed on 28 December 2026, when the results of both modalities were already known with the earlier list. `human_rho_given_text` and `typicality_rho` replaced the adjusted Rand index of the link-graph modules, which describes a graph rather than the expert sets themselves, and all five measures were extended to section 6.2, which had only the first two. The two new measures were chosen before their values without the units were computed. Dropping the graph hides no loss: its index rose from 0.720 to 0.791 / from 0.506 to 0.529 without the units, against 0.738 / 0.486 after random removals.

Any removal changes the measures a little, so the change is compared with 1,000 removals of random units (`matched_random_removal`). Each has as many units as the form units in every layer and in every **sharing bin**, the number of expert sets that hold the unit (1, 2, 3 to 4, 5 to 8, 9 or more). The bins matter because a unit held by many words changes the Jaccard index more than a unit held by one. The two-sided p is twice the smaller tail, the observed value counted.

`random_same_units` gives the share of the random units that are the form units themselves. Where few other units match, this share approaches 1 and the random removals repeat the real one, so an absence of effect then means nothing.

The same-token ratio of Study D, before and after, is written to `same_token_after_removal.csv` as proof that the removal worked. It is not a result, since units chosen for a first token lower the ratio by construction.

### The gate

`python -m core.written_form_gate` reads both models and applies a rule fixed before the probe responses existed. Sections 6.2 to 6.4 follow only if a removable group passes in at least one model, and if the removal changes at least one measure at p < 0.05, Holm-corrected over the ten tests (five measures, two models). With 1,000 random removals the smallest possible p is 0.002, or 0.02 after the correction. The gate was first applied with the earlier four measures and holds with both lists.

## Choices shared by sections 6.2 to 6.4

| Choice | What is done | Why |
|---|---|---|
| Units | the stable units of the groups that pass in section 6.1. Sections 6.2 and 6.4 use the removable groups only, section 6.3 every letter and prefix, also *co*, *de*, *ex*, *in* and *re* | section 6.3 removes nothing from the results, so forms with a meaning can be included |
| Where | the output of each linear layer is replaced while the model runs | this is the value on which the AP of a unit is computed |
| AP | same definition as the pipeline, equal values sharing one threshold. All sentences are padded to one length | sentences with the same opening then tie exactly, as in the stored results |
| Off | held at the unit's average, in section 6.3 also at zero | see *What off means* |
| Threshold | AP 0.6 | the threshold of the thesis |

### What off means

There is no agreed standard. Zero is the most common choice, but it can be an unusual value for a unit and then does damage of its own. The average keeps the unit in its usual range and removes only its information. With all the units of modality B at once, zero would ruin the model. `damage.csv` measures this on 192 negative sentences, whose undisturbed loss is 3.10 / 4.04:

| Added loss on whole sentences | Written-form units | Random units |
|---|---|---|
| Zero | +5.16 / +3.31 | +8.92 / +2.33 |
| Average | +4.00 / +2.55 | +3.88 / +2.26 |
| **Average, first token of the text left alone** | **+2.58 / +1.22** | **+2.79 / +1.31** |

Modality B uses the last row, the gentlest one, whose damage is about equal on both sides. The first token is left alone because the models give the first position extreme values. The choice was made before any run, on the loss alone. That first measurement compared the three ways in GPT-2, with the same order, and tried only the last one in Qwen3-1.7B-Base. There it gave smaller values (+1.77 and +1.86), probably because its averages came from the same 72 sentences on which the loss was read. Check 1 needs no such care, since it switches off at most 2.6% of the units, and its two versions agree. The literature is in `temp_docs/removal_modalities_2026-12-28/README.md`.

## 6.2 Main study, modality B: switched off inside the model

1. The intact model reads the 1,400 sentences of each of the 206 words. This returns the stored expert sets and the average of every unit.
2. All the written-form units are held at their average, the same units for every word, and all the expert sets are found again. A unit that is off cannot be an expert.
3. The same is done with four random sets, so the model reads all the sentences **six times**.
4. The five measures are computed from the new sets as in section 6.1.

| Choice | What is done | Why |
|---|---|---|
| Which units | the 73,887 / 14,254 that are in at least one expert set of this reading, 13% / 17% of the model | the same units as in modality A |
| All at once | not one form at a time | at most three of the 206 words open with the same form. Deleting a single form changes the AUC by at most 0.0009 / 0.0017 |
| Average | over the negative sentences of every tenth word, without the first token | 21,000 sentences in all, none of which names its concept |
| Random units | none recognizes a written form. As many per layer, and first those held by as many expert sets (the sharing bins of section 6.1) | the layer of a unit, or the number of words that share it, could explain a difference by itself |
| Too few in a layer | 26% / 6% come from the nearest layers of the same type | the two kinds of units stay apart |
| Four random sets | their results are averaged | a single draw can be harmless or harmful by chance |

**Main test.** Switching a unit off also deletes it from the sets, which modality A already measures. For a measure $m$, the test isolates the change inside the network and compares it with that of the random sets $R_1, \dots, R_4$:

$$\Delta_m = \left(m^{\text{off}}_{F} - m^{\text{deleted}}_{F}\right) - \frac{1}{4}\sum_{s=1}^{4}\left(m^{\text{off}}_{R_s} - m^{\text{deleted}}_{R_s}\right)$$

where $F$ are the written-form units. $\Delta_m < 0$ means that the network loses more without them than without other units. The 95% interval and the two-sided p come from 2,000 draws of the words within each category.

The decoding needs another error estimate, because a word drawn twice would enter both the training and the test part. Every condition is decoded on the same 198 members and on the same 50 test folds (10 repetitions of 5 folds). $\Delta_m$ is computed in each fold, and its mean is tested with the corrected resampled t of Nadeau and Bengio, as in Study E. The p values of the five measures are Holm-corrected over the ten tests of both models.

**Rules fixed before the run.**

- An interval wholly below zero after correction means that the overlap in meaning rests partly on these units.
- Otherwise the text reports the largest loss still possible and does not claim "no effect".
- If the random sets alone take away more than half of the AUC above 0.5, the model is too damaged. The test is then repeated with a random half of the units (`SWITCHED_OFF_SHARE`).

## 6.3 Check 1: reading a word

1. **Text.** Sentences of the main dataset with a word that opens with the group's token, for instance `t|ux|edo`. There are 1,692 / 1,716 sentences with 599 / 623 words, in 26 / 28 groups.
2. **Undisturbed loss** on the rest of the word, the tokens after the first one.
3. **One group at a time** is switched off on every token, and the text of every group is read again.
4. **Added loss**, averaged within each word and then over the words of a group.

| Choice | What is done | Why |
|---|---|---|
| Words | none of the probe words, never at the start of a sentence, no hyphen or apostrophe | the units were not chosen on these words |
| Limits | at most 5 sentences per word and 150 per group, at least 7 words per group (*ex* drops out in Qwen3-1.7B-Base) | a few frequent words cannot decide the result |
| Measure | the rest of the word, the whole sentence as a second value | the first token matters most there |
| Other groups | every group's units on every group's text | separates a specific effect from general damage |
| Random units | as many per layer, four draws, only the group's own units excluded | shows the damage of switching off that many units. The draws can hold units of other forms |
| Average | over the held-out sentences, without the first token | usual values on the same kind of text |

**Main test.** With $\ell_g(U_h)$ the added loss on the text of group $g$ when the units of group $h$ are off, and $G$ groups, $D_g = \ell_g(U_g) - \frac{1}{G-1}\sum_{h \neq g}\ell_g(U_h)$. The two-sided p comes from 100,000 random sign flips over the groups. Zero was named as the main version before the run.

**Words of the thesis.** The 8 / 12 members that open with a group's token get their expert sets found again, with the units of their own token at zero, those of another group of the same kind, or random ones. The share of experts that remain is counted over the units that no condition switches off, so every condition is judged on the same units. Only six pairs share a token, so their overlap is an illustration.

## 6.4 Check 2: steering

1. All units are ranked by their AP for a concept.
2. The best $k$ are held at a fixed value on every token while the model continues five neutral openings, four times each, by 40 tokens.
3. The texts that contain the word, or a related word, are counted.

Four sets of the same size $k$ are compared: **full**, **without written-form units**, **without random others** (the control) and **only written-form units**.

| Choice | What is done | Why |
|---|---|---|
| Concepts | 40 members, five per category, up to two of them split into tokens. Without *squash*, which has two meanings, and *trolley*, the trial word | the result does not rest on a few words |
| Control | skips as many units that are not written-form, drawn within windows of 20 ranks, three draws | skipping good units weakens steering in any case |
| Forced value | the median response to the concept's 400 sentences | the method of Suau et al. (2022), whose paper gives the mean and whose code uses the median |
| Number of units | 35 to 3,500 / 5 to 500, the same seven shares of both models (0.006% to 0.6%) | the useful range is not known in advance |
| Sampling | each token is drawn from the most likely ones that reach 90% of the probability | varied but readable text |
| Related words | the 30 most typical words of the concept's sentences (TF-IDF), without its own stem. One is enough | the word itself could come from spelling alone |
| Readability | perplexity under the other, unsteered model, and repeated word pairs. A text is broken when the perplexity doubles or more than 20% of the pairs repeat | a steered model cannot judge its own text, and repetition has a low perplexity |

**Main tests.** The word itself, and related words, without written-form units minus the control, averaged for each concept over the first six $k$, since the last one breaks nearly every text. The p comes from 100,000 sign flips over the concepts. A negative difference means that spelling units carry more of the topic than other units, a positive one that they carry less. The test counts only if the full set works better than no steering.

**Further checks**, chosen after the results were known: related words that people listed for the concept (module 2's feature norms, at least five words), related words in readable texts only, and the cases in which the control skips at least 80% as many units.

Holm's correction covers the six main tests of sections 6.3 and 6.4 in both models, apart from the ten of section 6.2. The related words became a second main test after the trial with *trolley* and before the run.

**Alternatives tried afterwards** on GPT-2, with 16 other members (`temp_docs/steering_variants_2026-12-28/README.md`). They are exploratory and do not change the test.

- **Gentler forcing** (half of the way, only raising, adding the usual difference, first token left alone) makes the text more readable at the price of the topic, or changes little.
- **Skipped units held at their average**, so that they cannot help indirectly. The topic does not fade, +4.3 points of related words (interval ±4.5) against −2.7 (±3.9) in the control. Not run in full.

## How to run it

```bash
python scripts/run_expertise_pipeline.py                                            # repository root, GPU, once per model
cd abstractiveness/scripts
python abstractiveness_executor.py --config gpt2_richie_hsj_v3 --modules 6 --ap 0.6                             # 6.1
python abstractiveness_executor.py --config gpt2_richie_hsj_v3 --modules 6 --ap 0.6 --sections 6.2 6.3 6.4      # GPU
python -m core.written_form_gate                                                    # both models, after each step
```

Use `qwen3_base_richie_hsj_v3` for Qwen3-1.7B-Base. Section 6.1 takes about five minutes per model on the CPU, since one random removal takes 0.3 seconds. The configuration field `form_probe_responses_subdir` names the folder of the probe responses, without which the section logs a warning and writes nothing.

Sections 6.2 to 6.4 run the model on a free GPU, so they start only when named. On an RTX 3090 section 6.2 takes about 4 hours / 25 minutes, and sections 6.3 and 6.4 together about 60 / 10 minutes. Each first checks that the model gives the stored AP of one word. They store what the model gives and compute their tables from it, so a second run only rewrites the tables, without a GPU. To run the model again, delete the stored files. Section 6.2 continues where a stopped run ended, and checks that it returns the values of section 6.1 before and after the deletion.

The analysis is in `modules/module_6_written_form_units.py`, the model with its units held or forced in `core/model_interventions.py`. The stored results of sections 6.2 to 6.4 come from the first version of the code (`temp_docs/form_unit_pilots_2026-12-23/`), which gives the same units, texts, losses and tables.

## Outputs, in `6_written_form_units/`

Section 6.1, in the folder itself:

- `form_unit_stability.csv`: one row per group with the units of each half, the stable ones, the chance count and its p, the two confirmation rates, the shares by quarter of depth, and whether the group passes
- `form_unit_confirmation_rates.csv`: the share of the units discovered by each group (row) that the second half of each group (column) confirms
- `stable_form_units.csv`: every stable unit with its layer, its AP in both halves, its group, and whether it is removed
- `removal_test.csv` and `removal_random_draws.csv`: the five measures before and after, the mean and 95% range of the random removals, the p, and every random value
- `single_form_removal.csv`: the change of `category_auc` and `human_rho` when the units of one letter or prefix are removed alone
- `same_token_after_removal.csv`: Study D's overlap of the same-token pairs before and after

Sections 6.2 to 6.4, each with a `tests.csv` that marks its main tests:

- `6.2_switched_off/`: `expert_sets/<condition>/<word>.npz` (stored), `damage.csv` (the table of *What off means*), `units_off.csv` (how well the random sets match) and `measures.csv`
- `6.3_reading/`: `held_out_text.csv`, `matrix.csv`, `words.csv` and `word_pairs.csv` (stored), and `word_pair_overlap.csv`
- `6.4_steering/`: `texts.csv.gz` (stored, every text with its loss), `rates.csv` (every set and number of units), `breaks.csv` and `skipped_units.csv`

`results/written_form_gate.csv` holds the gate, and `results/written_form_tests.csv` the main tests of sections 6.2 to 6.4 corrected over both models.

## Results

### 6.1 Deleted from the expert sets

35 of 36 / 35 of 37 groups pass. A letter has 6,036 / 1,466 stable units on average (372 / 59 by chance), 84% / 81% of its discovered units are confirmed by its own second half against 20% / 17% by the best other letter, and 73% / 45% of the stable ones lie in the last quarter. The control fails in both models, as it should.

The removal takes 73,889 / 14,254 units, 27% / 36% of the expert-set entries.

| Measure | Intact | Removed | Random | Intact | Removed | Random |
|---|---|---|---|---|---|---|
| `category_auc` | 0.960 | 0.966* | 0.964 | 0.905 | 0.911* | 0.895 |
| `human_rho` | 0.538 | 0.570* | 0.560 | 0.342 | 0.351* | 0.338 |
| `human_rho_given_text` | 0.217 | 0.236 | 0.230 | 0.140 | 0.148 | 0.143 |
| `typicality_rho` | 0.431 | 0.445 | 0.442 | 0.227 | 0.218 | 0.219 |
| `decoding_accuracy` | 0.507 | 0.485 | 0.500 | 0.290 | 0.321 | 0.297 |

The first three columns are Qwen3-1.7B-Base, the last three GPT-2, and * marks a Holm-corrected p < 0.05 against the random removals. Both conditions of the gate hold. None of the five results falls significantly without the written-form units, and the rise under random removal in Qwen3-1.7B-Base comes mostly from the written-form units that the random draws contain: removing only those raises `human_rho` to 0.554 and `category_auc` to 0.963, removing only the other picks gives 0.541 and 0.961 (`temp_docs/random_deletion_pearson_2026-12-22/redundancy.py`). Further numbers are in `temp_docs/written_form_reading_2026-12-22/`.

### 6.2 Switched off inside the model

Random sets are the mean of four.

| | Category AUC | $\rho_W$ | $\rho_W$ given the text | Typicality | Decoding |
|---|---|---|---|---|---|
| Intact | 0.960 / 0.905 | 0.538 / 0.342 | 0.217 / 0.140 | 0.431 / 0.227 | 0.507 / 0.290 |
| Written-form units off | 0.899 / 0.849 | 0.323 / 0.307 | 0.106 / 0.138 | 0.258 / 0.212 | 0.439 / 0.244 |
| Random units off | 0.841 / 0.815 | 0.280 / 0.279 | 0.106 / 0.135 | 0.213 / 0.206 | 0.351 / 0.301 |
| Written-form units deleted | 0.966 / 0.911 | 0.570 / 0.351 | 0.236 / 0.148 | 0.445 / 0.218 | 0.484 / 0.321 |
| Random units deleted | 0.960 / 0.889 | 0.540 / 0.330 | 0.222 / 0.131 | 0.435 / 0.218 | 0.537 / 0.268 |

| Main test $\Delta_m$ | Qwen3-1.7B-Base | GPT-2 |
|---|---|---|
| Category AUC | +0.052 [0.031, 0.073], p 0.001, Holm 0.010 | +0.011 [−0.006, 0.029], p 0.21, Holm 1 |
| $\rho_W$ | +0.013 [−0.037, 0.067], p 0.62, Holm 1 | +0.007 [−0.040, 0.051], p 0.75, Holm 1 |
| $\rho_W$ given the text | −0.015 [−0.073, 0.050], p 0.65, Holm 1 | −0.014 [−0.070, 0.035], p 0.58, Holm 1 |
| Typicality | +0.035 [−0.057, 0.118], p 0.47, Holm 1 | +0.006 [−0.077, 0.096], p 0.87, Holm 1 |
| Decoding | +0.140 [0.036, 0.244], p 0.009, Holm 0.083 | −0.110 [−0.212, −0.007], p 0.037, Holm 0.29 |

- After the correction no main test lies significantly below zero, so there is no clear sign that the results rest on the written-form units more than on others. Compared with random units, a loss of up to 0.037 / 0.040 in $\rho_W$, 0.073 / 0.070 in $\rho_W$ given the text and 0.057 / 0.077 in the typicality is still possible, and in GPT-2 one of 0.006 in the AUC and 0.212 in the decoding.
- The decoding of GPT-2 is the one hint of a loss, below zero before the correction (p 0.037) and against each of the four random sets (−0.084 to −0.123). It falls from 0.290 to 0.244 without the written-form units and rises to 0.301 without random ones. About half of the difference comes from the deletion, which raises it for the written-form units and lowers it for the random ones, and the two altered models compared directly differ by −0.057 (p 0.12). In Qwen3-1.7B-Base the same test points the other way.
- In Qwen3-1.7B-Base the categories depend less on the written-form units than on other units. The difference is positive against each of the four random sets (0.040 to 0.068). These sets also add slightly more loss over the whole run (2.86 to 3.03 against 2.79), so general damage may explain part of it.
- $\rho_W$, also given the text, and the typicality fall strongly in Qwen3-1.7B-Base whichever units are off. The result is a comparison and does not show that they survive unharmed.
- The random units keep 74% / 78% of the AUC above chance, so the test can be read and is not repeated with half of the units.

### 6.3 Reading a word

Added loss on the rest of the word. The main test is positive in 26 of 26 / 28 of 28 groups (Holm p 0.00006).

| Units held at | Own group | Other groups | Random |
|---|---|---|---|
| Zero | 8.00 / 4.08 | 2.11 / 0.41 | 1.19 / 0.35 |
| Average | 7.69 / 5.21 | 1.89 / 0.47 | 1.06 / 0.28 |

**How specific the units of a letter are.** Only in part. On average 62% / 64% of the units of a letter are also units of at least one other letter, although two given letters share only 14% / 11% and only 4% / 3% of all letter units belong to five letters or more. On words that open with a letter, at zero, the units of the other letters add 3.61 / 0.49 to the loss, those of the prefixes 1.26 / 0.45, random ones 1.35 / 0.34, and the letter's own 8.70 / 3.82. In Qwen3-1.7B-Base the units of the other letters exceed those of the prefixes and the random ones for all 14 letters. Sections 6.1 and 6.2 are not affected, since they take away the units of all the forms together. This was looked at after the results were known, with `temp_docs/form_unit_pilots_2026-12-23/letter_specificity.py`.

### 6.4 Steering

Share of the texts, with the 95% interval of the difference and the Holm p.

| | No steering | Full | Without written-form units | Control | Difference | p |
|---|---|---|---|---|---|---|
| Related word, Qwen3-1.7B-Base | 1.9% | 28.7% | 31.2% | 24.4% | +6.9 ± 2.8 | 0.0001 |
| Related word, GPT-2 | 1.4% | 15.0% | 15.9% | 11.7% | +4.2 ± 2.3 | 0.001 |
| Word itself, Qwen3-1.7B-Base | 0% | 23.4% | 21.5% | 17.6% | +4.0 ± 2.8 | 0.016 |
| Word itself, GPT-2 | 0% | 13.1% | 9.5% | 8.0% | +1.5 ± 2.0 | 0.15 |

The three further checks agree, without the written-form units against the control: listed words 40.5% against 33.9% (p 0.0015) / 25.3% against 20.7% (p 0.017), related words in readable texts 11.6% against 8.2% (p 0.00001) / 7.1% against 5.5% (p 0.005), and matched skips 32.4% against 25.1% / 18.5% against 13.5% (both p 0.0004 or less).

## Limits

- The probe words stand in 16 short frames, so the units are found in much poorer sentences than those of the 206 concepts. The frames themselves favor no group, since the same 16 are used for the positive and the negative words, and the tokens before the word give the same responses in both.
- Every frame holds other whole words, all of them one that begins with a consonant and four of them one that begins with a vowel, so the units of the `opening` groups and of `whole` can hardly reach the threshold. This costs little. In GPT-2 the word's own tokens alone give only 7 stable units for `vowel`, 1 for `consonant` and 5 for `whole`, against about 3,000 for the letter *t*. Of a sample of 5,150 positive sentences of the main dataset, 100% hold another whole word that begins with a consonant and 99% one that begins with a vowel, so such units could hardly enter the expert sets either (`temp_docs/form_probe_frames_2026-12-21/`).
- The word is not probed alone, because the first position of a text is read differently. The stable units of the letter *t* hold 83% of the 335 units that *trolley* and *tuxedo* share in GPT-2, and 32% when the words are read alone.
- Removing a unit from the expert sets does not remove it from the model. Whether the other expert units depend on them is the question of section 6.2.
- Only 2 (Qwen3-1.7B-Base) and 1 (GPT-2) of the 2,418 rated pairs share a first token, so $\rho_W$ can hardly change through the letters and prefixes.
- Section 6.2 alters a large part of the model. It shows whether meaning survives this change, not how the intact model works.
- Its random units are not a perfect match, in 3.2 / 2.9 expert sets on average against 3.9 / 3.3 for the written-form units.
- Section 6.3 concerns the next pieces of a word, not what the model knows about the concept.
- The control of section 6.4 cannot skip as many units where most of the best ones are written-form units. It skips at least 80% as many in 96% / 78% of the cases.
- Few steered texts are both on topic and readable, at best 17.5% / 9.9% in any set.

`tests/check_module6_written_form.py` covers section 6.1: the stable units, both conditions, the equality of the five measures with the pipeline's functions, the matching of the random removals, their false-positive rate, and the gate. `tests/check_module6_inside_model.py` covers sections 6.2 to 6.4 on a tiny model: the AP, the units held and forced, the matching of the controls, and the tests on planted differences.
