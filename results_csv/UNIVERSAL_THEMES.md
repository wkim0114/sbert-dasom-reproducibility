# Universal-theme counts — the two matching rules, where each count is stored, and the tables of code checks C4 and C6

A "universal theme" is a New York (NYC) cluster that has a sufficiently similar cluster in Chicago and in
Los Angeles (LA). The counts reported in the manuscript were produced by two rules that differ in the size
of the keyword set and in the way partners are assigned. This note defines both rules under the names used
in the manuscript, lists the file that holds each count, and documents the four tables of code check C6
(`E12_7_C6_*.csv` in this folder), in which every count was recomputed under both rules and both keyword-set
sizes, and the two tables of code check C4 (`E12_7_universal_themes_by_seed.csv`,
`E12_7_universal_themes_summary.csv`, written by `scripts/57_e12_7_code_checks.py`). The C6 tables are written
by `scripts/63_e12_7_c6_theme_definitions.py`; the definitions below are those of
its module docstring, and the line numbers were checked against the released scripts.

## 1. Common elements

- Keyword set of a merged cluster: the terms with c-TF-IDF rank ≤ N in the keyword table of the run
  (`extract_cluster_keywords_ctfidf` of the base pipeline script `05_evaluation_v2.py`, which is not part
  of this release and which the scripts locate through `SBERTDASOM_PIPELINE`; uni- and bigrams of the preprocessed text, at most 5,000 features).
  Terms with a score of 0 or less are not listed, so a cluster with fewer than N positive-score terms keeps
  the smaller set.
- Similarity: Jaccard index J(A, B) = |A ∩ B| / |A ∪ B| of two keyword sets (`12_cross_city_themes.py`,
  lines 56–57).
- Matching is done within a polarity group (positive clusters with positive clusters, negative with
  negative), with NYC as the reference city.
- Threshold: τ = 0.15 in every stored count (`12_cross_city_themes.py`, line 34). `24_e7_appendix.py`
  (line 40) adds τ = 0.10, 0.20 and 0.25 for the τ series of the primary run only.
- The count is the number of NYC clusters that are universal, out of 2K merged clusters (10 for the 5+5
  merge).

## 2. The two rules

| Name in the manuscript | Value of `rule` in the tables | Keyword set | Used for |
|---|---|---|---|
| **one-to-one rule** | `A_one_to_one` with `top_n` = 15 | top 15 | Table 11, Fig. 7 |
| **best-match rule** | `B_reuse` with `top_n` = 10 | top 10 | the corresponding row of Table 12; Sections 5.1, 5.10 and 5.11; Supplementary Tables S6 and S9 |

**One-to-one rule** (`12_cross_city_themes.py`: `TOP_K = 15` in line 33, `load_clusters` in lines 43–53,
matching loop in lines 73–102; the loop is replicated in `24_e7_appendix.py`, lines 48–68, which takes the
same top-15 sets in line 43).

1. The polarity groups are processed one after the other, positive first. The polarity group and the size of
   a cluster are taken from the saved keyword table (`polarity_majority`, `cluster_size`; lines 49–50).
2. The NYC clusters of the group are taken in descending cluster size (stable sort: clusters of equal size
   stay in ascending cluster id).
3. Each NYC cluster takes the Chicago cluster with the largest Jaccard index among the Chicago clusters of
   the group that have not been taken yet, and, independently, the LA cluster with the largest Jaccard index
   among the LA clusters that have not been taken yet. Both partners are then removed from their pools, so
   that every Chicago and every LA cluster serves at most one NYC cluster.
4. An exact tie is resolved in favour of the first maximum in ascending cluster id. A pool that is exhausted
   gives J = 0.
5. The NYC cluster is universal if J(NYC, Chicago partner) ≥ τ and J(NYC, LA partner) ≥ τ (line 95). The
   Jaccard index between the Chicago and the LA partner is stored but does not enter the count.

The module docstring of `12_cross_city_themes.py` (step 3, line 14) and the comment in line 34 describe the
test as "mean Jaccard >= tau". That wording is outdated: the code (line 95) requires each of the two Jaccard
indices with NYC to reach τ, and every stored one-to-one count follows the code. The mean of the three pairwise
indices is kept for information in the column `mean_jaccard` of `E7_theme_matching.csv`, and
`24_e7_appendix.py` counts the clusters with `mean_jaccard` ≥ τ in the column `n_universal_mean_criterion` of
`E7_tau_sensitivity.csv` for comparison (8 / 7 / 6 / 6 at τ = 0.10 / 0.15 / 0.20 / 0.25 in the rows
`matching = greedy`); the manuscript does not use that count. At τ = 0.15 the two tests mark the same seven
NYC clusters of the primary run.

**Best-match rule** (`23_e10_armA_downstream.py`, lines 219–230; `26_e11_m10_baseline.py`, lines 142–153;
`28_e11_seed_representativeness.py`, lines 72–80; `38_e12_3_m10_grid.py`, lines 87–101;
`52_e12_3_dasom_grid.py`, lines 49–63; `57_e12_7_code_checks.py`, lines 31–45. The top-10 sets come from
`kwsets(top=10)`: `23` lines 119–120, `26` lines 99–100, `28` lines 58–59, `38` lines 76–77, `e12_common.py`
lines 116–117).

1. Every NYC cluster (in ascending cluster id) takes the Chicago cluster of the same polarity group with the
   largest Jaccard index and, separately, the LA cluster of the same polarity group with the largest Jaccard
   index. A Chicago or LA cluster may be the partner of several NYC clusters.
2. The polarity group is taken from the merged cluster id (ids 1..K positive, K+1..2K negative).
3. The NYC cluster is universal if both maxima are ≥ τ.

Because partners may be reused, the best-match count depends neither on the order in which the NYC clusters
are processed nor on how ties are resolved. Comments in some of these scripts (`23` line 219, `26` line 140,
`28` line 5, `38` lines 11 and 88, `52` lines 13 and 50) refer to this rule as the
"greedy" rule or protocol of script `12`; the code they describe is the best-match rule as defined here.
The docstring of `57` (lines 7 and 32) names the rule correctly.

## 3. Which file holds which count

All files are in `results_csv/` unless a folder is given.

| Count | Rule | File and column |
|---|---|---|
| Primary run (full model, seed 42): 7 of 10; matched triples and Jaccard values (Table 11, Fig. 7) | one-to-one | `E7_theme_matching.csv`, column `universal` (7 rows `True`); figure data in `figures_data/fig_E7_themes_data.csv` |
| Primary run, τ = 0.10 / 0.15 / 0.20 / 0.25: 7 / 7 / 7 / 6 | one-to-one | `E7_tau_sensitivity.csv`, rows `matching = greedy`, column `n_universal_code_criterion` |
| Simplified variant (AF), resample set 0: 8 of 10 (Table 12) | best-match | `E10_theme_matching_armA.csv`, rows `type = cross_city`, column `universal` |
| M10 baseline, resample set 0: 5 of 10 | best-match | `E11_M10_themes.csv`, column `universal` |
| Full model, 20 resample sets: 7.10 ± 0.91 (range 6–9) | best-match | `E11_seed_representativeness.csv`: rows `section = per_seed_universal` (column `n_universal`) and columns `e3_mean`, `e3_sd`, `e3_min`, `e3_max` of the row `section = universal_summary` (see Section 5 for the other two columns of that row) |
| Full model, AF and M10, 20 resample sets each: 7.10 ± 0.91, 6.00 ± 1.26, 4.45 ± 1.15 (Supplementary Table S9) | best-match | `E12_7_C6_universal_summary.csv`, rows `site = E3_resample`, `top_n = 10`, `rule = B_reuse`, `tau = 0.15`; per set in `E12_7_C6_universal_by_run.csv`. The same counts, as computed by `57_e12_7_code_checks.py` before code check C6, are in `E12_7_universal_themes_by_seed.csv` (per seed) and `E12_7_universal_themes_summary.csv` (mean, SD, range), which also hold the initialisation-seed runs of the 10 × 10 grid with 5 + 5 clusters |
| SOM grid size × merge K, by initialisation seed | best-match | `E12_3_gridK_metrics.csv`, column `universal_themes` (one value per model, grid, merge size and seed, repeated in the rows of the three cities); mean, SD and the value of seed 42 in `E12_3_{m10,M6PM,AF}_summary_gridK.csv` (`universal_themes_mean`, `universal_themes_std`, `universal_themes_seed42`); figure data in `figures_data/fig_E12_3_universal_themes_{M10,M6PM,AF}_data.csv` |
| Every count above under both rules, both keyword-set sizes and four thresholds | both | `E12_7_C6_universal_by_run.csv` (one row per run and definition), `E12_7_C6_universal_summary.csv` (mean, SD, range per group of runs) |

For the same data the four combinations give, at τ = 0.15 (from `E12_7_C6_universal_summary.csv`):

| Runs | n | one-to-one, top 15 | one-to-one, top 10 | best-match, top 10 | best-match, top 15 |
|---|---|---|---|---|---|
| Primary run, full model (seed 42) | 1 | **7** | 7 | 8 | 9 |
| Full model, resample sets 0–19 | 20 | 4.95 ± 0.89 (3–6) | 4.50 ± 1.36 (2–7) | **7.10 ± 0.91** (6–9) | 7.95 ± 0.76 (7–10) |
| AF, resample sets 0–19 | 20 | 4.10 ± 0.91 (3–6) | 3.80 ± 0.89 (3–5) | **6.00 ± 1.26** (3–8) | 6.75 ± 1.16 (5–9) |
| M10, resample sets 0–19 | 20 | 3.20 ± 0.83 (2–5) | 2.70 ± 0.66 (2–4) | **4.45 ± 1.15** (3–6) | 5.40 ± 1.43 (2–8) |

Mean ± SD (ddof = 1) and range; bold = the value stored in the result files listed above. For the primary run
the four thresholds give 7 / 7 / 7 / 6 (one-to-one, top 15), 7 / 7 / 5 / 5 (one-to-one, top 10), 10 / 8 / 6 / 6
(best-match, top 10) and 10 / 9 / 9 / 8 (best-match, top 15).

`E12_7_C6_regression.csv` compares every stored count with the recomputation under the rule that produced it:
797 of 797 comparisons in its 19 rows are equal.

## 4. Data dictionary of the C6 tables and of the two universal-theme tables of script 57

Rule A = one-to-one rule, rule B = best-match rule. In all four C6 files `top_n` is the size of the keyword set
(10 or 15), `rule` is `A_one_to_one` or `B_reuse`, and `tau` is the threshold (0.10, 0.15, 0.20, 0.25). The
manuscript's one-to-one rule is the combination `A_one_to_one` / `top_n = 15`, its best-match rule the
combination `B_reuse` / `top_n = 10`; the other two combinations are given for comparison only.

Paths in the columns `stored_file` and `note` are those of the authors' working tree: `outputs/<name>` and
`outputs/E12/<name>` are the files `results_csv/<name>` of this release. In the `note` cells
N = `top_n`, S1-S6 = the six sites in the order in which the column `site` lists them below (S1 = `E0_seed42`,
S2 = `E3_resample`, S3 = `E10_armA_seed0`, S4 = `E11_M10_seed0`, S5 = `E12_3_grid`, S6 = `E12_3_grid_M10`), "E7 count" = the count of the
primary run in `E7_theme_matching.csv`, and "PM purity" = the purity of the polarity-aware merged clusters.

### `E12_7_C6_universal_by_run.csv` (11,808 rows = 738 runs × 2 keyword-set sizes × 2 rules × 4 thresholds)

| Column | Meaning |
|---|---|
| `site` | group of runs: `E0_seed42` = primary run of the full model (M6PM) on the primary sample; `E3_resample` = resample sets 0–19, models M6PM, AF and M10; `E10_armA_seed0` = the AF run of resample set 0 (the run behind `E10_theme_matching_armA.csv`); `E11_M10_seed0` = the M10 run of resample set 0 (the run behind `E11_M10_themes.csv`); `E12_3_grid` = AF and M6PM on the primary sample, SOM grids 6, 10, 15 × five merge sizes × initialisation seeds 42, 0, 1, 2, 3; `E12_3_grid_M10` = M10 on the primary sample, grids 6, 8, 10, 12, 15 × five merge sizes × 21 initialisation seeds (42 and 0–19) |
| `model` | `M6PM` (full model), `AF` (simplified variant with uniform attention weights), `M10` (SOM baseline on normalised SBERT embeddings) |
| `sample` | `E0_primary_set` or `E3_resample_set_<k>` (k = 0–19) |
| `seed` | 42 for the primary run; the number of the resample set for the sites on resample sets; the initialisation seed for the two grid sites |
| `grid` | side length of the SOM grid (10 = 10×10) |
| `K` | merge size, `k+k` = k positive and k negative merged clusters per city |
| `top_n`, `rule`, `tau` | the definition of the row (see above) |
| `n_universal` | number of universal NYC clusters under that definition |
| `n_clusters_per_city` | number of merged clusters in NYC / Chicago / LA |
| `source` | `saved_keywords` = the saved keyword tables of the primary run; `saved_labels` = keyword tables recomputed from the archived cluster labels of the run; `cpu_refit` = M10 fitted again on the CPU (Section 7) |
| `stored_value` | the count stored in the result file(s) named in `stored_file`; filled only in the rows whose definition is the one under which that count was stored, empty otherwise |
| `stored_file` | the result file(s) that hold `stored_value` (working-tree paths, see above) |
| `polarity_group_mismatch` | number of clusters of the run (over the three cities) whose polarity group in the keyword table (`polarity_majority`, the grouping the one-to-one rule uses) differs from the group given by the cluster id (ids 1..K positive, K+1..2K negative; the grouping the best-match rule uses). The value is 0 or 1 in every row |
| `n_universal_id_grouping` | filled only in the `A_one_to_one` rows of runs with `polarity_group_mismatch` > 0: the one-to-one count obtained when the polarity groups are taken from the cluster ids instead of the keyword table; empty in all other rows |

The two groupings can differ because the merge puts a cluster with a positive share of exactly 50 % into the
positive group, while the keyword table may record its majority as negative. This occurs in 33 of the 738
runs (one cluster each). In 10 of these runs a one-to-one count changes, always by 1, for at least one
combination of `top_n` and `tau`. The primary run and the 20 resample sets of the full model contain no such
cluster. The best-match counts are not affected, because that rule uses the cluster id throughout.

### `E12_7_C6_universal_summary.csv` (976 rows = 61 groups of runs × 16 definitions)

| Column | Meaning |
|---|---|
| `site`, `model`, `grid`, `K` | the group of runs (as above); the runs of a group differ in the resample set or in the initialisation seed |
| `top_n`, `rule`, `tau` | the definition |
| `n_runs` | number of runs in the group |
| `mean`, `sd` | mean and standard deviation (ddof = 1) of `n_universal` over the runs, rounded to 4 decimals; `sd` is empty when `n_runs` = 1 |
| `min`, `max` | smallest and largest `n_universal` in the group |
| `note` | for the rows `site = E12_3_grid_M10`: which grids were fitted again and the result of the acceptance test of each (Section 7); empty otherwise |

### `E12_7_C6_regression.csv` (19 rows)

| Column | Meaning |
|---|---|
| `site`, `model` | as above |
| `top_n`, `rule`, `tau` | the definition under which the stored number was produced (`tau` may list several thresholds separated by `\|`) |
| `scope` | the runs or values compared |
| `stored_file`, `stored_column` | where the stored number is (working-tree path, see above) and in which column or rows |
| `n_runs_compared`, `n_equal` | number of comparisons and number in which the recomputed value equals the stored one |
| `all_equal` | `True` if `n_runs_compared` > 0 and all comparisons are equal (`True` in all 19 rows) |
| `note` | details of the comparison (rows of a stored table reproduced, acceptance test of a re-fit, and, in the row on the `universal_summary` row of `E11_seed_representativeness.csv`, the remark of Section 5) |

### `E12_7_C6_tie_resolutions.csv` (9 rows; primary run, one-to-one rule, `top_n` = 10 and 15)

The file holds two kinds of rows, distinguished by `record`.

| Column | Filled in | Meaning |
|---|---|---|
| `record` | all rows | `tie` = one exact tie met by the matching loop; `resolution` = one complete way of resolving all ties |
| `top_n` | all rows | size of the keyword set |
| `polarity`, `partner_city` | `tie` | polarity group and city (Chicago or LA) in which the tie occurs |
| `step` | `tie` | position of the NYC cluster in the processing order of its polarity group (1 = largest cluster) |
| `nyc_cl` | `tie` | NYC cluster id |
| `tied_partners` | `tie` | ids of the partner clusters that share the largest Jaccard index, separated by `\|` |
| `code_takes` | `tie` | the partner the code takes (the smallest id) |
| `J` | `tie` | the tied Jaccard index (6 decimals) |
| `prior_assignments_in_chain` | `tie` | assignments made earlier in the same polarity group and partner city on the path on which the tie arises |
| `on_code_path` | `tie` | `True` if the tie arises on the path the code takes |
| `resolution_id` | `resolution` | running number of the resolution within `top_n` |
| `is_code_resolution` | `resolution` | `True` for the resolution the code takes (every tie resolved towards the smallest id) |
| `tie_choices` | `resolution` | the choice made at each tie of this resolution |
| `match_chicago`, `match_la` | `resolution` | the resulting assignments `NYC id>partner id`, separated by `\|` (positive group first, each group in processing order) |
| `n_universal_tau_<τ>` | `resolution` | one-to-one count at τ = 0.10, 0.15, 0.20, 0.25 |
| `universal_nyc_ids_tau_<τ>` | `resolution` | ids of the universal NYC clusters at that τ |

### `E12_7_universal_themes_by_seed.csv` (91 rows) and `E12_7_universal_themes_summary.csv` (6 rows)

Written by `57_e12_7_code_checks.py` (code check C4) before the C6 tables; best-match rule, `top_n` = 10, τ = 0.15,
5 + 5 merged clusters, 10 × 10 grid. The C6 regression compares these counts with its own recomputation.

| Column | Meaning |
|---|---|
| `model` | `M6PM`, `AF`, `M10` |
| `seed_system` | `resample (E3 sets 0-19)`: 20 resampled data sets per model; `init (fixed E0 sample, E12-3 10x10)`: initialisation seeds on the fixed primary sample (M6PM 5, AF 5, M10 21) |
| `seed` | number of the resample set, or the initialisation seed |
| `n_universal` | number of universal themes of the run (by-seed file) |
| `source` | by-seed file: origin of the count: `archived E3 artefacts` (M6PM, resample sets), `archived E9 uniform-alpha artefacts` (AF, resample sets), `deterministic CPU re-fit (E11 protocol)` (M10, resample sets; cluster labels were not archived), `E12_3_gridK_metrics.csv` (initialisation seeds; the count is copied from the column `universal_themes` of that file) |
| `n`, `mean`, `sd`, `min`, `max` | summary file: number of runs, mean, SD (ddof = 1; mean and SD rounded to 3 decimals), smallest and largest count |
| `regression` | summary file: outcome of the comparison made when the table was written; filled in two rows: M6PM resample, `recomputed == stored E11-f in 20/20` (counts equal to the rows `section = per_seed_universal` of `E11_seed_representativeness.csv` in 20 of 20 sets); M10 resample, `re-fit purity == E11 in 60/60 (re-fit, not archived labels)` (purity of the re-fit equal to `E11_M10_seeded.csv` within 1e-4 in 60 of 60 city-seeds); empty in the other four rows |

## 5. `percentile_of_seed42` = 75 in `E11_seed_representativeness.csv` is not to be used

`results_csv/E11_seed_representativeness.csv` is unchanged from release v1.0.0. Its row
`section = universal_summary` reads `seed42_value` = 7, `e3_mean` = 7.1, `e3_sd` = 0.91, `e3_min` = 6,
`e3_max` = 9, `percentile_of_seed42` = 75.

- `e3_mean`, `e3_sd`, `e3_min` and `e3_max` describe the best-match counts (top 10) of the 20 resample sets
  and are correct (reproduced in `E12_7_C6_regression.csv`, 4 of 4).
- `seed42_value` = 7 is the one-to-one count (top 15) of the primary run, entered as a constant in
  `28_e11_seed_representativeness.py` (line 88).
- `percentile_of_seed42` = 75 is the share of the 20 best-match counts that are ≤ 7 (15 of 20). It places a
  count obtained under one rule in the distribution of counts obtained under the other rule and therefore
  does not describe the position of the primary run. **Do not use this value, nor `seed42_value` of that
  row as a best-match count.**

Like for like, from `E12_7_C6_universal_by_run.csv` at τ = 0.15:

- best-match rule (top 10): the primary run has 8 universal themes; of the 20 resample sets, 15 have fewer,
  3 have 8, and 2 have more (share ≤ 8: 90 %);
- one-to-one rule (top 15): the primary run has 7; the 20 resample sets range from 3 to 6 (mean 4.95,
  SD 0.89), and none reaches 7.

The rows `section = seed42_percentile` of the same file (purity and silhouette) are not concerned.

## 6. The one-to-one count depends on the order in which exact ties are resolved

Under the one-to-one rule a partner that has been taken is no longer available, so the choice made at an
exact tie can change later assignments. `E12_7_C6_tie_resolutions.csv` lists the exact ties of the primary
run and the counts under every way of resolving them.

- Top 15 (the manuscript's rule): two exact ties, both among the negative clusters and Chicago partners —
  NYC cluster 10 between Chicago clusters 7 and 9 (J = 0.428571), and, if cluster 7 is taken there, NYC
  cluster 8 between Chicago clusters 6 and 9 (J = 0.034483). The code takes the smaller id in both cases;
  this gives 7 / 7 / 7 / 6 universal themes at τ = 0.10 / 0.15 / 0.20 / 0.25, the values in
  `E7_theme_matching.csv` and `E7_tau_sensitivity.csv`. The other two resolutions give 7 / 6 / 6 / 5 and
  6 / 5 / 5 / 5.
- Top 10: one exact tie (NYC cluster 7 among Chicago clusters 6, 8 and 10, at J = 0). As coded the counts
  are 7 / 7 / 5 / 5; the other two resolutions give 6 / 6 / 4 / 4 and 7 / 7 / 5 / 5.

The reported one-to-one counts ("7 of 10"; 7, 7, 7, 6) are therefore the counts obtained when ties are
resolved towards the smaller cluster id. The best-match counts do not depend on tie resolution.

## 7. M10 rows are deterministic CPU re-fits

Cluster labels of the M10 baseline were not archived. All rows with `model = M10` (`source = cpu_refit`) come
from fitting M10 again on the CPU with the original, seeded functions (`fit_m10` of `26_e11_m10_baseline.py`
for the resample sets, of `38_e12_3_m10_grid.py` for the grids), followed by the same merge. A re-fit was
accepted, and its rows written, only if it reproduced the stored results:

- resample sets 0–19: purity of the merged clusters equal to `E11_M10_seeded.csv` within 1e-4 in 60 of 60
  city × set cells; the best-match counts (top 10) equal the previously stored ones in 20 of 20 sets, and the
  matched rows of `E11_M10_themes.csv` (set 0) are reproduced in 10 of 10 rows;
- grids 6, 8, 10, 12 and 15: for each grid, best-match count (top 10) equal to `universal_themes` of
  `E12_3_gridK_metrics.csv` in 105 of 105 merge-size × seed cells, and merged purity equal to `merged_purity`
  within 1e-4 in 315 of 315 city × merge-size × seed cells.

The rows of M6PM and AF were computed from the archived cluster labels and SOM weights of the original runs
(`source = saved_labels`; `saved_keywords` for the primary run). Neither model was trained again for these
tables.
