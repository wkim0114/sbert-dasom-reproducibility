# Second-round expert panel — protocol (blind A/B panel; release v1.1.0)

This note documents how the second-round human evaluation was designed, run and analysed. All files it
refers to are in this folder (`human_eval/round2/`) unless a path is given.

## Panel and rating mode
- Raters: four raters, anonymous ids r1–r4 (panel composition is described in the manuscript; no names
  or contact data are stored in any released file).
- Mode: **separate, individually scheduled and supervised sessions, with no communication among raters**
  (as confirmed by the corresponding author on 2026-11-13). Each rater completed one protected Excel
  workbook (instructions sheet, 90-row rating sheet, exemplar cards). The design called for one session
  per rater with a 10-minute break after item 45.

## Items (90 per rater)
- Source models, seed 42, three cities (New York, Chicago, Los Angeles), 5 positive + 5 negative merged
  clusters per city and model: **M6PM** = the proposed model with attention (polarity-aware merge);
  **AF** = the same architecture with uniform attention weights and L2-normalised context vectors.
- 30 AF clusters and 30 M6PM clusters, each shown with **8 randomly drawn exemplar reviews** (main block,
  60 items), plus the 30 M6PM clusters shown again with **8 most-separated exemplars** (most-separated
  block, 30 items). In the data files and scripts the second set keeps its original label `boundary`; see
  "Erratum" and "Data dictionary" below.
  - random: uniform without replacement among the cluster members other than the 8 most-separated ones
    (this exclusion was applied for both models, although the most-separated set was rated for M6PM
    only), independent seeded stream per cluster;
  - most-separated (value `boundary` in the data files): the 8 reviews with the smallest signed margin
    m = d(review, own centroid) − d(review, nearest other centroid of the same polarity group), cosine
    distance in the SBERT input space, i.e. the first 8 of an ascending sort of m. m is negative for a
    review that is closer to its own centroid than to any other centroid of its polarity group, so these
    are the reviews most clearly separated from the neighbouring clusters, not reviews near a cluster
    boundary.
- Each item shows: item id (8 digits), model code, city, polarity, the cluster's top-15 c-TF-IDF keywords,
  and the 8 exemplar reviews with personal identifiers masked (names, room numbers, e-mail, phone).
  Cluster numbers and the exemplar-set type were not shown. The 8 reviews of an item were shown in their
  stored order: the most-separated exemplars in ascending order of m (the most-separated review first),
  the random exemplars in the order in which they were drawn.
- Files: `E12_5_panel_items.csv` (review texts removed), `E12_5_exemplar_indices.csv` (row indices of the
  exemplars in the preprocessed samples), `E12_5_exemplar_auto.csv` (automatic descriptive statistics
  of the three exemplar sets of every cluster, among them the mean signed margin `mean_margin`; it holds
  no indices), `E12_5_label_candidates.csv` (the 20 theme-label candidates, identical to round 1).

## Blinding
- The two models were shown as codes **A** and **B**, assigned by a seeded random draw and stored only in
  `E12_5_key.csv` until the aggregation had been saved. Key (opened 2026-11-13): **A = AF, B = M6PM**.
- The most-separated block necessarily consists of one code, and its items repeat the keyword profile of a
  main-block item. Raters were told that an identical keyword list is a separate item to be rated on the
  reviews shown, without looking back at earlier items; the transition between the two blocks was not
  marked.

## Presentation order
- One independent random order per rater (`E12_5_rater_order_r1..r4.csv`), blocks counterbalanced:
  r1 and r3 saw the main block first, r2 and r4 the most-separated block first (`block` = `a_main` /
  `b_boundary` in the order files). Within blocks the order was random under the constraint that no city
  (and, in the main block, no model code) appears four or more times in a row. The 10-minute break after
  item 45 does not coincide with the transition between the blocks (item 60/61 or 30/31).

## Scales and instructions
- Theme label (dropdown of 20 candidates, free text allowed) and three 1–5 scales — coherence,
  actionability, distinctiveness — with the round-1 definitions and anchors unchanged.
- Additional round-2 instructions: 90 items; a note on how the exemplars were chosen (translation of the
  Korean workbook text: "The 8 representative reviews of each item are not, as in round 1, close to the cluster
  centre, but were drawn at random from the cluster or are close to the boundary. If the reviews look less
  coherent, please rate them as they appear."; for the 30 most-separated items this description was
  inaccurate, see "Erratum"); codes A/B are not disclosed; proceed in order without returning to earlier
  items; an identical keyword list is a separate item; for distinctiveness, compare with the other items
  of the same city and model code.

## Registered analysis
- Extraction: `scripts/49_extract_panel_responses.py` (strict validation) → `panel_responses_r1..r4.csv`
  (4 × 90 rows; free-text memo column not released).
- Aggregation: `scripts/50_panel_aggregate.py`, default options (cluster-level bootstrap, 10,000
  resamples, seed 42): descriptives by code × exemplar set, ICC(2,k) and ICC(2,1), Fleiss' kappa of the
  theme labels, main contrast A vs B on the 30 + 30 random items (bootstrap 95% CI, Mann–Whitney U,
  Cliff's delta), most-separated vs random exemplars on the 30 same-cluster pairs (Wilcoxon signed-rank,
  d_z; section `exemplar_effect`, metric `random_minus_boundary_mean`), order effects (mixed models on the
  presentation index).
- **Decision rule, fixed before the ratings were collected:** in the random-exemplar condition, if the
  bootstrap 95% CI of AF − M6PM includes or lies above zero for both coherence and distinctiveness
  (no significant inferiority of AF), AF is presented as the recommended default configuration; if either
  scale shows a significant inferiority, M6PM is kept and the cost–interpretability trade-off is reported.
- **Blind-before-key sequence:** the script writes all aggregates keyed by code (117 rows) to
  `E12_6_panel_stats.csv` and to the frozen copy `E12_6_panel_stats_blind.csv`, computes the SHA-256 of that
  copy (first 16 hex digits printed to the console), and only then reads the key and appends the rows of
  section `unblinded`. The full SHA-256 is written to the run log of the authors' working tree (not released) in the key-read
  entry, i.e. immediately
  after the key file was read (`scripts/50_panel_aggregate.py`); in round 3 the hash line is logged before
  the key is opened.
  - SHA-256 of `E12_6_panel_stats_blind.csv`:
    `735b077adc18ad408b1f070bbfb441c1a9ec77287d1e91f35a0e9ed6dd396f75`
  - key read: 2026-11-13 10:24:25 (UTC+9).
- Outcome of the rule: "AF recommended default (no significant inferiority on coherence/distinctiveness)".
- `E12_6_panel_sensitivity.csv` (`scripts/55_e12_6_sensitivity.py`) repeats the contrasts on rater
  subsets (leave-one-rater-out and a two-rater subset). It is a sensitivity analysis, not the registered one.

## Analysed inputs
SHA-256 of the four completed workbooks used by the registered run (the workbooks themselves contain the
exemplar review texts and are not released):

| rater | SHA-256 |
|---|---|
| r1 | `baf4a171a82ea9840a08f2df9b9d3b8c864659022c9e6a2283f0a3ce1abd73ae` |
| r2 | `b18bac42fd1c79492259a20e1bd21855a0b37c7fb85ef930684a02bfc885dcb0` |
| r3 | `5f5317575cd607ff0af70f63f28ba84b10c9b307e5b6e6b8b95fb2be6555f492` |
| r4 | `223d1021e8d331d070de606c7c959e068fb20c5f687509712fb255df0d1a3779` |

## Deviations and limitations
- The second exemplar set does not hold the reviews it was designed to hold (reviews near a cluster
  boundary). It holds the most-separated reviews of each cluster, and the instruction sheet described the
  exemplars of all items as drawn at random or close to the boundary. See "Erratum" below.
- Before the registered run, the manuscript-writing side computed informal descriptive statistics from
  the completed workbooks; because one code carries 60 of the 90 items, the code-to-model mapping could be
  inferred at that point. Rating collection had already finished, and the decision rule, the rater set and
  the analysis scripts were fixed beforehand and were not changed. All reported numbers are those of the
  registered run.
- The first electronic copy of rater r1's workbook passed to the analysis had an incorrect Theme Label
  column (scale columns intact); the corrected copy designated by the corresponding author (hash above)
  was analysed.
- Most-separated items share the keyword profile of a main-block item, so a rater can recognise that two
  items belong to the same cluster; block order was counterbalanced and the repetition was announced in
  the instructions.
- Round 1 used centroid-nearest exemplars, a fixed presentation order and no blinding; comparisons between
  rounds are therefore descriptive only.

## Erratum: the exemplar set labelled `boundary`
The second exemplar set of this round was designed as a set of reviews near a cluster boundary and is
labelled `boundary` in the data files and scripts. The set that was built, shown and rated consists of the
reviews most clearly separated from the neighbouring clusters. The documents of this release therefore call
it the **most-separated exemplars**; the data files and scripts are unchanged.

- Intended: the 8 reviews of a cluster that lie nearest to the boundary between the cluster and its nearest
  neighbouring cluster of the same polarity group.
- Built: `scripts/36_e12_5_exemplars.py` computes for every cluster member x the signed margin
  m = d(x, own centroid) − min d(x, centroid of another cluster of the same polarity group) (line 327) and
  keeps the first 8 members of an ascending sort of m (line 328, `np.argsort(margin)[:N_EX]` with
  `N_EX = 8`); no absolute value is taken. m is negative when x is closer to its own centroid than to the
  nearest other centroid, and close to zero when x is about equally close to the two. The 8 smallest values
  are therefore the 8 most negative ones, and the set holds the most-separated reviews; near-boundary
  reviews would be those with the smallest |m|.
- Mean signed margin of the three exemplar sets (`mean_margin` in `E12_5_exemplar_auto.csv`, the mean of m
  over the 8 reviews of a set; below: mean over the 30 clusters of a model, with the smallest and the
  largest cluster value in parentheses):

| model | most-separated (`boundary`) | centroid-nearest (`centroid`) | random (`random`) |
|---|---|---|---|
| M6PM | -0.273 (-0.466 to -0.158) | -0.149 (-0.395 to -0.033) | -0.068 (-0.175 to +0.017) |
| AF | -0.375 (-0.536 to -0.254) | -0.250 (-0.463 to -0.076) | -0.136 (-0.282 to -0.036) |

- In each of the 60 clusters the mean margin of the most-separated set is negative and lower than that of
  the centroid-nearest set and of the random set of the same cluster. All 480 reviews of the set (60
  clusters × 8, of which the 240 M6PM reviews were rated) have m < 0; the largest values are -0.151 (M6PM)
  and -0.246 (AF). The individual values of m were recomputed for the row indices in
  `E12_5_exemplar_indices.csv` from the SBERT embeddings and the cluster labels, which are not part of this
  release.
- Tie at the 8th place: in 59 of the 60 clusters the 8 smallest signed margins are uniquely determined. In
  one cluster (M6PM, Chicago, cluster 5; 1,151 members) seven members lie below the 8th-smallest value and
  the next seven members (ranks 8 to 14) share that value to within floating-point rounding (m = -0.3446).
  The sort had no tie rule, and one of these seven was stored, at position 8 of the list. The seven are
  different reviews with the same preprocessed text, so the tie determined which of these review texts was
  shown as the eighth review of that item. Two further members with that preprocessed text lie within 1e-7
  of the value (ranks 7 and 15); the one at rank 7 is in the stored set.
- What the raters were told: the instruction sheet of every workbook contained one note (two sentences) on
  how the exemplars were chosen, which referred to the 8 reviews of each item (translation under "Scales and instructions";
  Korean text in `scripts/51_e12_5_build_workbooks.py`, lines 216-217). It said that the reviews are not
  close to the cluster centre and that they were drawn at random from the cluster or are close to the
  boundary. For the 30 most-separated items this was inaccurate: all 240 reviews have m of -0.151 or lower,
  and the mean cosine similarity of the set to its own centroid (`mean_cos_to_centroid` in
  `E12_5_exemplar_auto.csv`, mean over the 30 M6PM clusters) is 0.619, between the centroid-nearest set
  (0.751) and the random set (0.520); 17 of the 240 reviews also belong to the centroid-nearest set of
  their cluster. The exemplar-set type of an item was not shown, and the transition between the blocks was
  not marked.
- The contrast planned as boundary vs random (registered analysis: section `exemplar_effect` in
  `E12_6_panel_stats.csv`; sensitivity analysis: `M6PM_boundary_minus_random` in
  `E12_6_panel_sensitivity.csv`) compares most-separated with random exemplars of the same cluster. It is not a comparison of near-boundary with random exemplars.
- Two facts that concern the main contrast (A vs B on the random items): the random sets of both models
  were drawn by the same rule, among the cluster members other than the 8 most-separated ones (in none of
  the 60 clusters does a review belong to both sets); and the note on the exemplars appeared in the
  instruction sheet of every workbook and referred to all 90 items.
- Names that were not changed: no value or identifier in the data files was changed (see "Data
  dictionary"); in particular the frozen blind snapshot `E12_6_panel_stats_blind.csv` keeps the SHA-256
  given under "Registered analysis". The released scripts keep their identifiers (`boundary`, `b_boundary`,
  `bnd_sel`, `bnd`, `bcode`, `block_b`, `random_minus_boundary_mean`, `M6PM_boundary_minus_random`) and the
  texts written when the panel was designed and analysed, which describe the set as a boundary set:
  `scripts/36_e12_5_exemplars.py`, lines 9-10 (docstring), 323, 329 and 403 (comments);
  `scripts/50_panel_aggregate.py`, lines 12 (docstring), 200 (comment), 120 (text of a `note` cell) and
  245 (assertion message);
  `scripts/51_e12_5_build_workbooks.py`, lines 7 (docstring) and 216-217 (the instruction text);
  `scripts/55_e12_6_sensitivity.py`, lines 10 (docstring) and 77 (comment); and three check labels in
  `scripts/14_collect_and_verify.py`, lines 430, 550 and 562 (they begin "E12-5 composition 30 random x 2
  codes + 30 boundary x 1 code", "E12-6 item means A-rand / B-rand / B-bound" and "E12-6 M6PM
  random-boundary"). In all these places "boundary" stands for the most-separated set.

## Data dictionary
The names and values in the data files are those used when the panel was designed and analysed; none was
renamed. Wherever a name or value listed here contains `boundary`, it refers to the most-separated
exemplars (see "Erratum"); the one unrelated name is listed last.

- `set_type` (in `E12_5_panel_items.csv` and `E12_6_item_means.csv`: the 90 rated items, 30 A `random`,
  30 B `random`, 30 B `boundary`; in `E12_5_exemplar_indices.csv` and `E12_5_exemplar_auto.csv`: three sets
  for every cluster of both models, 60 rows per value):
  - `random` = 8 reviews drawn uniformly without replacement among the cluster members other than the 8 of
    the `boundary` set;
  - `boundary` = **the most-separated set**: the 8 cluster members with the smallest signed margin m. This
    value does not denote reviews near a cluster boundary. Rated for M6PM only; the AF rows with this value
    in the two exemplar files were not shown to raters;
  - `centroid` = the 8 members nearest to the cluster centroid (the round-1 rule); in the two exemplar files
    only, not rated in round 2.
- `row_indices` (`E12_5_exemplar_indices.csv`): the 8 row indices (0-based) of a set in the preprocessed
  sample of the city, in the stored order; for the rated items this is the order in which the reviews were
  shown.
- `mean_margin` (`E12_5_exemplar_auto.csv`): mean of the signed margin m over the 8 reviews of a set,
  rounded to 4 decimals; m = d(x, own centroid) − min d(x, centroid of another cluster of the same polarity
  group), cosine distance. A negative value means closer to its own centroid than to the nearest other
  centroid of the same polarity group. The other statistics of that file: `n` (number of reviews, 8),
  `mean_cos_to_centroid` (mean cosine similarity of the 8 reviews to their own cluster centroid),
  `keyword_hit_rate` (share of the 8 reviews whose preprocessed text contains at least one of the cluster's
  top-10 keywords), `mean_len_words` (mean number of words per review).
- `block` (`E12_5_rater_order_r1..r4.csv`): `a_main` = the 60 items with random exemplars; `b_boundary` =
  the 30 items with most-separated exemplars.
- `scope` (`E12_6_panel_stats.csv`, `E12_6_panel_stats_blind.csv`): `boundary` (section `agreement`) and
  `B/boundary` (section `descriptives`) = the 30 items with most-separated exemplars.
- Contrast between the two exemplar sets (same two files): section `exemplar_effect`, metrics
  `random_minus_boundary_mean`, `d_z`, `wilcoxon_W` and `wilcoxon_W_pratt`. These rows carry `scope` = `B`
  (the model code of the 30 cluster pairs), not `boundary`. `random_minus_boundary_mean` = mean over the 30
  same-cluster pairs of (item mean with random exemplars − item mean with most-separated exemplars); a
  negative value means that the most-separated items were rated higher.
- `metric` = `M6PM_boundary_minus_random` (`E12_6_panel_sensitivity.csv`): the same contrast with the
  opposite sign (most-separated − random), for each rater subset.
- `note` cells containing "15 random + 30 boundary" (`E12_6_panel_stats.csv` and
  `E12_6_panel_stats_blind.csv`: the three rows `last45_minus_first45_mean` of section `order`): 15 items
  with random and 30 items with most-separated exemplars.
- `panel_responses_r1..r4.csv` have no set-type column; the set type of a rating is obtained by joining on
  `item_id`.
- `cluster_id`: merged cluster 1–10 within city and model (1–5 positive, 6–10 negative). `model_code`: A or
  B, resolved in `E12_5_key.csv`.
- Unrelated to the exemplar sets: `neu_boundary_share`, a column of `results_csv/E12_2_metrics.csv` and a
  value of `metric` in `results_csv/E12_2_stats.csv`. It belongs to the sensitivity analysis with 3-star
  reviews (E12-2) and is the share of neutral SOM nodes whose 8-neighbourhood contains both a positive and
  a negative node. In the scripts it is computed by `neu_boundary()` in `scripts/e12_common.py` and used in
  `scripts/46_e12_2_m10_3class.py` and `scripts/47_e12_2_train_dasom_3class.py`. A node is neutral here when
  3-star reviews are its largest class or when two classes tie for the largest count (`node_polarity3()`);
  `results_csv/E12_2_neutral_nodes.csv` lists these nodes with their three counts (22 of the 24 are ties).
