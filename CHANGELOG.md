# Changelog

## v1.1.0 — second revision

Added
- Second-round blind expert panel (`human_eval/round2/`): per-rater responses (anonymous ids r1–r4),
  design files (items without review texts, presentation orders, theme-label candidates, exemplar
  indices, blind key), aggregation outputs including the blind snapshot frozen before the key was read
  (`E12_6_panel_stats_blind.csv`, SHA-256 in `SHA256SUMS.txt`), rater-subset sensitivity analysis, and
  the protocol (`protocol_round2.md`).
- Naming of the second exemplar set of that panel: the documents call it the **most-separated exemplars**
  (the 8 reviews of a cluster with the smallest signed margin m = d(review, own centroid) − d(review,
  nearest other centroid of the same polarity group)). The data files keep the original value
  `set_type = boundary`; it does not denote reviews near a cluster boundary. The protocol contains an
  erratum that describes how the selection differed from the intended near-boundary set (ascending sort
  of the signed margin, mean margins, one tie at the 8th place, wording of the rater instructions) and a
  data dictionary.
- Third-round expert panel on boundary reviews (`human_eval/round3/`), rated by the same four raters:
  72 items per rater = 60 boundary items (for each of the 30 merged clusters of each model, the 8 reviews
  with the smallest absolute margin |m|) and 12 second-round random-exemplar items shown again with the same keywords and reviews.
  The folder holds the per-rater responses (`panel3_responses_r1..r4.csv`), the design files (items
  without review texts, exemplar indices, selection checks, margin audit, positions of the additional
  masking, presentation orders with their draw record, workbook build record, design freeze, blind key),
  the registration, extraction and session records, the blind snapshot frozen before the key was read
  (`E12_7_panel_stats_blind.csv`, SHA-256 in `SHA256SUMS.txt`), the registered final table
  (`E12_7_panel_stats.csv`), the item means, five post hoc tables (`E12_7_stage2_*.csv`: agreement by
  round, leave-one-rater-out sensitivity, repeated reviews, item notes, session facts; computed after the
  key had been read and labelled `POST_HOC` in every row), and the protocol (`protocol_round3.md`). In the
  round-3 files `set_type = boundary` denotes reviews near a cluster boundary.
- Check of the universal-theme definitions (code check C6): `results_csv/E12_7_C6_universal_by_run.csv`,
  `E12_7_C6_universal_summary.csv`, `E12_7_C6_regression.csv` and `E12_7_C6_tie_resolutions.csv` recompute
  every universal-theme count under both matching rules (one-to-one rule, best-match rule), both
  keyword-set sizes (top 10, top 15) and four thresholds, and compare each stored count with the rule that
  produced it. `results_csv/UNIVERSAL_THEMES.md` defines the two rules, lists the file that holds each
  count and documents the four tables.
- Tables of the code checks C2–C4 (`57_e12_7_code_checks.py`): `results_csv/E12_7_final_K_by_run_family.csv`
  (final number of merged clusters against the target, per run family and model),
  `E12_7_E12_2_final_K_distribution.csv` (final number of clusters of the three-class merge) and
  `E12_7_universal_themes_by_seed.csv` with `E12_7_universal_themes_summary.csv` (universal themes per seed
  under the best-match rule; the M10 rows of the resample seeds are deterministic CPU re-fits).
- `results_csv/E12_2_neutral_nodes.csv` and `E12_2_neutral_node_summary.csv`
  (`65_e12_2_neutral_node_composition.py`, post hoc): the 24 map nodes labelled neutral in the 93 maps of the
  analysis with 3-star reviews, each with its numbers of positive, 3-star and negative reviews. A node is
  labelled neutral when 3-star reviews are its largest class or when two classes tie for the largest count
  (`node_polarity3()` in `e12_common.py`); 22 of the 24 nodes are ties, 18 of them with equally many positive
  and negative reviews and fewer 3-star reviews, and 2 nodes have 3-star reviews as their largest class.
  The columns `n_neu_nodes`, `neu_node_share`, `neu_boundary_share`, `neu_any_nonneu_nb_share`,
  `neu_review_recall`, `neu_node_review_share` and `n_neu_clusters` of `E12_2_metrics.csv`, and the rows of
  these metrics in `E12_2_stats.csv`, are based on every node labelled neutral, ties included. The note column
  of `E12_7_final_K_by_run_family.csv` states this rule.
  Columns of the node table: `n_positive`, `n_3star`, `n_negative`, `n_reviews` (reviews of the node),
  `share_3star`, `kind` (`strict_3star_plurality`: 3-star reviews are the single largest class; `tie_pos_neg`:
  positive = negative, 3-star fewer; `tie_with_3star`: 3-star ties with positive or negative for the largest
  count; `tie_three_way`), `on_pos_neg_boundary` (the 8 neighbouring nodes include a positive and a negative
  node), `labels` (where the node labels come from: archived, or the deterministic re-fit of the classical
  SOM) and `label` (the post-hoc marker). The summary table gives the same counts per model and, in
  `max_share_of_3star_reviews_in_*`, the largest share of a map's 3-star reviews that falls into such nodes.
- `results_csv/E11_M10_primary_seed.csv` (`33_e11_m10_primary.py`): the classical SOM on normalized SBERT
  input, seed 42, on the primary samples of the three cities; the M10 row of Table 6 and the M10 bars of
  Fig. 3. The verification script already read this file.
- E12 sensitivity analyses of the second revision (`results_csv/E12_*`, `S_reviews_by_year_pivot.csv`):
  review-date range, raw vs lemmatized input, natural rating distribution including 3-star reviews,
  SOM grid size × merge K for all three models, sub-themes of the largest negative cluster, runtimes.
  `E12_1_stats.csv` gives the Wilcoxon method used for each row and an exact sign-flip p-value where ties
  force a normal approximation.
- Manuscript Fig. 2–7 of the second revision (`figures/E12/manuscript_R2/`, `66_manuscript_figures_r2.py`): each figure as
  PNG (300 dpi) and PDF (vector; fonts embedded, text kept as text; in Fig. 4 the heat-map cells and the colour
  bar are embedded 600-dpi images), and the plotted values of Fig. 3–7 in `Fig3_data.csv` … `Fig7_data.csv`
  (Fig. 2 is a drawing without data). The script reads the result tables and the run files and ties every plotted
  number of Fig. 3–7 to them by assertions; the layer sizes and settings written into Fig. 2 were checked against
  `04_dasom_v2.py` by reading the code. These files replaced earlier images of the same figures in the
  manuscript (those of the manuscript file of 24 November 2026); the drawing code of those earlier images is not
  among the project's scripts. The new files follow
  the layout, colours and wording of the earlier images, with these differences: Fig. 2 states the
  reconstruction loss as ‖x − x′‖² / d (batch mean), as in the code; in Fig. 3 the dashed line at 0.50 and its
  label "chance" are removed from the purity panel; in Fig. 7 the title inside the image is removed, the two
  columns that enter the universal-theme criterion (New York–Chicago, New York–Los Angeles) are printed in bold
  instead of the mean column and are set off by a vertical line, and one printed value is corrected (see
  Corrected). Image sizes, font sizes and margins differ slightly in Fig. 2, 3 and 7. Fig. 4 and 5 differ from
  the earlier images in a small share of their pixels (0.5 % and about 2 %; Fig. 5 is also one pixel row
  shorter); no difference in content was found. The Fig. 6 image is pixel-identical. Fig. 1 (pipeline overview,
  no data) is not included.
- The five base pipeline scripts that the experiment scripts call and that v1.0.0 did not contain:
  `01_preprocessing.py`, `02_tfidf_vectorizer.py`, `03_sbert_embedding.py`, `05_evaluation_v2.py` and
  `06_sbert_baselines.py`. They are released as they were run (identical apart from line endings); the README lists wording
  inside them that predates the manuscript, the preprocessing and vectorisation settings, and the conditions
  for running the pipeline.
- `configs/validator_snapshots.md`: SHA-256 fingerprints of the two archived sentiment-validator snapshots
  (`model.safetensors` only), the upstream commits they were converted from, the conversion date and environment.
- `67_e12_3_regression_ari.py`: computes the three agreement columns of `results_csv/E12_3_regression.csv`
  (adjusted Rand index of the node labels and of the merged partitions, share of changed node labels), which had
  been computed outside any script; the stored values are reproduced and the verification script checks them.
- `figures/E12/manuscript_R2/LICENSE_NOTE.md` and the License section of the README: the figure images are not
  covered by the MIT License.
- README sections on the reproducibility of the trained runs (same seed does not give the same partition; state
  of the training script at the time of the runs; default-parameter BERTopic; Silhouette subsamples) and on the
  round-1 panel (composition, rater codes, where the rated items are).
- Scripts `33`–`53`, `55`, `57`–`67` and `e12_common.py`; per-figure data for Supplementary Fig. S6.
- `.gitattributes` (`* -text`): Git does not convert line endings on checkout, so that the SHA-256 values in
  the `SHA256SUMS.txt` files hold for a clone on any system.

Changed
- `README.md`: mapping table extended (Table 10 with its third-round rows, Section 5.11, Supplementary
  Tables S4–S12, Supplementary Fig. S6, universal-theme counts under both rules, final number of merged clusters and universal themes by seed,
  manuscript Fig. 2–7),
  section on the third
  round, data notice extended; the verification script now runs 248 checks.
- `scripts/36_e12_5_exemplars.py` (new in v1.1.0): in the released copy, examples in comments and in one docstring
  that quoted fragments of reviews or names of persons are removed (17 lines). Apart from the two relativised
  path lines, no executable statement differs from the file pinned by the round-3 design freeze.
- `supp_data/README.md`: the table reference of `E2_best_settings.csv` and the sentence on the reproduction
  scripts are corrected (see Corrected).
- `scripts/14_collect_and_verify.py`: checks for the E12 analyses, the third-round panel, code check C6,
  the post hoc tables, and the data and image files of manuscript Fig. 2–7 added.
- `configs/experiment_manifest.json`: blocks for the second revision (models, seed systems, second- and
  third-round panels, universal-theme rules, manuscript figures, number of automated checks); the entries of
  the sentiment validators point to `configs/validator_snapshots.md`.

Corrected
- **Rating mode in the round-1 human-evaluation protocol (`human_eval/protocol.md`, and the template in
  `scripts/30_e11_human_eval_extras.py`).** v1.0.0 described the mode as "remote, file-based, individual"
  with "no joint/face-to-face sessions". That wording had been inferred from file records when the note
  was generated and was wrong: the ratings were collected in separate, individually scheduled and
  supervised sessions with no communication among raters (confirmed by the corresponding author,
  2026-11-13). Wording that presupposed a remote return of the workbooks was adjusted accordingly.
- **Universal-theme counts: two rules, one value not to be used.** The counts of the primary run (7 of 10
  and its threshold series) follow the one-to-one rule on top-15 keywords; all other reported counts follow
  the best-match rule on top-10 keywords. Every stored count is reproduced under its own rule
  (`E12_7_C6_regression.csv`), and no result file was changed.
  `results_csv/E11_seed_representativeness.csv` is unchanged from v1.0.0; in its row
  `section = universal_summary`, `percentile_of_seed42` = 75 places the one-to-one count of the primary
  run (7) in the distribution of best-match counts and is not to be used. Like for like, the primary run
  has 8 universal themes under the best-match rule (20 resample sets: 15 below, 3 equal, 2 above) and 7
  under the one-to-one rule (20 resample sets: 3 to 6). The one-to-one count also depends on the order in
  which exact ties are resolved (`E12_7_C6_tie_resolutions.csv`). Details are in
  `results_csv/UNIVERSAL_THEMES.md`.
- **Manuscript Fig. 7, first matched theme, Chicago–Los Angeles overlap: 0.76, not 0.77.** The top-15 keyword
  sets of the Chicago and Los Angeles clusters matched to this theme share 13 of their 17 distinct terms
  (13/17 = 0.7647), which the figure now prints as 0.76. The earlier image printed 0.77, which is what rounding
  the stored three-decimal value 0.765 to two decimals gives. No result file is affected: `results_csv/E7_theme_matching.csv` holds 0.765 as in v1.0.0, and
  `figures/E12/manuscript_R2/Fig7_data.csv` holds the unrounded values. The overlap is not part of the
  universal-theme criterion, and no count or conclusion changes.
- **Base pipeline scripts were missing from v1.0.0.** The v1.0.0 README described `scripts/` as "all pipeline +
  experiment scripts" and the repository as containing "the complete experiment code". The base pipeline scripts
  `01_preprocessing.py`, `02_tfidf_vectorizer.py`, `03_sbert_embedding.py`, `05_evaluation_v2.py` and
  `06_sbert_baselines.py`, which the released experiment scripts import or start, were not in v1.0.0; v1.1.0 adds
  them. `supp_data/README.md` said that reproduction scripts for every file ship in `scripts/`; those scripts
  could not be imported without the missing files, and they need raw data and run files that are not released.
- **Validator fingerprints were not in v1.0.0.** The v1.0.0 manifest said of the primary validator "SHA-256 in
  manuscript"; the fingerprints were in neither the manuscript nor the repository. They are now in
  `configs/validator_snapshots.md`.
- **Round-1 panel composition in script headers.** The header of `13_human_eval_prep.py` ("3 authors + 1
  external hotel-management professor") and the rater names `author1`–`author3` in scripts 13, 17 and 18 describe
  the plan, not the panel: none of the four raters is an author of the manuscript (statement of the
  corresponding author, 4 December 2026; see the header of `19_finalize_E8_panel.py` for the change of plan).
  The script files are left as released in v1.0.0; the README states the facts.
- **Wording of the README.** The statement that raters appear only as codes now adds that one round-1 code
  (`hotel_prof`) denotes an occupation. The Data notice no longer calls all released files aggregate numerical
  outputs. `supp_data/README.md` referred to the model-comparison table as Table 3, its number in the original
  submission; it is Table 6 of the revised manuscript.

## v1.0.0 — first revision
Initial release (experiment families E0–E11, round-1 human evaluation).
