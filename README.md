# SBERT-DASOM — Reproducibility Package

Reproducibility package for a manuscript under review at *Knowledge-Based Systems*.

This repository contains the experiment code (the base pipeline scripts, the DASOM model script and the
experiment and analysis scripts), the numerical result files, the anonymized human-evaluation rating data of
the three expert-panel rounds, per-figure data files, and the image files of manuscript Fig. 2–7. It contains
**no review texts, no raw data, no trained-model files, no manuscript text other than the labels inside the
figure images, and no names, contact data or account names of any person** (see Data notice below). Raters and
the session supervisor appear only as codes, and one of the round-1 rater codes (`hotel_prof`) denotes an
occupation; the third-round
session records give the date, time and place of each session per rater code and quote statements of the
corresponding author.

Release history is in `CHANGELOG.md` (v1.1.0 adds the second-round blind expert panel, the third-round
panel on boundary reviews, the E12 sensitivity analyses of the second revision, the check of the
universal-theme definitions, manuscript Fig. 2–7 with their drawing script, the five base pipeline scripts that
v1.0.0 lacked and the SHA-256 fingerprints of the sentiment-validator snapshots, and corrects the rating-mode
statement of the v1.0.0 protocol note).

## Contents

```
scripts/         the base pipeline scripts (01_preprocessing, 02_tfidf_vectorizer, 03_sbert_embedding, 04_dasom_v2,
                 05_evaluation_v2, 06_sbert_baselines) and the experiment and analysis scripts (paths relativized;
                 see Environment). The run artefacts under runs/ and models/ are not included
configs/         experiment_manifest.json — seeds, hyperparameters, merge/collapse rules;
                 validator_snapshots.md — SHA-256 fingerprints of the two sentiment-validator snapshots
results_csv/     every numerical result CSV (E0–E12 experiment families); UNIVERSAL_THEMES.md defines
                 the two universal-theme rules and documents the E12_7_C6_* and E12_7_universal_themes_* tables
supp_data/       full parameter sweeps, per-seed raw pairs, TOST/mixed-model outputs (see its README)
human_eval/      round 1: anonymized 30x4 rating matrix + written protocol (anonymous rater ids only)
human_eval/round2/  round 2 (blind panel): per-rater responses, design files (items without review
                 texts, presentation orders, blind key), aggregation outputs incl. the frozen blind
                 snapshot, protocol (with erratum and data dictionary), SHA256SUMS.txt
human_eval/round3/  round 3 (boundary reviews, blind panel): per-rater responses, design files (items
                 without review texts, selection checks, presentation orders, design freeze, blind
                 key), registration, extraction and session records, aggregation outputs incl. the
                 frozen blind snapshot, post hoc tables (E12_7_stage2_*), protocol, SHA256SUMS.txt
figures_data/    data files of the figures drawn by scripts 15, 21 and 48 (fig*_data.csv; those of script 48 are
                 the plotted grids taken from the summaries of script 43)
figures/E12/manuscript_R2/  manuscript Fig. 2–7 of the second revision as PNG (300 dpi) and PDF (vector, text kept
                 as text; in Fig. 4 the heat-map cells and the colour bar are embedded 600-dpi images), with
                 the plotted values of Fig. 3–7 (Fig3_data.csv … Fig7_data.csv); drawn by
                 scripts/66_manuscript_figures_r2.py; LICENSE_NOTE.md: the image files are not under the MIT License
requirements.txt pinned environment (torch 2.5.1+cu121 — do not upgrade; reproducibility pin)
```

## Environment / installation

Python 3.10, CUDA 12.1 GPU (24 GB used originally). `pip install -r requirements.txt`.
Scripts read three environment variables (defaults in parentheses):
`SBERTDASOM_ROOT` (`.`) — workspace with `runs/`, `models/`, `outputs/`;
`SBERTDASOM_DATA` (`./data_raw`) — raw review CSVs (not redistributable, see Data notice);
`SBERTDASOM_PIPELINE` (`./scripts`) — location of the base pipeline scripts (`01_preprocessing.py`,
`02_tfidf_vectorizer.py`, `03_sbert_embedding.py`, `04_dasom_v2.py`, `05_evaluation_v2.py`,
`06_sbert_baselines.py`; all six are in `scripts/`).
The relative defaults do not work for the training scripts; see "Running the pipeline" below.
`torch==2.5.1+cu121` is a hard pin: the archived sentiment-validator weights are loaded from local
safetensors converted under this version, and the seeding and determinism settings of the training script were
set under it (they do not make GPU training bit-reproducible; see "Reproducibility of the trained runs").
The scripts write to and read from `outputs/` under `SBERTDASOM_ROOT`; the files in `results_csv/`,
`human_eval/` and `figures_data/` are the archived copies of those outputs.
`66_manuscript_figures_r2.py` writes to `figures/E12/manuscript_R2/` under `SBERTDASOM_ROOT` (or to the folder
given with `--out`). It reads result tables in `outputs/`, three figure data files in `figures/`
(`fig_E0_model_bars_data.csv`, `fig_E0b_som_heatmaps_data.csv`, `fig_E6_attention_data.csv`; archived here in
`figures_data/`) and the run files under `runs/` and `models/`. Because the run files are not included, the
script cannot be re-run from this repository alone. It also writes TIFF and SVG files, which are not part of
the release. It needs Pillow, which is installed with matplotlib. In `Fig3_data.csv` and `Fig6_data.csv` the
`source` column gives the working-tree path of the table (`outputs/…`; the same file is in `results_csv/`
here), and in `Fig5_data.csv` it gives the file name only; `Fig4_data.csv` and `Fig7_data.csv` have no such
column, and their sources are named in the mapping table below.
`14_collect_and_verify.py` runs all 248 checks in the authors' working tree. It reads the tables from
`outputs/` and the figure files from `figures/`, and skips a check whose input tables are absent: on the
release as laid out here only two checks run (the listing of the figure folder and the format of the image
files), and with `results_csv/` and `supp_data/` copied to `outputs/` and `figures_data/` to `figures/`,
73 checks run (all eight checks of the manuscript figures among them). The checks of the panel rounds need
files that are not released (review texts, run log) and stop with an error if only the released panel tables
are placed under `outputs/E12/`.

### Preprocessing and vectorisation settings

These values are read from the base pipeline scripts in `scripts/`.

- Text preprocessing (`01_preprocessing.py`): spaCy with the English model `en_core_web_sm` (parser and NER
  disabled); contraction expansion, negation joining, lemmatisation; a token is kept if it is tagged NOUN, ADJ,
  VERB or ADV and is at least 2 characters long; spaCy stop words and 61 hotel-domain stop words
  (`HOTEL_STOPWORDS` in the script) are removed. Negation-joined tokens (`not_…`, `no_…`, `never_…`,
  `without_…`) are kept as written, without the part-of-speech and stop-word filters; every other token must
  consist of letters only.
- Analysis sets: reviews with fewer than 3 tokens after preprocessing are dropped (`min_tokens` in
  `01_preprocessing.py`). This step reduces each 20,000-review sample to the analysis set (18,171 New York,
  17,853 Chicago and 17,867 Los Angeles reviews in the primary run).
- spaCy itself is pinned in `requirements.txt` (3.8.11). The model `en_core_web_sm` is not a PyPI package and is
  not listed there; install it with `python -m spacy download en_core_web_sm`. The authors' environment holds
  model version 3.8.0.
- TF-IDF for M1–M3 (`02_tfidf_vectorizer.py`): 5,000 features, 1–2-grams, `min_df` 5, `max_df` 0.95, sublinear
  term frequency.
- Embeddings (`03_sbert_embedding.py`): `all-MiniLM-L6-v2`, input = the preprocessed text, maximum sequence length
  256, L2-normalised. The model is fetched by name, without a pinned revision.
- `05_evaluation_v2.py` imports seaborn, which is not listed in `requirements.txt` (it is installed as a
  dependency of pingouin), and creates a folder `figures/` in the current directory when it is imported.

### Wording inside the base pipeline scripts that predates the manuscript

The five base pipeline scripts added in v1.1.0 (01, 02, 03, `05_evaluation_v2`, `06_sbert_baselines`) are
released as they were run: they are identical to the files of the runs apart from line endings (none of them
contains a path that needed treatment). Some texts in them are the wording of the runs and not the definitions
of the manuscript:

- `02_tfidf_vectorizer.py` labels the negative class "1-3★" in a console summary, and its module docstring says that the
  5,000-feature setting was taken over from "Paper 2". In the manuscript the negative class is 1–2 stars and
  3-star reviews are excluded from the balanced samples; the label is printed text and does not enter the
  computation. "Paper 2" is an internal reference to earlier work.
- `03_sbert_embedding.py` ends by suggesting `04_dasom.py` as the next step. That is an earlier model script,
  not part of this release; the model script of the reported runs is `04_dasom_v2.py`.
- The header of `06_sbert_baselines.py` shows calls with folders `set1`–`set3` of an earlier layout. In the
  reported runs it is called per city by `run_E0.py`, and its function `compute_metrics` is imported by the
  experiment scripts.
- `05_evaluation_v2.py` selects the merge sizes by maximum Silhouette when it is called without `--optimal_k`;
  the reported runs fix 5 + 5 (`--optimal_k 10`). The docstring of `03_sbert_embedding.py` describes a second
  embedding of the cleaned raw text; the runs skipped it (`--skip_clean`).

### Running the pipeline (paths, raw files, order)

In the layout of this release only `--help` of `00_build_city_dataset.py`, `run_E0.py`, `07_significance_seeds.py`,
`08_ablation_components.py`, `08b_merge_comparison.py`, `09_baseline_sweeps.py`, `04_dasom_v2.py` and the five
base pipeline scripts was tested (with the paths set as described here). No script was run on data in this layout.

- Paths. Put the raw review files in one folder and set `SBERTDASOM_DATA` to it. Place the contents of this
  repository in a folder named `revision_knosys` inside that folder, set `SBERTDASOM_ROOT` to that folder and
  `SBERTDASOM_PIPELINE` to its `scripts` folder. Give all three as absolute paths. The reasons:
  `00_build_city_dataset.py` writes the samples to `<SBERTDASOM_DATA>/revision_knosys/data_proc`, while
  `run_E0.py` reads them from `<SBERTDASOM_ROOT>/data_proc`, where `07_significance_seeds.py` also writes and
  reads its pool file `{city}_pool.csv` (built from the raw files under `SBERTDASOM_DATA`); and the training
  scripts start the base pipeline scripts inside each run folder, where the relative defaults do not resolve.
- Raw files. `00_build_city_dataset.py` expects `ny\Hotel_NY_final.csv`, `Hotel_Chicago_1.csv`,
  `Hotel_Chicago_2.csv`, `la\Hotel_LA_1.csv` and `la\Hotel_LA_2.csv` under `SBERTDASOM_DATA` (the names are
  written with Windows path separators), with the columns `text`, `score` and `published_at_datetime` and,
  where present, `place_name` and `lang`.
- Order. (1) `00_build_city_dataset.py --city {nyc,chicago,la}` filters the reviews of a city and writes the
  balanced sample. (2) `run_E0.py --city …` makes the primary run of a city: preprocessing (01), TF-IDF (02),
  embeddings (03), the DASOM variants (`04_dasom_v2.py`), evaluation and polarity-aware merge
  (`05_evaluation_v2.py`) and the baselines (`06_sbert_baselines.py`). (3) `09_baseline_sweeps.py`,
  `07_significance_seeds.py`, `08_ablation_components.py`, `08b_merge_comparison.py` and the later scripts produce
  the other result families; the header of each script gives its inputs and arguments. (4)
  `14_collect_and_verify.py` checks the result tables.
- The sentiment validators are loaded from local snapshots that `convert_models_to_safetensors.py` creates; their
  fingerprints and the upstream commits are in `configs/validator_snapshots.md`.

### Reproducibility of the trained runs

- Same seed, not the same partition. Training on a GPU was not bit-reproducible.
  `results_csv/E12_3_regression.csv` compares, for the 10 × 10 map and seed 42, a later re-training with the
  archived run on the same data (`67_e12_3_regression_ari.py` computes its three agreement columns). Simplified
  variant (rows `AF`), both runs made with the released training script (New York / Chicago / Los Angeles): merged purity
  differs by 0.0007 / −0.0020 / 0.0008, the adjusted Rand index is 0.59 / 0.70 / 0.92 between the merged
  partitions and 0.65 / 0.57 / 0.90 between the stage-1 node labels. Full model (rows `M6PM`), re-training against the primary
  run: purity differences −0.0055 / 0.0069 / 0.0005, adjusted Rand index 0.34 / 0.47 / 0.30 (merged) and
  0.29 / 0.19 / 0.25 (node labels); this comparison also includes the difference described in the next item.
  Comments in `04_dasom_v2.py` and `07_significance_seeds.py` that speak of identical runs or "full determinism"
  state the aim of the seeding settings, not this result.
- State of the training script. The primary runs (`runs/E0`) were made on 10–11 June 2026, before the `--seed`
  argument and the deterministic settings were added to the training script. The 60 seeded resample runs (E3,
  11–13 June 2026) and the component-ablation runs (E4, 13–18 June 2026) were made after that change. The
  released `04_dasom_v2.py` is the file as of 29 August 2026, which carries options added for later experiments.
  The file states of June 2026 were not kept, so the release cannot show line by line that this file is the
  code of those runs.
- Default-parameter BERTopic. Every row of `results_csv/E0_main_metrics.csv` carries seed = 42, but the
  `M9_bertopic` rows come from BERTopic with its default UMAP, which was given no random state (the Los Angeles
  row is empty: that default run failed). The tuned M9 results reported in the manuscript
  (`E2_best_settings.csv`, `09_baseline_sweeps.py`) use one UMAP reduction per city with random state 42. M8
  (HDBSCAN), default and tuned, runs on the 384-dimensional embeddings without UMAP.
- Silhouette subsamples. Silhouette is computed on a fixed subsample. In the main comparison
  (`E0_main_metrics.csv`) the DASOM variants M3–M6 and the merged M6-PM use 5,000 reviews
  (`05_evaluation_v2.py`), and M1, M2 and M7–M9 use 10,000 reviews (`compute_metrics` of
  `06_sbert_baselines.py`), as do the tuned M8 and M9 and M10. In the seeded result families every model,
  M6-PM included, uses `compute_metrics` (10,000 reviews).

## Table/figure → script + data mapping

| Manuscript item | Result file(s) | Producing script(s) |
|---|---|---|
| Corpus-construction table | `results_csv/E0_dataset_stats.csv` | `20_dump_dataset_stats.py` (build: `00_build_city_dataset.py`) |
| Star-vs-text validation (§4.2) | `results_csv/E1_rating_text_agreement.csv`, `E1_confusion_matrices.json` | `10_rating_text_agreement.py` |
| Main 3-city comparison table | `results_csv/E0_main_metrics.csv`, `E0_summary_3city.csv` | `run_E0.py` (+`04_dasom_v2.py`, `05_evaluation_v2.py`, `06_sbert_baselines.py`; M1/M2 purity patch: `patch_E0_m1m2_purity.py`) |
| Tuned density baselines | `results_csv/E2_best_settings.csv`; full sweeps in `supp_data/` | `09_baseline_sweeps.py` |
| Seeded significance + TOST | `supp_data/E3_seed_metrics.csv`, `E3_significance.csv`, `E_TOST_equivalence.csv` | `07_significance_seeds.py`, `16_strengthening_analyses.py` |
| Component ablation table | `supp_data/E4_component_ablation.csv` | `08_ablation_components.py` |
| Clean −attention ablation (2×2) | `supp_data/E9_clean_attention.csv` | `08_ablation_components.py` (`--uniform_alpha` arms), pre-flight `22_e9_preflight_checks.py` |
| Merge: polarity-aware vs naive | `results_csv/E5_merge_comparison.csv`, `E5_significance.csv`, `E5_keyword_quality.csv` | `08b_merge_comparison.py` |
| Attention stability | `results_csv/E6_attention_stability.csv` | `11_attention_stability.py` |
| Cross-city themes + τ/Hungarian appendix | `results_csv/E7_*.csv` incl. `E7_tau_sensitivity.csv`, `E7_hungarian_matching.csv` | `12_cross_city_themes.py`, `24_e7_appendix.py` |
| c-TF-IDF score figure data | `results_csv/E7_nyc_ctfidf_scores.csv`, `figures_data/` | `24_e7_appendix.py`, `15_paper_figures_revision.py` |
| Human evaluation, round 1 (κ/ICC) | `results_csv/E8_agreement_results.csv`, `E8_agreement_sensitivity.csv`, `E11_human_eval_stats.csv`; matrix and protocol in `human_eval/` | `13_human_eval_prep.py`, `17/18/19_*`, `30_e11_human_eval_extras.py` |
| **Human evaluation, round 2 — blind expert panel (Table 10)** | `human_eval/round2/E12_6_panel_stats.csv` (registered analysis), `E12_6_panel_stats_blind.csv` (frozen before the key was read; hash in `SHA256SUMS.txt` and in the protocol), `E12_6_item_means.csv`, `E12_6_panel_sensitivity.csv` (rater-subset sensitivity, not the registered analysis), `panel_responses_r1..r4.csv`, design files `E12_5_*`; protocol `protocol_round2.md` | `36_e12_5_exemplars.py` (items, blinding, orders), `51_e12_5_build_workbooks.py`, `49_extract_panel_responses.py`, `50_panel_aggregate.py`, `55_e12_6_sensitivity.py` |
| **Human evaluation, round 3 — boundary reviews (third-round rows of Table 10; Supplementary Tables S10–S12)** | `human_eval/round3/E12_7_panel_stats.csv` (registered analysis: third-round rows of Table 10 and Supplementary Table S10), `E12_7_panel_stats_blind.csv` (frozen before the key was read; hash in `SHA256SUMS.txt` and in the protocol), `E12_7_item_means.csv`, `panel3_responses_r1..r4.csv`; design files `E12_7_panel_items.csv`, `E12_7_exemplar_indices.csv`, `E12_7_exemplar_auto.csv`, `E12_7_selection_checks.csv`, `E12_7_margin_audit.csv`, `E12_7_mask_review_overrides.csv`, `E12_7_rater_order_r1..r4.csv`, `E12_7_rater_order_draws.csv`, `E12_7_workbook_build.json`, `E12_7_design_freeze.csv`, `E12_7_key.csv`; records `E12_7_workbook_receipts.csv`, `E12_7_extraction_manifest.csv`, `E12_7_session_log.csv`, `E12_7_session_log_addendum.csv`; **post hoc, not the registered analysis:** `E12_7_stage2_agreement.csv` (Supplementary Table S11), `E12_7_stage2_rater_sensitivity.csv` (Supplementary Table S12), `E12_7_stage2_duplicate_reviews.csv`, `E12_7_stage2_item_notes.csv`, `E12_7_stage2_session_facts.csv`; protocol `protocol_round3.md` | `58_e12_7_boundary_items.py` (boundary exemplars, checks, blinding, orders), `59_e12_7_build_workbooks.py`, `62_e12_7_design_freeze.py`, `60_e12_7_register_extract.py`, `61_e12_7_panel_aggregate.py`, `64_e12_7_stage2_descriptives.py` (post hoc tables) |
| Downstream replication on Arm A | `results_csv/E10_*.csv` | `23_e10_armA_downstream.py` |
| M10 normalized-SBERT+SOM baseline | `results_csv/E11_M10_*.csv` (`E11_M10_primary_seed.csv`: the seed-42 run on the primary samples, M10 row of Table 6 and of Fig. 3) | `26_e11_m10_baseline.py`, `33_e11_m10_primary.py` |
| K-sensitivity / hotel concentration / seed representativeness / external-label purity | `results_csv/E11_K_sensitivity.csv`, `E11_hotel_concentration.csv`, `E11_seed_representativeness.csv`, `E11_external_label_purity.csv` | `27/29/28/31_e11_*.py` |
| SOM heatmap figure (3 × 2 layout; manuscript Fig. 4 is drawn by `66` from the same node values) | `figures_data/fig_E0b_som_heatmaps_data.csv` | `21_som_heatmap_figure.py` |
| Topology diagnostics | `results_csv/E_topology_preservation.csv` | `16_strengthening_analyses.py` |
| **Second-revision sensitivity analyses (Section 5.11; Supplementary Tables S4–S8)** — by content: | | shared helpers `e12_common.py` |
| · review-date range and reviews per year | `results_csv/E12_0_date_range.csv`, `E12_0_reviews_by_year.csv`, `S_reviews_by_year_pivot.csv` | `34_e12_0_dates.py`, `53_s_reviews_by_year_pivot.py` |
| · raw vs lemmatized input text | `results_csv/E12_1_embedding_agreement.csv`, `E12_1_metrics.csv`, `E12_1_stats.csv` | `37_e12_1_rawtext.py`, `41_e12_1_embed_raw.py`, `44_e12_1_m10_raw.py`, `45_e12_1_train_dasom_raw.py` |
| · natural rating distribution incl. 3-star reviews | `results_csv/E12_2_sample_stats.csv`, `E12_2_validator_agreement.csv`, `E12_2_confusion.json`, `E12_2_metrics.csv`, `E12_2_stats.csv`; the nodes labelled neutral, with their numbers of positive, 3-star and negative reviews (a node is labelled neutral when 3-star reviews are its largest class or when two classes tie for the largest count; 22 of the 24 nodes are ties; post hoc): `E12_2_neutral_nodes.csv`, `E12_2_neutral_node_summary.csv` | `39_e12_2_build_sample.py`, `42_e12_2_embed_labels.py`, `46_e12_2_m10_3class.py`, `47_e12_2_train_dasom_3class.py`, `65_e12_2_neutral_node_composition.py` |
| · SOM grid size × merge K (purity, universal themes, seed stability) | `results_csv/E12_3_grid_metrics.csv`, `E12_3_gridK_metrics.csv`, `E12_3_stability.csv`, `E12_3_regression.csv`, `E12_3_{m10,M6PM,AF}_summary_{grid,gridK}.csv` | `38_e12_3_m10_grid.py`, `52_e12_3_dasom_grid.py`, `43_e12_3_m10_summary.py`; agreement columns of `E12_3_regression.csv`: `67_e12_3_regression_ari.py` |
| · sub-themes of the largest negative cluster | `results_csv/E12_4_subclusters.csv`, `E12_4_ari_vs_kmeans.csv` | `40_e12_4_subthemes.py` |
| · training / fitting wall-clock | `results_csv/E12_runtime.csv` | `35_e12_u3_runtime.py`, `45/47/52_*` |
| **Supplementary Fig. S6** (grid × K heatmaps: merged purity, universal themes) | `figures_data/fig_E12_3_merged_purity_{M10,M6PM,AF}_data.csv`, `fig_E12_3_universal_themes_{M10,M6PM,AF}_data.csv` | `48_e12_3_heatmaps.py` (from the `43` summaries) |
| **Universal-theme counts under both matching rules** (one-to-one rule: Table 11, Fig. 7; best-match rule: Table 12, Sections 5.1, 5.10 and 5.11, Supplementary Tables S6 and S9) | `results_csv/E12_7_C6_universal_summary.csv` (Supplementary Table S9), `E12_7_C6_universal_by_run.csv`, `E12_7_C6_regression.csv`, `E12_7_C6_tie_resolutions.csv`; definitions, file-by-file list of the stored counts and data dictionary in `results_csv/UNIVERSAL_THEMES.md` | `63_e12_7_c6_theme_definitions.py` (code check C6); tables of `57_e12_7_code_checks.py` in the next row |
| **Final number of merged clusters and universal themes by seed** (code checks C2–C4): final K against the target K in the run families E0, E3, E5, E10, E11 (M10 baseline), E12-1, E12-2 and E12-3, 2,940 runs (Section 3.4): 2,667 runs with two polarity groups, 180 runs with the polarity-blind merge of all nodes into one group (rows whose `model` ends in `NM`, E5 and E10) and 93 runs of the three-group variant (rows `4+2+4`); final K of the three-class merge (Section 5.11); universal themes per seed under the best-match rule, three models, resample and initialisation seeds (Supplementary Table S9) | `results_csv/E12_7_final_K_by_run_family.csv`, `E12_7_E12_2_final_K_distribution.csv`, `E12_7_universal_themes_by_seed.csv`, `E12_7_universal_themes_summary.csv` | `57_e12_7_code_checks.py` |
| **Manuscript Fig. 2–7 (second revision)** — image files `figures/E12/manuscript_R2/Fig<N>_<name>.png` (300 dpi) and `.pdf` (vector; Fig. 4 with embedded heat-map images), plotted values in `Fig<N>_data.csv`: | | `66_manuscript_figures_r2.py` |
| · Fig. 2 (architecture and training objective) | `Fig2_architecture.{png,pdf}`; a drawing without data; its statements were checked against `04_dasom_v2.py` by reading the code | `66_manuscript_figures_r2.py` |
| · Fig. 3 (model comparison: purity, Silhouette, active nodes, max-node share; mean ± SD over the three cities) | `Fig3_model_comparison.{png,pdf}`, `Fig3_data.csv`; from `results_csv/E0_main_metrics.csv` (M1–M7, M6-PM), `E2_best_settings.csv` (tuned M8, M9) and `E11_M10_primary_seed.csv` (M10) | `66_manuscript_figures_r2.py` |
| · Fig. 4 (SOM maps of the three cities: Stage-1 share of positive reviews with review counts; polarity-aware merge) | `Fig4_som_maps.{png,pdf}`, `Fig4_data.csv`; the node values equal those of `figures_data/fig_E0b_som_heatmaps_data.csv` | `66_manuscript_figures_r2.py` |
| · Fig. 5 (New York: top-8 c-TF-IDF keywords per merged cluster) | `Fig5_nyc_ctfidf_keywords.{png,pdf}`, `Fig5_data.csv`; ranks 1–8 of `results_csv/E7_nyc_ctfidf_scores.csv` | `66_manuscript_figures_r2.py` |
| · Fig. 6 (attention-weight stability; left panel: mean ± SD over the 190 pairs of the 20 resamples; centre and right panels: mean ± SD over the 20 resamples) | `Fig6_attention_stability.{png,pdf}`, `Fig6_data.csv`; from `results_csv/E6_attention_stability.csv` | `66_manuscript_figures_r2.py` |
| · Fig. 7 (cross-city matching of the ten New York themes under the one-to-one rule; the two criterion columns in bold) | `Fig7_cross_city_matching.{png,pdf}`, `Fig7_data.csv` (exact Jaccard values; `results_csv/E7_theme_matching.csv` holds them at 3 decimals) | `66_manuscript_figures_r2.py` |
| Sentiment-validator snapshots (Section 4.2): SHA-256 fingerprints and upstream commits | `configs/validator_snapshots.md` | `25_validator_provenance.py`, `convert_models_to_safetensors.py` |
| Every reported headline number | verified by | `14_collect_and_verify.py` (248 automated checks vs the raw CSVs) |

(Table/figure numbers follow the second revised manuscript, in which the second-round panel is Table 10 and the
former Tables 10 and 11 are Tables 11 and 12; the mapping above is by content.)

Fig. 1 of the manuscript (pipeline overview) is a drawing without data and is not part of this release. The
files of Fig. 2–7 replaced earlier images of the same figures in the manuscript; the header of
`66_manuscript_figures_r2.py` lists the differences, and `CHANGELOG.md` records the one number that changed
(Fig. 7). The PNG files hold the image header, the resolution (300 dpi) and the pixel data only, with no text,
time or profile chunk. The PDF files carry no date, author or title field; their document information names
the drawing library (Matplotlib 3.10.9), and they embed subsets of the DejaVu Sans fonts (the Fig. 2 file also
embeds subsets of two STIX fonts), which remain under their own licences.

## Human evaluation, round 1

- **Panel.** The round-1 panel consisted of four raters, none of whom is an author of the manuscript (statement
  of the corresponding author, 4 December 2026). The header of `13_human_eval_prep.py` ("3 authors + 1 external
  hotel-management professor") and the rater names `author1`, `author2`, `author3` in the constants of scripts
  13, 17 and 18 are the wording of the planning stage. The plan was changed before the panel was formed: the
  header of `19_finalize_E8_panel.py` records that the three seats beside the external professor went to
  non-author raters and that the ratings returned by one author were kept out of the panel. These script files
  are unchanged from v1.0.0.
- **Rater codes.** The released rating files identify the raters by codes only (`ext1`, `ext2`, `ext3`,
  `hotel_prof`). The code `hotel_prof` denotes an occupation.
- **Items.** Round 1 was not blind and has no key. The 30 rated clusters are the rows of
  `results_csv/E7_cross_city_themes.csv` (city, cluster, polarity, size, top-10 keywords); the 15 keywords shown
  to the raters are the `top15_keywords` of the full-model rows (model code B, see `E12_5_key.csv`) with
  `set_type = random` in `human_eval/round2/E12_5_panel_items.csv`. The review excerpts shown to the raters are
  not released.

## Human evaluation, round 3

The third round was rated by the four raters of the second round (anonymous ids r1–r4). Each rater rated
72 items: for each of the 30 merged clusters of each model, one item with the 8 reviews that have the
smallest absolute margin |m| in the cluster (boundary exemplars; 60 items), and 12 random-exemplar items of
the second round shown again with the same keywords and reviews (anchors, used to estimate the shift in rating level between the
rounds). The two models were shown as blind codes P and Q, resolved in `E12_7_key.csv`.

- **Registered analysis:** `human_eval/round3/E12_7_panel_stats.csv`. Its rows are the rows of the blind
  snapshot `E12_7_panel_stats_blind.csv`, which was stored and hashed before the key was read, followed by
  the rows resolved by model (section `unblinded`) and the boundary-proximity sensitivity analyses that
  were specified before rating (section `sensitivity_margin`).
- **Post hoc tables:** the five files `E12_7_stage2_*.csv` were computed after the key had been read and
  are not part of the registered analysis; every row carries the label `POST_HOC`.
- `E12_7_design_freeze.csv` lists the SHA-256 of the 30 files that were pinned before the first session
  (among them the item table, the presentation orders, the distributed workbooks, the second-round
  baseline files and the scripts).
- The protocol `human_eval/round3/protocol_round3.md` describes design, blinding, analysis plan and
  limitations. It also documents how the workbook files were registered and how the session log was
  written, and the limits of these records.

## Data notice

Raw reviews cannot be redistributed under the platform's terms. The release holds code, aggregate numerical
outputs (metrics, statistics, keyword lists), anonymized ratings with their protocols and records, and the
figure files of Fig. 2–7; it holds no review text and no trained-model file. The corpus-construction
statistics needed to rebuild comparable datasets are in `results_csv/E0_dataset_stats.csv`, and the
exact filter pipeline is `scripts/00_build_city_dataset.py`. The second-round panel item file
(`human_eval/round2/E12_5_panel_items.csv`) carries item ids, model codes, city, cluster id, polarity,
exemplar-set type and keyword lists only; the exemplar review texts shown to the raters are not included
(their row indices in the non-redistributable preprocessed samples are in `E12_5_exemplar_indices.csv`).
The second exemplar set of the round-2 panel is called the **most-separated exemplars** in this release.
In the data files it keeps the value `set_type = boundary`: this value denotes the 8 reviews of a cluster
with the smallest signed margin (the most-separated reviews), not reviews near a cluster boundary. The
erratum and the data dictionary are in `human_eval/round2/protocol_round2.md`.

The third-round panel item file (`human_eval/round3/E12_7_panel_items.csv`) is released in the same form,
with one more column, `r2_random_item_id`: the second-round random-exemplar item of the same cluster and
model (for an anchor, the item that was shown again). The row indices of the boundary exemplars are in
`human_eval/round3/E12_7_exemplar_indices.csv`; those of the anchors are the `random` rows of
`human_eval/round2/E12_5_exemplar_indices.csv`. **In the round-3 files `set_type = boundary` denotes
reviews near a cluster boundary** (the 8 reviews of a cluster with the smallest |m|), unlike in the round-2
files; in `E12_7_exemplar_auto.csv` the three second-round sets appear as `random_r2`, `centroid_r2` and
`most_separated_r2`. Round 3 used the theme-label candidates of round 2
(`human_eval/round2/E12_5_label_candidates.csv`); the file is not repeated in `round3/`.

In the released response files of rounds 2 and 3 the free-text `notes` column has been removed; it was
empty in every row. No rater workbook, blank or completed, is included. The SHA-256 values recorded in
`E12_7_design_freeze.csv`, `E12_7_workbook_build.json`, `E12_7_workbook_receipts.csv`,
`E12_7_extraction_manifest.csv` and `E12_7_stage2_session_facts.csv` are those of the files in the authors'
working tree. The released copies
differ from these files in the following respects only: the two item tables lack the review-text columns and the byte-order mark,
the response files lack the `notes` column, and the scripts have relativized path lines and CRLF line
endings (the pinned working-tree scripts use LF); in `36_e12_5_exemplars.py`, in addition, examples in comments
and in one docstring that quoted fragments of reviews or names of persons were removed (17 lines; no executable
statement was changed); the workbooks are not released. Script docstrings refer
to working documents of the authors (run log, instruction and report notes) that are not part of the
release. `SHA256SUMS.txt` in each round folder lists the hashes of the released files as stored in the repository and
in the release archive; the file `.gitattributes` (`* -text`) keeps Git from converting line endings on
checkout, which would change these hashes. Scripts `60`
and `61` run only when the design freeze verifies (`62_e12_7_design_freeze.py --check`), that is, in the
authors' working tree with its run log and the registered workbooks; they are released as the record of
the procedure.

## License

MIT (see `LICENSE`). The MIT License covers the source code and the data files of this release. The image files
in `figures/E12/manuscript_R2/` (PNG and PDF) are the figures of the associated article. They are © the authors,
are not covered by the MIT License, and are provided for reference only; once the article is published, their
reuse is governed by the licence of the published article. The same note is in
`figures/E12/manuscript_R2/LICENSE_NOTE.md`.

## Citation

Citation will be added upon publication.
