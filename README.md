# SBERT-DASOM — Reproducibility Package

Reproducibility package for a manuscript under review at *Knowledge-Based Systems*.

This repository contains the complete experiment code, all numerical result files, the anonymized
human-evaluation rating matrix, and per-figure data files. It contains **no review texts, no raw
data, no manuscript text, and no personal information** (see Data notice below).

## Contents

```
scripts/         all pipeline + experiment scripts (paths relativized; see Environment)
configs/         experiment_manifest.json — seeds, hyperparameters, merge/collapse rules
results_csv/     every numerical result CSV (E0–E11 experiment families)
supp_data/       full parameter sweeps, per-seed raw pairs, TOST/mixed-model outputs (see its README)
human_eval/      anonymized 30x4 rating matrix + written protocol (anonymous rater ids only)
figures_data/    the exact numbers behind every figure (fig*_data.csv)
requirements.txt pinned environment (torch 2.5.1+cu121 — do not upgrade; reproducibility pin)
```

## Environment / installation

Python 3.10, CUDA 12.1 GPU (24 GB used originally). `pip install -r requirements.txt`.
Scripts read three environment variables (defaults in parentheses):
`SBERTDASOM_ROOT` (`.`) — workspace with `runs/`, `models/`, `outputs/`;
`SBERTDASOM_DATA` (`./data_raw`) — raw review CSVs (not redistributable, see Data notice);
`SBERTDASOM_PIPELINE` (`./scripts`) — location of the base pipeline scripts (01–06).
`torch==2.5.1+cu121` is a hard pin: the archived sentiment-validator weights are loaded from local
safetensors converted under this version, and all determinism settings were validated against it.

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
| Human evaluation (κ/ICC) | `results_csv/E8_agreement_results.csv`, `E8_agreement_sensitivity.csv`, `E11_human_eval_stats.csv`; matrix in `human_eval/` | `13_human_eval_prep.py`, `17/18/19_*`, `30_e11_human_eval_extras.py` |
| Downstream replication on Arm A | `results_csv/E10_*.csv` | `23_e10_armA_downstream.py` |
| M10 normalized-SBERT+SOM baseline | `results_csv/E11_M10_*.csv` | `26_e11_m10_baseline.py` |
| K-sensitivity / hotel concentration / seed representativeness / external-label purity | `results_csv/E11_K_sensitivity.csv`, `E11_hotel_concentration.csv`, `E11_seed_representativeness.csv`, `E11_external_label_purity.csv` | `27/29/28/31_e11_*.py` |
| SOM heatmap figure | `figures_data/fig_E0b_som_heatmaps_data.csv` | `21_som_heatmap_figure.py` |
| Topology diagnostics | `results_csv/E_topology_preservation.csv` | `16_strengthening_analyses.py` |
| Every reported headline number | verified by | `14_collect_and_verify.py` (63 automated checks vs the raw CSVs) |

(Table/figure numbers follow the revised manuscript; the mapping above is by content.)

## Data notice

Raw reviews cannot be redistributed under the platform's terms; all released files are aggregate
numerical outputs (metrics, statistics, keyword lists, anonymized ratings). The corpus-construction
statistics needed to rebuild comparable datasets are in `results_csv/E0_dataset_stats.csv`, and the
exact filter pipeline is `scripts/00_build_city_dataset.py`.

## License

MIT (see `LICENSE`).

## Citation

Citation will be added upon publication.
