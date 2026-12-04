# Supplementary data package (E11 P1-k) — for the journal supplementary ZIP

All files are verbatim copies of the verified raw outputs (Truth-Protocol-checked by
`scripts/14_collect_and_verify.py`). Column notes below; ρ = active_nodes/100, κ = max_node_pct/100.

| file | content |
|---|---|
| `E2_hdbscan_sweep.csv` | full HDBSCAN sweep, 288 cells (96 configs x 3 cities): params, n_clusters, noise%, SI/DBI/CHI/Purity |
| `E2_bertopic_sweep.csv` | full BERTopic sweep, 48 cells (16 configs x 3 cities) |
| `E2_best_settings.csv` | tuned M8/M9 settings of the model-comparison table (Table 6 of the revised manuscript; Table 3 of the original submission) |
| `E3_seed_metrics.csv` | 120 rows: per (city, seed 0-19) M6-PM & M7 — purity, fair SI/DBI/CHI, native SI, stage-1 active/max-node |
| `E3_significance.csv` | paired stats incl. per-city Bonferroni and the **MixedLM city-random-intercept row** |
| `E_TOST_equivalence.csv` | TOST equivalence output (90% CIs; Chicago equivalence bound ±0.0095) |
| `E4_component_ablation.csv` | 75 rows: run-level component ablation incl. ρ·κ (active_nodes, max_node_pct) and collapse flags |
| `E9_clean_attention.csv` | 135 rows: clean −attention ablation (full/ArmA/ArmB) run-level metrics incl. ρ·κ |

The scripts that produce these files are in `scripts/` (07, 08, 09, 16; 09 reads the run files that `run_E0.py` writes). They need the raw reviews and the run files, which are not part of the release.
