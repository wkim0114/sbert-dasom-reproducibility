# E11 P1-j — E8 human-evaluation protocol metadata (records-based; generated 2026-09-02)

## Panel & collection
- Raters: 4-person panel = 1 external hotel-management professor (domain expert) + 3 raters who are
  not authors (anonymous ids hotel_prof, ext1-3). 6 workbooks were completed in total; panel selection
  was content-blind and independence-first, fixed before agreement was computed (scripts/19).
- Mode: **separate, individually scheduled and supervised sessions, with no communication among raters** —
  each rater completed a separate protected Excel workbook (instructions + rating sheet +
  representative-review cards); raters were instructed not to confer (independence stated in the
  workbook instructions sheet).
  [Corrected in release v1.1.0. The v1.0.0 text read 'remote, file-based, individual ... There were NO
  joint/face-to-face sessions'; that wording had been inferred from file records when this note was
  generated and was wrong. The mode stated here was confirmed by the corresponding author on 2026-11-13.]
- Rating window (last-saved timestamps of the completed workbooks): 2026-08-01 .. 2026-08-24.

## Materials & presentation
- Items: 30 clusters (3 cities x K=10, primary seed-42 M6-PM), each presented as top-15 c-TF-IDF
  keywords + 8 representative reviews = nearest to the cluster centroid by cosine on SBERT embeddings
  (selection rule: scripts/13_human_eval_prep.py build_cards()).
- Presentation order: **fixed, not randomized** — NYC -> Chicago -> LA, clusters 1..10 within city
  (identical for all raters). Disclose as a limitation; no order counterbalancing was applied.
- Scales: coherence / actionability / distinctiveness, 1-5, anchored definitions at 1/3/5 in the
  instructions sheet; theme label = 20-candidate dropdown + free-text option (warning-style validation).
- Candidate-label generation rule: 20 labels derived from the clusters' c-TF-IDF keywords plus the
  E7 cross-city theme skeleton (scripts/17_build_E8_excel.py THEME_LABELS); provided to make
  exact-match Fleiss kappa meaningful while preserving free text.
- One worked example (NYC c5) with values 5/3/5 appeared in the instructions; sensitivity without
  that item: kappa 0.767 (E8_agreement_sensitivity.csv).
- Label normalization at collection: typographic only (whitespace collapse, slash spacing); NA-like
  labels rejected (scripts/18).

## Statistics (E11_human_eval_stats.csv)
- ICC(2,1) single-rater + existing ICC(2,k); Fleiss kappa 0.776 with bootstrap 95% CI
  [0.660, 0.860] (1,000 item resamples, seed 42).
- Anonymized full rating matrix: E8_ratings_anonymized.csv (30 items x 4 raters x [label + 3 scales]).
