# Third-round expert panel — protocol (boundary-review panel, blind codes P/Q; release v1.1.0)

This note documents how the third-round human evaluation was designed, run and analysed. All files it
refers to are in this folder (`human_eval/round3/`) unless a path is given. Times are local times (UTC+9).
"The analysis side" is the side that built the items, registered the returned files and ran the scripts;
"the manuscript-writing side" is the side that drafted the manuscript. Some released records were written
with product names instead of these terms: `Claude Code` stands for the analysis side in the column `notes`
of `E12_7_session_log.csv`, the column `source` of `E12_7_session_log_addendum.csv` and the column
`session_log_entry` of `E12_7_stage2_session_facts.csv`, and comments in some scripts name `Claude Code`
(the analysis side) and `Claude AI` (the manuscript-writing side). These records are released as written;
the session log cannot be reworded because its SHA-256 is recorded in the extraction manifest. The item
table is released without the review texts; the rating workbooks (blank and completed) are not released.

Three sources cited below are not part of the release: the run log of the authors' working tree (the
append-only log to which scripts 58-62 write and which scripts 60-62 and 64 check before they run), the
operating rules for the sessions, and the internal record mentioned in section 6. The time of the design freeze, the statement that the log holds one
freeze line, the directory listing of 2026-11-15 and the times of the corresponding author's decisions rest
on that log alone. The registration, extraction and key-read times are also recorded in the released files
`E12_7_workbook_receipts.csv`, `E12_7_extraction_manifest.csv` and `E12_7_panel_stats.csv` (row
`unblinded_at`); the workbook build time is in `E12_7_workbook_build.json`.

Rounds: round 1 = 30 items with centroid-nearest exemplars (`human_eval/protocol.md`); round 2 = 90 items,
blind codes A/B (`human_eval/round2/protocol_round2.md`); round 3 = the 72 items described here. Models as
in round 2: **M6PM** = the proposed model with attention (polarity-aware merge), the "full model" of the
manuscript; **AF** = the same architecture with uniform attention weights and L2-normalised context
vectors, the "simplified variant".

## 1. Purpose and history
- The round-2 design called for a second exemplar set, next to the random set: reviews near a cluster
  boundary. The set that was
  built, shown and rated in round 2 holds the reviews most clearly separated from the neighbouring clusters
  (see "Erratum: the exemplar set labelled `boundary`" in `human_eval/round2/protocol_round2.md`). The error
  was recorded on 2026-11-13, after the round-2 key had been opened (2026-11-13 10:24:25). Reviews near a
  cluster boundary had therefore not been rated.
- The corresponding author decided on 2026-11-13 to run an additional panel. Round 3 rates true boundary
  reviews: for each of the 30 merged clusters of each model, the 8 reviews with the smallest absolute
  margin |m| (section 2).
- Round 3 has no decision rule. The round-2 rule on the recommended configuration is not reopened; the
  results are reported whatever their direction (`scripts/61_e12_7_panel_aggregate.py`, docstring).
- Sequence of events:

| date and time | event |
|---|---|
| 2026-11-13 | error in the round-2 set recorded; additional panel decided; composition of the 72 items fixed by the corresponding author |
| 2026-11-14 01:26 | item table final (after the position masks of section 5) |
| 2026-11-14 23:15 | the corresponding author approves decisions D1 (codes P/Q shown, round-2 Distinctiveness note), D2 (three sensitivity analyses) and D3 (two further order constraints); no rating exists |
| 2026-11-14 23:31 | rater orders drawn again under the four constraints (decision D3); item table unchanged |
| 2026-11-15 04:47:26 | workbooks built (marker "E12-7 panel workbook v5 (2026-11-15)") |
| 2026-11-15 12:47 | two further answers of the corresponding author (one sentence of note 1 kept; order constraints not widened; sections 3 and 4) |
| 2026-11-15 18:23:07 | design freeze (section 6) |
| 2026-11-16 to 2026-11-20 | four sessions, as logged (section 7) |
| 2026-11-20 20:05:51-20:05:59 | the four completed workbooks registered |
| 2026-11-20 20:14:10-20:14:12 | responses extracted |
| 2026-11-20 20:18:28 | blind table frozen, then key read (section 8) |
| 2026-11-20, after the key read | post hoc tables (section 9a) |

## 2. Items (72 per rater)
- Source: the runs and merged clusters of round 2 (seed 42; New York, Chicago, Los Angeles; 5 positive + 5
  negative merged clusters per city and model; cluster ids 1-5 positive, 6-10 negative), with the same
  top-15 c-TF-IDF keyword profiles.
- **Boundary set, definition** (`scripts/58_e12_7_boundary_items.py`, functions `margins` and
  `select_boundary`, lines 79-91): E = unit-normalised SBERT input embeddings; centroid of a cluster = the
  normalised mean of its members; d = cosine distance;
  m(x) = d(x, own centroid) − min d(x, centroid of another cluster of the same polarity group).
  The boundary set of a cluster is **the 8 members with the smallest |m|**. Ties are broken by ascending
  row index (`np.lexsort((idx, np.abs(m)))`, line 90). No other filter is applied (no length, keyword or
  content filter). The margin is computed as in `scripts/36_e12_5_exemplars.py`; script 58 stops unless it
  reproduces the mean margins stored in round 2 (difference at most 0.0001 after rounding to 4 decimals;
  line 290).
- **Checks run right after the selection** (`E12_7_selection_checks.csv`, 60 rows; `E12_7_margin_audit.csv`,
  60 rows):

| check | result |
|---|---|
| V1 independent recomputation (separate code path: other normalisation routine, pairwise distance matrix, double precision, explicit tie handling) | same 8 reviews in 60 of 60 clusters; same order in 60 of 60 |
| V2 mean \|m\| of the boundary set smaller than that of the round-2 random set, the round-2 centroid-nearest set and the round-2 most-separated set of the same cluster | true in 60 of 60 clusters (against each of the three sets) |
| V3 distribution of m per cluster and the 8 selected values stored | `E12_7_margin_audit.csv` |
| V4 overlap of the 480 selected reviews (60 clusters × 8) with the round-2 exemplars of the same cluster | random set 16 reviews (M6PM 8 in 6 clusters, AF 8 in 7 clusters; 1 or 2 per cluster); most-separated set 0; centroid-nearest set 3 (M6PM 2, AF 1) |

The three comparison sets are the sets stored for every cluster by the round-2 script
(`human_eval/round2/E12_5_exemplar_indices.csv`: `random`, `centroid`, `boundary` = most-separated). Of
these, round 2 showed raters the random sets of both models and the most-separated sets of M6PM only; a
centroid-nearest set was not shown in round 2.

- **Mean |m| per set and model** (mean over the 30 clusters of a model of the cluster mean over 8 reviews;
  `E12_7_selection_checks.csv`, columns `mean_abs_m_*`; smallest and largest cluster value of the boundary
  set in parentheses):

| model | boundary (round 3) | random (round 2) | centroid-nearest (round 2) | most-separated (round 2) |
|---|---|---|---|---|
| M6PM | 0.0023 (0.0001 to 0.0327) | 0.0977 | 0.1519 | 0.2730 |
| AF | 0.0157 (0.0001 to 0.0848) | 0.1437 | 0.2508 | 0.3748 |

- Further facts from `E12_7_margin_audit.csv`: members with m > 0 exist in 55 of the 60 clusters. The five
  clusters without such a member are AF clusters (New York 5 and 10, Chicago 10, Los Angeles 9 and 10); in
  them the boundary set is the 8 least-separated members, and the largest selected |m| is 0.052, 0.092,
  0.079, 0.054 and 0.100. Of the 480 selected reviews 198 have m > 0 (M6PM 117, AF 81). The largest
  selected |m| over all clusters is 0.047 for M6PM and 0.100 for AF. The largest selected |m| is at most
  0.01 in 27 of the 30 M6PM clusters and in 20 of the 30 AF clusters. The boundary sets of the two models
  are therefore not equally close to a boundary (sections 9 and 10).
- **Order of the reviews inside an item.** Boundary items: the 8 reviews are listed in ascending order of
  |m|, so the first review is the one closest to the boundary (script 58, line 267; the stored values in
  `selected_m` are in ascending order of |m| in 60 of 60 clusters). Anchor items: the stored round-2 order,
  i.e. the order in which the reviews were drawn in round 2.
- **Anchors (12 items).** Round-2 random-exemplar items shown again with the same keyword list and the same
  8 reviews in the same order (new item id, code P or Q, no Polarity column; section 3), so that a shift in
  rating level between the rounds can be estimated. Two per city × model stratum, drawn without replacement with
  `numpy.random.default_rng(20261113)`: strata in the order M6PM, AF × New York, Chicago, Los Angeles; the
  10 round-2 random items of a stratum sorted by cluster id; `rng.choice(10, size=2, replace=False)`
  (script 58, lines 300-315). Drawn clusters: M6PM — New York 2 and 9, Chicago 8 and 10, Los Angeles 2 and
  10; AF — New York 3 and 5, Chicago 5 and 6, Los Angeles 1 and 7. The keyword list and the 8 reviews of
  all 12 anchors are identical, in the same order, to those of the round-2 item (compared with the full
  round-2 item table, which holds the review texts).
- **Links.** Every item carries `r2_random_item_id`, the round-2 random-exemplar item of the same model,
  city and cluster. For a boundary item it is the partner of the primary analysis; for an anchor it is the
  round-2 item that is shown again. An anchor and the boundary item of the same model and cluster have the
  same city and the same 15 keywords; there are 12 such pairs, and no other two items share a keyword list.
- **Composition and codes.** 72 items = 60 boundary items (30 M6PM + 30 AF) + 12 anchors (6 + 6). The two
  models were shown as codes **P** and **Q**, assigned by one draw of `numpy.random.default_rng(20261114)`
  (script 58, lines 321-324) and stored in `E12_7_key.csv`; the script does not print the assignment. Each
  code has 36 items (30 boundary + 6 anchors). Key (read 2026-11-20 20:18:28): **P = AF, Q = M6PM**.
- Item ids are new 8-digit numbers, disjoint from the 90 round-2 ids.
- Each item shows: item id, model code (P or Q), city, the cluster's top-15 keywords, and the 8 reviews
  with personal identifiers masked (section 5). Model names, the exemplar-set type, cluster numbers and
  polarity were not shown.
- Files: `E12_7_panel_items.csv` (review texts removed), `E12_7_exemplar_indices.csv` (row indices of the
  boundary reviews in the preprocessed samples), `E12_7_exemplar_auto.csv`, `E12_7_selection_checks.csv`,
  `E12_7_margin_audit.csv`, `E12_7_key.csv`.

## 3. Workbook
- One protected Excel workbook per rater: instruction sheet, rating sheet (72 rows in the rater's order:
  No, Item ID, Model code, City, Top-15 Keywords, link to the card, Theme Label, Coherence, Actionability,
  Distinctiveness, optional memo), one card sheet per city with the 8 reviews of every item. Built by
  `scripts/59_e12_7_build_workbooks.py` with the option `--partition_code`.
- Scales and labels are those of rounds 1 and 2: the three 1-5 scales with their definitions and anchors
  (script 59, lines 92-94 and 143, reads these texts from `scripts/51_e12_5_build_workbooks.py`) and the
  theme-label dropdown with the 20 candidates of `human_eval/round2/E12_5_label_candidates.csv` (free text
  allowed).
- The instruction sheet has seven blocks: task, independence, procedure, scale definitions, points to
  note, input example, colour legend. Block 5 is the block that differs most from round 2.

**Block 5 of the instruction sheet, Korean original** (the text the raters read; script 59, lines 147-177,
variant `partition_code`, 72 items, break after No. 36):

> 5. 이번 평가에서 유의할 점
>
> ①  항목 수는 72개입니다. 3개 도시 × 두 모델(P·Q)의 클러스터가 섞여 있으며, 어느 쪽이 어떤 모델인지는 공개되지 않습니다(블라인드). P·Q는 이번 평가에서 새로 붙인 코드이며 이전 평가의 코드와 무관합니다. 각 항목을 그 자체로 평정해 주세요.
>
> ②  각 항목의 대표 리뷰 8건은 클러스터 중심에 가까운 리뷰가 아니라, 클러스터에서 무작위로 뽑았거나 경계에 가까운 리뷰입니다. 리뷰들이 덜 일관되게 보이면 보이는 그대로 평정해 주세요.
>
> ③  1번부터 72번까지 순서대로 진행하고, 이미 평정한 항목으로 되돌아가 보거나 수정하지 마세요. 실수로 비워 둔 칸을 나중에 채우는 것은 괜찮지만, 이미 입력한 점수·라벨은 바꾸지 마세요(다음 항목으로 넘어가기 전에 알아챈 오입력, 빨간 칸, 세션을 마칠 때 파일 점검에서 표시된 칸은 고칠 수 있습니다).
>
> ④  일부 항목은 앞서 나온 항목과 키워드 목록이 같지만 리뷰 표본이 다른(일부 리뷰는 겹칠 수 있는) 별개의 항목입니다(오류가 아닙니다). 각 항목은 그 항목에 제시된 키워드와 리뷰 8건만으로 평정하고, 앞 항목의 점수를 찾아보거나 복사하지 마세요.
>
> ⑤  Distinctiveness의 '다른 클러스터'는 같은 City·같은 Model 코드의 다른 항목들을 뜻합니다(1차와 같은 비교 범위). 키워드 목록이 앞서 본 항목과 완전히 같은 항목은 같은 클러스터의 다른 리뷰 표본이므로 '다른 클러스터'로 간주하지 말고, 그 클러스터가 같은 City·Model의 나머지 클러스터들과 구별되는 정도로 평정하세요.
>
> ⑥  세션 중에는 이 워크북만 열어 주세요. 이전 평가의 워크북·점수·결과는 열거나 참고하지 않습니다. 값은 직접 입력하거나 드롭다운으로 고르고, 다른 칸에서 복사해 붙여넣지 마세요.
>
> ☕  No. 36 항목을 마친 뒤 10분간 휴식해 주세요([평가표]에서 No. 36 칸이 연두색으로 표시되어 있습니다).

**English translation** (a translation made for this note; the raters saw the Korean text only):

> 5. Points to note in this evaluation
>
> (1) There are 72 items. Clusters of 3 cities × two models (P and Q) are mixed, and which is which model
> is not disclosed (blind). P and Q are codes newly assigned for this evaluation and are
> unrelated to the codes of earlier evaluations. Please rate each item on its own.
>
> (2) The 8 representative reviews of each item are not reviews close to the cluster centre, but were drawn
> at random from the cluster or are close to the boundary. If the reviews look less coherent, please rate
> them as they appear.
>
> (3) Proceed in order from No. 1 to No. 72, and do not go back to look at or change items you have already
> rated. Filling in later a cell that was left empty by mistake is fine, but do not change scores or labels
> that you have already entered (an entry error noticed before moving on to the next item, red cells, and
> cells flagged in the file check at the end of the session may be corrected).
>
> (4) Some items have the same keyword list as an earlier item but are separate items with a different
> sample of reviews (some reviews may overlap); this is not an error. Rate each item only on the keywords
> and the 8 reviews shown for that item, and do not look up or copy the scores of an earlier item.
>
> (5) For Distinctiveness, "other clusters" means the other items of the same City and the same Model code
> (the same comparison set as in round 1). An item whose keyword list is exactly the same as that of an
> item seen earlier is a different sample of reviews of the same cluster; do not regard it as an "other
> cluster", and rate how far that cluster is distinguished from the remaining clusters of the same City and
> Model.
>
> (6) During the session, please keep only this workbook open. Do not open or consult the workbooks, scores
> or results of earlier evaluations. Type the values or choose them from the dropdown, and do not copy and
> paste them from other cells.
>
> (Break) After finishing item No. 36, please take a 10-minute break (on the rating sheet the No. 36 cell is
> marked in light green).

**Differences between the round-2 and the round-3 sheet** (compared in `scripts/51_e12_5_build_workbooks.py`,
lines 213-225, and script 59, lines 147-177; quoted texts are translations). Round 2 numbered the notes of
block 5 from 1 to 6; round 3 merges the round-2 notes 1 and 3 into its note 1 and adds a new note 6.

| content | round 2 | round 3 |
|---|---|---|
| heading of block 5 | "Changes from the round-1 evaluation (round 2)" | "Points to note in this evaluation" |
| number of items and blinding | note 1: "There are 90 items (30 in round 1). The clusters of 3 cities × two models (A and B) are all included." Note 3: "Items of model A and model B are mixed, and which is which model is not disclosed (blind). Please rate each item on its own." | note 1: one note (72 items, P and Q) with one added sentence: "P and Q are codes newly assigned for this evaluation and are unrelated to the codes of earlier evaluations." The sentence was added by the analysis side and was not part of the wording approved as decision D1; the corresponding author decided on 2026-11-15 12:47, before the design freeze, to keep it |
| description of the exemplars | note 2: "... are not, as in round 1, close to the cluster centre, but were drawn at random from the cluster or are close to the boundary ..." | note 2: the same sentences without the words "as in round 1" |
| proceeding in order | note 4: "Proceed in order from No. 1 to No. 90, and do not go back to look at or change items you have already rated." | note 3: the same sentence (72) plus the exceptions for empty cells and entry errors |
| items with the same keyword list | note 5: "... separate items whose 8 representative reviews differ ..." | note 4: "... separate items with a different sample of reviews (some reviews may overlap) ..." |
| comparison set of Distinctiveness | note 6 | note 5: identical to the round-2 note 6, character for character, apart from the number of the note |
| only this workbook open, no copying | none | note 6 (new) |
| Polarity column and polarity colours | present in the rating sheet and in the card headers (also for the 12 items that return as anchors); the input example had a Polarity cell | absent |
| break | after item 45 | after item 36 |
| display | the last words of the Distinctiveness note and of procedure step 3 were cut off on screen by the row height | the full text is shown |

Further differences found when the two build scripts were compared include: the titles say "round-2 panel" and
"additional panel"; the task description of round 3 does not mention the two models; procedure step 3 of
round 3 adds that the label cell must not be left empty or filled with "N/A", "-" or "?"; procedure step 6
says "save and return" in round 2 and "save" in round 3 (360 and 288 input cells); in round 3 a score that
is not an integer from 1 to 5 and a label cell holding such a placeholder are also shown in red, and the
colour legend says so; the card header gives the code before the city; smaller differences of wording
and cell colour (break line, input example, legend, header line of the rating sheet) are visible in the
two scripts.

**Items whose keywords overlap the worked example of the instruction sheet.** The input example of block 6
is the round-2 example: City NYC, label "View / Rooftop / Bar", Coherence 5, Actionability 3,
Distinctiveness 5, with a line that names the keywords rooftop / view / bar (script 59, lines 104-105 and
188-189). Three boundary items contain all three words among their 15 keywords:

| item | city, model, set | position of rooftop / view / bar among the 15 keywords | position in the order of r1 / r2 / r3 / r4 |
|---|---|---|---|
| 84749998 | New York, M6PM (Q), boundary | 1 / 2 / 3 | 64 / 2 / 46 / 10 |
| 29262821 | Chicago, AF (P), boundary | 2 / 1 / 7 | 25 / 67 / 6 / 54 |
| 64335343 | Los Angeles, M6PM (Q), boundary | 7 / 2 / 3 | 8 / 57 / 32 / 3 |

Their ratings, as a **post hoc description** (`E12_7_stage2_item_notes.csv`, rows `example_overlap_item`;
computed after the key read, section 9a). Item mean of the four raters, the four ratings (r1/r2/r3/r4) in
parentheses, and in brackets the percentile of the item among the other 29 boundary items of the same
model (share of those items with a mean not above this item's mean):

| item | Coherence | Actionability | Distinctiveness | theme label |
|---|---|---|---|---|
| 84749998 | 4.50 (5/4/4/5) [97] | 3.00 (3/4/2/3) [14] | 4.75 (5/5/4/5) [97] | View / Rooftop / Bar (all four raters) |
| 29262821 | 3.50 (4/3/3/4) [45] | 3.00 (3/3/3/3) [14] | 4.25 (4/4/4/5) [83] | View / Rooftop / Bar (all four raters) |
| 64335343 | 3.25 (3/3/3/4) [59] | 3.00 (3/4/2/3) [14] | 3.25 (3/3/3/4) [72] | Location & Accessibility (all four raters) |

Two of the three items received the label of the example from all four raters, and all three have a mean
Actionability of 3.00, the value of the example. The data do not show whether this reflects the example or
the clusters themselves. No analysis without these items was specified, and none was run.

## 4. Presentation order
- One order per rater (`E12_7_rater_order_r1..r4.csv`), without blocks.
- **Constraints** (script 58, function `draw_order`, lines 138-156):
  1. no city four or more times in a row;
  2. no model code four or more times in a row;
  3. 6 anchors in positions 1-36 and 6 in positions 37-72;
  4. the two items of each of the 12 pairs with an identical keyword list (an anchor and the boundary item
     of the same cluster) at least 12 rows apart.
  Constraints 3 and 4 are decision D3 of the corresponding author (2026-11-14). A first version of the
  orders used constraints 1 and 2 only and was never distributed.
- **Generator.** Permutations of the 72 item ids, taken in the row order of `E12_7_panel_items.csv`, are
  drawn one after another from
  `numpy.random.default_rng([43, r])` (r = 1..4, `Generator.permutation`), and the first permutation that
  meets all four constraints is used. Environment of the draw: python 3.10.9, numpy 1.26.4.
- **Number of draws** (`E12_7_rater_order_draws.csv`; `draws` = the number of the permutation that is stored):

| rater | draws | anchors in positions 1-36 / 37-72 | smallest distance within an identical-keyword pair | longest run of a city / of a code |
|---|---|---|---|---|
| r1 | 15,879 | 6 / 6 | 27 | 3 / 3 |
| r2 | 46,975 | 6 / 6 | 12 | 3 / 3 |
| r3 | 18,772 | 6 / 6 | 13 | 3 / 3 |
| r4 | 57,734 | 6 / 6 | 23 | 3 / 3 |

- **Pairs that were not constrained.** Besides the 12 identical-keyword pairs, 16 pairs of items of the
  same city share 10 to 13 of their 15 keywords. Each of them is one item of code P and one of code Q (13
  pairs boundary + boundary, 3 pairs anchor + boundary); within one code and city no two different
  clusters share more than 9 keywords. These 16 pairs were **not** constrained. In the stored orders 12 of
  the 64 rater × pair cases lie closer than 12 rows (r1 5, r2 1, r3 2, r4 4), and two of them are on
  adjacent rows (r3: rows 65 and 66; r4: rows 26 and 27). For orders without any constraint about 18 of 64
  would be expected (64 × 726 / 2556). The corresponding author was asked on 2026-11-15 12:47, before the
  design freeze, whether to widen constraint 4 to these pairs and decided to leave the orders unchanged.
- An anchor is shown before the boundary item of the same cluster in 6 / 6 / 7 / 5 of the 12 pairs
  (r1 / r2 / r3 / r4).
- The positions of the anchors in the four orders were stated in the run log before the sessions and were
  thus available to the manuscript-writing side and to the session supervisor; that the raters did not
  learn which items were anchors rests on the workbook, which shows no set type, and on the conduct of
  the sessions.

## 5. Masking
- Rule: the final round-2 rule (`mask()` in `scripts/36_e12_5_exemplars.py`, unchanged since round 2; names,
  room numbers, e-mail addresses and telephone numbers are replaced by [NAME], [ROOM], [EMAIL], [PHONE]).
- **In addition, 17 spans in 8 boundary reviews were masked by position.** An independent reading of the
  masked cards on 2026-11-14 found personal names that the rule had left in 8 boundary reviews (New York 3
  reviews, Chicago 4, Los Angeles 1). `E12_7_mask_review_overrides.csv` lists for each of these reviews the
  city, the row index, the character positions in the output of the rule (17 spans: New York 12, Chicago
  4, Los Angeles 1) and the SHA-256 of that output. It holds positions and hashes only, no names. Script 58
  replaces each span by [NAME] after the rule has run and stops if the output of the rule does not have
  the stored hash (lines 64-76). The rule itself was not changed. A second reading of the regenerated cards
  found no further clear or probable personal name, room number, e-mail address, telephone number or
  signature.
- Anchors are round-2 items; their review texts are those of round 2 and were not masked again.
- The 576 review cells of the 72 items contain [NAME] 82 times (65 before the 17 position masks), [ROOM] 7
  times, and no [EMAIL] or [PHONE].
- **Left as it is** (recorded on 2026-11-14 and accepted by the manuscript-writing side on the same day):
  - ordinary words and brand names that the rule masks as [NAME] (about 16 places; same rule as round 2;
    it affects readability, not privacy);
  - one four-letter token in capitals in a New York review, a misspelt hotel brand that refers to the
    hotel itself;
  - two lower-case words in one review that appear to be a brand or cultural reference;
  - one review in which the name is masked but the incident described was reported in the news and can be
    found by a search (the set is fixed by its definition, and the text was not altered);
  - a professional qualification after a masked signature;
  - a suite name and a range of room numbers (not an individual room);
  - in one anchor, a duty manager mentioned with a date and a time (the review texts of the anchors are those of round 2).

## 6. Freeze
- **Design freeze: 2026-11-15 18:23:07**, before the first session as logged (2026-11-16) and before any
  registration, by `scripts/62_e12_7_design_freeze.py`. The freeze table `E12_7_design_freeze.csv` holds one
  SHA-256 per file; the SHA-256 of the table itself was written to the run log (not released):
  `e8f869e8068e36cb06b44941461ee110ede4b2b0671076881ecb71129cc19206`.
- **What the table pins (30 files):**
  - 16 design files: the item table (with review texts), the workbook build record, the mask override
    table, the 20 label candidates, the exemplar indices, the selection checks, the margin audit, the four
    rater orders, the table of draws, and the four distributed workbooks;
  - 6 round-2 baseline files: the round-2 item table, the round-2 key (public since 2026-11-13) and the four
    round-2 response files;
  - 8 scripts: 36, 50, 51, 58, 59, 60, 61, 62.
  The round-3 key is not in the table and was not opened by the freeze.
- **Rules after the freeze** (enforced by scripts 60-62):
  - a workbook can be registered and the responses can be aggregated only while no pinned file differs from
    the table and the table has the logged hash;
  - once the first workbook is registered, the design files and the round-2 baseline files may not change;
    only scripts can be frozen again, with a logged reason. No second freeze took place: the run log holds
    one freeze line;
  - the analysis scripts 50 and 61 have not been changed since this first freeze. The verification script
    (`scripts/14_collect_and_verify.py`) checks that both are byte-identical to the first freeze (in the
    authors' working tree; the released copies of the scripts differ from the pinned files in their path
    lines and line endings, and the released copy of `36_e12_5_exemplars.py` also lacks comment and docstring
    examples that quoted review fragments or names, see `E12_7_design_freeze.csv` in the data dictionary);
    this check is the basis
    of the statement that the analyses were specified before rating;
  - scripts 58 and 59 refuse to regenerate the items, the orders and the workbooks; before the first
    registration this could be lifted only with a reason that is written to the run log, followed by a new
    freeze. The run log holds no such line.
- **The threshold 0.01 of the sensitivity analysis** (D2 (ii), section 9) was set on 2026-11-14 after the
  margin audit table had been seen and before any rating existed (no workbook distributed, no session
  held). It was approved with decision D2 on 2026-11-14 23:15 and is pinned with script 61 by the freeze.
- **Disclosure about the key file.** On 2026-11-14 (01:24 and 01:26), when the items were regenerated after
  the position masks, the analysis side computed the SHA-256 of `E12_7_key.csv` twice, once before and once
  after the regeneration, and compared the two digests with each other to confirm that the regeneration
  had not changed the file. The file was not opened, the digests were not printed or compared with
  candidate contents, and the assignment was not derived from them. Because the file has only two possible
  contents, a digest is equivalent to the content, so this departs from the rule that nothing reads the key
  before the aggregation is saved. The digests had been written to a scratch file, which an independent review noticed and reported; that
  file was deleted on 2026-11-14. The run log records no further hashing or reading of the key file before
  the logged key read (the regeneration of the orders on 2026-11-14 rewrote the file without reading or
  hashing it). The check was unnecessary, since the draw is
  deterministic. In addition, a directory listing made on 2026-11-15 showed the byte size of the key file
  (the run log records one such listing; the internal record of that day mentions a second one). The file
  was not opened, and the size is the same for either assignment.
- The step before the key read (section 8) freezes the analysis. It does not blind the analysis: every
  round-3 item is linked to a round-2 item whose model is public, and the seed of the code draw is
  documented, so the assignment can be worked out from the design files.

## 7. Sessions and registration
- Raters: the four raters of round 2, anonymous ids r1-r4; no names or contact data are stored in any
  released file. Design: one supervised session per rater on the rater's own copy of the workbook, with a
  10-minute break after item 36.
- **Session log** (`E12_7_session_log.csv`):

| rater | date | time | mode | supervisor (code) | same person as in round 2 | round-2 material kept closed during the session | round-2 results known to the rater |
|---|---|---|---|---|---|---|---|
| r1 | 2026-11-16 | 11:30-12:30 | in person | S1 | yes | yes | no |
| r2 | 2026-11-17 | 17:00-18:00 | in person | S1 | yes | yes | no |
| r3 | 2026-11-20 | 16:30-17:30 | in person | S1 | yes | yes | no |
| r4 | 2026-11-18 | 17:00-18:00 | in person | S1 | yes | yes | no |

- **How the session log was written.** The operating rules asked the corresponding author to enter one row
  per session. This was not done. The four rows were entered on 2026-11-20, after all sessions, by the
  analysis side from values that the corresponding author dictated on that day; the corresponding author
  did not edit the file. The first values given were one block without a rater code, dated 2026-11-13,
  10:00-11:00. They were not entered, because that date precedes the creation of the round-3 workbooks
  (2026-11-15). The corresponding author then stated that only the times differ between the raters and
  gave the four dates and times of the table; mode, supervisor and the three yes / no items are entered
  alike for the four raters on that statement.
- **When the workbooks were registered.** The operating rules asked for each workbook to be registered at
  the end of its session, while the rater was present. This was not done. The corresponding author handed
  the four completed workbooks to the analysis side on 2026-11-20, and all four were registered together
  on 2026-11-20 between 20:05:51 and 20:05:59. That each file is the file as it stood at the end of its
  session is therefore supported by statements of the corresponding author, not by a hash taken at that
  time.
- **Registered files** (`E12_7_workbook_receipts.csv`; last-saved time = the time stored inside the
  workbook, converted from UTC):

| rater | last saved | after the logged end of the session | registered | SHA-256 of the registered workbook |
|---|---|---|---|---|
| r1 | 2026-11-16 12:40:21 | 10 min 21 s | 2026-11-20 20:05:51 | `73117e8e284ec6ad5faa63aaf4b4bc4f42301792275957602e18ce8e2fa8d1dc` |
| r2 | 2026-11-17 22:42:06 | 4 h 42 min 6 s | 2026-11-20 20:05:54 | `200231d279d88e6981ed9b52529d1e758fceb6779b70cc6ae25204d803af325c` |
| r3 | 2026-11-20 17:43:41 | 13 min 41 s | 2026-11-20 20:05:56 | `04dc7f6f73277c94e8aeaf4479ca07aa529a5de535e2f16f7bed7bf4c8919df1` |
| r4 | 2026-11-18 18:06:14 | 6 min 14 s | 2026-11-20 20:05:59 | `f6a88b54f4caa2cd27149318066dd917341c2c2c612c203add10d94a73ca9c11` |

- All four registered files pass the strict validation of `scripts/60_e12_7_register_extract.py`: 72 rows
  in the rater's order, all 288 input cells filled, scales integer 1-5, no memo, no formula, and every cell
  that is not an input cell equal to the distributed workbook. The 18 distinct theme labels all belong to
  the 20 candidates. A first extraction attempt right after the registration wrote no file, because the
  session log had no rows yet; the extraction ran at 20:14 after the rows had been entered. The response
  files were not edited after the extraction (the released copies lack the empty `notes` column; see the
  data dictionary).
- **The r2 file** was last saved 4 h 42 min after the logged end of its session (22:42 against 18:00); the
  extraction printed a warning. Before the key read the analysis side put this to the corresponding author
  and asked whether to aggregate with the four registered files. The answer (translation): "The file was
  not saved after the session ended, so it was saved belatedly." The analysis side read this as: the r2
  workbook was not saved at the end of the session and was saved later that evening. Who saved it cannot
  be established from the file, and that its 288 responses are those of the session rests on this
  statement.
- **Same account for the r2 and r3 files.** The r2 and the r3 file were last saved by the same Excel
  account and with the same window position and size. The r1 file was last saved by a different account,
  and the r4 file carries no account. Account names were not read out; the released tables distinguish the
  accounts by the anonymous labels `account_1` and `account_2` only, and the labels do not say whose
  accounts they are. The revision counter of the last save is 1 for the r3 file and 0 for the others. The
  window position and size stored in the r1 file and in the r4 file differ from those of the r2 and r3
  files and from each other (`E12_7_stage2_session_facts.csv`, column `excel_window`); these values describe
  the screen arrangement of the computer that last saved a file and were not compared with the stated
  device. The
  r3 file was last saved at 17:43:41, shortly before the four files were passed to the manuscript-writing
  side (17:45).
- **Place, device and Excel account, as stated.** Place and device were not recorded when the session log
  was written. On 2026-11-20 21:01 the corresponding author stated, as relayed to the analysis side by the
  manuscript-writing side (translation): "Conducted in the UX Lab
  on campus. The rating was done on a laptop and, naturally, with Excel running under my account." The
  statement is recorded in `E12_7_session_log_addendum.csv`; the session log itself was not edited, because
  its SHA-256 is recorded in the extraction manifest. Statement and file facts side by side, not
  reconciled:

| rater | place (stated) | device (stated) | Excel account (stated) | account recorded in the registered file as last saving it | file fact against the statement |
|---|---|---|---|---|---|
| r1 | university UX Lab | laptop | the corresponding author's account | `account_1` | a different account than for the r2 and r3 files; not explained by the statement |
| r2 | university UX Lab | laptop | the corresponding author's account | `account_2` | same account as for the r3 file; consistent with the statement |
| r3 | university UX Lab | laptop | the corresponding author's account | `account_2` | same account as for the r2 file; consistent with the statement |
| r4 | university UX Lab | laptop | the corresponding author's account | none recorded | the file carries no account; not explained by the statement |

- **No separate originals.** No separate original saved by a rater exists for any of the four files.
  Whether a file was saved again after it had been received, and whether its 288 responses then equal the
  original ones, could not be checked.
- **Registered files and the copies of the manuscript-writing side.** The manuscript-writing side had
  received copies of the four workbooks on 2026-11-20 at 17:45. For r4 the SHA-256 of its copy equals that
  of the registered file. For r1, r2 and r3 the bytes differ (SHA-256 of the copies beginning `795e45bd`,
  `4b7929ce` and `b7a894bf`), although the last-saved times stored inside the files agree for all four.
  Asked which copy to register, the corresponding author answered (translation; the two terms in brackets
  replace product names): "I think this is an issue that arises because the environments in which [the
  analysis side] and [the manuscript-writing side] run are different. They are the same files." A SHA-256
  does not depend on the machine that computes it, and the r4 values agree, so this statement does not
  explain the byte difference. The files handed to the analysis side were registered on this statement.
  The cause of the byte difference has not been established on either side.
- **Content digest of the 288 responses.** Definition: for one rater, the 72 lines
  `item_id|theme_label|coherence|actionability|distinctiveness`, sorted by ascending item id, joined by a
  line feed (no line feed after the last line), encoded as UTF-8; label with leading and trailing blanks
  removed, runs of blanks reduced to one and one blank on each side of a slash; SHA-256 of that text
  (`E12_7_stage2_session_facts.csv`, column `response_content_digest`). The manuscript-writing side
  computed the same digest on its copies on 2026-11-20 and confirmed that it is **identical for all four
  raters**:

| rater | content digest of the 288 responses |
|---|---|
| r1 | `88eb73e97feb95eb77cafea9f3104560a92b82c5089792fe178ddf5f38230a37` |
| r2 | `38bae24a36d626a31be9250ba9d1c775aff13ff3d10199bbcd12964f110caf61` |
| r3 | `90a63e03bd5025d7d07c4b38b6f29d2076b8b3e7fdbe9c83eebb99611380adac` |
| r4 | `f1cedbdc970a7861285ef4693916f9051b4af7b9e2cef079581f6193796d09f8` |

## 8. Aggregation
- Extraction: script 60 → `panel3_responses_r1..r4.csv` (4 × 72 rows; the empty memo column `notes` is not
  released) and `E12_7_extraction_manifest.csv`.
- Aggregation: `scripts/61_e12_7_panel_aggregate.py` with default options (seed 42, 10,000 bootstrap
  resamples; python 3.10.9, numpy 1.26.4, scipy 1.15.3, pandas 2.3.3, statsmodels 0.14.6, pingouin 0.6.1).
  The script runs only if the design freeze is clean, the hash of every stored workbook equals the receipt
  and the manifest, and the workbook passes the strict validation again; it aggregates the ratings read
  from the hashed workbook bytes and stops if a response file differs from them.
- **Freeze, then key.** All aggregates keyed by code (133 rows) are written to `E12_7_panel_stats.csv` and
  to the frozen copy `E12_7_panel_stats_blind.csv`; the SHA-256 of that copy is logged; only then is the
  key read, and the time of the key read is logged before the file is opened.
  - SHA-256 of `E12_7_panel_stats_blind.csv`:
    `0923f312a38a6370877b73428343cbaae20d50926ab252b3d89b6a073ed6fd91`
  - key read: 2026-11-20 20:18:28 (UTC+9).
  - Key: **P = AF, Q = M6PM** (it agrees with the round-2 link of all 72 items).
- **Rows of the final table: 133 + 59 + 42 = 234.** 133 rows frozen before the key read; 59 rows of section
  `unblinded` (the per-code rows again under the model names, AF − M6PM, the key and the time of the key
  read); 42 rows of section `sensitivity_margin` (section 9). The SHA-256 of the 42 sensitivity rows was
  logged when the key stage was completed
  (`f847e36a5fa895e8a53265a5e1b81a0eb30c96d07c5c6f5e6059f6b2f9d3dfc6`); a later run must reproduce them.
- The first 133 rows of the final table hold the same values as the frozen copy. The two files are not
  byte-identical in these rows: the column `n` is written as integer text in the frozen copy and as
  decimal text in the final table.
- After the aggregation the manuscript-writing side recomputed, from its copies of the workbooks, the main
  analysis, the shift on the anchors and the AF − M6PM difference on the boundary items, and found them
  equal to `E12_7_panel_stats.csv` (2026-11-20).

## 9. Analysis plan, labels and registered results
The plan is the code of script 61, pinned by the design freeze before the first session. Item mean = mean
of the four raters. Values below come from `E12_7_panel_stats.csv` and are rounded to 3 decimals from
the stored values (4 decimals; p at 6 decimals), exact halves away from zero (-0.3125 -> -0.313,
0.0625 -> 0.063); p values below 0.001 are given as stored. The ICC intervals are given with the 2 decimals
of the table, and the values per rater and per code in the session-shift table are taken from the `note`
column. CI = 95 %
percentile bootstrap, 10,000 resamples, seed 42.

**Agreement and descriptives** (same functions as round 2).

| | Coherence | Actionability | Distinctiveness |
|---|---|---|---|
| ICC(2,k), all 72 items [95 % CI] | 0.938 [0.91, 0.96] | 0.839 [0.70, 0.91] | 0.915 [0.87, 0.95] |
| ICC(2,1), all 72 items [95 % CI] | 0.792 [0.72, 0.85] | 0.566 [0.37, 0.71] | 0.729 [0.62, 0.81] |
| ICC(2,k), 60 boundary items | 0.936 | 0.833 | 0.919 |
| ICC(2,1), 60 boundary items | 0.784 | 0.555 | 0.740 |
| mean (SD) of the item means, M6PM boundary (n = 30) | 3.025 (0.945) | 3.875 (0.672) | 2.792 (0.952) |
| mean (SD) of the item means, AF boundary (n = 30) | 3.483 (0.954) | 3.933 (0.838) | 3.150 (1.016) |
| mean (SD) of the item means, M6PM anchors (n = 6) | 3.708 (0.765) | 4.458 (0.579) | 3.375 (0.905) |
| mean (SD) of the item means, AF anchors (n = 6) | 4.208 (0.732) | 4.250 (0.548) | 3.667 (0.563) |

Theme labels: Fleiss' kappa 0.742 on the 72 items (majority label, at least 3 of 4 raters, on 60 items;
unanimous on 44) and 0.707 on the 60 boundary items (48; 34).

**Primary analysis** (section `main` of the table; "main analysis" in the docstring of script 61) — the
only contrast the plan specifies as its main analysis. Per model: item mean of the boundary
item (round 3) minus item mean of the random-exemplar item of the same cluster (round 2), paired over the
30 clusters. Paired bootstrap CI; Wilcoxon signed-rank test (the call of round 2: zeros dropped); d_z.
Robustness rows, labelled `ROBUSTNESS` in the table: Wilcoxon with Pratt's handling of zeros, and an exact
conditional p (sign-flip distribution with tied ranks).

| model | scale | boundary (round 3) | random (round 2) | difference [95 % CI] | Wilcoxon p | d_z | p (Pratt) | p (exact conditional) |
|---|---|---|---|---|---|---|---|---|
| M6PM | Coherence | 3.025 | 3.142 | -0.117 [-0.425, 0.200] | 0.359 | -0.132 | 0.316 | 0.369 |
| M6PM | Actionability | 3.875 | 3.617 | +0.258 [0.092, 0.425] | 0.010 | +0.548 | 0.009 | 0.009 |
| M6PM | Distinctiveness | 2.792 | 3.200 | -0.408 [-0.658, -0.167] | 0.005 | -0.584 | 0.005 | 0.004 |
| AF | Coherence | 3.483 | 3.692 | -0.208 [-0.425, 0.025] | 0.079 | -0.325 | 0.080 | 0.080 |
| AF | Actionability | 3.933 | 3.683 | +0.250 [0.008, 0.492] | 0.080 | +0.361 | 0.056 | 0.081 |
| AF | Distinctiveness | 3.150 | 3.633 | -0.483 [-0.717, -0.267] | 0.000518 | -0.752 | 0.000705 | 0.000217 |

This difference crosses rounds: the boundary items were rated in round 3 and the random items in round 2.

**Session shift** — the 12 anchors. s = item mean in round 3 minus item mean of the same item in round 2;
bootstrap over the 12 items (the table notes that with 12 units the interval tends to be too narrow). The
section `anchor` gives the same comparison per rating (12 items × 4 raters = 48 pairs; the session log
gives the same person for all four rater codes).

| scale | s [95 % CI] | s by code (AF / M6PM, 6 anchors each) | mean change per rater (r1 / r2 / r3 / r4) | mean absolute change | identical rating | within 1 point |
|---|---|---|---|---|---|---|
| Coherence | +0.479 [0.333, 0.646] | +0.583 / +0.375 | -0.083 / +0.417 / +1.000 / +0.583 | 0.604 | 23 of 48 | 45 of 48 |
| Actionability | +0.500 [0.271, 0.729] | +0.500 / +0.500 | +0.250 / +0.250 / +1.083 / +0.417 | 0.542 | 28 of 48 | 44 of 48 |
| Distinctiveness | -0.125 [-0.313, 0.063] | -0.125 / -0.125 | -0.333 / +0.083 / -0.250 / 0.000 | 0.583 | 25 of 48 | 45 of 48 |

The same rater gave the same theme label to the same item in 41 of the 48 pairs.

**Exploratory: difference net of the shift** — labelled `EXPLORATORY`. Primary difference minus s; CI from
independent resampling of the 30 pairs and the 12 anchors. The interval is approximate: 6 of the 30
round-2 partners of a model are also anchors, and the same raters enter both terms.

| model | Coherence | Actionability | Distinctiveness |
|---|---|---|---|
| M6PM | -0.596 [-0.950, -0.246] | -0.242 [-0.538, 0.046] | -0.283 [-0.600, 0.021] |
| AF | -0.688 [-0.963, -0.417] | -0.250 [-0.596, 0.083] | -0.358 [-0.654, -0.075] |

**Descriptive: comparison of the two models on the boundary items** — labelled `DESCRIPTIVE`, because the
boundary sets of the two models differ in how close they lie to a boundary. AF − M6PM on the 30 + 30
boundary items; independent cluster-level bootstrap; Mann-Whitney U; Cliff's delta.

| scale | AF − M6PM [95 % CI] | U (AF) | p | Cliff's delta |
|---|---|---|---|---|
| Coherence | +0.458 [-0.017, 0.942] | 569.5 | 0.077 | +0.266 |
| Actionability | +0.058 [-0.317, 0.442] | 471.5 | 0.754 | +0.048 |
| Distinctiveness | +0.358 [-0.133, 0.850] | 542.0 | 0.174 | +0.204 |

**Sensitivity analyses D2 (i)-(iii)** — every row labelled "SENSITIVITY, specified before rating (author
decision D2 of 2026-11-14)". They were specified on 2026-11-14 and coded in script 61 before any rating;
the script is pinned by the design freeze. They are computed after the key read, because the margin tables
are keyed by model name, and are therefore not part of the frozen 133 rows. The threshold 0.01 was set
after the margin audit table had been seen (section 6).

(i) Closeness to the boundary: distribution over the 30 clusters of a model of the cluster mean |m| of the
8 selected reviews (no rating enters these rows; values as stored).

| model | mean | SD | median | minimum | maximum | clusters whose largest selected \|m\| is at most 0.01 |
|---|---|---|---|---|---|---|
| M6PM | 0.002329 | 0.006053 | 0.000564 | 0.000061 | 0.032670 | 27 of 30 |
| AF | 0.015680 | 0.025063 | 0.002388 | 0.000081 | 0.084769 | 20 of 30 |

(ii) The primary analysis and the model comparison repeated on the clusters whose largest selected |m| is
at most 0.01.

| | scale | difference [95 % CI] | p | d_z or Cliff's delta |
|---|---|---|---|---|
| M6PM, boundary − random (27 clusters) | Coherence | -0.065 [-0.389, 0.259] | 0.570 | -0.072 |
| | Actionability | +0.287 [0.111, 0.463] | 0.010 | +0.593 |
| | Distinctiveness | -0.417 [-0.685, -0.148] | 0.009 | -0.568 |
| AF, boundary − random (20 clusters) | Coherence | -0.300 [-0.588, 0.000] | 0.059 | -0.434 |
| | Actionability | +0.250 [-0.075, 0.588] | 0.203 | +0.320 |
| | Distinctiveness | -0.675 [-0.975, -0.375] | 0.001 | -0.980 |
| AF − M6PM on the boundary items (20 against 27 clusters) | Coherence | -0.068 [-0.491, 0.376] | 0.754 | -0.056 |
| | Actionability | -0.012 [-0.430, 0.411] | 0.965 | -0.009 |
| | Distinctiveness | -0.153 [-0.579, 0.281] | 0.649 | -0.080 |

(iii) Spearman correlation between the cluster-level difference boundary (round 3) − random (round 2) and
log10 of the cluster mean |m|. The mean |m| is used as stored at 6 decimals; the rounding makes two pairs
of clusters tie, which can move the coefficient in the third decimal (M6PM, pooled). The pooled row is
confounded with the model.

| | Coherence | Actionability | Distinctiveness |
|---|---|---|---|
| M6PM (30 clusters) | -0.197 (p = 0.296) | -0.172 (p = 0.364) | +0.228 (p = 0.226) |
| AF (30 clusters) | +0.243 (p = 0.195) | -0.032 (p = 0.868) | +0.539 (p = 0.002) |
| pooled (60 clusters) | +0.031 (p = 0.816) | -0.081 (p = 0.537) | +0.369 (p = 0.004) |

**Order model.** Slope of the presentation index (1-72) in a linear mixed model of the single ratings (288
per scale), REML. Primary: crossed random intercepts for rater and item. Secondary: random intercept for
rater only. The fit with the highest log-likelihood among three optimiser sequences is reported. Values as
stored (4 decimals).

| model | scale | slope per position [95 % CI] | p |
|---|---|---|---|
| crossed rater × item (primary) | Coherence | 0.0024 [-0.0006, 0.0053] | 0.116 |
| | Actionability | 0.0030 [-0.0001, 0.0061] | 0.057 |
| | Distinctiveness | -0.0012 [-0.0045, 0.0021] | 0.475 |
| rater only (secondary) | Coherence | 0.0052 [-0.0006, 0.0110] | 0.079 |
| | Actionability | 0.0064 [0.0017, 0.0111] | 0.008 |
| | Distinctiveness | 0.0021 [-0.0038, 0.0081] | 0.485 |

Random numbers: `SeedSequence(42).spawn(4)` gives the streams for the shift, the pairs, the anchors of the
net-of-shift interval and the model comparison; the index matrices are shared by both codes and all
scales. The sensitivity analyses use the children 4-6 of `SeedSequence(42).spawn(7)`.

## 9a. Post hoc tables (not part of the registered analysis)
The five tables `E12_7_stage2_*.csv` were computed by `scripts/64_e12_7_stage2_descriptives.py` on
2026-11-20 **after the key read**. Three of their contents were asked for by the manuscript-writing side
on 2026-11-20, after it had looked at key-free descriptives of the completed workbooks: the agreement by
round, the repeated reviews, and the comparison of the session record with the files. Two had been asked
for earlier and were asked for again on that day: the ratings of the three items of section 3 and the 16
unconstrained pairs of section 4. The leave-one-rater-out table (`E12_7_stage2_rater_sensitivity.csv`) was
not asked for; the analysis side added it, and the manuscript-writing side afterwards used it for
Supplementary Table S12. The manuscript-writing side had also asked for a sensitivity analysis by whether a
rater knew the round-2 results; there was nothing to compute, because the session log gives "no" for all
four raters. None of the tables was specified before rating, and none is part of the frozen analysis.
Every row carries the column `label`: "POST_HOC: computed after the key read of 2026-11-20; requested by
the writing side on 2026-11-20; not part of the frozen analysis" in four tables, and "POST_HOC: computed
after the key read of 2026-11-20; added by the analysis side, not requested; not part of the frozen
analysis" in the leave-one-rater-out table. The script refuses to run before the run log holds the key-read line. No rater is
excluded from the registered analysis.

| file | rows | content |
|---|---|---|
| `E12_7_stage2_agreement.csv` | 504 | agreement by round and item set: ICC(2,1), ICC(2,k), Fleiss' kappa of the labels, exact and within-1 agreement and Pearson r for the six rater pairs, SD of the item means, pooled within-item SD. Item sets: round 2 all 90 / 60 random / 30 most-separated / the 12 items that return as anchors; round 3 all 72 / 60 boundary / 12 anchors |
| `E12_7_stage2_rater_sensitivity.csv` | 75 | the primary difference, the shift on the anchors and the difference net of the shift with all four raters and with one rater left out |
| `E12_7_stage2_item_notes.csv` | 72 | the three items of section 3 (12 rows); the 16 unconstrained pairs of section 4 with row distance and ratings (48 rows) and a summary by row distance (12 rows) |
| `E12_7_stage2_duplicate_reviews.csv` | 8 | reviews that occur in two items of round 3 (text given as a hash prefix only) |
| `E12_7_stage2_session_facts.csv` | 4 | per rater code: logged session, last-saved time, registration, hashes, content digest (section 7) |

Values from these tables, stated as post hoc description:
- ICC(2,k) on the 12 items rated in both rounds by the same raters: round 2 0.771 / 0.726 / 0.542, round 3
  0.922 / 0.827 / 0.842 (Coherence / Actionability / Distinctiveness). The ICC values of the full item sets
  in this table equal those of the registered tables of rounds 2 and 3.
- Primary difference with one rater left out (three raters):

| model, scale | all four | without r1 | without r2 | without r3 | without r4 |
|---|---|---|---|---|---|
| M6PM Coherence | -0.117 | +0.067 | -0.133 | -0.200 | -0.200 |
| M6PM Actionability | +0.258 | +0.422 | +0.200 | +0.078 | +0.333 |
| M6PM Distinctiveness | -0.408 | -0.356 | -0.489 | -0.256 | -0.533 |
| AF Coherence | -0.208 | -0.089 | -0.233 | -0.267 | -0.244 |
| AF Actionability | +0.250 | +0.333 | +0.289 | +0.033 | +0.344 |
| AF Distinctiveness | -0.483 | -0.489 | -0.489 | -0.411 | -0.544 |

- Reviews shown twice in round 3: the 576 review cells hold 568 distinct texts; the 8 repetitions are each
  the same review (same city and row index) in two items — 7 in an anchor and a boundary item (6 of them
  in the anchor and the boundary item of the same model and cluster), 1 in the boundary sets of the two
  models.
- The 16 unconstrained pairs: where the two items were fewer than 12 rows apart (36 rater × pair × scale
  cells) the two ratings were identical in 16 cells, mean absolute difference 0.611; at 12 rows or more
  (156 cells) in 58 cells, 0.737; on adjacent rows (6 of the 36 cells) in 3 cells, 0.500.

## 10. Limitations
1. Boundary and random exemplars were rated in different rounds. The difference of the primary analysis
   includes the shift between the rounds. Subtracting the shift measured on the 12 anchors (Coherence
   +0.479, Actionability +0.500) is exploratory, and the number of anchors is small.
2. The anchors were not presented as in round 2: the Polarity column was absent and parts of the
   instruction text differ (section 3). Whether the shift is an effect of the round or of the presentation
   cannot be separated.
3. In 13 of the 60 pairs of the primary analysis the two items share one or two of their reviews (16
   reviews in all; check V4 in section 2). In these clusters the boundary set and the round-2 random set
   are not independent.
4. The workbooks were not registered at the end of the sessions, and the r2 file was last saved 4 h 42 min
   after the logged end of its session. That the registered files are the files of the sessions is
   supported only by statements of the corresponding author (section 7).
5. The session log holds values that the corresponding author dictated afterwards. Place, device and Excel
   account are known only from a later statement; the account recorded in the r1 file and the absence of
   an account in the r4 file are not explained by it (section 7).
6. The registered files of r1-r3 differ in bytes from the copies of the manuscript-writing side. The
   content digests of the 288 responses are identical for all four raters; the cause of the byte
   difference is not established (section 7).
7. The boundary sets of the two models are not equally close to a boundary (largest selected |m| at most
   0.01 in 27 of 30 M6PM clusters and in 20 of 30 AF clusters). The comparison of the models is descriptive,
   and on the near-boundary clusters alone the sign of the difference reverses (sensitivity analysis (ii)).
8. The figures of section 9a are post hoc.
9. Round 3 was run when the round-2 key and results were already open. According to the session log the
   raters did not know the round-2 results.

Recorded before the sessions and described in the sections above: the raters' blinding rests on the
conduct of the sessions, because city and keyword list of all 72 items equal those of items of the round-2
workbooks, which showed the codes A and B, and the 12 anchors repeat round-2 items with their 8 reviews;
the 12 identical-keyword pairs partly reveal the anchors (each pair is one anchor and one boundary item;
which of the two is the anchor is not shown); the analysis was not blind to the models (section 6); the
order constraint covers identical keyword lists only (section 4); the threshold 0.01 was set after the
margins had been seen (section 6).

## Data dictionary
Names and values are those used when the panel was designed and analysed; none was renamed. Identifying
columns (`rater`, `model`, `city`, `cluster_id`, `polarity`, `n_members`) are not repeated below.
`SHA256SUMS.txt` lists the SHA-256 of the released files of this folder.

- **`set_type` in round 3** (`E12_7_panel_items.csv`, `E12_7_item_means.csv`, `E12_7_exemplar_indices.csv`):
  - `boundary` = **the near-boundary set of round 3**: the 8 cluster members with the smallest |m|. In the
    round-3 files this value means what it says. It differs from the value `boundary` of the round-2 files
    (`human_eval/round2/E12_5_*`, `E12_6_*`), which denotes the most-separated set (see the round-2
    protocol);
  - `anchor` = a round-2 random-exemplar item shown again with the same keywords and reviews (12 items).
- `set_type` in `E12_7_exemplar_auto.csv` (4 sets per cluster, 240 rows): `boundary` = the round-3 set;
  `random_r2`, `centroid_r2`, `most_separated_r2` = the three round-2 sets, the last being the set that the
  round-2 files call `boundary`. Statistics: `n` (8), `mean_m` (mean signed margin), `mean_abs_m` (mean |m|),
  `mean_cos_to_centroid`, `keyword_hit_rate` (share of the 8 reviews whose preprocessed text contains at
  least one of the cluster's top-10 keywords), `mean_len_words`; all four sets are evaluated with the same m.
- `E12_7_panel_items.csv` (72 rows; the columns `review_1`..`review_8` are removed): `item_id`,
  `model_code` (P or Q, resolved in `E12_7_key.csv`), `city`, `cluster_id` (merged cluster 1-10 within city
  and model; 1-5 positive, 6-10 negative), `polarity`, `set_type`, `top10_keywords`, `top15_keywords`,
  `r2_random_item_id` (the round-2 random-exemplar item of the same model, city and cluster).
- `E12_7_exemplar_indices.csv` (60 rows): `row_indices` = the 8 row indices (0-based) of the boundary set in
  the preprocessed sample of the city, in ascending order of |m| = the order shown. The indices of an
  anchor are those of the `random` set of the same model, city and cluster in
  `human_eval/round2/E12_5_exemplar_indices.csv`.
- `E12_7_selection_checks.csv` (60 rows): `n_members`; `V1_same_ids`, `V1_same_order`;
  `mean_abs_m_boundary`, `mean_abs_m_r2_random`, `mean_abs_m_r2_centroid`, `mean_abs_m_r2_most_separated`
  (cluster mean |m| over the 8 reviews of the set, 6 decimals); `V2_smaller_than_all`;
  `V4_overlap_r2_random`, `V4_overlap_r2_most_separated`, `V4_overlap_r2_centroid` (number of the 8
  boundary reviews that also belong to that round-2 set).
- `E12_7_margin_audit.csv` (60 rows): `m_min`, `m_p5`, `m_p25`, `m_p50`, `m_p75`, `m_p95`, `m_max`
  (distribution of the signed margin over all members of the cluster), `share_m_gt_0`, `selected_m` (the 8
  selected signed values in the order shown), `selected_abs_m_max`, `n_selected_m_gt_0`.
- `E12_7_mask_review_overrides.csv` (8 rows): `city`, `row_index`, `masked_sha256` (SHA-256 of the output of
  the masking rule for that review), `n_spans`, `spans` (start-end character positions in that output, end
  exclusive, separated by `;`), `reason` (with a code of the finding; no names).
- `E12_7_rater_order_r1..r4.csv`: `order_index` (1-72), `item_id`. `E12_7_rater_order_draws.csv`: `generator`,
  `draws`, `anchors_pos_1_36`, `anchors_pos_37_72`, `min_pair_distance`, `max_run_city`, `max_run_code`,
  `anchor_positions`.
- `E12_7_design_freeze.csv` (30 rows): `role` (`design`, `round2_baseline`, `script`), `file`, `sha256`. The
  paths are those of the working project (`outputs/E12/` held the data files of rounds 2 and 3). The hashes
  describe the files as they were at the freeze. Released copies that do not reproduce their hash: the two
  item tables (review-text columns removed), the four round-2 response files (`notes` column removed) and
  the eight scripts (path lines relativised, CRLF instead of LF line endings; in `36_e12_5_exemplars.py` also 17
  comment and docstring lines whose examples quoted review fragments or names of persons are replaced, with no
  change to any executable statement); the four workbooks are not released.
- `E12_7_workbook_build.json`: `marker`, `show_city`, `partition_code`, `variant`,
  `distinctiveness_scope`, `items_sha256`, `workbook_sha256` (the four distributed blank workbooks),
  `built_at`.
- `E12_7_key.csv`: `model`, `model_code`.
- `panel3_responses_r1..r4.csv` (72 rows each): `item_id`, `rater`, `theme_label`, `coherence`,
  `actionability`, `distinctiveness`, `order_index`. The extracted files had an eighth column `notes` (the
  optional memo, empty in all 288 rows); it was removed for the release. The released files therefore do
  not reproduce the `responses_sha256` values of `E12_7_extraction_manifest.csv` and
  `E12_7_stage2_session_facts.csv`; their hashes are in `SHA256SUMS.txt`. The `response_content_digest` of
  section 7 does not use `notes` and is reproduced by the released files. There is no set-type column; the
  set type of a rating is obtained by joining on `item_id`.
- `E12_7_workbook_receipts.csv`: `rater`, `sha256`, `bytes`, `registered_at`, `status` (`active`), `reason`
  (filled only if a file replaces an earlier one; empty), `wb_modified_utc` (last-saved time stored inside
  the workbook, UTC).
- `E12_7_extraction_manifest.csv`: `rater`, `workbook_sha256`, `responses_sha256` (of the response file as
  extracted, with its empty `notes` column; not the hash of the released copy), `rows`, `extracted_at`,
  `session_log_sha256`.
- `E12_7_session_log.csv`: `rater`, `date`, `start_time`, `end_time`, `mode` (`대면` = in person),
  `supervisor` (a code), `same_person_as_round2`, `round2_materials_closed`,
  `round2_results_known_to_rater`, `notes` (how the row was entered; section 7).
  `E12_7_session_log_addendum.csv`: `place_as_stated`, `device_as_stated`, `excel_account_as_stated`,
  `file_last_saved_by_account` (anonymous label, or the text `no account recorded in the file`),
  `file_fact_vs_statement`, `source`. In `notes`, `source` and in `session_log_entry` of
  `E12_7_stage2_session_facts.csv` the name `Claude Code` denotes the analysis side (see the first
  paragraph of this note).
- `E12_7_panel_stats.csv` (234 rows) and `E12_7_panel_stats_blind.csv` (133 rows): `section`, `metric`,
  `scale`, `scope`, `value`, `ci_lo`, `ci_hi`, `p`, `n`, `note`. The labels EXPLORATORY, DESCRIPTIVE,
  ROBUSTNESS and SENSITIVITY stand in `note`. In the `order` rows `note` marks the crossed model as PRIMARY
  and the rater-only model as secondary; this refers to the two order models. The rows of section
  `main` do not carry the word PRIMARY; its robustness rows (`wilcoxon_W_pratt`,
  `wilcoxon_exact_conditional_p`) are labelled ROBUSTNESS.

| `section` | `metric` | `scope` |
|---|---|---|
| `descriptives` | `item_mean_mean`, `item_mean_sd`; `rater_mean` | `P/boundary`, `Q/boundary`, `P/anchor`, `Q/anchor`; `r1`..`r4` |
| `agreement` | `ICC2k`, `ICC21`, `fleiss_kappa_theme_label`, `majority_label_share_ge3of4`, `unanimous_label_share` | `all_72`, `boundary_60` |
| `anchor` | `same_rater_mean_diff_r3_minus_r2`, `same_rater_mean_abs_diff`, `same_rater_share_identical`, `same_rater_share_within_1`, `same_rater_share_same_label` | `12 items x 4 raters` |
| `session_shift` | `s_anchor_item_mean_r3_minus_r2` | `12 anchors` |
| `main` | `boundary_r3_minus_random_r2`, `wilcoxon_W`, `wilcoxon_W_pratt`, `wilcoxon_exact_conditional_p`, `d_z`, `mean_boundary_r3`, `mean_random_r2` | `P`, `Q` |
| `corrected_exploratory` | `boundary_minus_random_minus_s` | `P`, `Q` |
| `model_comparison_descriptive` | `diff_P_minus_Q_boundary`, `mannwhitney_U`, `cliffs_delta_P_vs_Q` | `P-Q` |
| `order` | `mixedlm_slope_order_index_crossed_rater_item`, `mixedlm_slope_order_index_rater_only` | `all_72` |
| `unblinded` (final table only) | the `main` and `corrected_exploratory` metrics with the prefix `M6PM:` or `AF:`; `diff_AF_minus_M6PM_boundary`, `cliffs_delta_AF_vs_M6PM_boundary`, `mannwhitney_U_AF`; `code_to_model`, `unblinded_at` | `M6PM`, `AF`; `boundary`; `key`; empty for `unblinded_at` |
| `sensitivity_margin` (final table only) | (i) `mean_abs_m_cluster_mean`, `_sd`, `_median`, `_min`, `_max`, `n_clusters_max_abs_m_le_0.01`; (ii) `boundary_r3_minus_random_r2_subset`, `d_z_subset`, `diff_AF_minus_M6PM_boundary_subset`, `cliffs_delta_AF_vs_M6PM_boundary_subset`, `mannwhitney_U_AF_subset`; (iii) `spearman_diff_vs_log10_mean_abs_m` | `M6PM`, `AF`; `boundary`; `pooled_60` |

  In all metric names and scopes of these two files `boundary` denotes the near-boundary set of round 3,
  and `random_r2` the round-2 random set. `value` is rounded to 4 decimals (6 in part (i) of
  `sensitivity_margin`), `p` to 6. For `wilcoxon_W`, `n` is the number of non-zero differences. The ICC
  intervals are those of the ICC routine, at 2 decimals.
- `E12_7_item_means.csv` (72 rows): item mean of the four raters per scale, with `model_code`, `city`,
  `cluster_id`, `set_type`, `r2_random_item_id`.
- **Post hoc tables** (`E12_7_stage2_*.csv`): the column **`label`** begins with "POST_HOC" in every row
  and marks the table as not registered; it contains "requested by the writing side on 2026-11-20" in four
  tables and "added by the analysis side, not requested" in `E12_7_stage2_rater_sensitivity.csv` (section
  9a).
  - `E12_7_stage2_agreement.csv`: `round`, `scope` (`all_90`, `random_60`, `most_separated_30`,
    `anchors_12`; `all_72`, `boundary_60`, `anchors_12`), `n_items`, `scale` (`all_three` = the three scales
    together), `rater_pair`, `metric` (`ICC21`, `ICC2k`, `sd_item_means`, `pooled_within_item_sd`,
    `mean_rating`, `fleiss_kappa_theme_label`, `majority_label_share_ge3of4`, `unanimous_label_share`,
    `pair_exact_agreement`, `pair_within_1`, `pair_pearson_r`), `value`, `note`.
  - `E12_7_stage2_rater_sensitivity.csv`: `subset` (`all four raters`, `without r1` .. `without r4`),
    `n_raters`, `model`, `scale`, `metric` (`boundary_r3_minus_random_r2`, `s_anchor_item_mean_r3_minus_r2`,
    `boundary_minus_random_minus_s`), `value`, `p_wilcoxon` (Wilcoxon signed-rank on the non-zero
    differences), `n`.
  - `E12_7_stage2_item_notes.csv`: `note_type` (`example_overlap_item`, `near_identical_keyword_pair`,
    `near_identical_keyword_pair_summary`), `item_a`, `item_b`, `city`, `model_a`, `model_b`, `set_a`,
    `set_b`, `shared_keywords_of_15`, `scale`, `item_mean_a`, `item_mean_b`, `per_rater_a`, `per_rater_b`,
    `position_or_distance` (position of the item in the four orders, or row distance within a pair),
    `context`.
  - `E12_7_stage2_duplicate_reviews.csv`: `text_sha256_16` (first 16 hex digits of the SHA-256 of the
    masked text), `text_len_chars`, `occurrences_of_text`, and for the two occurrences `city_`, `item_`,
    `model_`, `code_`, `set_`, `cluster_`, `review_no_` (1-8), `row_index_`; `same_review_row`, `kind`.
  - `E12_7_stage2_session_facts.csv`: the session-log values, `workbook_last_saved_kst`,
    `minutes_last_saved_after_session_end` (rounded to whole minutes: 10, 282, 14, 6; section 7 gives the
    seconds), `registered_at`, `workbook_sha256`, `workbook_bytes`,
    `responses_sha256` (as in the extraction manifest), `response_content_digest` (section 7), `last_saved_by_account` (anonymous label;
    empty if the file carries none), `excel_window` (window position and size stored in the workbook),
    `revIDLastSave`, `session_log_entry`.
- **Tables of code check C6** (`E12_7_C6_*.csv`, all four in `results_csv/`, written by
  `scripts/63_e12_7_c6_theme_definitions.py`; full data dictionary in `results_csv/UNIVERSAL_THEMES.md`).
  They carry the prefix of this round but are not panel data: they recompute the number of cross-city
  ("universal") themes under two matching rules and two keyword counts. `rule` = `A_one_to_one` or
  `B_reuse`; `top_n` = number of top keywords compared (10 or 15); `tau` = matching threshold (0.10, 0.15,
  0.20, 0.25). The one-to-one rule of the manuscript is `A_one_to_one` with `top_n` = 15, its best-match
  rule is `B_reuse` with `top_n` = 10; the other two combinations are given for comparison.
  - `E12_7_C6_universal_summary.csv`: `site`, `model`, `grid`, `K`, `top_n`, `rule`,
    `tau`, `n_runs`, `mean`, `sd`, `min`, `max`, `note`.
  - `E12_7_C6_universal_by_run.csv`: one row per run and definition (`n_universal`, with `sample`, `seed`,
    `source`, `stored_value`, `stored_file`, `polarity_group_mismatch`, `n_universal_id_grouping`).
  - `E12_7_C6_regression.csv`: comparison of the recomputed counts with the stored ones (`n_runs_compared`,
    `n_equal`, `all_equal`, `note`). `E12_7_C6_tie_resolutions.csv`: the exact ties met by the one-to-one
    rule in the seed-42 run and the counts under each way of resolving them.

## Manuscript tables and files

| manuscript | file | rows used |
|---|---|---|
| Table 10, third-round rows | `E12_7_panel_stats.csv` | section `unblinded`: `M6PM:mean_boundary_r3`, `AF:mean_boundary_r3`, `M6PM:boundary_r3_minus_random_r2`, `AF:boundary_r3_minus_random_r2`; section `session_shift`; section `agreement`: `ICC2k`, scope `all_72`, and the theme-label rows |
| Supplementary Table S10 | `E12_7_panel_stats.csv` | sections `unblinded` (primary analysis with its robustness rows `...:wilcoxon_W_pratt` and `...:wilcoxon_exact_conditional_p`, net of the shift, AF − M6PM), `session_shift`, `anchor`, `sensitivity_margin` (D2 (i)-(iii)), `order` |
| Supplementary Table S11 | `E12_7_stage2_agreement.csv` | post hoc (section 9a) |
| Supplementary Table S12 | `E12_7_stage2_rater_sensitivity.csv` | post hoc (section 9a) |
| Supplementary Table S9 | `results_csv/E12_7_C6_universal_summary.csv` | code check C6 (not panel data): rows `site = E3_resample`, `top_n = 10`, `rule = B_reuse`, `tau = 0.15`; the same counts per seed and summarised are in `results_csv/E12_7_universal_themes_by_seed.csv` and `E12_7_universal_themes_summary.csv` (code check C4, `scripts/57_e12_7_code_checks.py`) |
