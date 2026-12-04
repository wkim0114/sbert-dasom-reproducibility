# Sentiment-validator snapshots: SHA-256 fingerprints

The star-versus-text validation (manuscript Section 4.2; `scripts/10_rating_text_agreement.py`) loads two sentiment
classifiers from locally archived snapshots. The snapshot files themselves are not part of this release. This file
records what identifies them.

| | primary validator | auxiliary validator (three classes) |
|---|---|---|
| Hugging Face model id | `siebert/sentiment-roberta-large-english` | `j-hartmann/sentiment-roberta-large-english-3-classes` |
| upstream commit of the downloaded files | `74cea614e245b0832c770ec9aa51bd58df965b9c` | `81cdc0fe3eee1bc18d95ffdfb56b2151a39c9007` |
| upstream weight file that was converted | `pytorch_model.bin` | `pytorch_model.bin` |
| archived snapshot (working tree) | `models/siebert/model.safetensors` | `models/roberta3class/model.safetensors` |
| size of `model.safetensors` (bytes) | 1,421,495,416 | 1,421,499,516 |
| **SHA-256 of `model.safetensors`** | `60b93272656cbb07677c51485fc47837e1533557d4262fd8f79f065fde714011` | `fa8e7a4a3d356c0aa43b207ddb9db921c493f3944838d96be9634d9ec126c83f` |
| conversion date | 2026-06-10 | 2026-06-10 |

Notes

- **What the fingerprint covers.** The SHA-256 is that of `model.safetensors` only. The configuration and tokenizer
  files of the snapshots are not fingerprinted.
- **Conversion.** The upstream repositories provide `pytorch_model.bin`. `scripts/convert_models_to_safetensors.py`
  downloads that file, loads the weights into the sequence-classification model built from the upstream
  configuration, and saves the model as safetensors. Environment of the conversion: torch 2.5.1+cu121,
  transformers 5.3.0, safetensors 0.7.0 (the versions pinned in `requirements.txt`).
- **Upstream revision.** The conversion script does not pin a revision, so it fetches whatever the default branch
  holds on the day it is run. The commits in the table are those the download of 2026-06-10 resolved to. They were
  not written down at the time; they were read on 2026-11-28 from the Hugging Face cache of the machine that made the
  snapshots. To obtain the same upstream files, add `revision=<commit>` to the three download calls of the script
  (`AutoConfig.from_pretrained`, `hf_hub_download`, `AutoTokenizer.from_pretrained`).
- **Reproduction.** On 2026-12-04 the released conversion script was run again on the cached upstream files of these
  two commits, in the environment above and on the same machine. Both `model.safetensors` files came out byte-identical
  to the archived snapshots (same SHA-256). Other machines and operating systems were not tested.
- **Computation of the fingerprint.** `scripts/25_validator_provenance.py` computes the SHA-256 of the two snapshot
  files.
- **Where the snapshots are used.** `10_rating_text_agreement.py` (both validators), `31_e11_external_purity.py`
  (primary validator) and `42_e12_2_embed_labels.py` (auxiliary validator; text labels of the natural-distribution
  samples of Section 5.11).
