# Licences, terms to accept on the hub, and what a reader without a large GPU can reproduce

This is a reading of the licence texts and model cards by the author's team on 8 December 2026, not legal advice. "Not verified" means that it could not be confirmed the
statement from a file or a page it could read.

## 1. Models that need terms to be accepted on the hub before download

The hub column of `pins/models.tsv` (`hub_requires_accepting_terms`) is the source. **No model is confirmed to need terms.** The evidence is of two strengths:

- **no**: the cached model card has no `gated` or `extra_gated_*` field (a gated repository carries them) and the web page read on 8 December 2026 showed no gate; for Nemotron the card read on the
  download day (2026-11-25) also says it is not gated. The web reader used may not show a gate, so read "no" as "probably no"; no download in the project used a recorded access token
  (no script or log records whether `HF_TOKEN` was set either way).
- **not verified**: four repositories whose cached snapshot has **no model card**, so there is nothing to read locally: `Qwen/Qwen2.5-Omni-7B`, `Qwen/Qwen2.5-7B-Instruct`,
  `microsoft/deberta-large-mnli`, and `google/gemma-4-31B-it`, which has a card without gate fields but whose earlier releases of the family were gated: it is the one to check on the hub first
  (the list of what to check names Gemma 4 and Nemotron). If a repository asks for terms, accept them on its hub page while logged in and put the token in `HF_TOKEN`
  before `steps/3_download_models.sh`; `--dry-run` prints this list.

## 2. Licence of each model and third-party code base (as named by the card or file; not a statement about the project's own files)

| Item | Licence | Hub terms | Notes |
|---|---|---|---|
| VideoLLaMA2-7B-16F (weights) | Apache-2.0 (card) | no | the code README adds "research preview intended for non-commercial use ONLY", subject to the licences of LLaMA and Mistral, OpenAI data terms and ShareGPT privacy practices (a request outside the licence file; those texts were not read). The checkpoint contains Mistral-7B-Instruct-v0.2 (Apache-2.0) |
| CLIP ViT-L/14-336 (vision tower of VideoLLaMA2) | **none named in the card** | no | the OpenAI CLIP repository is MIT (from memory, not verified) |
| Gemma 4 31B-it | Apache-2.0 (card; `license_link` https://ai.google.dev/gemma/docs/gemma_4_license) | not verified | the link redirects to a domain the author's check of 8 December 2026 did not open; the official licence text was not read. The earlier Gemma Terms of Use are not the terms of this card |
| Qwen2.5-Omni-7B, Qwen2.5-7B-Instruct | Apache-2.0 (web page; no card in the cache) | not verified | |
| Qwen2.5-VL-7B-Instruct, Qwen2.5-VL-32B-Instruct, Qwen2.5-32B-Instruct | Apache-2.0 (cards; `LICENSE` file in the 32B-Instruct snapshot) | no | |
| VideoLLaMA3-7B | Apache-2.0 (card; base LLM Qwen2.5-7B) | no | the project's notes say "research preview, non-commercial"; the sentence was not found in the cached card. Runs remote code |
| Ming-Lite-Omni | MIT (card) | no | the card refers to a LEGAL.md of the upstream repository (not read); base LLM Ling-lite (licence not read). Runs remote code |
| Nemotron 3.5 Super VL 120B-A12B NVFP4 | OpenMDW License Agreement 1.1 (card: `license: other`, `license_name: openmdw-1.1`) | no | only a summary of the licence page was read: free use, copy of the agreement and notices when distributing any part, no restriction on outputs, patent termination clause. Runs remote code |
| Granite-3.3-8B-Instruct | Apache-2.0 (card) | no | |
| all-mpnet-base-v2 | Apache-2.0 (card) | no | |
| deberta-large-mnli | MIT (web page; no card in the cache) | not verified | |
| FaceXFormer weights and code | MIT | no | the weights were trained on face data sets whose terms were not read |
| OmniHead code | AGPL-3.0 (Idiap Research Institute) | not a hub download; the version used for the paper is not public (`pins/omnihead.md`) | the project's `make_oh_features.py` imports it |
| OmniHead weights and YOLO head detector | README: CC BY-NC-SA 4.0; the `.license` files next to the weights: CC-BY-NC-4.0 (they disagree) | not a hub download | NonCommercial; the README says the training data included CC BY-NC-SA data sets |
| ultralytics 8.4.108 (dependency of OmniHead, imported by `make_oh_features.py`) | AGPL-3.0 | - | |
| BotSort (tracker configuration inside OmniHead) | GPL-3.0 (OmniHead `THIRDPARTY`) | - | |
| Omnivore (trunk code and Swin-T weights, fetched by OmniHead) | CC BY-NC-SA 4.0 (OmniHead `THIRDPARTY`; the licence file of the clone was not read) | - | |
| VideoLLaMA2 source code | Apache-2.0 | - | one patched file (`pins/patches/`): Apache-2.0 asks for a notice of the change in a redistributed modified file; the patch carries one |
| Seamless Interaction toolbox (four csv files used) | LICENSE file: CC BY-NC 4.0; source headers say "BSD-style licence" (they disagree) | - | |
| Seamless Interaction dataset | CC BY-NC 4.0 ("Attribution-NonCommercial 4.0 International", dataset README and LICENSE file; the hub card: `cc-by-nc-4.0`) | the dataset page showed no gate; the download of the project goes through Meta's public mirror with no terms step | commercial use is excluded; privacy and personality rights are not licensed by the licence; the licence texts do not say whether outputs derived from the data count as adapted material |
| transformers, peft, torch, sentence-transformers, vllm, decord, qwen-omni-utils, PyAV, opencv-python | Apache-2.0 or BSD (installed metadata); the opencv wheel bundles FFmpeg (LGPL; not verified) | - | not redistributed: the environments are rebuilt from the lock files |
| PyMuPDF 2.2 (manuscript check) | dual: GNU AGPL 3.0 or Artifex commercial licence (installed metadata) | - | used only by the check, not imported by any other script |
| Source Sans Pro, TeX Gyre Heros (fonts of the figures) | SIL OFL 1.1 (named inside the font files); GUST Font License (file in the folder) | - | `envs/paper_end.txt` |

**The licence of the project's own code, of the adapters and of the per-moment outputs is the author's decision and none is stated here.**

## 3. What a reader can reproduce, by hardware

| Hardware | What can be reproduced | Basis |
|---|---|---|
| **No GPU (a laptop)** | The last step: numbers, tables and figures, from the shipped result files (`steps/7_paper.sh`, the packages of `envs/paper_end.txt`, tectonic for the PDF). Nothing else needs the models. What is shipped is the author's decision (adapters and the generated texts of the tuned models are not decided yet) | `envs/paper_end.txt` lists no GPU package |
| **One GPU of 80 GB** (A100 80 GB, H100) | **Everything of VideoLLaMA2-7B**: tuning (blank frames, body frames, three seeds; the face inputs), evaluation with the replacements at test time, the instruments, scoring. Measured peaks: 68.7 GB (smoke) and 70.7 GB (full run) at batch size 2 for the usual runs; 81.0 GB at batch size 2 with a second video stream, so those runs used batch size 1 with 32 accumulation steps (peak at batch size 1 not recorded). The runs on 40 GB GPUs are **not supported by any measurement**: the tuning peak is above 40 GB, and the evaluation peak of VideoLLaMA2 was not recorded. The 7B and 8B instruments (parser, judge, text reader, second parser) and the small models (mpnet, DeBERTa, FaceXFormer) have weights of 0.4 to 16 GB in bfloat16; their peaks were not recorded either | run notes of 2026-11-16/17; `jobs/33_run_vl2.sbatch` requests one GPU of any type |
| Also on one 80 GB GPU | Qwen2.5-Omni-7B (peak 19.6 to 21 GB), Qwen2.5-VL-7B, VideoLLaMA3-7B (peak not recorded), OmniHead features (peak not recorded). Ming-Lite-Omni peaked at 47.5 GB and its job refuses GPUs below 60 GB | run notes; `jobs/29_run_ming.sbatch` |
| **An H200-class GPU (141 GB)** | **Gemma 4 31B tuning and evaluation**: weights 62 GB in bfloat16, training peak 115.5 GB (smoke) and 118.8 GB (full run) of 141 GB, about 2.5 hours per run on one H200; evaluation peak 67 GB in the smoke (the jobs asked for an H200 and were not tried on a smaller GPU). **Nemotron 3.5 Super VL** (4-bit weights 75 GB, `--gpu-memory-utilization 0.89`, one H200; the jobs were pinned to H200). **Qwen2.5-VL-32B and the second judge Qwen2.5-32B-Instruct**: bfloat16 weights of 68 and 65 GB; their jobs asked for one GPU of any type and the peak was not recorded, so an 80 GB card may suffice but it was not tested | `jobs/36_run_nemotron.sbatch`, `jobs/38_run_gemma_tune.sbatch`; run notes of 2026-11-25 |

A reader without a GPU that can hold a 31B model can therefore still reproduce all VideoLLaMA2-7B experiments (Experiments 1 to 4 and the VideoLLaMA2 parts of 5 and 7) on one 80 GB
GPU, the zero-shot rows of the smaller open models, and the paper's numbers, tables and figures from the shipped files; Gemma 4 31B (Experiment 6, the Gemma part of Experiment 3),
Nemotron, Qwen2.5-VL-32B and the second judge need a larger GPU. The three seeds of the author's runs ran on whichever of A100, H100, H100 NVL and H200 was free, so even equal seeds
give texts that can differ in single tokens (`seeds.md`).
