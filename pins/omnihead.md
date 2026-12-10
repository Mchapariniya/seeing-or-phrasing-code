# How OmniHead was used

OmniHead (Idiap Research Institute) is the second face model of Experiment 4. Its code is **not part of this release and is not copied anywhere in
it**: the project's scripts import it. The paper's runs used a version of the code from the OmniHead authors' own repository that had not been
published (commit `7def0774619ea5b062f5ca6d76fc9e9dcb81063f`, "update pyproject license", 2026-06-04). That version is not public, and it is for
the OmniHead authors to publish it. This file records what was done with it, so that the rows of the paper that depend on
OmniHead can be checked against the description and repeated once the code can be obtained.

## What depends on OmniHead

| In the paper | Run names | What OmniHead supplies |
|---|---|---|
| Experiment 4, describer with OmniHead tokens | `r6g_rot0` (training R114, evaluation R134, R133) | 8 tokens of 256 values at each of the 16 time points of a moment |
| Experiment 4, describer with OmniHead's labels as a line of text | `r1oh_rot0` (training R104, evaluation R116, labels of another moment R117) | one line of text per moment, made from OmniHead's predictions by fixed rules |
| Experiment 4, agreement of OmniHead's labels with the cues that observers cite (exploratory) | `oh_cues.json` (R177) | per-frame predictions |

Nothing else in the paper uses OmniHead. The result files of these rows are shipped like all others (`pipeline/results/vl2/`), so step 7 rebuilds
their numbers without OmniHead.

## The steps, with the scripts that ran

1. **Features** (`pipeline/si_moments/make_oh_features.py`, run through `jobs/35_run_oh.sbatch`; 4 shards and a collect call, 9.7 GPU-hours on H100
   and A100; `steps/2_prepare_data.sh`, part `omnihead`). The script imports `omnihead.extraction_head_tracks`, `omnihead.extraction_omnihead`,
   `omnihead.extract_head_tracks`, `omnihead.extraction.dataset` (`AnnotationNPY`, `TransformBase`, `VideoDataset`) and
   `omnihead.model.register_feature_hooks` through `PYTHONPATH=<root>/omnihead/src`, and uses OmniHead's two-stage pipeline unchanged:
   - stage 1: OmniHead's head detector (YOLO11-m) and tracker (BoT-SORT) on the full-view clip of the target person (406x720, 30 frames per
     second); gaps interpolated, boxes smoothed over 5 frames, tracks with a mean box width below 40 pixels dropped (OmniHead's defaults); the
     primary track is the one with the largest length times mean area;
   - stage 2: for an anchor frame the model receives the 16-frame window around it (every second frame, anchor at position 8 of 16), all frames
     cropped with the anchor's head box by OmniHead's own transform; the outputs at the anchor position are kept.
   Anchors are (a) the 16 time points of the describer, for which the 7 task tokens and the pooled feature map are stored, and (b) every second
   frame between the first and the last of these time points, for which the raw predictions are stored. The header of the script states this in
   full. Two things are done to OmniHead at run time and nothing else: `load_model` of its head-track module is replaced by a function that
   returns the detector already in memory (so that it is loaded once per job), and the tracker's identity counter is reset between clips
   (`ultralytics` `BaseTrack.reset_id()`).
2. **Labels as text** (`make_oh_text.py`, CPU; R103). OmniHead's predictions are summarised by fixed rules with OmniHead's own decision rules and
   no tuned threshold (share of frames per head gesture, expressions and action units with at least 10 %, number of blinks at OmniHead's
   threshold of 0.65, mean valence and arousal); the template was fixed before any model was trained with it. The header of the script gives
   the rules.
3. **Agreement with cited cues** (`oh_cue_agreement.py`, CPU; R177).
4. **Training and evaluation** of the two describers read the stored features and the text line (`train_vl2.py --rung R6`, `--oh-text`); they do
   not import OmniHead.

## Weights, environment and local changes

- **Weights.** `omnihead_finetuned.pt` (sha256 `5fb01ca7...438a2`, 137,360,026 bytes) and the head detector `yolo11m_merged.torchscript` (sha256
  `2dea3a8c...0b1f`, 80,773,062 bytes); file date 2026-07-29, where they were obtained was not recorded. They are identical, by checksum, to the files that
  the OmniHead authors have published since (Hugging Face `Idiap/OmniHead` and `Idiap/HeadTracking`; checked 2026-12-08). Full checksums and
  revisions: `pins/third_party.md`.
- **Tracker configuration.** The author's `botsort_custom.yaml` is the published file plus one line, `model: auto`, a key that ultralytics 8.3 and
  later require (`pins/patches/botsort_custom_yaml.patch`).
- **Video trunk.** The version used loads the Omnivore Swin-T trunk by `torch.hub.load("facebookresearch/omnivore", "omnivore_swinT")`; the
  trunk code and its weights were fetched once on a node with internet (commit and checksum in `pins/third_party.md`).
- **Environment.** OmniHead's own pixi environment `cu124` (Python 3.10.14, torch 2.5.1 with CUDA 12.4, ultralytics 8.4.108; all packages in
  `envs/omnihead_pixi_cu124.lock.txt`), with pandas and pyarrow added in a side folder (`envs/env_oh_extra.lock.txt`).
- **One local change to OmniHead's code:** in `src/omnihead/extraction/extraction_manager_lmdb.py` the default size of the LMDB feature store
  is read from the variable `LMDB_MAP_SIZE`, with 32 GB as the default instead of 1 TB. No job set the variable. The change concerns the size
  of an output file of OmniHead's own extraction manager and not the features; the reason was not recorded. The change is described here in
  words; the diff is not shipped because it quotes OmniHead's code.

## What a reader can do today

The OmniHead authors have published a version of the code (https://github.com/idiap/omnihead, one commit, `b7050e53`) and the weights.
`steps/3_download_models.sh --only third_party --omnihead-public` fetches both. **That is another version than the one the paper used, and
nothing of the paper was run with it.** Compared with the version used, the files that the project's script imports differ in their licence
header line only, except `model.py`, which builds the Swin-T trunk from a bundled file instead of loading it by `torch.hub`. Whether it gives the
same features has not been tested. For the exact version of the paper's runs, ask the OmniHead authors.
