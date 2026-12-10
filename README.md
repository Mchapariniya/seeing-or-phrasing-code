# Seeing or Phrasing?

**Controlled Instruction Tuning for Describing Behaviour and Attributed Internal State in Dyadic Conversation**

Masoumeh Chapariniya<sup>1</sup>, Jean-Marc Odobez<sup>2,3</sup>, Volker Dellwo<sup>1</sup>, Sarah Ebling<sup>1</sup>, Teodora Vuković<sup>1</sup><br>
<sup>1</sup> University of Zurich &nbsp; <sup>2</sup> Idiap Research Institute &nbsp; <sup>3</sup> EPFL

Code, run registry and result files of the article (submitted to the International Journal of Computer Vision, December 2026).

![The task, the describer and the experiments of the paper](docs/overview.png)

*The overview figure of the paper. The frames and the notes of its example are content of the dataset; placeholders stand in for them here.*

## The paper in short

When a video language model describes a person in a conversation, does the description come from **seeing** the video, or from **phrasing**:
the transcript and the wording the model learned from its training notes? A good score alone does not tell the two apart.

- **Task.** For a moment of a conversation between two people, the model receives 16 video frames of one participant, the transcript and an
  instruction. It writes what the participant visibly does (*behaviour*) and the internal state an outside observer would attribute to that
  participant (*state*). The references are the paired notes that trained observers wrote for the
  [Seamless Interaction](https://arxiv.org/abs/2506.22554) dataset. The models are tested on 782 moments of participants they never saw in tuning.
- **Models.** Two video language models, VideoLLaMA2-7B and Gemma 4 31B, tuned with low-rank adapters.
- **Controls.** The same model tuned on blank frames; one constant note and text-only baselines; the transcript removed; the frames replaced at
  test time (blank, another person, the same person at another moment, one repeated frame, random order); the face input varied.
- **Findings.** Tuning improves every automatic measure, but a model tuned on blank frames does not reliably outperform one constant training
  note at naming the observer's behavioural cues. Body frames raise cue F1 from 0.181 to 0.241 for VideoLLaMA2 and from 0.192 to 0.269 for Gemma 4 31B.
  With frames of the same person at another moment, neither model shows an advantage over its blank-frame control. The visual gains are smaller
  for the observer-attributed state.

## This repository

| You want to | You need | Go to |
|---|---|---|
| rebuild every number, table and result figure of the paper from the result files | a laptop, a few minutes, no dataset, no GPU | Sect. 2 |
| run any script in a short version | the dataset and one GPU | Sect. 3 |
| repeat the inference and the scoring of a run | the dataset, one GPU and adapters (your own training; the author's adapters are not in this repository) | Sect. 3 and 4 |
| know what was verified in a clean copy of this repository, and what was not | | Sect. 7 |
| compare your numbers with the paper's | | Sect. 8 |

What is here: the code as it was run, the command of every run (`REGISTRY.csv`, 305 rows), the result files behind every number, and one step
script per stage from the dataset download to the paper's numbers, tables and figures. What is not here: the text of the article, any content of
the dataset (video, frames, transcripts, notes), the trained adapters and the answers the models wrote.

**Licence.** The code is under the MIT licence (`LICENSE`). The dataset and the models keep their own terms (Sect. 9).

**Citation.** The article is under review. Until it appears, please cite it as:

```bibtex
@unpublished{chapariniya2026seeing,
  title  = {Seeing or Phrasing? Controlled Instruction Tuning for Describing Behaviour and Attributed Internal State in Dyadic Conversation},
  author = {Chapariniya, Masoumeh and Odobez, Jean-Marc and Dellwo, Volker and Ebling, Sarah and Vukovi{\'c}, Teodora},
  note   = {Manuscript submitted to the International Journal of Computer Vision},
  year   = {2026}
}
```

## How to use it

**Read this first.** Three levels of use, from cheap to expensive:

| Level | What you need | What you get | Command |
|---|---|---|---|
| A. The paper's numbers from the author's result files | a laptop with Python 3.12; a few minutes with the set-up; no dataset, no GPU | the number files, the tables and the result figures, compared file by file with those of the paper as submitted | `bash steps/7_paper.sh` |
| B. Replay | the dataset, one GPU (80 GB for VideoLLaMA2, an H200-class GPU for Gemma 4 31B), and **adapters**: the author's adapters are not in this folder (Sect. 9), so a replay of a tuned model needs your own training (step 4) first; the models without tuning can be replayed directly | inference and scoring again for any run of the registry, compared with the author's per-moment files | steps 0 to 3, then (4,) 5 and 6 |
| C. From nothing | the same, and 2 to 3 GPU hours per tuned model | data preparation, training, inference, scoring, paper | steps 0 to 7 |

What was run again in this clean folder, and what was not, is in the table **Reproduction status** below. A row that says "not run" means exactly that.

## 1. What is in this folder

```
README.md  REGISTRY.csv  env.sh  LICENSE
steps/                 the eight steps (one command each) and their helpers
jobs/                  scheduler wrappers of the runs (SLURM; partition and node lines removed: add those of your site)
envs/                  one lock file per environment, as the environments were when the results were made
pins/                  model revisions and checksums, third-party commits and patches, seeds, dataset pins, licences and access
lists/                 the fixed lists: components and split, distractors, donors of the replacements, instructions, prompts, cue ontology
expected/              manifests of the author's runs, one per step, for the check mode of each step
pipeline/si_moments/   the code of data preparation, training, inference and scoring, as it was run
pipeline/paper/        the generators of numbers and tables; pipeline/paper/as_run/ holds the unchanged originals
pipeline/results/      the author's result files: summaries, and per-moment scores keyed by moment identifier
models/facedyn/        the training logs of the tuned models (no weights)
paper/manuscript/      the scripts that build the paper's numbers, tables and figures, and those files as they are in the paper (no text of the article)
```

**The code is the code that was run.** Every script of `pipeline/` and `paper/manuscript/scripts/` is the file of the author's working tree with one
mechanical change: the absolute project path became a root variable (`pipeline/si_moments/si_root.py`). Nothing was reformatted, renamed or
tidied; the style is that of research code. `pins/provenance.tsv` lists every file with the checksum of the file it was copied from and what was
changed. Three files differ by more than the path, and each is verified by an exact comparison of its output:

- `pipeline/paper/make_numbers.py` and `make_tables.py` were cut down, by deleting whole statements only, to what the paper uses (the originals
  compute 76,197 values and 34 tables for earlier drafts; the paper uses 290 values and 8 of the tables). Values that need the dataset are read
  from `pipeline/manifests/paper_aggregates.json` when the dataset is absent. The reports of the cut are `pins/make_numbers.py.cut.json` and
  `pins/make_tables.py.cut.json`.
- `paper/manuscript/scripts/check_numbers.py` and `style_tables.py` read the generator outputs from the folder `generated` instead of a frozen
  copy; the manuscript check no longer reads an earlier draft of the paper as a source of permitted values. (`check_numbers.py` compares the
  compiled article with the number files. It ships as part of the code, but it needs the text of the article, which is not here.)

One more file differs in one line: `pipeline/si_moments/parse_cues.py` carries a marker where the prompt of the cue parser quotes an observer's
note. `steps/restore_note.py` puts the note back from your own download and verifies the file by its checksum (Sect. 8).

New for the release, and marked as such in their headers: the files in `steps/`, `env.sh`, and this README.

**What is not here, on purpose.** No content of the dataset: no video, frame, keypoint, transcript or observer's note, and no figure or table that
shows one. The qualitative figures and the example of Fig. 1 are rebuilt by step 7 once the dataset has been prepared; before that, placeholders
stand in for them. The answers that the models wrote (`gen.csv`), the cue labels parsed from the observers' notes, the judge's reference events
and the trained adapters are not in this folder either (see `pins/licences_and_access.md`).

## 2. Level A: the paper from the result files

Run it in this folder as it is (no work root, see Sect. 3):

```
python3.12 -m venv .venv                                   # any Python 3.12 (the author used 3.12.16; 3.12.10 gives the same files)
.venv/bin/pip install --no-deps -r envs/paper_end.txt      # numpy, pandas, pyarrow, scipy, matplotlib, pillow at the author's versions
export PY=$PWD/.venv/bin/python
bash steps/7_paper.sh --check
```

The compute takes seconds. The step runs the generators and the scripts of the paper in the order in which the paper was built, into
`paper/rebuild/`, and compares:

- every rebuilt number file, table and figure-data file with the file of the paper as submitted (`paper/manuscript/tex/`), byte for byte: 37 files;
- the 290 values that the paper uses with `expected/paper_values.json`.

**The text of the article is not part of this repository**: no section file, title page or bibliography, and so no compiled manuscript. What
is here are the files that the scripts generate and the article reads: the number files (`numbers*.tex`), the tables (`tables/`) and the
figures (`figures/`). They are in LaTeX format because the article includes them as they are. The author's own check of the compiled article
against these files (`check_numbers.py`) was run in the author's project and passed there; it cannot be run from this repository.

Figures are compared through the files of plotted values (`*_data.json`), because PDF bytes differ between runs. The figure files are named by an
earlier numbering: `Fig_data` is Fig. 2 of the paper, `Fig3_results_overview` Fig. 3, `Fig_transcript` Fig. 4, `Fig_replacements` Fig. 5, `Fig_face_inputs` Fig. 6;
`Fig4_interventions` is a figure of an earlier draft that the script still draws and the paper does not use.

How to read the output. `numbers.tex: 71139 keys written ... (the submitted file holds 76197 keys)`: the generator of this folder writes the
values the paper needs and many it does not; the submitted file also holds values of earlier drafts; what counts is that no written key differs.
`rebuilt files identical to the files of the paper as submitted: 37` and `keys used by the paper: 290; with another value than in the paper: 0`
are the two comparisons. `7_paper: 5 entries equal` is the manifest of the run (level, checksums of all rebuilt files, numbers of used and of
wrong keys, list of different files) against `expected/7_paper.json`.

Without the dataset, these are taken from the author's run instead of being recomputed: 31 dataset statistics (`paper_aggregates.json`), 17 values
that combine per-moment files with the observers' notes (`numbers_extra.tex`, `numbers_qual.tex`), and the seed means inside `Fig3_data.json`.
With the prepared dataset in place the same command recomputes them.

## 3. Levels B and C: the steps

Three variables, set by `env.sh`: `SI_REPO` is this folder; `SI_ROOT` is the project root below which every script reads and writes (`data/`,
`models/`, `code/`, `pipeline/manifests`, `pipeline/results`); `SI_ENVS` is where the environments of step 0 live. The scheduler wrappers take them from the environment of the shell that submits, so set them there
(`export SI_ROOT=<work root>; export SI_ENVS=<folder of the environments>; source env.sh`); on a cluster where jobs are submitted from a login
node, these lines belong into the command that runs on the login node. By default all three are this
folder, which is right for level A and wrong for everything else (steps 4 to 6 refuse to submit there): this folder holds the author's result files, and a step that finds a result
skips it. Run the pipeline in a **work root**, so that the author's files stay as they are and can be compared with yours:

```
bash steps/new_root.sh /path/to/work_root
export SI_ROOT=/path/to/work_root; source env.sh
```

| Step | Command | What it does | Needs |
|---|---|---|---|
| 0 | `bash steps/0_environments.sh` | builds the environments from the lock files (`--only <name>` for one) | conda; about 60 GB |
| 1 | `bash steps/1_download_dataset.sh` | downloads the part of Seamless Interaction that the paper uses: 2,150 recordings of 1,075 interactions | 170 GB, of which the audio is 125 GB and the SMPL-H files 13 GB (both needed by step 2: a moment is in the core set only if no stream of its two recordings is missing and its side-by-side clip with the audio of both exists) |
| 2 | `bash steps/2_prepare_data.sh` | moments, components, split, clips, frames, face track, distractors, cue parse of the notes, face-model features | hours of CPU; a GPU for four parts |
| 3 | `bash steps/3_download_models.sh` | downloads the 15 models at their pinned revisions and verifies checksums; third-party code and patches | 481 GB for all models |
| 4 | `bash steps/4_train.sh` | trains the tuned models | 1.6 to 2.6 GPU hours per model |
| 5 | `bash steps/5_inference.sh` | answers and the two scoring variants of state discrimination (option choice, likelihood choice) on the 782 test moments, with the replacements at test time | 0.6 to 1.25 GPU hours per run |
| 6 | `bash steps/6_score.sh` | cue parse, text reader, judge; then `--stats` for the bootstrap statistics | 0.3 to 0.4 GPU hours per run; CPU |
| 7 | `bash steps/7_paper.sh` | numbers, tables and figures, compared with those of the paper | minutes |

Every step has `--dry-run` (steps 4 to 6 also accept `--list`): it prints what would run, with disk space or measured GPU hours, and does nothing.
Every step can be resumed, writes a manifest of what it produced (counts, checksums of identifier lists and of files; never content), and has
`--check`, which compares that manifest with the author's (`expected/`). Steps 4 to 6 take
`--experiment N`, `--run NAME`, `--model videollama2|gemma`, `--submit` (scheduler) or `--local` (this machine), and `--short` (a handful of
moments, with the options of the paper's own test runs).

A quick end-to-end test without a full run: `--short` on steps 4, 5 and 6 runs a few moments of the selected rows in minutes each, for example

```
bash steps/4_train.sh     --id R004 --short --submit      # two minutes of tuning; writes models/facedyn/r1g_rot0_short
bash steps/5_inference.sh --id R008 --short --submit      # VideoLLaMA2 without tuning on 30 moments; writes results/vl2/r0_rot0_eval_short
bash steps/6_score.sh     --id R017,R026,R034 --short --submit   # cue parse, text reader and judge on those answers (of the runs these rows name, the ones present)
```

These are five jobs (one training, one inference, three scoring), each submitted with a time limit of 40 minutes. A short training run uses 64
training moments for one epoch (about one minute of training after three minutes of loading the model) and writes its adapter to
`models/facedyn/<name>_short` and, for the epoch, `<name>_short_ep1`. A short inference run answers 30 moments (VideoLLaMA2) or 8 (the other
models). A short scoring run reads the first 20 (cue parse, text reader) or 24 (judge) test moments and scores those among them that have an answer; after a
short inference run the judge may find a single one, as it did in the check runs. The inference example runs the model without tuning (`--adapter none`), so it does not
depend on the training example. Inference with a tuned model needs its adapter: a full training run (step 4) or the author's adapter. Where neither
is present, a short inference run with `eval_vl2.py` or `eval_gemma.py` takes the adapter of the short training run (`<name>_short`).
A scoring row that names several runs takes those whose answers are present. Scoring loads its instruments (Qwen2.5-7B-Instruct for the cue
parse, the text reader and the judge) from the model cache of step 3; the jobs run offline.

Short runs exist for training, for inference with `eval_vl2.py`, `eval_gemma.py`, `gen_bench.py` and `letter_start_gemma.py`, and for the three
scoring instruments; rows without one say "no short version" in the listing. The listing shows, for each row, the base model and the GPU and
duration of the paper's full run; the wrappers themselves ask for one GPU of any type (see the notes below).

Order and dependencies that the table does not show:

- Steps 2 and 3 depend on each other in one place: four parts of step 2 need models. Run `2_prepare_data.sh --only cpu`, then step 3, then
  `2_prepare_data.sh --only gpu`. Step 2 also downloads each native video once (step 1 does not).
- OmniHead (only the rows of Experiment 4 with OmniHead tokens or labels) is not fetched or built by default: the version of its code that the
  paper used is not public (`pins/omnihead.md`). `3_download_models.sh --omnihead-public` fetches the version its authors have published, and
  `0_environments.sh --only omnihead,env_oh_extra` then builds its environment with the tool `pixi` (https://pixi.sh).
- Steps 4 to 6 submit one job per row and do not chain them (the recorded commands were chained by job numbers of the author's cluster, which
  the driver drops). Let step 4 finish before step 5, and step 5 before step 6, or pass the job numbers of the earlier step with `--after id:id:...`. Inside step 4 the rows are independent of each other; the eight
  runs of the selection of the adapter setting (`hp_A` to `hp_H`) are part of the record and are not needed for the other rows, which carry the
  selected setting in their commands. Inside step 6 the cue parse, the text reader and the judge of a run are independent of each other;
  `6_score.sh --stats` comes last.
- The scheduler wrappers in `jobs/` ask for one GPU and name no partition, account or GPU type: add those of your site. The author's wrapper for
  Gemma 4 31B asks for an H200 (`--gres=gpu:H200:1`, kept in `jobs/38_run_gemma_tune.sbatch`); VideoLLaMA2 tuning needs an 80 GB GPU.
- The registry has 305 rows: 40 training, 83 inference, 174 scoring, and 8 of data preparation (features of the two face models and the cue
  parse of the notes), which belong to step 2.

## 4. The run registry

`REGISTRY.csv` lists every run behind the paper: 305 runs, 198 GPU hours. Columns: experiment, kind of run, name of the run, base model, input,
seed, **command**, where the command comes from, job number, GPU type, elapsed time, GPU hours, outputs, a note on the code version, notes.

The command of a run is the line that the scheduler recorded when the job was submitted, with one change: options that name nodes of the
author's cluster are removed. Steps 4 to 6 run these lines as they stand. Nine runs were CPU scripts started by hand and have no recorded line:
eight of their commands were confirmed by running them again (identical output) and are marked so; one (`token_counts.py`) is marked as not logged.

A run whose script was edited after the run carries a note in the column `code_version`. For four scripts the earlier version is preserved and
the difference is options that were added later, with defaults unchanged. For two files (`vl2_core.py`, `judge_vl2.py`) no earlier version is
preserved. The replay of level B is the test of whether the code in this folder gives the stored outputs.

## 5. From the paper to the code

| In the paper | Runs (REGISTRY.csv) | Result files | Rebuilt by |
|---|---|---|---|
| Table 1, comparison with related work | written by hand (part of the article's text; not here) | none | none |
| Table 2, experimental design | written by hand (part of the article's text; not here) | none | none |
| Fig. 2, Tables A3 and A14: cues and notes in the three sets; recall on rare cues (exploratory) | experiments 1 and 6 (cue parses of the answers) | dataset content: the observers' notes and their cue parses; `gen_cues.parquet` of twelve runs | step 7 with the prepared dataset (`make_data_stats.py`); without it the author's values are used |
| Table 3 and A2, Fig. 3: tuning with and without frames (Experiment 1) | experiment 1 | `score_ladder_rot0.json`, `score_extra_rot0.json`, `extras_rot0.json`, `review_rot0.json`, `cue_extras_rot0.json` | step 7 |
| Fig. 4, Table A5: transcript (Experiment 2) | experiment 2 | `score_extra_rot0.json` | step 7 |
| Fig. 5, Tables A6 and A7: replacements at test time (Experiment 3) | experiment 3 | `interv_seeds_rot0.json`, `score_ginterv_rot0.json`, `ginterv_regions_rot0.json`, `review2_rot0.json` | step 7 |
| Fig. 6, Tables A4, A8, A12: face input (Experiment 4) | experiment 4 | `score_extra_rot0.json`, `cue_extras_rot0.json`, `oh_cues.json` | step 7 |
| Table 4 and A9: open models without tuning (Experiment 5) | experiment 5 | `score_ladder_rot0.json`, `review_rot0.json` | step 7 |
| Table 5 and A10: second base model; option choice with an answer prefix (Experiment 6) | experiment 6 | `score_extra_rot0.json`, `letter_tokens_gemma.json`, `letter_ans_rot0.json` | step 7 |
| Sect. 6.8: robustness (Experiment 7) | experiment 7 | `judge_compare_q32.json`, `cue_extras_rot0.json`, `tem_order_rot0.json`, `review_rot0.json`, `extras_rot0.json` | step 7 |
| Tables A11 to A13: paired differences | all | the number files | step 7 |
| Sect. 6.1: diagnostic study | diagnostic study | `pipeline/results/omni/e1_test/analysis_*.json` | step 7 |
| Sect. 6.9: the two parts of the answer | two parts of the answer | `score_extra_rot0.json`, `reader_rot0.json` | step 7 |
| Table A1: prompts, instruments, cue ontology | none | quoted from the code | step 7 |
| Fig. 1 (example and token counts), Figs. 7 to 9 and their tables: qualitative moments | experiments 1, 4, 6 | dataset content; `token_counts.json` | step 7 with the prepared dataset |
| Algorithm 1, the controlled comparison | experiments 1, 3, 4 | | `train_vl2.py`, `eval_vl2.py`, `train_gemma.py`, `eval_gemma.py`, `score_vl2.py` |
| Selection of the adapter setting (Sect. 4.4) | selection of the adapter setting | `models/facedyn/hp_*/train_log.json` | step 7 |

All result files named without a folder are in `pipeline/results/vl2/`.

## 6. Glossary: internal names and the terms of the paper

The internal names stay in file names, keys and commands, because the values of the paper are addressed by them.

| Internal | In the paper |
|---|---|
| `fd`, `facedyn` | the describer experiments (prefix of keys, tables and folders) |
| `vl2` | VideoLLaMA2-7B; `results/vl2` holds the results of all tuned and untuned models |
| `rot0` | the fixed split into training, validation and test sets |
| `r0`, `r0blank` | VideoLLaMA2 without tuning, on body frames and on blank frames |
| `r1blank` | blank-frame control (tuned and evaluated on blank frames) |
| `r1g` | body-frame model (`g` is the selected adapter setting) |
| `r2g`, `r3g` | + face stream in a fixed box, + tracked face stream |
| `r4g`, `r6g` | + FaceXFormer tokens, + OmniHead tokens |
| `r5g` | token-matched control (the body frames a second time) |
| `r1oh` | + OmniHead's labels as a line of text |
| `rface` | face frames only |
| `r1`, `r3e_projT` | large adapter (rank 64); tracked stream with the connector trained |
| `_noT` | without the transcript |
| `_s43`, `_s44` | training seeds 43 and 44 (the first seed, 42, has no suffix) |
| `_f25`, `_f50` | a quarter and a half of the training moments |
| `body<kind>`, `face<kind>` | replacement of the body frames or of the face stream at test time: `blank` blank frames, `swap` another person, `person` the same person at another moment, `static` one repeated frame, `shuffle` random order |
| `liknone`, `likswap` | likelihood choice without the behaviour line, and with the line of another moment |
| `g31base`, `g31blank`, `g31body` | Gemma 4 31B without tuning, blank-frame control, body-frame model |
| `bench_omni`, `_vl`, `_vl32`, `_vl3`, `_ming`, `_nemo`, `_gemma` | the open models without tuning |
| `base_const`, `base_retr` | constant note, retrieved note |
| `hp_A` to `hp_H` | the eight adapter settings of the selection |
| `letter`, `lik` | option choice and likelihood choice of state discrimination (the code and the file names say letter and lik) |
| `letter_ans` | option choice with an answer prefix |
| `cue_F1_llm` | cue F1 (parser: Qwen2.5-7B-Instruct); `granite`: the second parser |
| `autodq_F`, `tem`, `vc_*` | event F, TEM, the four judge scores; `q32`: the second judge |
| `rv.sm`, `rv.smn` | generated-state match with the embedding model and with the entailment model |
| `xs`, `crs`, `sx` | means over the three seeds; cue F1 by body region over seeds; summaries computed for the submission |
| `x.*.ti`, `x.*.ts` | test moments on which the text reader with the transcript alone is wrong, or right |
| `review2`, `rv2` | the analysis of the donor moments and of tuning by frames |
| `ds` | statistics of cues and notes; recall on rare and frequent cues (`make_data_stats.py`) |
| `gi`, `iv3`, `la` | replacements on Gemma; replacements on three seeds; option choice with an answer prefix |
| `m1` | the diagnostic study with frozen Qwen2.5-Omni (`C2` audio and transcript, `C3` with video, `ORACLE` the observer's behaviour note) |
| `component` | connected group of participants; the unit of the split and of the bootstrap |
| `event`, `event_id` | moment, identifier of a moment |

## 7. Reproduction status

State of 10 December 2026. Everything in this section was done with this folder as built: a fresh clone of it, the environments built from the
lock files (step 0), the models downloaded into an empty cache (step 3). All runs were made on the author's cluster from 8 to 10 December 2026:
CPU nodes with 16 cores, and one GPU per job of the type the scheduler assigned (NVIDIA A100 80 GB, H100 80 GB or H200). All check runs
together took 61 GPU-hours (224 GPU jobs).

The words used below:

- **retrained**: trained again from the base model;
- **replayed from adapters**: inference run again in full on the 782 test moments from the author's stored adapters, and scored again;
- **rescored from outputs**: the statistics computed again from the author's stored per-moment files;
- **short run only**: the `--short` version of the run finished (64 training moments, or 8 to 30 test moments). A short run shows that the code
  runs in the rebuilt environment. It says nothing about scores;
- **not run**.

**No model was retrained in full.** The check runs therefore do not show that training from the base model reaches the paper's scores. They
show that the paper's adapters give the paper's outputs again (with the differences listed in Sect. 7.3), and that the training code runs.

### 7.1 The steps

| Step | What was done | Difference observed |
|---|---|---|
| 0, environments | **built** from the lock files (CPU): the four conda environments and the folders of extra packages | package lists equal to the author's (11 manifest entries equal). Not built: the OmniHead environment and its extra packages (the tool `pixi` was not installed), and the PyMuPDF folder for the manuscript check (a virtual environment with the same pins was used) |
| 1, dataset download | **run** into an empty folder (CPU, 9 min without audio and SMPL-H; audio 8 min, SMPL-H 12 min) | none: 22 of 22 manifest entries equal |
| 2, data preparation | **run** on the fresh download (16 cores, 13 h 23 min for the CPU parts up to the window clips; GPU parts on an H100), except the OmniHead part | moment table, audit report, core set (4,733 of 4,974 moments) and list of windows identical to the author's; 9,820 window clips made and the same 2 windows without a source; 108 face crops retried, where the author's run had 106 (2 more, of a recording whose video cannot be probed). `--check`: 32 of 41 manifest entries equal, among them the three sets, the distractors, the cue parse of the notes by the first parser and the FaceXFormer features (compared value by value: identical for all 4,730 moments). Different: the three OmniHead entries (not run); the second parser on 235 of 4,974 notes (a model; other GPU family); the sizes of the clip files (within 0.1%; encoded again); 118 superseded face crops kept on disk; and the frames: face frames identical for all 4,730 moments, body frames for 4,249, the other 481 differing by 1.6 of 255 on average. One replay on these frames gave scores within 0.002 of the stored ones (Sect. 8). |
| 3, models | **run** into an empty cache (481 GB in 12 min) | none: every file of the 15 snapshots identical by SHA-256 to the author's cache |
| 4, training | **short run only**: every kind of training run (15 of the 40 rows; the other rows repeat a kind with another seed, data share or setting) | no scores to compare. The chain of short runs (training, inference with the short adapter, cue parse, text reader, judge) also ran on the freshly prepared data of step 2, for VideoLLaMA2 and for Gemma (training and inference) |
| 5, inference | **replayed from adapters**: 44 runs (Sect. 7.2). **Short run only**: one run of every other kind that has a short version | Sect. 7.3 |
| 6, scoring on a GPU | cue parse, text reader and judge **run again** on the answers of the replays; second parser, second judge and `judge_compare.py`: **short run only** or **not run** | Sect. 7.3 |
| 6, statistics (`--stats`) | **rescored from outputs** on copies of the author's per-moment files, with the rebuilt environment (CPU, 30 min) | 14 of 15 summary files identical byte for byte. `score_ginterv_rot0.json` (replacements on Gemma): the stored file was written five minutes before the judge of one run finished and is reproduced exactly when that judge file is absent; with all files present the estimates are equal and 19 interval bounds of Table A6 differ by 0.001 to 0.002, none changing side of zero. The paper prints the stored file |
| 7, level A: the paper's numbers from the shipped result files | **run** (CPU) | none: 37 rebuilt number files, tables and figure-data files identical to the paper's; 290 of 290 used values equal. With the text of the article in place (not shipped), the same run also compiled the manuscript and passed the manuscript check |
| 7 with the prepared dataset | **run** in a work root that shares the author's prepared data (8 December, before the revision of the paper) | none then; the statistics of cues and notes added on 9 December (`make_data_stats.py`) were **not run** in the clean folder at this level |
| Token counts of Fig. 1 (`token_counts.py`) | **not run**; its two calls were not logged | |

### 7.2 The experiments

"Replayed" means replayed from the author's adapters. A replay covers inference, the cue parse, the text reader and the judge of the run.

| Experiment | Training | Inference and scoring | GPU | Difference observed (Sect. 7.3) |
|---|---|---|---|---|
| 1, tuning with and without frames (VideoLLaMA2) | short run only (R001, R004) | **replayed**: blank-frame control and body-frame model of the first run (R010, R013), text-only baselines (R007). Short run only: the model without tuning (R008, R009). Not run: the two further runs of each model (R011, R012, R014, R015) | H200 | answers and both state-discrimination files identical; five main scores equal to three decimals |
| 2, transcript | short run only (R038) | **replayed**: all three runs (R039 to R041) | H100, A100 | answers and both state-discrimination files identical. All scores equal, except cue F1 of one run (0.2365 against 0.2355) |
| 3, replacements at test time | none (uses the adapters of Experiments 1 and 6) | **replayed**: the 15 VideoLLaMA2 runs (five replacements on each of three body-frame models, R053 to R067). Short run only: one Gemma run (R052). Not run: four Gemma runs (R048 to R051) | H100, A100 | 10 runs identical in every answer; 5 runs (other GPU family) differ |
| 4, face input | short run only, every kind (R104, R105, R108, R109, R112 to R115) | **replayed**: all 20 runs (R116 to R135), including the runs with OmniHead tokens and labels, from the author's stored features | H100, A100 | 11 runs identical in every answer; 9 runs (other GPU family) differ |
| 5, open models without tuning | none | short run only: all seven models (R185 to R191) | H100, H200 | no scores to compare |
| 6, second base model (Gemma 4 31B) | short run only (R213, R216) | **replayed**: blank-frame control and body-frame model of the first run (R222, R223) and option choice with an answer prefix (R228). Short run only: the model without tuning (R219 to R221). Not run: the two further runs of each model | H200 | answers identical for 84% and 89% of the moments; scores within 0.003 |
| 7, robustness | short run only (R259) | not run: the four runs on a share of the training data (R261 to R264; their script, `eval_selected.py`, has no short version and was replayed in Experiments 2 and 4). Second parser and second judge: not run on replays | | |
| Selection of the adapter setting | short run only (R285) | not run | | |
| Two parts of the answer | none | short run only (R294); R293 not run | H100 | no scores to compare |
| Diagnostic study (frozen Qwen2.5-Omni) | none | **not run** (no short version) | | its analysis was rescored from the stored outputs: identical |

For every experiment the numbers, tables and figures of the paper are rebuilt from the shipped result files (step 7, level A), and the summary
files are rescored from the author's per-moment outputs (step 6, statistics).

### 7.3 A replay against the stored outputs

A replay is not always identical to the stored run, and the GPU decides it. The paper's runs and the replays used A100, H100 and H200 GPUs as
the scheduler assigned them. For VideoLLaMA2, a replay on the same family as the stored run (A100 for A100; H100 or H200 for H100 or H200) gave
the same answer for every one of the 782 moments and the same values in both state-discrimination files: 26 of 26 runs. A replay on the other
family gave the same answer for 72% to 84% of the moments: 14 of 14 runs. Gemma, replayed on the GPU type of the stored run, gave the same
answer for 84% and 89% of the moments (greedy decoding in bfloat16). No code, seed or setting was changed to reduce these differences.

The scores of the 44 replayed runs, computed by `score_vl2.py` with one list of runs on the replayed files and on the stored files (largest
absolute difference of a run's score, replay against stored):

| Runs | Option choice | Likelihood choice | Cue F1 | TEM | Event F |
|---|---|---|---|---|---|
| answers identical (28 runs, two of them the text-only baselines, which have no state discrimination) | 0.0000 | 0.0000 | 0.0016 | 0.0040 | 0.0044 |
| answers not identical (16 runs) | 0.0015 | 0.0060 | 0.0058 | 0.0087 | 0.0062 |

Cue F1, TEM and event F differ a little even where the answers are identical, because the cue parser and the judge are language models and
were not always run on the GPU family of the stored scoring. The largest difference of any score is 0.0087 (TEM of one replacement run, 0.2385 against 0.2298; stored on an A100, replayed on an H100). The differences have no
common sign: their means over the runs lie between -0.0018 and +0.0004. For comparison, the body-frame model and the blank-frame control of
the first run differ by 0.060 in cue F1 (0.240 against 0.180). The table per run is not shipped; steps 5 and 6 make it.

The text reader shows the same dependence: for the blank-frame control of the first run (stored on an A100, replayed on an H200) 49 of 9,384
choices differ, and its accuracy is 0.6319 against 0.6318.

Generated-state match was not computed on the replays: its script (`review_extras.py`) takes a fixed list of all runs. It was rescored from the
stored outputs (step 6, statistics).

### 7.4 Runs made with an older version of a script

This folder ships one version of each script, the last one. Some stored runs were made earlier, with the version of the day. The column
`code_version` of `REGISTRY.csv` names these rows and says what is known about the difference (128 of the 305 rows: 36 training, 55 inference,
36 scoring or data preparation, 1 analysis).

- Inference. 29 of the 44 replayed runs were stored by an older version of their inference script. 20 of these replays are identical to the
  stored outputs in every answer and in both state-discrimination files, so for these runs the shipped version gives what the older one gave.
  The other 9 differ: 8 VideoLLaMA2 runs replayed on the other GPU family, and the blank-frame control of Gemma. For these 9 the check cannot
  separate the version of the script from the GPU. Every VideoLLaMA2 run that was replayed on the GPU family of its stored run is identical,
  older version or not.
- Training. 36 of the 40 adapters were trained by an older version of the training script. Because no model was retrained, it is not tested
  whether the shipped training scripts give these adapters again.

## 8. What you should know before comparing your numbers with the paper's

- **Body frames.** The paper's body frames were cut from a 720p copy of the recordings that the author received from a collaborator. This folder
  cuts them from the native video of the public mirror. The moments, the time points and the code are the same. In the check run (Sect. 7) the
  face frames were identical to the paper's for all 4,730 moments with frames, and the body frames for 4,249 of them. For the other 481 moments
  (97 of the 782 test moments) the body frames differ by 1.6 of 255 on average over the pixels. The effect on the scores was measured for one
  model: the first body-frame model of VideoLLaMA2, replayed from the author's adapter on the freshly cut frames and on the GPU family of the stored
  run. For the 685 test moments with identical frames every answer and both state-discrimination files are identical; for the 97 others, 50 answers
  differ. Its scores on the fresh frames against the stored ones: cue F1 0.2394 against 0.2401, TEM 0.3228 against 0.3222, event F 0.3520 against
  0.3511, option choice 0.7157 against 0.7153, likelihood choice 0.6245 against 0.6228. Training on the fresh frames was not tested.
- **The download** uses the author's script with plain requests to the public mirror of the dataset, which has no versions; the pins are the
  checksums of the list files (`pins/dataset.md`).
- **GPU types.** The paper's runs used A100, H100 and H200 GPUs, also within one experiment; no deterministic flag was set. Decoding is greedy.
  A replay on another GPU can differ in single answers.
- **Intervals** depend on the order and the set of runs given to the scoring script, because all bootstrap samples come from one random generator.
  Step 6 uses the recorded lists.
- **OmniHead** (only the rows of Experiment 4 with OmniHead tokens or labels). The paper's features were made with a version of the OmniHead code
  from its authors' own repository that had not been published. That version is not public and not part of this folder; `pins/omnihead.md` describes
  how it was used. The result files of these rows are shipped, so their numbers are rebuilt by step 7. The weights are public and identical, by
  checksum, to the files the paper used. The OmniHead authors have published a later version of the code, which
  `steps/3_download_models.sh --omnihead-public` fetches; nothing of the paper was run with it, and whether it gives the same features has not
  been tested.
- **The prompt of the cue parser** contains three worked examples, and one of them is an observer's note of the dataset. Because no content of
  the dataset ships, `pipeline/si_moments/parse_cues.py` carries a marker in its place. `steps/restore_note.py` puts the note back from the moment
  table of your own download and accepts the file only if its checksum is that of the file the paper's runs used (`pins/restored_files.tsv`).
  Step 2 does this before the cue parse; steps 4 to 6 refuse the parser's rows until it is done.
- **Tool versions at the time of data preparation** (ffmpeg, OpenCV) were not recorded; `pins/dataset.md` gives the versions of the environment today.

## 9. Licences and access

The licences of the models, of the third-party code and of the dataset, which models may ask you to accept terms on the hub, and what can be
reproduced without a GPU that holds a 31B model are in `pins/licences_and_access.md`. The dataset is released by its authors under CC BY-NC 4.0.
**The code in this folder is released under the MIT licence (`LICENSE`).** This covers the scripts, the step and scheduler wrappers and the
lists written for the paper. It does not cover what the steps download or what other people wrote:

- the patch in `pins/patches/` changes a file of VideoLLaMA2 and stays under that project's licence (Apache-2.0);
- the dataset, and everything made from it by the steps, stays under the dataset's licence (CC BY-NC 4.0, non-commercial);
- every model keeps the licence of its card (`pins/licences_and_access.md`);
- the scripts that call OmniHead (`make_oh_features.py`) import code under AGPL-3.0, which governs any combined use;
- the text of the article is not in this repository. The number files, tables and figures in `paper/manuscript/tex/` are outputs of the code.

The result files in `pipeline/results/` hold scores and choices per test moment and no text of the dataset. The trained adapters and the
generated answers of the models are not part of this folder.
