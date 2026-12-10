# How the dataset files are identified, and the decoders

## The dataset has no version

The data are the Meta FAIR **Seamless Interaction** dataset (naturalistic and improvised interactions), fetched from the public mirror `https://dl.fbaipublicfiles.com/seamless_interaction`
(the constant `S3_BASE` of `pipeline/scripts/download_streams.py`). **No version exists to pin**: the URLs of the mirror carry no release tag, no manifest of our downloads carries
one, and the toolbox's package version is "0.1.0". What identifies the files that the paper used is therefore:

1. **The list of recordings.** `acquisition_filelist.csv` (2,150 rows; sha256 `1cb7fae4d19215518e000e5fb00bc1aebe95e6de1d8ebae3e1c3aecfc90f1547`) is a subset of the official
   `filelist.csv`. It names the files that `download_streams.py` fetches in three phases (annotations, voice activity and transcripts; denoised audio; body-model and keypoint files).
2. **The checksums of the official list files** of the toolbox, commit `b61b0324461f05221659cc38a1130f854fdd2855` (`pins/third_party.md`):

   | File | sha256 |
   |---|---|
   | `filelist.csv` (129,370 clips) | `e8ecdfd690286502193489b638208b70d1834dc3e25e2145050618e14dd568dc` |
   | `interactions.csv` | `af692f173b346fb3c0985ecce64eb0f6602d7958d3fdd9139bc0a65971485318` |
   | `relationships.csv` | `aa5b272864a55cbddb51da1e5b5467c2f1353fdf897fed78ef7e6684310a6841` |
   | `participants.csv` | `99c418c97e768092e128b96978bf8656b1e599c1c4950cd93b12744d8b11a38d` |

3. **The video.** The 720p video of the subset `seamless_minimal` is **not** a download of the mirror's files: a collaborator built it in July 2025 (builder in
   `seamless_minimal_build_code`: `download_seamless_interaction_minimal.py`, urllib from the same mirror, ffmpeg `libx264` re-encode to 720p with the default CRF 23;
   speakers shuffled with `random.Random(42)`, files with `random.Random(43)`, `--seed 42`), and it reached the project as ten `tar.gz` parts with a `SHA256SUMS` file, extracted
   on 2026-10-29 (16,172 mp4 and 19,777 json files; the marker `seamless_minimal.EXTRACTED`). `pipeline/README.md` says the parts were "sha256-verified"; the checksums were
   **not recomputed in the author's check of 8 December 2026** (about 200 GB). The ffmpeg binary and the x264 version of that re-encode are **not recorded**.
4. **Files we added** (annotations, transcripts, voice activity, audio, keypoints) have their status per file in `pipeline/manifests/download_status.csv`, written by `download_streams.py`;
   their dates are the file times only (2026-10 to 2026-11).

What a reader gets from step 1 is a fresh download of the same files by the same list; whether the mirror still serves byte-identical files cannot be known from the project. Step 2
compares the lists of moments, components and the three sets with the author's manifests, and counts, which is the test that the data are the same.

## Decoder and ffmpeg versions of today (8 December 2026)

These are the versions **installed now** in the environments (`envs/`). **The versions at the time of data preparation (2026-10-29 to 2026-11-18) are not recorded**; the shared
environment received unlogged pip installs after its creation, so it may have been different then.

| Task | Decoder, installed version | Script |
|---|---|---|
| Frame extraction, crops, upper-body clips, media for the frozen models | command line `ffmpeg` and `ffprobe` of the conda package **ffmpeg 9.0.2** (build `gpl_h584299d_905`, gcc 15.3.0, `--enable-libx264`; x264 conda package 1!164.3095) in `env`; clips are re-encoded with `libx264 -preset fast -crf 23` (`cut_upperbody.py:32`), masked media with `-preset veryfast -crf 23 -pix_fmt yuv420p` | `crop_faces.py`, `cut_upperbody.py`, `make_omni_media.py`, `make_static_media.py`, `check_media.py` |
| Tracked and fixed face frames (16 uint8 frames per moment) | `cv2.VideoCapture`, **opencv-python 4.12.0.88** in `env`; the wheel bundles its own FFmpeg libraries: libavcodec 59.37.100, libavformat 59.27.100, libavutil 57.28.100 (read from `cv2.getBuildInformation()` today; the FFmpeg release number is not stated by the wheel) | `make_face_track.py` |
| Features of the early frozen-feature stage | PyAV **13.1.0** in `env` (bundles libavcodec 61.3.100, libavformat 61.1.100) | `extract_features.py:135` |
| Qwen2.5-Omni and Qwen2.5-VL | `qwen_omni_utils` 0.0.9 `process_mm_info`; no decord in `env`, so the torchvision reader (`torchvision.io.read_video`, torchvision 0.21.0, through PyAV 13.1.0); 2 frames per second | `omni_core.py`, `run_vl.py`, `gen_bench.py` |
| VideoLLaMA2 | frames are decoded beforehand and passed in (`vl2_core.frames`); the upstream video loader (decord 0.6.0 in `env_vl2`) is not used on the paper's path | `vl2_core.py` |
| Gemma 4 31B, without tuning | PyAV **19.0.2** in `env_vllm` | `gen_bench.py:66-71` |
| Nemotron 3.5 Super VL | decoded inside the vLLM server (vllm 0.32.0), `--media-io-kwargs fps 2, num_frames 256`; opencv-python-headless 5.1.0.95 and av 19.0.2 in `env_vllm` | `jobs/36_run_nemotron.sbatch` |
| VideoLLaMA3, Ming-Lite-Omni | the models' own readers with decord **0.6.0** in `env_ming` (Ming caps at 2 frames per second, `run_ming.py:68`) | `gen_bench.py`, `run_ming.py` |
| OmniHead | `cv2.VideoCapture`, opencv-python **5.0.0.93** in the OmniHead environment | `make_oh_features.py:94` |

A checksum of a decoded frame depends on the decoder; a difference found when comparing frames of a fresh preparation with the author's has to be read together with this table.
