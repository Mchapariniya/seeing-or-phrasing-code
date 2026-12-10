Local changes to third-party code, as patch files. The first line of each file ("# Why: ...") says why the change was made; the rest is the unified diff
as found by the author's check of 8 December 2026 (videollama2_encoder.patch: diff of encoder.py.orig against encoder.py).
  videollama2_encoder.patch               apply:  patch videollama2/model/encoder.py < videollama2_encoder.patch   (in the VideoLLaMA2 source folder; the file name is given explicitly)
The one local change to OmniHead's code is described in words in pins/omnihead.md; its diff is not shipped because it quotes OmniHead's code.
The author's OmniHead checkout also shows files deleted from its git index (REUSE.toml, THIRDPARTY, pixi.toml, pyproject.toml, two data files): they exist in the
copy that the jobs used (<root>/omnihead) and are not a change of the code that ran; the project's own scripts added to the checkout are not patches.

botsort_custom_yaml.patch
  One line added to the tracker configuration of the OmniHead head tracker (checkpoints/models_head_tracks/config/botsort_custom.yaml):
  the key `model`, which ultralytics 8.3 and later require. Normal diff format (the added line only). Applied by steps/3_download_models.sh.
