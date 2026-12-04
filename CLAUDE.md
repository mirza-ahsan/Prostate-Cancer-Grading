# PANDA — prostate cancer ISUP grading

## Read this first

`docs/01-preprocessing_and_feature_extraction_handbook.md` is the spec for this
phase. Read Parts 0–4 before doing anything technical, and read the current
stage in Part 6 before touching code for it. Do not re-derive things it already
decides.

`FINDINGS.md` holds facts we have established by measurement. Prefer it over
your priors. If a question in it is still unanswered, we do not know the
answer — say so rather than guessing.

`README.md` has the status table, the setup steps, what each notebook reads and
writes, and the fold table.

## What the project is

Predict ISUP grade (integer 0–5) from prostate biopsy whole-slide images.
Metric is quadratic weighted kappa. Data is the Kaggle PANDA dataset: 10,616
slides, ~400 GB, from two hospitals (Radboud and Karolinska) with different
scanners, stains and label pipelines.

Pipeline: slide → tiles → frozen UNI2-h encoder → feature vectors → attention
MIL model → grade. This repo currently covers slide → feature vectors.

A previous attempt chose tile locations by clustering `train_label_masks`,
which do not exist for test slides, so it could not run at inference and was
never submitted. We are rebuilding the preprocessing half so that it can be.
When writing about it (reports, slides), state that limitation factually and
without criticism.

Longer term this goes to a clinical collaboration with King Edward Medical
College, Lahore. So generalisation across sites matters more than a leaderboard
number. Published external validation of the winning PANDA algorithms dropped
from ~0.93 internal to ~0.86 on independent cohorts; expect worse on a
Pakistani cohort. Treat cross-site robustness as the real objective.

## Current state

- Stages 1 to 12 are done, with findings and artifacts recorded. See "Stage 9
  so far" below. Stage 10's extraction was notebook 9's run on all slides; its
  one zero-tile slide, `3790f55c...`, is an empty, all-white file (FINDINGS,
  Stage 10), and the submission will need a rule for a slide with no tiles.
- Stage 11: `notebooks/11_pack_and_verify.ipynb` packed the tissue set with
  `src/features.py` (10,615 slides, 691,236 tiles; the empty slide excluded by
  name in the notebook's `EXCLUDED` and in the manifest). Train from the packed
  set through `open_packed`; `tests/test_feature_set.py` re-runs the
  verification. The per-slide files stay: the reproduction test and the
  verification's round trip read them.
- Baseline (`notebooks/12_baseline.ipynb`, `src/mil.py`): notebook 9's ABMIL
  trained from the packed set reproduces Stage 9 exactly (0.8643 mixed, 0.5959
  fold-based Radboud to Karolinska). Cross-site is now every slide of one
  hospital to every slide of the other, both directions, seeds 0 to 4: 0.632
  (std 0.020) Radboud to Karolinska, 0.780 (std 0.004) Karolinska to Radboud.
  Its predictions are saved next to the tissue set for paired comparisons.
- Stain normalisation (notebooks 13 and 14, `src/stain.py`, `src/extract.py`):
  tissue-only Reinhard, Macenko, Vahadane and Retinex, targets from 30 Radboud
  slides, each a full feature set `uni2h-L1-224-t144-hsv-<method>-v1`. No
  method beats the baseline in both cross-site directions; Macenko gains 0.047
  from Radboud to Karolinska but loses 0.009 the other way. Decision
  (2026-11-18): the baseline, no stain step, goes to Stage 12 (FINDINGS, "Stain
  normalisation ablation").
- Heads and losses (notebooks 15 to 17, `src/mil.py`): a transformer layer
  with 2D RoPE from tile grid positions before ABMIL (RoFormer-MIL) beats ABMIL;
  the positions, not the size, are what help (notebook 16: a 4.2 M-parameter
  ABMIL gains nothing). Ordinal losses beat cross-entropy for both heads in
  every direction (notebook 17). Best: RoPE model with soft labels, 0.887
  mixed, 0.750 Radboud to Karolinska, 0.794 Karolinska to Radboud; ABMIL with
  soft labels 0.886, 0.696, 0.789. Decision (2026-11-19): both heads go
  forward, both with soft labels; no tuning yet.
- Stage 12 done: notebook 18 trained both heads with soft labels on all
  10,615 slides, five seeds each, saved as `data/models/<head>_soft_labels.pt`
  (not tracked); notebook 19 is the submission (live tiling, encoding and the
  averaged five models; grade 0 for a slide with no tiles, an error or no time
  left). Locally its predictions equal those from the stored features exactly.
  It runs on Kaggle as kernel `aztrek/pcg-submission` (private datasets for
  `src/`, the UNI2-h weights, the heads and the offline wheels, staged in
  `~/kaggle-upload/`; Kaggle account `aztrek`, CLI installed with
  `uv tool install kaggle --with six`). The RoPE model with soft labels scored
  0.9157 private, 0.8869 public (2026-11-26); it is the submission.
- Per-grade accuracy and Radboud only (notebooks 20, 21): grades 2 to 4 are
  right only 48-61% of the time on mixed folds; across hospitals grades 3 and
  5 are mostly predicted as 4. With Karolinska left out entirely
  (`radboud_only`), the ranking is unchanged; the RoPE model with soft labels
  scores 0.872.
- Tuning (notebooks 22 to 24, `src/tune.py`): Optuna on both soft-label heads,
  tuned on folds 0 to 2 against fold 3, judged on held-out fold 4. Neither
  passes the decision rule. Tuned ABMIL gains 0.077 from Radboud to Karolinska
  but is level elsewhere; it was submitted anyway (2026-12-04, decision to
  relax the rule for it) and scored 0.9088 private, 0.8878 public, below the
  RoPE model. Both heads keep their current settings. Details in FINDINGS.
- Settled code lives in `src/`. Notebooks 5 onward import from it. Notebooks 1
  to 4 are finished and keep their own path cells; leave them alone.
- There is no notebook 08: Stage 8 was moving code into `src/`.

## Setting up a machine

1. Python 3.12 (`.python-version`) and [uv](https://docs.astral.sh/uv/).
   Run `uv sync`. Torch comes from the PyTorch CUDA 12.6 index (set in
   `pyproject.toml`). OpenSlide comes as a wheel (`openslide-bin`); no system
   library needed.
2. Competition data into `data/`: `train.csv`, `test.csv`,
   `sample_submission.csv`, `train_images/` (~347 GB), `train_label_masks/`
   (~37 GB). None of it is tracked.
3. Tracked derived files already in the repo: `data/derived/*.parquet`
   (inventory, colour stats, duplicate groups) and `data/folds.csv`.
   `data/derived/cache/` is rebuildable and not tracked.
4. UNI2-h is gated on HuggingFace. Request access, then log in once with
   `.venv/bin/python -m huggingface_hub.cli.hf auth login`. The
   token lives in `~/.cache/huggingface/token`, outside the repo. Then run
   notebook 7 once: it saves the weights to `data/weights/uni2h.pt` (fp32
   state_dict, 2.73 GB). `*.pt` and `weights/` are git-ignored.
5. Run notebooks from the `notebooks/` folder. Notebooks 5 onward start with a
   bootstrap cell that puts the repo root (or `/kaggle/input/*/src` on Kaggle)
   on `sys.path`. Scripts run from the repo root need `PYTHONPATH=.`.

Two local machines. Check `nvidia-smi` first on either.

- **Laptop:** Linux, NVIDIA RTX A1000 Laptop GPU with 4 GB. UNI2-h in fp16
  takes about 1.4 GB, so a Jupyter kernel holding the model plus a second
  process loading it will run out of GPU memory. Every timing recorded through
  Stage 7 was measured here.
- **This PC:** Linux, AMD Ryzen 7 7700 (8 cores, 16 threads), 14 GB RAM,
  NVIDIA RTX 4060 with 8 GB (driver 610.57). The display already holds about
  0.7 GB of that. Notebook 7 re-run here on 2026-10-14: same results, 1.31 s
  per slide. Whether two processes holding the model fit at once has not been
  checked. Notebooks run on the Jupyter kernel `pcg`, which points at this
  repo's `.venv`. uv writes `version_info = 3.12` into `.venv/pyvenv.cfg`,
  which VS Code shows as "Python 3.12.undefined"; setting it to the full
  version (3.12.14) fixes the label and changes nothing else.

## Kaggle

- `src/paths.py` detects Kaggle by `/kaggle/input`. Competition data is read
  from `/kaggle/input/prostate-cancer-grade-assessment/`; outputs go to
  `/kaggle/working/derived/` (`/kaggle/input` is read-only, so never write
  under `DATA_DIR` there).
- `find_input(name)` looks in `DERIVED_DIR`, then in any attached dataset at
  the top level or under `derived/` or `data/`. It prints where it found the
  file and stops with a clear error if it is missing.
- Attach the repo's `src/` folder as a dataset. Attach the UNI2-h weights as a
  separate **private** dataset. Submission notebooks run with internet off, so
  they use `load_encoder_offline(weights_path())`.
- The PANDA notebook runtime limit is not confirmed; notebook 7 assumes 9 h.

## The code in `src/`

- `paths.py`: `ON_KAGGLE`, `DATA_DIR`, `DERIVED_DIR`, `FEATURES_DIR`,
  `MODELS_DIR`, `IMAGE_DIR`, `MASK_DIR`, `find_input`, `slide_path(slide_id)`,
  `weights_path()`, `head_path(name)`. On Kaggle `DATA_DIR` is the first of
  `KAGGLE_DATA_DIRS` that exists, and `find_input` searches `/kaggle/input` at
  any depth (Kaggle has nested competitions and datasets differently over time). `FEATURES_DIR` is `data/features/` locally and
  `/kaggle/working/features/` on Kaggle. Notebook 9, finished, still computes
  the same folder in its own cell.
- `tiling.py`: `get_tiles(slide_path)` returns `(tiles, coords, tissue_frac)`:
  a list of 224×224 PIL RGB tiles, int32 level-0 (x, y) coords, float32
  fractions. It imports only cv2, numpy, openslide and PIL; notebook 6 asserts
  this. Settings: `TILE_SIZE=224`, `READ_LEVEL=1`, `SATURATION_CUT=15`,
  `MIN_CC_AREA=40`, ink = saturation > 60 with hue 30–135, `MIN_FRAC=0.05`,
  `PAD_EDGES=True`, `TILE_PER_SLIDE_CAP=144`.
- `encode.py`: `load_encoder_online()` (HuggingFace, needs login),
  `load_encoder_offline(path)` (timm `vit_giant_patch14_224` + `UNI2H_KWARGS`,
  strict load, `weights_only=True`), `prepare(model)` (eval, fp16 on GPU),
  `encode_tiles(encoder, tiles)` returns a float16 CPU tensor `[n, 1536]`. The
  pixel transform (scale to 0–1, ImageNet mean/std) lives only inside
  `encode_tiles`. There is no resize; a wrong-size tile raises.
- `features.py`: one feature set on disk. File names (`SLIDES_SUBDIR`,
  `FEATURES_FILE`, `INDEX_FILE`, `TILES_FILE`, `MANIFEST_FILE`) live only here.
  `check_complete`, `read_slide` (the one reader of a per-slide `.pt`),
  `count_tiles`, `pack(version, expected_ids, excluded, ...)` (writes
  `features.npy` fp16 [tiles, 1536], `index.parquet` with `start`/`end`/`n_tiles`
  per slide, `tiles.parquet` with level-0 `x`, `y` and `tissue_frac` per tile,
  and a `packed` section in the manifest; all under `.part` names, renamed when
  complete), `open_packed` (returns `features` memory-mapped read-only, `index`,
  `starts`, `ends`, `tiles`, `manifest`; slide i is
  `features[starts[i]:ends[i]]`; no global state, so safe per DataLoader
  worker) and `verify` (nine checks; raises `VerificationError` with `.failed`).
  Also `file_sha256` and `code_commit`, shared with the tests. Every function
  takes `features_dir`, default `FEATURES_DIR`.
- `mil.py`: notebook 9's `GatedABMIL` and its fixed settings (`HIDDEN`,
  `ATTENTION`, `DROPOUT`, `LR`, `WEIGHT_DECAY`, `EPOCHS`), `fit_abmil` (seeded;
  the model is created after seeding, which keeps runs exact), `predict_abmil`,
  `load_bags` (packed set into RAM), `cross_validate` on the folds ("mixed",
  "radboud_to_karolinska_folds"), `cross_site` (every slide of one hospital to
  the other, one model per seed in `SEEDS`; directions in `CROSS_SITE`), `qwk`,
  `seed_summary`, `grade_distribution`, `paired_bootstrap(_seeds)`,
  `score_table`, `save_predictions` (to `predictions_file` in `features.py`),
  `compare_runs`. `TileTransformerABMIL(rope=True)` is the RoPE model;
  `load_positions` gives tile grid positions (level-0 coordinates / 896).
  Training functions take `model_fn`, `positions` and `loss` (`LOSSES`:
  cross_entropy, soft_labels with `SOFT_LABEL_SIGMA` 1.0, corn); defaults
  reproduce the baseline exactly. `grid_positions(coords)` is the one rule from
  level-0 coordinates to grid positions, for training and inference.
  `HEAD_BUILDERS`, `fit_final` (every slide, one model per seed),
  `save_ensemble`, `load_ensemble` (weights only) and `predict_ensemble`
  (averaged probabilities) are what the submission uses. `load_ensemble`
  builds a head with the fixed widths, so a tuned head must keep them.
  `per_grade_accuracy` and `confusion` give per-grade scores; the
  `radboud_only` protocol trains and tests on Radboud slides of the folds.
  Learning rate, weight decay, soft-label sigma and the RoPE model's MLP ratio
  can be passed in; the defaults are unchanged.
- `tune.py`: the tuning study. `search_space`, `model_builder(head, params)`,
  `tune` (Optuna TPE with median pruning, stored in SQLite and resumable),
  `holdout_predictions` (train on folds 0 to 3, predict fold 4, five seeds).
  `DEFAULTS` are the current settings; fold 4 (`HOLDOUT_FOLD`) is never used
  for tuning.
- `stain.py`: `normalise_slide(method, tiles)` is the one stain step: fit the
  slide on its tiles' tissue pixels (our saturation and ink rule), map every
  tile to `TARGETS[method]`; returns the tiles and whether the fit ran.
  `METHODS`: reinhard (maps glass too; not used), reinhard_tissue, macenko,
  vahadane, retinex (ported from Hamza's FRSG code). `calibrate` makes a
  target. Imports only the tiling constants; never labels or hospital.
- `extract.py`: `extract_set(version, slide_ids, encoder, method=None)` with
  `NUM_WORKERS` CPU workers tiling and normalising while the GPU encodes;
  resumable, atomic writes, failures returned; with no method it reproduces the
  stored tissue set bit for bit. `write_extraction_manifest` adds a `stain`
  section. Extraction runs about 1.0 s per slide here, GPU-bound.
- `display.py`: `show_positions` and `show_tiles`, the two pictures for
  checking tiling by eye.

## Decisions already made (evidence in FINDINGS.md)

- Folds: 5 folds, `StratifiedGroupKFold`, seed 0, grouped by duplicate cluster,
  stratified on grade × hospital. `data/folds.csv` is final.
- Duplicates: perceptual hash (phash, `hash_size=16`) at Hamming distance 44.
- Tissue: fixed HSV saturation cut 15 (not Otsu), ink removed, open 1 then
  close 2 iterations (pass `iterations=` by keyword), components ≥ 40 px at the
  smallest level, `connectivity=8` by keyword.
- Tiles: grid of tile-sized cells (~56 mask px), 5% tissue floor, padded edges,
  cap 144, ordered by tissue fraction with ties broken on (row, col), then put
  in reading order. Median ~70 tiles per slide.
- Encoder: UNI2-h, frozen, fp16 on GPU (cosine ≥ 0.99997 against fp32). The
  offline path matches the online path exactly. `uni2h.pt` is bit-identical to
  the HuggingFace weights; its sha256 is in FINDINGS.md. Tiling plus encoding
  takes 1.96 s per slide on the A1000 (~33 min per 1,000 slides, ~5.8 h for
  the training set) and 1.31 s on the RTX 4060 (~22 min, ~3.9 h). Encoding is
  about 90% of it.
- Features repeat exactly on one GPU but differ slightly between GPUs (fp16
  arithmetic). The Stage 9 reproduction test needs a feature tolerance when
  machines differ; coordinates must still match exactly.
- Microns per pixel are about the same on both hospitals, so tile size is set
  in pixels.

## Stage 9 so far (`notebooks/09_pilot_study.ipynb`)

- Pilot: 2,000 slides from `train_test_split`, stratified on (ISUP grade,
  provider), `random_state=42`. `ALL_SLIDES` (default `True`) runs every
  slide instead; extraction then reuses the pilot's files.
- Two feature sets over the same slides, in the per-slide format the full run
  will use: `data/features/<version>/slides/<slide_id>.pt` (on Kaggle,
  `/kaggle/working/features/`), each file holding features, level-0 coords,
  tissue fraction (`None` for the grid set), the version and the GPU. Writes
  are atomic and extraction skips slides already saved, so a re-run resumes.
  - Tissue set `uni2h-L1-224-t144-hsv-v1`: `get_tiles` → `encode_tiles`.
  - Grid set `uni2h-L1-224-g144-grid-v1`: `get_grid_tiles` in the notebook
    places up to 144 tiles on an evenly spaced grid over the whole slide,
    ignoring tissue (~74% blank glass), with the same `read_tiles` and
    `encode_tiles`. It is a floor that the tissue set must clearly beat.
- `load_set` checks every file of a set and lists zero-tile slides;
  `write_manifest` writes `manifest.json` (tracked in git; the `.pt` files are
  not) with the handbook Part 7 fields, `masks_used: false` and the weights
  sha256. The manifest records the commit, with `-dirty` if any tracked file
  other than a manifest has changed, so commit the notebook before the run
  that writes it. VS Code saves outputs into the notebook during Run All, which
  marks the manifest `-dirty`; after such a run, commit the notebook, restore
  the manifests with `git checkout`, then re-run the cells up to the check cell
  headless to rewrite them.
- A slide that errors during extraction is printed as `FAILED`, listed, and
  skipped; `load_set` then stops on it as missing. Training loads one feature
  set at a time (the full grid set is 4.2 GB in RAM).
- Baselines, in the notebook: mean pool + logistic regression, and gated ABMIL
  with fixed settings (hidden 512, dropout 0.25, AdamW 1e-4, weight decay
  1e-5, cosine, 20 epochs, cross-entropy, no early stopping), each on mixed
  folds and Radboud→Karolinska from `data/folds.csv`, with a paired bootstrap
  interval on tissue minus grid.
- Pilot done and recorded (FINDINGS.md, Stage 9; manifests at commit
  `657c9b0`). Tissue clearly beats the grid with ABMIL: 0.824 against 0.745 on
  mixed folds, 0.689 against 0.517 Radboud→Karolinska. Mean pooling ties
  cross-site. ABMIL is the head to carry forward.
- Run on all 10,616 slides done 2026-10-22 and recorded (FINDINGS.md, Stage 9
  — all slides; manifests at commit `b778b50`). The tissue set covers every
  slide (one zero-tile slide, `3790f55c...`, the blank one); this is the
  Stage 10 extraction for that version, done ahead of the reproduction test.
  ABMIL: 0.864 against 0.806 mixed, 0.596 against 0.449 Radboud→Karolinska.
  Mean pooling on tissue falls to 0.140 cross-site, below the grid; cross-site
  scores dropped from the pilot while mixed rose. Both unexplained.
- Reproduction test: `tests/test_reproduction.py`, run with `.venv/bin/pytest`
  from the repo root (about 19 s; `-s` shows each slide), or as a plain script
  with `PYTHONPATH=. .venv/bin/python tests/test_reproduction.py`. It checks the
  manifest matches the code and weights now, then re-tiles and re-encodes five
  fixed slides from the `.tiff`: coords and tissue fractions must match
  exactly, features exactly on the same GPU. Passes on the RTX 4060
  (2026-11-03). On another GPU it prints the difference and fails until
  `CROSS_GPU_MIN_COSINE` is set from measurements. Re-run it after any change
  to tiling, tile count, level, encoder or preprocessing.

## How we work

Two people, sitting together, one stage at a time.

- **Stay in the current stage.** Do not scaffold directories, config systems
  or module layouts ahead of need.
- **Default is review.** When we explicitly ask you to write, fix or run
  something, do the whole of it and verify it (run it, compare against the old
  result), but keep to what was asked. Mention anything else and let us decide.
- **Small diffs.** Prefer pointing at the three lines that are wrong over
  rewriting the cell. "Minimal changes" means exactly that.
- **Say when you don't know.** Several facts here are dataset-specific and
  version-specific. If it's checkable in ten lines, give us the check instead
  of an assertion. Prefer research-backed answers.
- **Style.** Brief, plain English. No emojis in markdown files. Code gets
  multi-line docstring-style comments explaining the steps in order, like the
  ones in `src/`. Notebooks must run both locally and on Kaggle.

## Git

- Commit or push only when asked.
- Conventional, one-line messages: `feat:`, `docs:`, `fix:`, `chore:`. Usually
  one file per commit.
- Two people commit from this laptop: `mirza-ahsan` (repo owner) and
  `abdullahahmad0629-glitch` (collaborator). When told to commit under one of
  them, set both author and committer (the emails are in `git log`). Do not add
  a Claude co-author line.
- Pushes go over SSH with the owner's key to
  `git@github.com:mirza-ahsan/Prostate-Cancer-Grading`.

## Security and licences

- Never paste, log or commit a HuggingFace token or any other secret. If one
  appears in chat, do not use it; advise revoking it.
- UNI2-h is CC-BY-NC-ND 4.0: the weights are never committed or shared
  publicly, and reach Kaggle only as a private dataset.

## Tooling

- Lint with ruff (line length 120, config in `pyproject.toml`).
- Test with pytest (dev group; `[tool.pytest.ini_options]` in `pyproject.toml`
  sets `testpaths` and `pythonpath`, so `.venv/bin/pytest` needs no
  `PYTHONPATH`). It runs `tests/test_reproduction.py` and
  `tests/test_feature_set.py`, about 25 s together. A deprecation warning from
  anyio's pytest plugin is harmless.
- VS Code uses the Pyrefly language server, not Pylance. `[tool.pyrefly]
  search-path = ["."]` makes `from src...` imports resolve.
- `uv run --with <tool>` has hung on this machine; use a tool already
  installed instead.

## Hard invariants

1. **Tiling code touches nothing but the image file.** No masks, no CSVs, no
   labels, no provider info. If a tiling function needs any of those, it is
   wrong and cannot be submitted. Flag this immediately if you see it creeping
   in — including via an innocent-looking import.
2. **The fold assignment file is never regenerated.** Changing it invalidates
   every previously recorded result.
3. **Every feature set gets a version string and a manifest**, including an
   explicit flag that masks were not used. Every recorded result names the
   version that produced it.
4. **Thresholds are chosen by looking at images**, not by picking plausible
   numbers. If we ask you for a threshold, give us the diagnostic that picks
   it, not the number.
5. **A notebook is for looking at things; a module is for anything run twice.**

Masks may inform *what we learn* (auxiliary training labels, validating a
detector) but never *what we look at* (tile placement). Keep that boundary
visible in the code.

## Traps specific to this codebase

Check for these in every review:

- `read_region` takes its location in **level-0 coordinates always**, whatever
  level you pass. Its size is in that level's pixels. Mixing these produces
  tiles from the wrong part of the slide with no error.
- `read_region` returns **RGBA**. `.convert("RGB")` turns out-of-bounds pixels
  black; composite onto white instead (`rgba_to_rgb_white`).
- OpenSlide handles must be closed in a `finally`, or long loops exhaust file
  descriptors around slide 1,000.
- OpenCV hue is 0–179, not 0–359. Arrays from PIL are RGB; from `cv2.imread`
  they are BGR.
- Morphology functions need uint8, not bool.
- OpenCV optional arguments go by keyword. `cv2.connectedComponentsWithStats(mask, 8)`
  puts 8 into `labels`, not `connectivity`; a positional `iterations` once
  made the closing run once instead of twice.
- Tile ordering must be **deterministic** — break sort ties on position, never
  rely on insertion order. Stage 9's reproduction test depends on it.
- Coordinates are stored in level-0 units. Never anything else.
- The encoder's output dtype may be fp32 despite fp16 (final LayerNorm). Cast
  explicitly; `encode_tiles` already does.
- Preprocessing transform lives in exactly one function. Two copies is the
  failure mode that silently breaks submission.
- `get_tiles` returns a tuple; pass `[0]` (the tiles) to `encode_tiles`.

## Things we do NOT want

- Config frameworks, experiment registries, sweep orchestrators, YAML layers.
- Hyperparameter tuning before the loss function and the folds are correct.
- Suggestions to fine-tune UNI2-h. We costed it: ~14 GPU-hours per epoch at
  144 tiles/slide, versus a ~30 h/week Kaggle quota. Fine-tuning happens with a
  small CNN in a separate branch, much later.
- Optimising the mixed-fold score without also reporting the Radboud→Karolinska
  cross-site score.

## When reviewing a notebook

Work through, in this order:

1. Does anything in the tiling path read labels, masks or CSVs?
2. Coordinate-system errors around `read_region`.
3. Resource leaks — unclosed slides, full-resolution reads of whole slides.
4. Determinism — unseeded randomness, unstable sorts.
5. Silent-failure paths — bare excepts, defaults that mask a missing file.
6. Then, and only then, style and structure.

Prioritise findings by whether they cause **silent** wrongness. A crash is
cheap. A tile read from the wrong coordinates is not.
