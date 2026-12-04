# Prostate Cancer Grading — PANDA

Predicting the ISUP grade (0–5) of prostate biopsies from whole-slide images,
using the [PANDA challenge](https://www.kaggle.com/c/prostate-cancer-grade-assessment)
dataset: 10,616 slides, about 400 GB, from two hospitals (Radboud and
Karolinska). The metric is quadratic weighted kappa.

The longer-term aim is a clinical collaboration with King Edward Medical
College, Lahore, so **robustness across hospitals matters more than a
leaderboard score**. Every result is reported for the mixed folds *and* for
Radboud-to-Karolinska transfer.

```
slide.tiff ──> tissue mask ──> tiles ──> UNI2-h (frozen) ──> features ──> attention MIL ──> grade
               └──────────── this repository, so far ────────────┘        └──── later ────┘
```

The tiling reads the slide image and nothing else, so exactly the same code runs
on test slides at submission time. A previous attempt chose tiles using the
label masks, which do not exist for test slides, and so could never be
submitted. Rebuilding that half correctly is what this repository does.

---

## Status

| Stage | Notebook | State |
|---|---|---|
| 1. Inventory | `01_inventory` | done |
| 2. Visual survey | `02_visual_survey` | done |
| 3. Duplicate slides | `03_duplicates` | done |
| 4. Folds | `04_folds` | done — fold file committed |
| 5. Tissue detection | `05_tissue_detection` | done |
| 6. Tile placement | `06_tile_placement` | done |
| 7. Encoder (UNI2-h, offline) | `07_encoder` | done |
| 8. Code into modules | `src/` | done |
| 9. Pilot and reproduction test | `09_pilot_study`, `tests/test_reproduction.py` | done |
| 10. Full extraction | `09_pilot_study` (run on all slides) | done — tissue features for all 10,616 slides |
| 11. Pack and verify | `11_pack_and_verify`, `src/features.py`, `tests/test_feature_set.py` | done — tissue set packed and verified |
| Baseline from the packed set | `12_baseline`, `src/mil.py` | done — 0.864 mixed; cross-site 0.632 Radboud→Karolinska, 0.780 Karolinska→Radboud (5 seeds) |
| Stain normalisation (handbook Stage 13 item) | `13_stain_normalisation`, `14_stain_ablation`, `src/stain.py`, `src/extract.py` | done — no method helps in both directions; the baseline goes forward |
| Heads and losses | `15_rope_mil`, `16_capacity_control`, `17_loss_test` | done — RoPE model and ABMIL both go forward with soft labels (best: 0.887 / 0.750 / 0.794) |
| 12. First submission | `18_final_models`, `19_submission` | done — RoPE model with soft labels on Kaggle: 0.9157 private, 0.8869 public |
| Per-grade accuracy, Radboud only | `20_per_grade`, `21_radboud_only` | done — grades 2 to 4 are the weak ones; RoPE model best on Radboud only (0.872) |
| Tuning | `22_tuning`, `23_tuned_vs_default`, `24_tuned_abmil_final`, `src/tune.py` | done — neither head passes on held-out fold 4; tuned ABMIL submitted anyway, 0.9088 private, below the RoPE model |

The full plan, and the reasoning behind every stage, is in the
[handbook](docs/01-preprocessing_and_feature_extraction_handbook.md).
Everything we have measured is in [`FINDINGS.md`](FINDINGS.md).

---

## Setup

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). OpenSlide comes as a
Python wheel (`openslide-bin`), so no system library is needed.

```bash
uv sync
```

Download the competition data (accepting the competition rules on Kaggle first)
into `data/`:

```
data/
├── train.csv, test.csv, sample_submission.csv
├── train_images/          10,616 slides, ~347 GB        (not tracked)
├── train_label_masks/     10,516 masks,  ~37 GB         (not tracked)
├── derived/               tables made by the notebooks  (tracked)
│   └── cache/             rebuildable bulk data         (not tracked)
└── folds.csv              the fold assignment           (tracked, never regenerated)
```

From Stage 7 on you need access to [UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h),
which is gated: request access on HuggingFace, then log in once with
`.venv/bin/python -m huggingface_hub.cli.hf auth login`. Never
commit or paste the token.

---

## Running the notebooks

Run them in order, from the `notebooks/` folder. Each one reads only what
earlier notebooks wrote, and re-running any of them reproduces its outputs
exactly.

| Notebook | Question | Reads | Writes | Time |
|---|---|---|---|---|
| `01_inventory` | What do we have? | `train.csv`, every slide | `derived/slide_inventory.parquet` | ~8 min |
| `02_visual_survey` | What does it look like? | inventory | `derived/slide_colour_stats.parquet`, thumbnail cache | ~8 min first run, then ~1 min |
| `03_duplicates` | Which slides are near-copies? | inventory, every slide | `derived/duplicate_groups.parquet`, distance cache | ~8 min first run, then seconds |
| `04_folds` | How is every result measured? | the three tables above | `folds.csv`, once | seconds |
| `05_tissue_detection` | Where is the tissue? | inventory, colour stats, masks (scoring only) | nothing: its output is the detector and its settings | ~4 min |
| `06_tile_placement` | Which squares does the encoder see? | inventory, colour stats, masks (scoring only) | nothing: it checks `src/tiling.py` | ~1 min |
| `07_encoder` | Can tiles become features, offline too? | inventory, UNI2-h | `data/weights/uni2h.pt`, once | ~1 min |
| `09_pilot_study` | Does tissue placement beat a blind grid? | inventory, UNI2-h, `folds.csv` (training only) | `data/features/<version>/`: per-slide `.pt` and `manifest.json`, for a tissue set and a grid set | all slides: ~8 h first run, then under 1 h |
| `11_pack_and_verify` | Is the feature set complete, self-describing and fast to read? | the tissue set's per-slide `.pt` files and manifest, `folds.csv` (slide IDs only) | `data/features/<version>/`: `features.npy`, `index.parquet`, `tiles.parquet`, and a `packed` section in `manifest.json` | under 1 min |
| `12_baseline` | What does our model score from the packed set, and how noisy is the cross-site score? | the packed tissue set, `folds.csv` | `data/features/<version>/predictions/abmil-*.parquet` (not tracked) | ~35 min |
| `13_stain_normalisation` | Can each stain method map our tiles to one target without damaging them? | 76 slides' tiles, `folds.csv` (to choose Radboud reference slides) | nothing: the targets go into `src/stain.py` | ~6 min |
| `14_stain_ablation` | Does stain normalisation help our model across hospitals? | every slide, UNI2-h, `folds.csv`, notebook 12's predictions | four feature sets `data/features/uni2h-L1-224-t144-hsv-<method>-v1/` (per-slide, packed, manifest, predictions) | ~14 h |
| `15_rope_mil` | Does self-attention with tile positions before ABMIL help? | the packed tissue set, `folds.csv`, notebook 12's predictions | predictions of the two transformer arms (not tracked) | ~3 h |
| `16_capacity_control` | Is the RoPE model's gain just its size? | the same, notebook 15's predictions | predictions of a 4.2 M-parameter ABMIL (not tracked) | ~1 h |
| `17_loss_test` | Cross-entropy, soft labels or CORN? | the same | predictions of both heads with each loss (not tracked) | ~4.5 h |
| `18_final_models` | What will the submission run? | the packed tissue set, `folds.csv` | `data/models/<head>_soft_labels.pt` (not tracked) | ~70 min |
| `19_submission` | What does the pipeline score on unseen slides? | test slides (or 4 training slides without them), UNI2-h weights, a trained head | `submission.csv` (on Kaggle in `/kaggle/working`) | ~2 s per slide here, ~3 s on Kaggle's T4 |
| `20_per_grade` | How often is each true grade predicted exactly right, and as what otherwise? | every model's saved predictions | nothing | seconds |
| `21_radboud_only` | How does each model score with Karolinska left out entirely? | the packed tissue set and the four stain sets, `folds.csv` | `<version>/predictions/<name>-radboud_only.parquet` (not tracked) | ~2 h |
| `22_tuning` | Which settings make each soft-label head best, judged on fold 3? | the packed tissue set, `folds.csv` | `data/models/tuning/<head>.db`, the Optuna studies (not tracked) | ~9.5 h |
| `23_tuned_vs_default` | Do the tuned settings win on held-out fold 4? | the same, the studies | nothing | ~3.7 h |
| `24_tuned_abmil_final` | The tuned ABMIL for a second submission | the packed tissue set, `folds.csv`, the ABMIL study | `data/models/abmil_soft_labels_tuned.pt` (not tracked) | ~15 min |

**On Kaggle** the notebooks detect the environment themselves. Competition data
is read from `/kaggle/input/prostate-cancer-grade-assessment/`, and outputs go
to `/kaggle/working/derived/`. Because each Kaggle notebook runs on its own,
attach the output of the earlier notebooks as datasets. Each notebook's
`find_input()` looks for them there, prints where it found each file, and stops
with a clear message if one is missing.
Notebooks 5 to 7 also import from `src/`, so attach the project's `src/` folder
as a dataset too; they find it on their own. The UNI2-h weights go up as a
separate **private** dataset.

---

## The code in `src/`

Code that is settled, or that more than one notebook needs, lives in `src/`.
Everything else stays in the notebooks.

| Module | What it holds |
|---|---|
| `paths.py` | where the data, derived files, feature sets and weights are, locally and on Kaggle |
| `tiling.py` | `get_tiles`: slide file in, tiles out, plus its settings. Imports image libraries only |
| `encode.py` | UNI2-h loading, online and offline, and `encode_tiles`, the one place the pixel transform lives |
| `features.py` | packing a feature set into one memory-mapped array plus index and tile table, opening it, and verifying it |
| `mil.py` | gated ABMIL and the RoPE model, the losses, the evaluation protocols (mixed folds; each hospital to the other, five seeds; Radboud only), scores, per-grade accuracy, paired bootstraps, saved predictions, and the five-seed models the submission uses |
| `tune.py` | the tuning study: search space, objective, the fold split (tune on folds 0 to 2 against fold 3, hold out fold 4), and the fold 4 comparison |
| `stain.py` | stain normalisation of a slide's tiles (Reinhard, Macenko, Vahadane, Retinex) and each method's target |
| `extract.py` | extraction with an optional stain step, CPU workers feeding the GPU, and the set's manifest |
| `display.py` | `show_positions` and `show_tiles`, the two pictures for checking tiling by eye |

`tiling.py` must never import anything that can reach a label, a mask or a CSV.
Notebook 6 checks its imports every time it runs.

`tests/test_reproduction.py` tiles and encodes five slides again from the
`.tiff` and checks the result against the stored tissue features: coordinates
exactly, and features exactly on the GPU that stored them. Run it after any
change to tiling or encoding (about 20 seconds), from the repo root:

```
.venv/bin/pytest
```

`tests/test_feature_set.py`, run by the same command, verifies the packed
tissue set: every expected slide present or listed as excluded, contiguous
index ranges, no non-finite values, `masks_used: false`, the array's
fingerprint, and every slide's packed rows equal to its per-slide file.

---

## The fold assignment

`data/folds.csv` is the shared ruler for the whole project: five folds, grouped
so that duplicate slides never straddle two folds, and stratified on grade and
hospital together.

**This file is never regenerated.** Changing it makes every previously
recorded result incomparable. `04_folds` refuses to overwrite it, and on Kaggle
it looks for an attached copy before writing anything. The copy committed here
is authoritative.

Worst drift of any grade or hospital share across folds: 0.0005.

| Fold | Slides | ISUP 0 | 1 | 2 | 3 | 4 | 5 | Karolinska | Radboud |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 2,123 | 0.2723 | 0.2515 | 0.1267 | 0.1173 | 0.1173 | 0.1149 | 0.5144 | 0.4856 |
| 1 | 2,123 | 0.2727 | 0.2511 | 0.1262 | 0.1168 | 0.1178 | 0.1154 | 0.5134 | 0.4866 |
| 2 | 2,123 | 0.2723 | 0.2511 | 0.1267 | 0.1168 | 0.1178 | 0.1154 | 0.5144 | 0.4856 |
| 3 | 2,124 | 0.2721 | 0.2514 | 0.1266 | 0.1168 | 0.1177 | 0.1153 | 0.5137 | 0.4863 |
| 4 | 2,123 | 0.2727 | 0.2506 | 0.1262 | 0.1173 | 0.1178 | 0.1154 | 0.5139 | 0.4861 |
| all | 10,616 | 0.2724 | 0.2511 | 0.1265 | 0.1170 | 0.1177 | 0.1153 | 0.5139 | 0.4861 |

The 317 pen-marked slides are spread 66 / 62 / 64 / 61 / 64 across the folds.

---

## What we have learned so far

The short version; the evidence and caveats for each point are in
[`FINDINGS.md`](FINDINGS.md).

- **Both hospitals scan at the same resolution** (about 0.45–0.50 µm per pixel),
  contrary to the widely repeated factor-of-two claim. Magnification is not
  what separates them.
- **Karolinska slides are about 4.5× larger.** Any per-slide ratio with slide
  size underneath (percent blank, share of frame) separates the hospitals and
  means nothing; compare in physical units or within a hospital.
- **Stain is what differs:** Radboud slides are markedly paler.
- **Pen marks are on 317 slides (3.0%), all Radboud,** and are more common on
  some grades than others: a possible shortcut, since test slides have no pen.
- **555 slides (5.2%) are near-duplicates,** 505 of them Radboud, grouped by
  perceptual hash at a Hamming distance of 44.
- **The tissue detector** (a fixed saturation cut of 15, with ink excluded)
  finds 95.6% of the annotated cancer on Karolinska and 99.4% on Radboud,
  using the label masks only to score it.
- **Tile placement** (a grid of tile-sized cells, a 5% tissue floor, padded
  edges, at most 144 tiles) keeps a median 99.4% of the annotated cancer on
  Karolinska and 99.7% on Radboud, with a median of about 70 tiles per slide.

---

## Rules this codebase keeps

1. **Tiling reads the image file and nothing else.** No masks, no CSVs, no
   labels, no hospital. Masks may inform what we learn, never what we look
   at.
2. **The fold file is never regenerated.**
3. **Every feature set gets a version string and a manifest** that states masks
   were not used.
4. **Thresholds are chosen by looking at images**, then checked with numbers.
5. **Coordinates are stored in level-0 units**, and tile order is deterministic.

---

## Licences

UNI2-h is released under CC-BY-NC-ND 4.0: non-commercial use, no derivatives,
no redistribution. Its weights must only ever be shared as a *private* Kaggle
dataset. The PANDA data is used under the competition's terms.
