# Findings

Facts we have established by measurement. If a question here is unanswered, we
do not know the answer — say so rather than guessing.

Each finding records the date and the notebook it came from. Questions move up
into the answered section when they are actually measured, not when they are
assumed.

## Answered

### Stage 1 — inventory

Measured 2026-09-08, from `notebooks/01_inventory.ipynb`, saved as
`data/derived/slide_inventory.parquet` (10,616 rows).

**Every slide opens, and every file is built the same way inside.** All 10,616
images in `train.csv` exist on disk and open with OpenSlide. All 10,616 have
exactly 3 pyramid levels with downsample factors 1, 4 and 16. Nothing in the
dataset is a special case at the file level.

**The two hospitals scan at the same physical resolution.** This contradicts
the widely repeated claim that Radboud is around 0.24 microns per pixel and
Karolinska around 0.48 — a factor of two. In our copy of the data they are the
same scale:

| Provider | Slides | Microns per pixel |
|---|---|---|
| Radboud | 5,160 | 0.4862, one value for every slide |
| Karolinska | 5,456 | 0.4520 on 3,263 slides, 0.5032 on 2,193 |

Pixels are square everywhere — the x and y values agree on every slide. The
practical consequence is that a tile of a fixed pixel size covers the same
amount of real tissue on both hospitals' slides, so tile size can be chosen in
pixels for now. Whatever drives the Radboud-to-Karolinska collapse, it is not
magnification.

**Karolinska slides are physically much larger.** Median level-0 area is 714
megapixels for Karolinska against 161 for Radboud, roughly four and a half
times. Any per-slide quantity has to be compared within provider, not across.

**A typical slide is mostly blank glass, and Karolinska more so.** Measured as
the fraction of pixels in the brightest eighth of the grayscale range, read at
the smallest pyramid level:

| Provider | Median blank | 90th pct | 99th pct |
|---|---|---|---|
| Karolinska | 95.8% | 97.0% | 97.9% |
| Radboud | 85.0% | 91.5% | 94.9% |

Seven slides are more than 99% blank. One, `3790f55cad63053e956fb73027179707`
(Karolinska, ISUP 0), measures exactly 100.0% and may be an empty or failed
scan — look at it in Stage 2 before assuming it is tissue.

This number is a rough ranking only. It is not a tissue detector and is never
used to place a tile.

**All 100 slides without a label mask are Radboud.** None are Karolinska. That
is 1.94% of Radboud, and it is systematic rather than scattered, so it is not
simply a dataset assembly slip. By grade they skew low: 19 at ISUP 0, 50 at 1,
2 at 2, 16 at 3, 4 at 4, 9 at 5. Consequence for Stage 5: masks can validate
the tissue detector on every Karolinska slide and on 98% of Radboud, which is
ample. Consequence for any future auxiliary mask task: the missing rows are all
from one hospital, so the auxiliary loss must be masked per slide rather than
assumed present.

**One row has a grade that contradicts its Gleason score.**
`b0a92a74cb53899311acc30b7405e101` (Karolinska) is recorded as Gleason 4+3 with
ISUP grade 2. Gleason 4+3 maps to ISUP 3, and ISUP 2 corresponds to 3+4, so
either field could be the error and we cannot tell which without a pathologist.
Decision: leave `train.csv` untouched and keep the row in training. One row in
10,616 cannot move quadratic weighted kappa.

Read this as evidence that the CSV was entered carefully, not that the labels
are 99.99% correct. The check only finds rows that contradict themselves. A
slide graded 3 that other pathologists would call 4 is invisible to it and far
more common.

**The two hospitals write "no cancer" differently.** Radboud writes `negative`
on 967 rows; Karolinska writes `0+0` on 1,925. Normalise one to the other
before any comparison, or every clean slide looks like a disagreement. A small
sign that the two labelling pipelines never met.

### Stage 2 — visual survey

Measured 2026-09-08, from `notebooks/02_visual_survey.ipynb`, using the
thumbnail cache at `data/derived/cache/thumbnails_256.npy` (10,616 slides, one padded
256 x 256 square each, 2.09 GB, built in about eight minutes with no failures).

**The two hospitals look clearly different, and the difference is in
saturation.** Measured over the non-blank pixels of every thumbnail:

| Provider | Median saturation | Median brightness |
|---|---|---|
| Karolinska | 88.3 | 193.6 |
| Radboud | 64.6 | 211.8 |

Radboud slides are paler and brighter; Karolinska's stain is noticeably
stronger. A saturation threshold tuned on one hospital will not transfer to the
other unchanged, which is the thing to carry into Stage 5.

**Pen marks exist, and they are a Radboud phenomenon.** Ranking all 10,616
slides by the fraction of coloured pixels sitting in the green-to-blue part of
the hue wheel, where stained tissue never sits, puts pen at the top of the list
with no false positives visible in the first twenty. Walking down the ranking:

| Rank | Ink score | What the slides look like |
|---|---|---|
| 0-100 | above 0.144 | heavy blue and green strokes across the tissue |
| 300 | 0.063 | clear ink, smaller marks |
| 600 | 0.018 | small ink dots and dashes, mostly at the biopsy tips |
| 900 | 0.003 | no visible ink |

Of the top 600 by ink score, 599 are Radboud and 1 is Karolinska. 611 Radboud
slides, 11.8% of that hospital, score above 0.017.

There is no clean edge in the ranking — the ink shrinks continuously from
strokes across the tissue, to coloured caps on the ends, to specks at the tips.
We set the cutoff at an ink score of **0.06**, which is the point above which
every slide still carries a visible coloured mark. Below it the marks are a few
pixels at the biopsy tip and would touch at most one or two tiles.

At that cutoff: **317 slides, 3.0% of the dataset, every one of them Radboud**
(6.1% of that hospital). No Karolinska slide qualifies.

**Pen is not evenly spread across grades, which makes it a leakage risk.**
Within the pen slides, ISUP 1 is 26.2% against 16.5% of Radboud overall, and
ISUP 0 is 8.2% against 18.7%. A model can therefore learn "ink means not grade
0" as a shortcut. Since test slides carry no pen at all, that shortcut is worth
nothing at submission time and would show up as an unexplained gap between our
score and the leaderboard. Worth revisiting if a model ever scores far better
locally than it does on Kaggle.

Relevant framing: the competition states that test slides are free of pen. So
removing pen is about making training look like test, not about surviving test.

**The emptiest slides are all Karolinska.** Every one of the 20 slides with the
highest blank fraction comes from Karolinska. Nineteen of them show a thin
sliver of real tissue. The twentieth, `3790f55cad63053e956fb73027179707`, shows
nothing at all at thumbnail scale — it is either an empty scan or has tissue too
small to see at 256 pixels. Confirm it at higher zoom in Stage 5 before letting
a tiling routine meet it.

**Grade is invisible at this zoom.** Ten slides from each ISUP grade, 0 through
5, are indistinguishable by eye at thumbnail scale. This is the reason the
pipeline exists: the pattern that defines a Gleason grade lives at cell scale,
far below one thumbnail pixel, so the grade cannot be read off the whole slide
and the image has to be cut into tiles.


### Stage 3 — duplicate slides

Measured 2026-09-09, from `notebooks/03_duplicates.ipynb`. Perceptual hash
(`imagehash.phash`, `hash_size=16`, so 256 bits) computed on each slide's
smallest pyramid level, then every pair compared by Hamming distance.

**We are using a distance threshold of 44.** Two slides whose hashes differ in
44 or fewer of their 256 bits are treated as the same biopsy.

How that number was chosen. Perceptual hashing gives a distance, not a verdict,
so the threshold is the whole stage. Three pieces of evidence were used, and
none of them is the hash itself:

*Grade agreement.* If two slides really are the same biopsy, the pathologist
gave both the same grade. Two slides drawn at random share a grade 19.4% of the
time overall (26.3% within Karolinska, 16.9% within Radboud), so that is the
floor that coincidence alone produces. Agreement among matched pairs stays at
95% or better out to distance 42, is 92.3% at 44, and then falls away — 89.6%
at 46, 82.5% at 50, 72.4% at 54. The grades were never shown to the hashing, so
this is an independent check rather than a circular one.

*Cross-hospital matches.* Two slides from different hospitals cannot be the
same physical biopsy, so any such match is proof of an error. The first one
appears at distance 46. At 44 there are none.

*Group sizes.* Matches are chained: if A matches B and B matches C, all three
form one group. At 44 the largest group is 4 slides. By 52 it is 9 and by 56 it
is 13, which is the signature of a threshold loose enough to string unrelated
slides together.

44 is the largest value that satisfies all three: agreement still far above the
floor, no cross-hospital matches, and no runaway groups.

*Why we lean loose rather than tight.* The two possible errors are not equally
costly. Missing a duplicate puts a slide in training and its twin in validation,
which inflates every score we record and is invisible in the metrics — and
because the fold assignment is never regenerated, it cannot be corrected later
without discarding every result derived from it. Merging two unrelated slides
only means they cannot be split across folds, which costs almost nothing. So
where the evidence was ambiguous we took the looser option.

*A rule we considered and rejected.* "Take the largest threshold with no
cross-hospital groups" would give 45. It is rejected as the selection rule
because it is decided by a single pair — had that one pair not existed, the same
rule would have allowed 49 or beyond, where groups have begun to chain. It also
fires late: slides from one hospital share a scanner and a stain, so nearly all
false matches are within a hospital, and by the time one happens to cross,
roughly one pair in ten is already wrong. Cross-hospital matching is kept as a
veto, never as the selector.

**What the threshold finds:** 285 pairs, forming 273 groups covering 555 slides,
5.2% of the dataset. Group sizes are 265 pairs, 7 triples and 1 group of four.

**Duplicates are overwhelmingly a Radboud phenomenon.** 505 of the 555 grouped
slides are Radboud — 9.8% of that hospital against 0.9% of Karolinska. Every
matched pair is same-hospital.

**The visual check, and what it showed.** Ten pairs spanning distances 40 to 46
were put on screen side by side. Most are convincing: same outline, same grade,
same hospital. But there are visible mistakes at 44 — `1d6450` (ISUP 0) paired
with `db472d` (ISUP 5), and `ae273c` (ISUP 2) with `e0c427` (ISUP 0), both
Karolinska, similar in silhouette but not the same tissue. At 46, `dd5c14`
(ISUP 3) with `e3431a` (ISUP 5) is the same kind of miss.

That is what 92.3% grade agreement looks like from the inside: roughly one pair
in twelve is wrong at this threshold. We are keeping 44 anyway, for the reason
above — a false merge only stops two unrelated slides being split across folds,
which costs nearly nothing, while a missed duplicate inflates every score
permanently. But 44 is at the edge of the usable range, not comfortably inside
it, and that is worth knowing if a fold ever behaves oddly.

Worth recording about method: at thumbnail scale every slide is a thin pink
streak, so the eye is a weaker instrument here than the grade statistic. This is
the one place in the project so far where the numbers are the primary evidence
and the pictures are the sanity check, rather than the other way round.

**Artifact:** `data/derived/duplicate_groups.parquet` — one row per slide, all
10,616, with `slide_id`, `duplicate_group` and `is_duplicate`. Slides with no
duplicate get a group of their own, so Stage 4 can pass `duplicate_group`
straight to the fold splitter without a cleanup step. The file is tracked in
git, because the fold assignment derives from it and is never regenerated.

The distance matrix is cached at
`data/derived/cache/hamming_phash16_smallest_level.npy` (901 MB, not tracked).
The hash settings are in the filename deliberately: change `hash_size` or the
pyramid level and the name no longer matches, so it rebuilds instead of silently
reusing a stale file.


### Stage 4 — folds

Measured 2026-09-09, from `notebooks/04_folds.ipynb`, saved as `data/folds.csv`
(10,616 rows, committed to git).

**Five folds, grouped by duplicate cluster and stratified on grade and hospital
together.** `StratifiedGroupKFold` with seed 0. Three seeds were tried; the
metric for choosing was the largest drift of any grade or hospital share in any
fold away from the dataset as a whole. Seed 0 gave 0.0005, seeds 1 and 2 gave
0.0006 — so the choice barely mattered, which is itself worth knowing.

**The balance is better than expected.** Worst drift of five hundredths of a
percentage point:

| fold | ISUP 0 | 1 | 2 | 3 | 4 | 5 | Karolinska | Radboud |
|---|---|---|---|---|---|---|---|---|
| 0 | 0.2723 | 0.2515 | 0.1267 | 0.1173 | 0.1173 | 0.1149 | 0.5144 | 0.4856 |
| 1 | 0.2727 | 0.2511 | 0.1262 | 0.1168 | 0.1178 | 0.1154 | 0.5134 | 0.4866 |
| 2 | 0.2723 | 0.2511 | 0.1267 | 0.1168 | 0.1178 | 0.1154 | 0.5144 | 0.4856 |
| 3 | 0.2721 | 0.2514 | 0.1266 | 0.1168 | 0.1177 | 0.1153 | 0.5137 | 0.4863 |
| 4 | 0.2727 | 0.2506 | 0.1262 | 0.1173 | 0.1178 | 0.1154 | 0.5139 | 0.4861 |
| overall | 0.2724 | 0.2511 | 0.1265 | 0.1170 | 0.1177 | 0.1153 | 0.5139 | 0.4861 |

Fold sizes are 2,123, 2,123, 2,123, 2,124, 2,123.

The handbook warned that grouping would fight stratification hardest on
Radboud, since duplicates are ten times more common there. It did not bind:
duplicate groups top out at 4 slides, which leaves the splitter plenty of room.
Worth recording so nobody re-litigates it.

**No duplicate group straddles a fold.** Asserted, not assumed. This is the
check the whole stage exists for.

**Pen-marked slides are spread across folds:** 66, 62, 64, 61, 64 against 63
expected if perfectly even. Stage 12 can report a score on them separately.

**The file is never regenerated.** The notebook refuses to overwrite an
existing `data/folds.csv` — re-running reports whether the file on disk matches
what the run produced and leaves it alone. Replacing it takes a deliberate
manual delete. Every result recorded from here on is measured against this file.

### Stage 5 — tissue detection

Measured 2026-09-16, from `notebooks/05_tissue_detection.ipynb`. Corrected
2026-09-25: the sweep, the chosen-setting scores and the coverage figures were
first taken from a side script whose hole-filling step ran once instead of
twice (an OpenCV argument passed by position rather than by name), so it was a
slightly weaker detector than the notebook's. Every figure below is now measured
with the detector exactly as the notebook defines it. The decisions are
unchanged; individual numbers moved by up to about 4 points.

**The detector.** Convert to HSV, keep pixels whose saturation exceeds a fixed
cut, subtract pen ink (saturation above 60 with hue in the green-to-blue window
30-135, where stained tissue never sits), clean up with morphological opening
then closing, and drop connected blobs under 40 pixels at the smallest pyramid
level. It reads the image and nothing else — no masks, no CSVs, no hospital.

**Settings chosen: a fixed saturation cut of 15**, minimum component area 40
pixels at the smallest level. Not the per-slide automatic alternative.

**Why fixed rather than per-slide Otsu.** Otsu picks a cut from each slide's own
histogram, clamped here to 20-60. It lost on every measure, on both hospitals:

| | mean cancer recall | std | worst slide |
|---|---|---|---|
| Karolinska, fixed cut 30 | 0.904 | 0.058 | 0.721 |
| Karolinska, Otsu clamped | 0.863 | 0.065 | 0.570 |
| Radboud, fixed cut 30 | 0.961 | 0.038 | 0.794 |
| Radboud, Otsu clamped | 0.934 | 0.057 | 0.753 |

Precision was effectively tied. The worst-slide column decided it: on its worst
Karolinska slide Otsu loses 43% of the annotated cancer against the fixed cut's
28%. Since missed tissue is the expensive error, the tail matters more than the
average. A fixed number is also one value to record in a manifest rather than a
procedure whose output we cannot predict on a slide we have not seen.

**Why 15 and not 30.** 30 was an arbitrary starting point. Sweeping the cut
against annotated cancer recall, on 80 slides per hospital that have masks (56
Karolinska and 58 Radboud of them contain annotated cancer):

| cut | Karolinska mean / worst | Radboud mean / worst | tissue kept, mm² K / R |
|---|---|---|---|
| 10 | 0.963 / 0.876 | 0.995 / 0.947 | 6.39 / 5.75 |
| 15 | 0.946 / 0.845 | 0.989 / 0.923 | 6.21 / 5.62 |
| 20 | 0.934 / 0.817 | 0.983 / 0.897 | 6.12 / 5.49 |
| 25 | 0.922 / 0.782 | 0.975 / 0.865 | 6.04 / 5.37 |
| 30 | 0.908 / 0.721 | 0.961 / 0.794 | 5.98 / 5.28 |
| 35 | 0.889 / 0.533 | 0.933 / 0.596 | 5.88 / 5.03 |
| 40 | 0.867 / 0.353 | 0.890 / 0.234 | 5.78 / 4.72 |

Lower is monotonically better for recall and the cost is small: going from 30 to
15 gains about 4 points of mean cancer recall on Karolinska and 3 on Radboud,
and lifts the worst slide from 0.721 to 0.845 on Karolinska and from 0.794 to
0.923 on Radboud, while keeping only 4-6% more tissue by area. If a low cut were sweeping in blank glass the area would
balloon; it creeps, which is the tell that the extra is real tissue.

Confirmed by looking, which is what actually settled it: at cuts of 5, 10, 15
and 20 on the faintest and a typical slide from each hospital, the extra kept at
low cuts is the pale ends of real fragments. The grey halo visible around
Radboud tissue is *not* picked up even at a cut of 5. 15 rather than 10 leaves a
margin against a paler slide than anything in the sample.

**Scored against the label masks at the chosen setting**, 100 slides per
hospital. Masks are used here to grade the detector and nowhere else; the
detector never sees them.

| Hospital | Recall, all labels | Recall, cancer | Precision | Median tissue |
|---|---|---|---|---|
| Karolinska | 0.933 | 0.956 | 0.917 | 6.13 mm² |
| Radboud | 0.798 | 0.994 | 0.997 | 5.51 mm² |

These are medians over the slides scored. Cancer recall spread, over the 63
Karolinska and 77 Radboud slides whose masks contain cancer: Karolinska mean
0.944, 5th percentile 0.865, worst 0.845; Radboud mean 0.989, 5th percentile
0.956, worst 0.923.

**Read the cancer column, not the overall one.** The masks label stroma — the
pale connective tissue between glands — as tissue, and stroma carries very
little colour, so a saturation cut misses much of it. That holds Radboud's
overall recall to 0.80 while its cancer recall is 0.99. Only the second bears on
the grade. Reporting the combined number alone would argue for dropping the
threshold further and keeping background for no benefit.

**Tissue coverage is comparable across hospitals; share-of-frame is not.**
Measured over the notebook's sample of 200 slides per hospital, at the chosen
cut, the share of the frame kept looks like a detector heavily biased against
Karolinska — median 0.041 against 0.144. It is not. Karolinska frames are 3.7
times larger, and in physical units the detector finds slightly *more* tissue
there: median 6.62 mm² against 6.19, a ratio of 1.07, with heavily overlapping
distributions (5th to 95th percentile 3.21-10.71 mm² for Karolinska, 2.23-10.39
for Radboud).

Any per-slide quantity that is a ratio with slide size in its denominator will
separate the two hospitals cleanly and mean nothing. The notebook now plots both
and the thin-slide check uses mm² rather than percent — which changes the answer:
at the chosen cut, under 1% of frame flags none of the 400 slides, while under
1 mm² of tissue flags 2, both Radboud. The percentage version hides genuinely
thin Radboud slides, because their small frames make a little tissue look like a
healthy share.

**`3790f55cad63053e956fb73027179707` has no detectable tissue.** The Karolinska
slide that measured exactly 100% blank in Stage 2 returns 0.0% of frame at every
saturation cut from 5 to 30. It is not a threshold problem. Either an empty scan
or tissue below the 40-pixel component floor; worth one look at full resolution
before Stage 6 meets it.

**A smaller asymmetry that does survive.** Cancer recall is 0.956 on Karolinska
against 0.994 on Radboud. Precision runs the other way, 0.917 against 0.997, so
on Karolinska the detector keeps *more* unannotated material rather than less —
which is not the signature of being too strict. This may be a real gap or it may
reflect the two hospitals' annotation protocols, since Karolinska masks carry 3
classes and Radboud's carry 6. Unresolved.

### Stage 6 — tile placement

Measured 2026-09-30 with the grid functions in `notebooks/06_tile_placement.ipynb`
(`score_grid`, `select_cells`) and its tissue mask, which is identical to
notebook 5's detector. Sample: 80 slides per hospital that have masks, of which
103 contain annotated cancer (47 Karolinska, 56 Radboud). The label masks are
used only to score where the tiles landed, never to place them. Cap of 144
tiles throughout.

**How much annotated cancer lands inside the chosen tiles.** Share of each
slide's annotated cancer covered by its tiles, as median / 5th percentile /
worst slide:

| Setting | Karolinska | Radboud | Tiles per slide, median (max) |
|---|---|---|---|
| Detector alone, pixel level | 0.952 / 0.849 / 0.813 | 0.994 / 0.972 / 0.893 | — |
| Grid, trimmed edges, 10% floor | 0.984 / 0.956 / 0.916 | 0.990 / 0.938 / 0.847 | 62 (104) |
| Grid, padded edges, 10% floor | 0.984 / 0.956 / 0.916 | 0.990 / 0.972 / 0.847 | 62 (104) |
| Grid, padded edges, 5% floor | 0.994 / 0.983 / 0.980 | 0.997 / 0.993 / 0.953 | 67 (113) |
| Grid, padded edges, any tissue | 1.000 / 0.999 / 0.993 | 1.000 / 1.000 / 0.999 | 75 (134) |

No slide lost more than half its cancer under any setting.

**The tiles keep more cancer than the detector marks.** A tile is a whole
square, so it also covers pale cancer lying beside the tissue the detector did
find. On Karolinska the median rises from 0.952 at pixel level to 0.984 inside
tiles at a 10% floor; on the worst Radboud slide, from 0.893 to 0.953 at a 5%
floor.

**Pad the edges rather than trim them.** Trimming discards the last partial
row and column of cells. Padding scores them too, which lifts Radboud's 5th
percentile from 0.938 to 0.972 with no change in tile count.

**The floor is where cancer is lost.** Moving from 10% to 5% raises the worst
slide from 0.916 to 0.980 on Karolinska and from 0.847 to 0.953 on Radboud, for
about 5 more tiles per slide. Going down to any tissue at all recovers almost
everything but adds about 10 tiles per slide that are mostly blank glass. The
full sweep, 0% to 25% in steps of 5%, is in the notebook; above 10% the worst
slide keeps falling, to 0.788 on Karolinska and 0.822 on Radboud at 25%.

**What the tiles between floors look like.** Below 5%: mostly glass, with a
sliver of tissue or a dye-coated edge at one side. From 5% to 10%: thin strips
of real tissue along the edge of a fragment, none blank. From 10% to 25%: many
are tissue edges covered in blue marking dye, which the detector removes as
ink, so their tissue fraction understates the tissue they hold.

**Decision: 5% floor, padded edges, cap 144.** Chosen from the sweep and the
band grids above.

**Tile counts at that setting.** On a separate sample of 120 slides (60 per
hospital): median 72 tiles per slide on Karolinska and 66 on Radboud, fewest
26. The cap of 144 binds on 1 slide in 120.

**Overhang is small.** With padded edges, 28 of 7,966 tiles (0.35%) reach past
the slide edge; the white compositing fills the part outside.

**Tile count varies by grade.** Median tiles per slide by ISUP grade on the
same 120 slides: 73, 70, 65, 65.5, 77.5 and 57 for grades 0 to 5. There is no
steady trend, but grade 5 gets the fewest. The sample is small; see the open
question below.

### Stage 7 — encoder

Measured 2026-09-30 on the laptop (RTX A1000, 4 GB) and again 2026-10-14 on the
desktop (RTX 4060, 8 GB), from `notebooks/07_encoder.ipynb`. Both runs use the
same 32 test tiles (16 from one slide per hospital, seed 0) and the same 20
timed slides.

**The model's own settings match ours.** 224 x 224 input, ImageNet mean and
standard deviation, 681 million parameters, as read from the model's
`pretrained_cfg` rather than assumed.

**fp16 costs nothing that matters.** Lowest cosine similarity against full
precision over 4 tiles: 0.999977 on the laptop, 0.999976 on the desktop.

**The offline path equals the online path exactly**, on both machines: largest
difference 0.0, with the network blocked during loading and encoding. Two runs
on the same tiles are identical.

**The weights file is the published model, bit for bit.** `data/weights/uni2h.pt`
(2,725,701,806 bytes, 343 fp32 tensors, 681,394,176 parameters) has the same
keys as HuggingFace's `pytorch_model.bin` at snapshot `d517a8dd`, every tensor
equal to it, and loads strictly into the network built from `src/encode.py`.
sha256 `fabfb136dea151098c74610157fceeebff66c537af32d8908a54325b9bc16bff`;
checked on the desktop 2026-10-14. A copy anywhere else (laptop, Kaggle
dataset) is the same file only if this hash matches.

**Features are repeatable on one GPU, but not identical across GPUs.** The same
tiles through the same weights printed a lowest feature value of -2.213 on the
laptop and -2.215 on the desktop, and the fp16 cosine moved in the sixth
decimal. Tiling is deterministic and the libraries come from one lock file, so
the difference is the GPUs' fp16 arithmetic. This is read from the printed
summaries only; the size of the per-feature difference has not been measured.
It matters for Stage 9: a reproduction test that compares features extracted
on one machine against features recomputed on another needs a tolerance, while
coordinates must still match exactly.

**Encoding is the cost, not tiling.** Seconds per slide over the 20 timed
slides (10 per hospital), from each run's saved output:

| Machine | Tiling | Encoding | Total | Karolinska / Radboud | 1,000 slides | 10,616 slides |
|---|---|---|---|---|---|---|
| Laptop, RTX A1000 | 0.19 | 1.77 | 1.96 | 2.22 / 1.70 | 33 min | 5.8 h |
| Desktop, RTX 4060 | 0.15 | 1.16 | 1.31 | 1.46 / 1.16 | 22 min | 3.9 h |

Mean tiles per timed slide: 76.9 Karolinska, 65.7 Radboud, the same on both
machines. Encoding is about 90% of the time on both, so a faster GPU is what
moves the total. Both fit inside 60% of a 9-hour limit, but that limit is not
confirmed for PANDA and Kaggle's GPU has not been timed.

### Stage 9 — pilot

Measured 2026-10-15 on the desktop (RTX 4060), from
`notebooks/09_pilot_study.ipynb` at commit `657c9b0`. The pilot is 2,000 slides
(1,029 Karolinska, 971 Radboud) from `train_test_split`, stratified on ISUP
grade and hospital, `random_state=42`. Both feature sets cover the same slides;
their pilot manifests are in `data/features/<version>/manifest.json` as of
commit `2ff66b4` (the run on all slides below has since replaced them).

| Feature set | Version | Tiles | Per slide: median (min to max) | Extraction |
|---|---|---|---|---|
| Tissue (`get_tiles`) | `uni2h-L1-224-t144-hsv-v1` | 129,405 | 65 (6 to 144) | 38 min |
| Grid, tissue ignored | `uni2h-L1-224-g144-grid-v1` | 262,476 | 143 (4 to 144) | 73 min |

No slide had zero tiles in either set. The tissue set's 38 minutes for 2,000
slides (1.14 s per slide) is in line with Stage 7's 1.31 s.

**Tissue beats the grid clearly with ABMIL, under both protocols.** Quadratic
weighted kappa over all scored slides; the interval is the 95% paired bootstrap
interval of tissue minus grid (2,000 resamples of slides). Mixed is 5-fold on
`data/folds.csv`; Radboud to Karolinska trains on the Radboud slides of four
folds and tests on the Karolinska slides of the fifth, pooled over the five.

| Head | Protocol | Scored on | Slides | Tissue | Grid | Tissue − grid [95%] |
|---|---|---|---|---|---|---|
| Mean pool + logistic regression | mixed | all | 2,000 | 0.750 | 0.711 | +0.039 [0.011, 0.065] |
| | mixed | Karolinska | 1,029 | 0.708 | 0.600 | +0.108 [0.057, 0.158] |
| | mixed | Radboud | 971 | 0.716 | 0.706 | +0.010 [−0.029, 0.052] |
| | Radboud → Karolinska | Karolinska | 1,029 | 0.423 | 0.439 | −0.016 [−0.079, 0.045] |
| Gated ABMIL | mixed | all | 2,000 | 0.824 | 0.745 | +0.079 [0.056, 0.103] |
| | mixed | Karolinska | 1,029 | 0.826 | 0.624 | +0.202 [0.151, 0.256] |
| | mixed | Radboud | 971 | 0.784 | 0.768 | +0.016 [−0.008, 0.040] |
| | Radboud → Karolinska | Karolinska | 1,029 | 0.689 | 0.517 | +0.172 [0.114, 0.232] |

ABMIL settings were fixed in advance and not tuned: hidden 512, attention 256,
dropout 0.25, AdamW 1e-4, weight decay 1e-5, cosine, 20 epochs, cross-entropy,
no early stopping. Mean pooling only separates the sets on mixed folds; from
Radboud to Karolinska the two tie at about 0.43. ABMIL is the head to carry
forward.

**The gain is almost all on Karolinska.** On mixed folds tissue gains +0.202
(ABMIL) and +0.108 (mean pool) on Karolinska, against +0.016 and +0.010 on
Radboud, where both intervals include zero. This fits Stage 2: Karolinska
slides are about 96% blank glass against 85% for Radboud, so an evenly spaced
grid wastes more tiles there. The cross-site test set is all Karolinska, so
part of the +0.172 is likely the same effect.

**Training repeats on one GPU.** A headless run and a VS Code run of the same
code on the RTX 4060 gave the same eight scores and sixteen interval bounds to
three decimals.

**Not comparable to the handbook's 0.247.** That published Radboud to
Karolinska score used UNI and its own split. Ours trains on 759 to 787 pilot
Radboud slides per fold, with UNI2-h. Every score here is one seed on a fifth
of the training set.

### Stage 9 — all slides

Measured 2026-10-22 on the desktop (RTX 4060), from
`notebooks/09_pilot_study.ipynb` run with `ALL_SLIDES = True` at commit
`7370937`. Manifests rewritten at `b778b50` (same code, plus a fix to how the
manifest marks its commit dirty) and committed in `ed5443b`. The run reused the
pilot's 2,000 files per set and extracted the other 8,616.

| Feature set | Version | Tiles | Per slide: median (min to max) | Extraction, 8,616 slides |
|---|---|---|---|---|
| Tissue | `uni2h-L1-224-t144-hsv-v1` | 691,236 | 66 (0 to 144) | 2 h 39 min (1.11 s per slide) |
| Grid | `uni2h-L1-224-g144-grid-v1` | 1,390,497 | 140 (2 to 144) | 5 h 08 min (2.15 s per slide) |

Times are from the files' write times. Training and scoring took under an hour
after that. No slide failed. On disk the tissue set is 2.1 GB and the grid set
4.1 GB. Checking both sets one after the other, without the encoder loaded,
peaked at 5.1 GB of RAM.

**Every slide in the fold table has a tissue feature file.** One has zero
tiles: `3790f55cad63053e956fb73027179707`, the slide Stage 2 measured as
100.0% blank. It is the only one. It is left out of scoring, so 10,615 slides
are scored.

**Tissue beats the grid with ABMIL under both protocols, again.** Same heads,
settings and folds as the pilot:

| Head | Protocol | Scored on | Slides | Tissue | Grid | Tissue − grid [95%] |
|---|---|---|---|---|---|---|
| Mean pool + logistic regression | mixed | all | 10,615 | 0.792 | 0.754 | +0.038 [0.026, 0.049] |
| | mixed | Karolinska | 5,455 | 0.730 | 0.669 | +0.061 [0.040, 0.081] |
| | mixed | Radboud | 5,160 | 0.789 | 0.749 | +0.040 [0.024, 0.057] |
| | Radboud → Karolinska | Karolinska | 5,455 | 0.140 | 0.429 | −0.289 [−0.315, −0.264] |
| Gated ABMIL | mixed | all | 10,615 | 0.864 | 0.806 | +0.058 [0.048, 0.067] |
| | mixed | Karolinska | 5,455 | 0.881 | 0.731 | +0.149 [0.131, 0.168] |
| | mixed | Radboud | 5,160 | 0.824 | 0.814 | +0.010 [−0.004, 0.023] |
| | Radboud → Karolinska | Karolinska | 5,455 | 0.596 | 0.449 | +0.147 [0.119, 0.176] |

As in the pilot, ABMIL's gain is on Karolinska; on Radboud the two sets tie.

**Mean pooling on tissue collapses across sites.** From Radboud to Karolinska
it scores 0.140 on the tissue set against 0.429 on the grid set, an interval
well below zero. In the pilot the two tied at about 0.43. ABMIL on the same
tissue features scores 0.596. The cause is not known.

**More training data raised the mixed scores and lowered the cross-site
ones.** Tissue set, pilot against all slides:

| Head | Mixed | Radboud → Karolinska |
|---|---|---|
| Mean pool | 0.750 → 0.792 | 0.423 → 0.140 |
| ABMIL | 0.824 → 0.864 | 0.689 → 0.596 |

The cross-site models trained on 4,127 to 4,129 Radboud slides per fold here,
against 759 to 787 in the pilot. With the epoch count fixed at 20, they also
took about five times as many training steps. Which of these, if either, drives
the drop has not been checked. One seed; nothing tuned.

### Stage 9 — reproduction test

Measured 2026-11-03 on the desktop (RTX 4060), with `tests/test_reproduction.py`
against the tissue set `uni2h-L1-224-t144-hsv-v1` (manifest at `b778b50`).

**Inference reproduces the stored features exactly on the same GPU.** Five
slides, tiled and encoded again from the `.tiff` with the offline encoder:
coordinates, tissue fractions and fp16 features all identical to the stored
files, bit for bit. The run takes about 19 seconds. The slides, chosen by rule:

| Slide | Why |
|---|---|
| `1836f6539ccc9e37d426603cc4526f8b` | Radboud, at the 144-tile cap |
| `4726ffb66a6516baff6de98df2b5a26b` | Karolinska, at the cap, two kept tiles tied at the cut-off |
| `0240270d611683829ea5bee2a8c52eb0` | Radboud, median tile count (59) |
| `03b113d63b06f6740d82b4cfa1ee4a75` | Karolinska, median tile count (70) |
| `3790f55cad63053e956fb73027179707` | the blank slide, zero tiles |

Ties at the cap's cut-off are rare: no cap slide (70 of them, 66 Karolinska)
kept only full-tissue tiles, and the most kept tiles tied at the cut-off
fraction on any of them is two.

**The test catches what it is for.** Each fault below was put in on purpose and
made it fail:

| Fault | Reported |
|---|---|
| a tiling setting changed (saturation cut 15 to 16) without a new version | the manifest no longer matches the code |
| tile order reversed | coordinates and tissue fractions differ |
| tiles mirrored before encoding, standing in for a second pixel path | features differ, largest difference 0.949 |
| features stored on another GPU | prints the largest difference and lowest cosine, and fails: tolerance not set |

**The cross-GPU tolerance is still unset.** On another GPU the test reports
the numbers needed to set `CROSS_GPU_MIN_COSINE` and fails until it is set.
See the Stage 7 open question.

### Stage 10 — full extraction

Done for the tissue set `uni2h-L1-224-t144-hsv-v1` by notebook 9's run on all
slides (see Stage 9 — all slides): a feature file for every one of the 10,616
slides in the fold table, written one file per slide with a skip-if-exists
check. It ran on one machine, so no stride split was needed. Tiling and
encoding ran in sequence, without the worker-process overlap the handbook
suggests; that only matters for speed if the set is extracted again.

**The one zero-tile slide is empty.** `3790f55cad63053e956fb73027179707`
(Karolinska, ISUP 0) was checked by eye on 2026-11-03 and shows no tissue. Read
back pixel by pixel, every level is pure white: every pixel at levels 0, 1 and
2 is exactly 255 in all three colour channels, and levels 1 and 2 are fully
opaque, with no missing image data. Real scans of glass are never this uniform,
so the file looks blanked or failed rather than scanned. Either way it holds no
tissue, which answers the Stage 2 and Stage 5 questions about it.

It has no features, so training leaves it out. A test slide like it would reach
the model with no tiles at all; the submission (Stage 12) needs a rule for that
case.

### Stage 11 — pack and verify

Measured 2026-11-13 on the desktop (RTX 4060 PC, 14 GB RAM, NVMe disk), with
`notebooks/11_pack_and_verify.ipynb` and `src/features.py`, on the tissue set
`uni2h-L1-224-t144-hsv-v1`, packed at commit `b77b3d2` (the manifest's
`packed.code_commit`); the extraction's own `code_commit` (`b778b50`) is kept.
Packing twice gave the same `features.npy`, byte for byte.

**The tissue set is complete and packed.** All 10,616 expected slides have a
per-slide file and nothing else is in the folder. 10,615 slides are packed,
691,236 tiles, 66 per slide at the median (4 to 144; 70 slides at the cap).
The one zero-tile slide, `3790f55cad63053e956fb73027179707`, is the only one,
and is left out by name with its reason (Stage 10), in the notebook's
`EXCLUDED` and in the manifest's `packed.excluded_slides`.

| File | Contents | Size |
|---|---|---|
| `features.npy` | fp16 [691,236, 1536] | 2,123.5 MB |
| `index.parquet` | one row per slide: `slide_id`, `start`, `end`, `n_tiles` | 0.5 MB |
| `tiles.parquet` | one row per tile: `slide_id`, `tile`, level-0 `x`, `y`, `tissue_frac` | 2.5 MB |

`features.npy` sha256 `14386ff532415f186d9ce7f7ac8a7cb66dfdffa351e38ec0063d9a5e4bdc41dd`.
Counting took 2 to 6 s and packing 9 s, with the per-slide files already in memory
from an earlier read.

**Verification passes, all nine checks.** Slides (10,615 packed + 1 excluded =
10,616 expected), no empty slides, contiguous ranges, array shape and dtype,
tile table, all 1,061,738,496 values finite, manifest (`masks_used: false`,
counts), fingerprint, and the round trip: every packed slide's rows identical
to its `.pt` file. It takes 6 s with the files in memory, 12 s from disk
(`tests/test_feature_set.py`).

**The verification was seen to fail.** On scratch copies of 40 slides
(including the empty one), each fault below was planted on its own and caught:

| Fault | Must be caught by | Caught by |
|---|---|---|
| two slides' `start`/`end` swapped in the index | round trip, tile table | contiguity, tile table, round trip |
| a gap between two slides' ranges | contiguity | contiguity, tile table, round trip |
| one slide's index row deleted | slides | slides, contiguity, tile table, manifest |
| `masks_used` set to true | manifest | manifest |
| one NaN written into the array | finite, fingerprint | finite, fingerprint, round trip |
| one value of the array changed | fingerprint, round trip | fingerprint, round trip |
| two tiles of one slide swapped | round trip | fingerprint, round trip |
| a `.part` file left in `slides/` | `check_complete` stops | stops: 1 other file in `slides/` |
| a zero-tile slide not in the exclusions | `pack` stops | stops: zero-tile slide not excluded |
| an excluded slide that has tiles | `pack` stops | stops: excluded slide has tiles |
| packing again without `overwrite` | `pack` stops | stops: already packed |

**Reading is faster packed, but both are fast here.** Every slide's features
read once (the 10,615 packed slides), in one shuffled order, on this PC:

| Source | From disk (page cache dropped) | From memory |
|---|---|---|
| 10,615 `.pt` files | 6.1 s (0.58 ms per slide) | 1.9 s |
| packed, memory-mapped | 1.0 s (0.10 ms per slide) | 0.1 s |

About 6 times faster from disk and 19 times from memory (a first run gave
6.7 s against 1.5 s from disk). On this NVMe disk
either way costs seconds per epoch; on a slower disk, such as Kaggle's, the
gap will be different and has not been measured.

### Baseline from the packed set (notebook 12)

Measured 2026-11-17 on the desktop (RTX 4060), `notebooks/12_baseline.ipynb`
at commit `4342ff2`, on the packed tissue set `uni2h-L1-224-t144-hsv-v1`
(10,615 slides). The model is notebook 9's gated ABMIL, moved unchanged into
`src/mil.py`.

**Stage 9 reproduces exactly from the packed set.** Mixed 0.8643 (Radboud
0.8240, Karolinska 0.8807) and fold-based Radboud to Karolinska 0.5959, equal to
Stage 9 to four decimals. So the module is the same model and the packed rows
feed it the same data.

**Cross-site, now in both directions with five seeds.** Every slide of one
hospital trains, every slide of the other is tested; no folds are needed,
because no duplicate group spans both hospitals (0 of 273):

| Direction | Test slides | QWK, mean of 5 seeds | Seed std | Min to max |
|---|---|---|---|---|
| Radboud to Karolinska | 5,455 | 0.632 | 0.020 | 0.602 to 0.656 |
| Karolinska to Radboud | 5,160 | 0.780 | 0.004 | 0.775 to 0.784 |

Radboud to Karolinska rises from 0.596 (four folds of Radboud) to 0.632 (all
of Radboud) and spans 5 points across seeds: one seed cannot judge a change of a
few points. Karolinska to Radboud is much higher and steadier.

**The cross-site errors are confusions of the middle grades, not a general
over-grading.** Share of test slides per predicted grade against the truth:
Radboud to Karolinska predicts grade 2 for 5.5% (true 12.2%) and grade 3 for
16.2% (true 5.8%); Karolinska to Radboud predicts grade 4 for 29.6% (true
14.9%) and grade 3 for 9.6% (true 17.9%). The hospitals' grade distributions
differ: Karolinska is 69% grades 0 and 1, Radboud roughly flat.

### Stain normalisation: calibration and look (notebook 13)

Measured 2026-11-17, `notebooks/13_stain_normalisation.ipynb` at commit
`33637a7`, methods in `src/stain.py`. Each method is fitted once per slide on
the tissue pixels of all its tiles (our saturation and ink rule) and applied to
every tile. Targets: the median over 30 Radboud slides (seed 0), all fitted;
Radboud only, so the Karolinska test hospital never shapes the Radboud to
Karolinska inputs. Values are in `TARGETS` in `src/stain.py`.

**All methods narrow the colour gap between the hospitals.** Mean CIE LAB of
tissue pixels, 20 slides per hospital not used for calibration:

| Method | Gap between hospitals | Spread within a hospital | Seconds per slide, 1 thread |
|---|---|---|---|
| none | 20.6 | 7.9 | |
| Reinhard, every pixel | 8.3 | 6.3 | 0.23 |
| Reinhard, tissue only | 0.1 | 0.4 | 0.26 |
| Macenko | 9.0 | 5.4 | 0.46 |
| Vahadane | 9.5 | 5.0 | 2.64 |
| Retinex | 3.7 | 5.1 | 0.96 |

Tissue-only Reinhard's near-zero gap is circular: it sets exactly the measured
quantity to the target.

**By eye.** Retinex gave the most uniform look with glass untouched; Macenko and
Vahadane kept tissue intact, Karolinska a little more mauve; standard Reinhard
mapped glass too, tinting it cyan on Radboud and cream on Karolinska (a new
hospital difference) and washing out Karolinska tissue, so it was not run;
tissue-only Reinhard left glass alone, with faint speckle at a few pale tissue
edges. Vahadane fitted on 5,000 sampled pixels gives the same stain vectors as
on 20,000 (cosine 1.000), four times faster.

### Stain normalisation ablation (notebook 14)

Measured 2026-11-17 to 18, `notebooks/14_stain_ablation.ipynb`; extraction and
packing at commit `8df64a2`. One change from the baseline: the stain method
between `get_tiles` and `encode_tiles`. Everything else identical: tiles,
UNI2-h fp16, packing (all nine checks passed for every set), gated ABMIL,
protocols and seeds. Before the run, `src/extract.py` with no stain method
reproduced the stored tissue features bit for bit on the five
reproduction-test slides.

| Version | Tiles | Stain not fitted | Extraction |
|---|---|---|---|
| `uni2h-L1-224-t144-hsv-reinhard_tissue-v1` | 691,236 | 0 slides | 3.04 h |
| `uni2h-L1-224-t144-hsv-macenko-v1` | 691,236 | 0 slides | 2.91 h |
| `uni2h-L1-224-t144-hsv-vahadane-v1` | 691,236 | 0 slides | about 2.9 h |
| `uni2h-L1-224-t144-hsv-retinex-v1` | 691,236 | 0 slides | 2.90 h |

Six CPU workers tiling and normalising while the GPU encodes: about 1.0 s per
slide for every method, the GPU being the limit. Training took 23 minutes per
set (mixed plus ten cross-site models).

**No method helps by the rule fixed in advance** (better than the baseline in
both cross-site directions, 95% paired bootstrap interval above zero, slides
resampled and seeds averaged; mixed not worse). Difference from the baseline:

| Method | Mixed (all) | Radboud to Karolinska | Karolinska to Radboud |
|---|---|---|---|
| Reinhard, tissue only | -0.003 [-0.009, +0.004] | -0.043 [-0.059, -0.027] | -0.024 [-0.034, -0.014] |
| Macenko | -0.004 [-0.011, +0.003] | +0.047 [+0.030, +0.063] | -0.009 [-0.017, -0.002] |
| Vahadane | -0.008 [-0.015, -0.001] | +0.016 [-0.001, +0.032] | -0.007 [-0.014, +0.001] |
| Retinex | +0.002 [-0.005, +0.008] | -0.022 [-0.038, -0.006] | -0.004 [-0.011, +0.004] |

Baseline: 0.864 mixed, 0.632 Radboud to Karolinska, 0.780 Karolinska to
Radboud. Mixed hardly moves for any method.

- **Macenko is the only clear cross-site gain**: +0.047 from Radboud to
  Karolinska (0.679 against 0.632; seed std 0.009 against the baseline's 0.020),
  but slightly worse the other way (-0.009).
- **Matching colour is not what helps.** Tissue-only Reinhard and Retinex make
  the hospitals look most alike (gaps 0.1 and 3.7) and are the two that lose
  from Radboud to Karolinska; Reinhard loses in both directions.
- Predicted grades: Retinex and tissue-only Reinhard move Radboud to Karolinska
  predictions towards grades 2 and 5; Macenko and Vahadane keep the baseline's
  shape. Karolinska to Radboud's excess of grade 4 (baseline 29.6%, true 14.9%)
  shrinks only with Retinex (19.4%) and tissue-only Reinhard (23.3%), without a
  better score.

### Self-attention and tile positions before ABMIL (notebook 15)

Measured 2026-11-18 on the desktop (RTX 4060), `notebooks/15_rope_mil.ipynb`,
packed tissue set `uni2h-L1-224-t144-hsv-v1`. Model from RoFormer-MIL (Pochet,
Maroun and Trullo, MICCAI MLMI workshop 2023): one pre-norm transformer layer
(8 heads, MLP four times wider, dropout 0.25; not tuned) between the tile
embedding and the ABMIL pooling, with 2D rotary position embedding from each
tile's grid cell (level-0 coordinate divided by 896 px and rounded; every tile
within 26 px of its cell) or without it as a control. Training, protocols and
seeds exactly as the baseline (notebook 12). `TileTransformerABMIL` in
`src/mil.py`; 4.2 M parameters against ABMIL's 1.05 M.

| Model | Mixed | Radboud to Karolinska (5 seeds) | Karolinska to Radboud (5 seeds) |
|---|---|---|---|
| ABMIL (baseline) | 0.864 | 0.632 (0.602 to 0.656) | 0.780 (0.775 to 0.784) |
| transformer layer + ABMIL | 0.871 | 0.662 (0.644 to 0.685) | 0.751 (0.732 to 0.773) |
| RoPE transformer layer + ABMIL | 0.874 | 0.719 (0.653 to 0.744) | 0.766 (0.753 to 0.777) |

Differences, 95% paired bootstrap (slides resampled, seeds averaged):

| Comparison | Mixed | Radboud to Karolinska | Karolinska to Radboud |
|---|---|---|---|
| transformer - ABMIL | +0.007 [-0.000, +0.014] | +0.030 [+0.015, +0.044] | -0.029 [-0.037, -0.021] |
| RoPE - ABMIL | +0.010 [+0.002, +0.017] | +0.087 [+0.073, +0.103] | -0.014 [-0.022, -0.006] |
| RoPE - transformer | +0.003 [-0.004, +0.009] | +0.057 [+0.047, +0.068] | +0.015 [+0.010, +0.021] |

**Tile positions help, given self-attention.** RoPE against the same layer
without positions (equal parameters) gains in both cross-site directions
beyond noise. Unlike the paper's own ablation (0.92 against 0.91 on
TCGA-NSCLC), here positions are most of the gain.

**Self-attention without positions does not help across sites:** +0.030 from
Radboud to Karolinska, -0.029 the other way.

**Against the baseline, the RoPE model fails the rule in one direction.**
Mixed +0.010 and Radboud to Karolinska +0.087, the largest cross-site gain
measured so far (four of five seeds at 0.73 to 0.74, the fifth 0.653), but
Karolinska to Radboud -0.014. Its four times larger parameter count is not
controlled against the baseline.

### Capacity control for the RoPE model (notebook 16)

Measured 2026-11-18 on the desktop (RTX 4060), `notebooks/16_capacity_control.ipynb`.
The baseline's `GatedABMIL` widened to the RoPE model's size (hidden 2046,
attention 256: 4,205,305 parameters against 4,205,319), the control the
RoFormer-MIL paper used; same set, recipe, protocols and seeds.

| Model | Mixed | Radboud to Karolinska | Karolinska to Radboud |
|---|---|---|---|
| ABMIL, 1.05 M | 0.864 | 0.632 | 0.780 |
| wide ABMIL, 4.21 M | 0.864 | 0.642 (0.612 to 0.693) | 0.771 (0.770 to 0.775) |
| RoPE transformer + ABMIL, 4.21 M | 0.874 | 0.719 | 0.766 |

| Comparison | Mixed | Radboud to Karolinska | Karolinska to Radboud |
|---|---|---|---|
| wide ABMIL - ABMIL | -0.000 [-0.007, +0.006] | +0.011 [+0.001, +0.021] | -0.009 [-0.013, -0.004] |
| RoPE - wide ABMIL | +0.010 [+0.003, +0.017] | +0.077 [+0.064, +0.089] | -0.005 [-0.014, +0.003] |
| transformer - wide ABMIL | +0.007 [-0.000, +0.015] | +0.019 [+0.007, +0.032] | -0.021 [-0.029, -0.012] |

**Capacity is not the explanation.** Four times the parameters in plain ABMIL
change mixed by nothing and cross-site by about a point either way. At equal
size the RoPE model gains on mixed and strongly from Radboud to Karolinska and
ties the other way (interval across zero): better or equal everywhere, though
it does not meet the strict rule, which asks for a gain in both directions.
Most of its -0.014 against the small baseline from Karolinska to Radboud comes
with the size (the wide ABMIL loses 0.009 there too).

### Loss: cross-entropy, soft labels, CORN (notebook 17)

Measured 2026-11-18 to 19 on the desktop (RTX 4060),
`notebooks/17_loss_test.ipynb`, packed tissue set `uni2h-L1-224-t144-hsv-v1`.
Both heads (ABMIL, and the RoPE model of notebook 15) with each loss, everything
else fixed. Soft labels and CORN as Abdul Haleem defined them in the FRSG repo:
soft labels are cross-entropy against a Gaussian over the grades centred on the
true one (sigma 1.0), predicted grade the argmax; CORN (Shi, Cao and Raschka
2021) has five conditional binary tasks, predicted grade the count of
cumulative probabilities above 0.5. `loss_value` and `decode` in `src/mil.py`
match his formulas to within 1e-6.

| Head | Loss | Mixed | Radboud to Karolinska | Karolinska to Radboud |
|---|---|---|---|---|
| ABMIL | cross-entropy | 0.864 | 0.632 | 0.780 |
| ABMIL | soft labels | 0.886 | 0.696 | 0.789 |
| ABMIL | CORN | 0.872 | 0.713 | 0.791 |
| RoPE model | cross-entropy | 0.874 | 0.719 | 0.766 |
| RoPE model | soft labels | **0.887** | **0.750** | **0.794** |
| RoPE model | CORN | 0.876 | 0.733 | 0.777 |

**Both ordinal losses beat cross-entropy for both heads in every direction**,
each passing the decision rule against its head's cross-entropy run. Against
cross-entropy: ABMIL soft labels +0.021 mixed, +0.065 and +0.009 cross-site;
ABMIL CORN +0.007, +0.081, +0.010; RoPE soft labels +0.013, +0.031, +0.028;
RoPE CORN +0.002 (not significant), +0.014, +0.011. This agrees with Abdul
Haleem's ranking on EfficientNet patches (soft labels first).

**The RoPE model with soft labels is the best combination**, highest in all
three columns. Against ABMIL with soft labels: mixed +0.001 [-0.004, +0.006],
Radboud to Karolinska +0.054 [+0.042, +0.066], Karolinska to Radboud +0.005
[+0.000, +0.010]: it passes the decision rule.

Soft labels restore the middle grades the cross-site models under-predicted
(Radboud to Karolinska, ABMIL grade 2 from 5.5% to 13.5% of slides, true
12.2%). The excess of grade 4 from Karolinska to Radboud remains (about 29%
for ABMIL, 24% for the RoPE model, true 14.9%).

### Stage 12: final models and the submission notebook (notebooks 18, 19)

Measured 2026-11-19 on the desktop (RTX 4060).

**Final models.** Both heads, soft labels, trained on all 10,615 packed slides
once per seed (0 to 4); a head's five models are saved together and their
probabilities averaged at prediction time (`fit_final`, `save_ensemble`,
`predict_ensemble` in `src/mil.py`). ABMIL took 14.4 minutes (21.1 MB), the RoPE
model 54.3 (84.1 MB). The averaged ensemble itself was not cross-validated; the
cross-validation scores of notebook 17 are per-seed means.

**The submission reproduces training.** `notebooks/19_submission.ipynb` runs
`get_tiles`, `encode_tiles` and the ensemble live from the `.tiff`. On four
training slides its grades and probabilities equal those from the stored
features exactly, for both heads, so live inference computes what the models
were trained on. Median 1.85 s per slide on the RTX 4060 with everything
loaded. Tile grid positions for the RoPE model come from one function,
`grid_positions`, used for training and inference alike.

Kaggle (internet off) is still to be run: its GPU's time per slide, the hidden
test set's size, and the runtime limit are not known.

### Per-grade accuracy, Radboud only, and tuning (notebooks 20 to 23)

Measured 2026-12-04 on the desktop (RTX 4060), packed tissue set
`uni2h-L1-224-t144-hsv-v1` (stain sets for their rows).

**Per-grade accuracy (notebook 20).** Here this means recall: the share of each
true grade's slides predicted exactly right. It is read from the saved
predictions of every model.

- On mixed folds, every model gets grades 0 and 1 right 75-93% of the time, and
  grades 2 to 4 only 48-61%.
- Soft labels lower exact accuracy (ABMIL 0.725 to 0.713) while raising QWK:
  their errors are one grade off.
- Across hospitals, grades 3 and 5 are mostly predicted as grade 4. For ABMIL
  with soft labels that is 46% of grade 3 slides from Karolinska to Radboud,
  and 53% of grade 5 slides the other way. The RoPE model cuts these to 38% and
  40%.

**Radboud only (notebook 21).** Each model is trained on the Radboud slides of
four folds and tested on those of the fifth (`radboud_only`), seed 0.

| Model | QWK | Accuracy |
|---|---|---|
| RoPE model, soft labels | **0.872** | 0.700 |
| ABMIL, soft labels | 0.851 | 0.655 |
| RoPE model, cross-entropy | 0.846 | 0.735 |
| ABMIL, cross-entropy | 0.820 | 0.681 |
| Four stain sets, ABMIL cross-entropy | 0.817-0.823 | 0.667-0.682 |

- The ranking is the same as on mixed.
- Leaving Karolinska out of training costs Radboud slides little. Mixed training
  scores 0.858 for ABMIL and 0.860 for the RoPE model on Radboud slides, both
  with soft labels.

**Tuning (notebooks 22, 23, `src/tune.py`).** Optuna (TPE, median pruning) tuned
both soft-label heads: 40 trials for ABMIL and 25 for the RoPE model.

- Search space: learning rate, weight decay, dropout, epochs, soft-label sigma
  and widths.
- Objective: mean QWK of mixed and both cross-site directions, trained on folds
  0 to 2 and scored on fold 3, two seeds.
- Fold 4 was held out. Tuned and current settings were then compared on fold 4,
  five seeds, with 95% paired bootstrap intervals (tuned minus current):

| Head | Mixed | Radboud to Karolinska | Karolinska to Radboud | Radboud only |
|---|---|---|---|---|
| ABMIL | +0.003 [-0.004, +0.009] | +0.077 [+0.054, +0.101] | -0.003 [-0.011, +0.004] | +0.030 [+0.016, +0.046] |
| RoPE model | -0.016 [-0.024, -0.009] | -0.071 [-0.095, -0.046] | +0.015 [+0.004, +0.027] | -0.018 [-0.031, -0.005] |

**Neither passes the decision rule, so the current settings and the Kaggle
submission stay** (decided beforehand, 2026-12-04). The rule was then relaxed
for tuned ABMIL alone, to submit it as a second submission (notebook 24; see
"Kaggle submissions").

- Tuned ABMIL fails only on Karolinska to Radboud, where it is level. Its
  settings: learning rate 2.9e-4, weight decay 2.7e-4, dropout 0.46, sigma 1.18.
- The RoPE model's best tuning trial beat its current settings by 0.002 on
  fold 3, but lost on fold 4. That small lead was selection noise.

### Kaggle submissions (notebooks 19 and 24)

Both submissions run notebook 19 with internet off on Kaggle's Tesla T4: live
tiling, UNI2-h encoding, and one head's five models averaged.

| Submitted | Head | Private | Public |
|---|---|---|---|
| 2026-11-26 | RoPE model, soft labels, current settings | **0.91570** | 0.88687 |
| 2026-12-04 | ABMIL, soft labels, tuned (notebook 24) | 0.90881 | **0.88776** |

- The RoPE model stays the better submission: +0.007 on private, -0.001 on
  public. A 0.001 gap on one test split is likely noise; its size is unknown.
- Tuned ABMIL was trained on all 10,615 slides, five seeds, in 14.9 minutes
  (`data/models/abmil_soft_labels_tuned.pt`, 21.1 MB). Its widths are the fixed
  ones, so notebook 19 loads it unchanged.
- On Kaggle's T4, the four check slides took a median 2.96 s per slide, against
  1.85 s on the RTX 4060. That is four slides only, the first including warm-up.
- Tuned ABMIL's scored run took about 57 minutes from submission to score.

## Open questions

**Stage 2 — looking at the data**

- Why do only Radboud slides lack label masks?
- Does the grade skew among pen slides actually leak into a trained model, or
  is it too small to matter?

**Stage 3 — duplicates**

- Why are duplicates ten times more common in Radboud than Karolinska? Is it a
  scanning practice, or an artefact of how each hospital assembled its cases?

**Stage 5 — tissue detection**

- Is the Karolinska/Radboud cancer-recall gap (0.956 against 0.994) a real
  detector weakness, or an artefact of the two annotation protocols?
- The threshold sweep was still improving at a cut of 10 and was not tested
  below it, so the floor is unknown. Does `MIN_COMPONENT_AREA = 40` still suit a
  cut of 15, given the two were tuned against each other at 30?

**Stage 6 — tile placement**

- Does the number of tiles per slide carry grade information a model could
  use as a shortcut? The medians by grade above come from 120 slides; measure
  it over all slides once features are extracted.
- The tissue fraction understates dye-coated tissue edges. Does that drop any
  cancer that matters, or are those edges almost always benign?

**Stage 7 — encoder**

- How large is the per-feature difference between GPUs, and is it the same
  between our machines and Kaggle's? Stage 9's reproduction test needs this to
  set its tolerance. Running `tests/test_reproduction.py` on the laptop and on
  Kaggle prints it.

**Stage 9 — pilot**

- How much do the scores move with another seed? Partly answered for ABMIL
  cross-site (notebook 12): standard deviation 0.020 from Radboud to Karolinska
  and 0.004 the other way, over five seeds. Mixed is still one run.
- Why does mean pooling on the tissue set fall to 0.140 from Radboud to
  Karolinska on all slides, below the grid set's 0.429, while ABMIL on the same
  features scores 0.596?
- Why did the cross-site scores drop from the pilot to all slides (ABMIL 0.689
  to 0.596) while the mixed scores rose? Is it the larger Radboud training set,
  or the five times as many training steps at a fixed 20 epochs?
- How much of tissue's cross-site gain is the blank-glass difference between
  the hospitals rather than better tiles?

**Stain normalisation**

- Why does Macenko help from Radboud to Karolinska (+0.047) but not the other
  way, while the methods that match colour best (tissue-only Reinhard,
  Retinex) do worse? The targets come from Radboud, so normalisation moves the
  Karolinska slides in both directions; one guess is that Macenko changes stain
  balance without discarding information UNI2-h uses, but it is untested.
- Would a target from both hospitals, or one per test hospital, change this?

**Heads (notebook 15)**

- Answered (notebook 16): the RoPE model's gain over ABMIL is not capacity; a
  plain ABMIL of the same size gains about a point at most.
- Why does any self-attention layer lose from Karolinska to Radboud, where
  ABMIL is steadiest (seed std 0.004 against 0.010 to 0.018)?

**Later**

- The public `test.csv` (3 rows) has an `image_id` and a `data_provider`
  column. Does the hidden test set's file have the same columns?
- Seconds per slide for tiling plus encoding on Kaggle's GPU? Partly answered:
  a median 2.96 s over four check slides on a T4 ("Kaggle submissions").
- How many slides are in the hidden test set?
