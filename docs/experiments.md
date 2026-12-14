# Experiment log

## 2026-11-04: frozen_embed_v1, frozen ImageNet ConvNeXt-Tiny with a balanced logistic head, plus capture-shortcut audit

**Status: capture-confounded. Do not cite as an authenticity signal.**

**Git commit:** 323a740 (HEAD when run). The working tree was not clean: `.claude/settings.json` was modified and `data/audit_exif.csv` and `saffron_project.zip` were untracked. No `exp(...)` commit was made before the run, so this entry breaks the commit-before-experiment rule. The audit scripts live in the session scratchpad, not in the repository, so the audit rows below cannot be reproduced from this commit alone.

**Command (main run):**
`python scripts/frozen_embedding_cv.py --out runs/frozen_embed_v1/frozen_embedding_cv.csv --cache runs/frozen_embed_v1/frozen_embeddings.npz`
Defaults used: `data/manifest.csv`, `data/audit_exif.csv`, 256 px, seed 42, shuffle seeds 101, 202, 303. Results are in `runs/frozen_embed_v1/` (`frozen_embedding_cv.csv`, `_camera.csv`, `_shuffle.csv`). The run has no `summary_sample.csv` or `summary_image.csv`, and no colour-baseline row of its own.

**Audit commands:** scratchpad scripts `audit_probe.py` (steps `probes_crop`, `sessions`, `nn`), `crop_embed.py` and `audit_probe2.py`, run with `python -I`. Outputs are in `runs/audit_v1/`. `python scripts/matched_subset_eval.py --run runs/cv_repro --out runs/audit_v1/matched_subset_results.csv` failed with `FileNotFoundError: fold 0 OOF predictions or thresholds are missing`. `scripts/label_shuffle_test.py` was not run because it retrains the deep model.

**Hypothesis:** pretrained ImageNet features carry signal about saffron authenticity beyond the colour shortcut (colour mean/std AUC about 0.94 per CLAUDE.md).

**Setup:** manifest folds, 59 groups (31 real, 28 fake), 311 images. Test = fold k, validation = fold k+1, train = the rest. Backbone frozen, pooled 768-d embedding, `StandardScaler` plus `LogisticRegression(class_weight="balanced")`. Sample-level AUC by logit fusion over a group's shots. One seed (42) for the head.

### Results (sample-level AUC, mean +/- std over 5 folds unless stated)

| Probe | Mean AUC | Std | Per-fold range |
|---|---|---|---|
| Frozen embedding (main run) | 1.000 | 0.000 | 1.00 to 1.00 |
| Frozen embedding, 50% centre crop | 1.000 | 0.000 | 1.00 to 1.00 |
| EXIF full (iso, exposure, hour, flash, focal length, width, height, file size) | 0.980 | 0.045 | 0.90 to 1.00 |
| EXIF without hour | 0.974 | 0.043 | 0.90 to 1.00 |
| EXIF without hour or size dims | 0.911 | 0.035 | 0.89 to 0.97 |
| exposure_time alone | 0.944 | 0.054 | 0.87 to 1.00 |
| iso alone | 0.918 | 0.038 | 0.88 to 0.97 |
| Hour only (one-hot) | 0.880 | 0.067 | 0.77 to 0.94 |
| Colour mean/std only (this harness, logistic head) | 0.862 | 0.093 | 0.77 to 1.00 |
| Size + file size only (this harness, logistic head) | 0.598 | 0.102 | 0.42 to 0.67 |
| Group-label shuffle control (15 fold x seed runs) | 0.466 | 0.214 | not recorded here |

Colour baseline for comparison: 0.862 +/- 0.093 above (logistic head, this harness) and 0.909 +/- 0.063 from `runs/audit/phase2_shortcut_same_folds_summary.csv` (sample level, random forest). The frozen embedding does not have a colour-baseline row in its own output.

**SM-G973F only (25 groups: 17 real, 8 fake; sessions 04-05 h15 and 04-06 h10, both contain both classes):**

| Probe | 5-fold mean AUC | Std | Range | Pooled OOF AUC | Leave-one-session-out pooled AUC |
|---|---|---|---|---|---|
| Embedding | 1.000 | 0.000 | 1.00 to 1.00 | 0.985 | 0.662 |
| EXIF full | 0.920 | 0.179 | 0.60 to 1.00 | 0.897 | 0.669 |
| Colour | 1.000 | 0.000 | 1.00 to 1.00 | 0.993 | 0.985 |

Leave-one-session-out per session, embedding: 0.867 (held out 04-05 h15, trained on 12 real and 5 fake groups) and 0.683 (held out 04-06 h10, trained on 5 real and 3 fake groups). Only two sessions exist, so this is thin evidence either way.

**Other findings:**
- On SM-J600G every real sample was captured at hour 12 and every fake at hour 13 or 14 (2021-04-14), so capture hour alone separates the classes for that camera. Of 7 date+hour sessions, 5 contain a single class.
- Nearest-neighbour check: the nearest train sample shares the label for 57 of 59 test samples (96.6%); the neighbour shares the capture session in 88% of cases.
- Camera is confounded with class at image level (SM-G973F 101 real / 40 fake; SM-J600G 60 real / 100 fake).
- `data/audit_exif.csv` has a `fold` column that disagrees with `data/manifest.csv` for 246 images (46 of 59 groups). All analyses here use the manifest folds. Whether the `runs/audit/phase2_*` results depend on the stale column is unchecked.
- Size probe reconciliation: the earlier 0.598 and the prior script's 0.882 differ in both model and features. On these folds: logistic regression on the prior features 0.764, forest on my features 0.787, forest on the prior features 0.886.

### Verdict vs the colour baseline
The embedding's 1.000 exceeds the colour baseline (0.862 to 0.909), but the result is not valid evidence of authenticity signal. Capture-condition features reach 0.91 to 0.98 on their own, the embedding falls to 0.66 when a whole session is held out on SM-G973F, and only colour holds up in that test. A 1.0 on 59 groups with this many capture shortcuts is treated as a shortcut until shown otherwise. Inconclusive, leaning shortcut.

**Caveats:** one seed for the head; 11 to 13 groups per test fold; 25 groups and 2 sessions for the SM-G973F tests; the main run's own colour row is missing, so the colour comparison uses two different harnesses.

Fold pinning: manifest sha256 347b74549aa5b0663df55a0e5402d4148bf4a654bbad74386f003c9b54e5db4c (311 rows, 59 groups); audit_exif.csv fold column is stale and unused; pinned copy at data/manifest_folds.csv.


## 2026-11-05: cv_imagenet_v1 (5-fold deep run, imagenet=True)

**Commit:** 4eaa086 (branch fix-eval). Folds are the pinned `data/manifest_folds.csv` (311 images, 59 groups); the audit confirmed that every fold's test groups and paths in `runs/cv_imagenet_v1/fold*/preds_test.csv` match `data/manifest.csv`, with no duplicate paths and no group in more than one fold.

**Command (reconstructed from the CLAUDE.md template and `fold0/config.json`; the exact Colab cell was not saved in the repo):** `python scripts/run_cv.py --manifest data/manifest.csv --out runs/cv_imagenet_v1 --img-size 256` with `imagenet: true`, seed 42, 3 warm + 25 fine-tune epochs, batch 16, mc_samples 16. Run on Colab. Library versions as reported by the user, not recorded in `runs/`: TF 2.21.0, Keras 3.13.2, numpy 2.4.6, scikit-learn 1.6.1 (local: Keras 3.15.1, scikit-learn 1.9.1).

**Hypothesis:** the Wombat-OA + weighted beam + log-prob fusion model with ImageNet initialisation beats the colour baseline under group-level folds.

**Results, sample level, mean +/- std over 5 folds (`summary_sample.csv`):**

| Model | AUC | Accuracy |
|---|---|---|
| PROPOSED: Wombat-OA + weighted beam + log-prob fusion | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| single view, cnn / hafm | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| single view, gnn | 1.0 +/- 0.0 | 0.985 +/- 0.031 |
| colour-statistics random forest (baseline) | 0.909 +/- 0.056 | 0.831 +/- 0.051 |
| exposure iso flash random forest (shortcut) | 0.945 +/- 0.036 | 0.849 +/- 0.093 |
| size file bpp random forest (shortcut) | 0.882 +/- 0.098 | 0.746 +/- 0.093 |

Image level (`summary_image.csv`): PROPOSED AUC 1.0 +/- 0.0 (acc 0.997 +/- 0.006); colour baseline AUC 0.924 +/- 0.052; EXIF 0.95 +/- 0.032; size 0.842 +/- 0.092.

Frozen-embedding probe in `runs/frozen_embed_v2`: AUC 1.0 in all 5 folds (`frozen_embedding_cv.csv`). Group-label shuffle control (`frozen_embedding_cv_shuffle.csv`): mean AUC 0.466 +/- 0.214 over 15 runs.

**Audit (runs/audit_v1/, rebuilt harness, `probe_table_rebuilt.csv`):** SM-G973F-only pooled OOF AUC over 25 samples (8 fake): proposed 1.000, frozen probe 1.000, colour RF 0.985, EXIF RF 0.710, size RF 0.640. Both SM-G973F sessions (2021-04-05 h15, 2021-04-06 h10) give AUC 1.0 for proposed and hafm (`g973f_session_auc.csv`). The rebuilt RF rows differ from the logged phase 2 values (colour 0.904 vs 0.909, size 0.862 vs 0.879; EXIF 0.939 matches exactly), so rebuilt-harness numbers are not interchangeable with the table above.

Matched G973F subset (ISO 100/125/160, flash off; 8 real/8 fake): proposed AUC 1.0, EXIF-only 0.703. Per-session G973F AUC 1.0 in both sessions. Cross-session transfer untested.

**Discrepancy with the user's notes:** the notes quoted colour 0.904, EXIF 0.941 and size 0.827, which match no file in `runs/cv_imagenet_v1` or `runs/audit_v1`; the values in this entry are copied from the files. The 0.904 matches only the rebuilt colour row. The quoted G973F EXIF 0.74 is close to 0.739 in `matched_subset_results.csv` (EXIF-only baseline, all 25 G973F samples), whereas the 0.710 above comes from the rebuilt harness. Both are kept, and they are different computations.

**Matched-subset script:** `scripts/matched_subset_eval.py --run runs/cv_imagenet_v1 --out runs/audit_v1/matched_subset_results.csv` first failed with `AttributeError: 'DataFrame' object has no attribute 'camera'` because `preds_test.csv` already holds camera columns. `load_oof` was then fixed to drop the duplicate columns before the merge (test in `tests/test_matched_subset_load_oof.py`, not yet committed), and the run wrote `runs/audit_v1/matched_subset_results.csv`.

### Verdict vs the colour baseline
Proposed AUC 1.0 +/- 0.0 exceeds the colour baseline 0.909 +/- 0.056, but under rule 5 this is treated as a shortcut, not authenticity signal. Test folds hold 11 to 13 groups, the G973F sessions each have a single capture batch, and capture features alone reach 0.88 to 0.95. Status: capture-confounded, do not cite as an authenticity signal.

**Caveats:** one seed; no per-seed variance; AUC 1.0 in every fold of the deep model, frozen probe, and both G973F sessions.


## 2026-11-05: session_holdout_v1 (SM-G973F cross-session transfer, Colab)

**Commit:** 2a1a087 (HEAD of fix-eval when this entry was written, the commit that added `scripts/session_holdout_cv.py`). The run directory does not record the commit it ran at.

**Command:** `python scripts/session_holdout_cv.py --out runs/session_holdout_v1 --img-size 256` (settings in `session_holdout_run.json`: seed 42, batch 16, 3 warm + 25 fine-tune epochs, mc_samples 16, pop 20, iters 25, imagenet true, `--date-a 2021:04:05 --date-b 2021:04:06`). Colab versions from `pip_freeze.txt`: tensorflow 2.21.0, keras 3.13.2, numpy 2.4.6, scikit-learn 1.6.1.

**Hypothesis:** if the deep model carries authenticity signal beyond capture conditions, it should still separate real from fake when trained on one SM-G973F capture session and tested on the other, and it should beat the colour baseline there.

**Files:** this run has no `summary_sample.csv` or `summary_image.csv`, because each direction is a single train/val/test split with no folds to average. Values below are from `session_holdout_results.csv` and `<direction>/ablation_sample_level.csv`. There is no std or CI: one run, one seed per direction.

**Splits (`split_counts.csv`; validation = random 20% of train groups, stratified, seed 42):**

| Direction | Train real/fake groups | Val real/fake groups | Test real/fake groups |
|---|---|---|---|
| 04-05 -> 04-06 | 4 / 2 | 1 / 1 | 12 / 5 |
| 04-06 -> 04-05 | 10 / 4 | 2 / 1 | 5 / 3 |

**Results, sample level (AUC; accuracy at the validation-tuned threshold in brackets):**

| Method | 04-05 -> 04-06 | 04-06 -> 04-05 |
|---|---|---|
| PROPOSED: Wombat-OA + weighted beam + log-prob fusion | 0.8 (acc 0.882) | 0.7 (acc 0.375) |
| single view, hafm (no beam) | 0.95 | 1.0 |
| colour-statistics random forest (baseline) | 1.0 (acc 0.294) | 1.0 (acc 1.0) |
| exposure iso flash random forest (shortcut) | 0.5 (acc 0.294) | 0.5 (acc 0.625) |

In the 04-06 -> 04-05 direction the proposed model has specificity 0.0 and recall 1.0, so it labels all 8 test samples fake at the tuned threshold. In the 04-05 -> 04-06 direction it has specificity 1.0 and recall 0.6. The beam random search lowered AUC relative to the earlier ablation rows (0.933 to 0.8, and 1.0 to 0.7), and it was tuned on a validation set of 2 and 3 groups.

### Verdict vs the colour baseline
The proposed model does not beat the colour baseline in either direction (0.8 vs 1.0 and 0.7 vs 1.0). The colour random forest separates the classes perfectly in both directions, so colour statistics transfer across these two sessions. This does not show whether the signal is saffron colour or a capture/batch difference; there are only 8 and 17 groups. The deep model's 1.0 in the within-session folds is therefore not evidence of authenticity signal that transfers across sessions. The exposure/ISO/flash baseline is at chance (0.5), so EXIF does not transfer here. The proposed model's cross-session AUC (0.7 to 0.8) is above chance but is based on 8 and 17 test samples.

**Caveats:** one seed per direction; tiny training sets (6 and 14 groups) and validation sets (2 and 3 groups) make the tuned thresholds and beam parameters unreliable; test AUCs rest on 5 and 3 fake samples, so a single sample changes AUC by 0.07 to 0.2; single-view hafm without the beam/random-search stage scores 0.95 and 1.0 across sessions, so the beam stage, tuned on 2-3 validation groups, is what lowered the proposed model's AUC here. This is indicative only (5 and 3 fake test groups); sessions differ in date and hour as well as in sample composition, and only two exist.


## 2026-11-06: session_holdout_v1 probes (frozen, colour, EXIF, shuffle on the same splits)

**Commit:** f365fdf (HEAD when this entry was written; `scripts/session_holdout_probes.py` is tracked at this commit).

**Command:** `python scripts/session_holdout_probes.py` (defaults: `runs/session_holdout_v1` role manifests, `runs/frozen_embed_v2/frozen_embeddings.npz`, `data/audit_exif.csv`). CPU only, no training. Colour/EXIF seed 42; frozen head StandardScaler + LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42), fit on train only.

**Hypothesis:** a frozen ImageNet embedding probe carries more cross-session signal than the deep model's beam stage, and a group-label shuffle control stays near 0.5.

**Files:** the run has no `summary_sample.csv` or `summary_image.csv` (one split per direction, no folds). Values are from `runs/session_holdout_v1/probes_results.csv`; no std or CI exists (one seed per direction, except the three shuffle seeds). Test groups: 12 real / 5 fake for 04-05 -> 04-06, 5 real / 3 fake for 04-06 -> 04-05.

**Results, sample-level AUC:**

| Method | 04-05 -> 04-06 | 04-06 -> 04-05 |
|---|---|---|
| frozen probe | 0.85 | 0.80 |
| colour-statistics RF (baseline) | 1.0 | 1.0 |
| colour mean only RF (RGB+HSV means) | 0.933333 | 1.0 |
| exposure iso flash RF | 0.5 | 0.5 |
| frozen probe, shuffle seed 101 | 0.616667 | 0.333333 |
| frozen probe, shuffle seed 202 | 0.033333 | 0.0 |
| frozen probe, shuffle seed 303 | 0.8 | 1.0 |

For comparison, from the same run's `session_holdout_results.csv`: proposed model 0.8 and 0.7. The colour and EXIF rows reproduce `session_holdout_results.csv` with a gap of 0.0 in both directions.

### Verdict vs the colour baseline
The frozen probe (0.85, 0.80) is above the proposed model (0.8, 0.7) but below the colour baseline (1.0 in both directions), so neither beats colour. The shuffle control does not stay near 0.5: with 5 and 3 fake test groups it ranges from 0.0 to 1.0, so this control cannot separate signal from noise on these two splits. The colour-mean-only variant also reaches 0.933 and 1.0, so simple colour averages already transfer across these two sessions. Whether that is saffron colour or a capture/batch difference cannot be told from 8 and 17 test groups.

**Caveats:** one seed for the real heads; 6 and 14 training groups; AUC steps of about 0.07 to 0.2 per test group; the shuffle AUCs of 0.0 and 1.0 show how unstable AUC is at this size.


## 2026-11-11: hf_saffron_verify_inspect_v1 (inspection of the Hugging Face saffron-verify dataset)

**Status: inspection only, nothing trained. The dataset is not used in any experiment.**

**Commit:** 2b0d557 (HEAD at the time). The inspection script lives in the session scratchpad (`inspect_hf.py`), not in the repository, so the numbers below cannot be reproduced from a commit alone. Data: `Arko007/saffron-verify` at revision `b41e9b19a57538da56a812a164596290f468547b`, 208 images, downloaded to `data/external/saffron_verify/` (git-ignored). Outputs: `runs/hf_saffron_verify_inspect_v1/`.

**Findings:**
- Classes: mogra 80, lacha 80, adulterated 48; provided split 167 train / 41 val.
- No exact duplicates. Near-duplicate clustering (dHash distance <= 30 of 256 bits, or 32x32 thumbnail correlation >= 0.95, hand-set thresholds) gives 177 groups; 10 of 41 validation images have a near-duplicate in train. No group spans two classes.
- No image has EXIF. 193 of 208 images have sizes typical of image generators (for example 1024x1024, 1024x559, 1376x752); only 11 mogra images have irregular sizes.
- The user inspected the images visually and reported Gemini and Grok logos in the bottom-right corner.
- Shortcut baselines, grouped 5-fold x 3 seeds (`shortcut_baselines_summary.csv`): adulterated vs rest AUC 0.751 +/- 0.100 (colour) and 0.707 +/- 0.076 (size).

The faculty advisor was informed; the dataset was not adopted.


## 2026-11-12: saffron_db_inspect_v1 (inspection of Mendeley Saffron-DB v3)

**Status: inspection only.**

**Commit:** 2b0d557. Scratchpad scripts (`remote_zip.py`, `inspect_sdb.py`), not in the repository. Data: Mendeley dataset hm6jfgvwsm version 3 (CC BY 4.0), all 2,117 files downloaded to `external_data/saffron_db/real/` (git-ignored), every file size matching the zip listing. Outputs: `runs/saffron_db_inspect_v1/`.

**Findings:**
- 318 originals (Meknes 107, Azilal 107, Taliouine 104), 1,590 augmented (exactly 5 per original), 209 NEF. The description states 214 NEF; 5 Meknes originals have none. No metadata file is in the zip.
- All 1,908 JPGs decode. No exact duplicates among originals or with our 311 images; 13 augmented files are byte-identical to another augmentation of the same specimen.
- Region is tied to camera and session: Meknes and Azilal on a Nikon D3100 (2026-02-02 and 2026-02-04, ISO 100, 1/60 s, f/8), Taliouine on an iPhone 15 Pro Max (2024-12-19, hour 14).
- Grouped CV (5-fold x 3 seeds, `shortcut_baselines_summary.csv`): region from colour alone, accuracy 0.883 +/- 0.026 (chance 0.336); Meknes vs Azilal from colour, AUC 0.920 +/- 0.050; Saffron-DB vs our real images, AUC 1.000 +/- 0.000 from colour, background or size alone.
- Image-level colour forest on our images (exploratory harness, not the run_cv baseline): AUC 0.958 +/- 0.040 trained on ours only, 0.940 +/- 0.059 with Saffron-DB added as real.

The faculty advisor chose to add Saffron-DB to training only, keep our test folds unchanged and report the false-alarm rate on held-out Saffron-DB separately.


## 2026-11-13: cv_imagenet_v1 external false-alarm test on held-out Saffron-DB

**Commit:** e3511be (`scripts/score_external.py`, `scripts/make_sdb_manifests.py`). Run locally on CPU, inference only, with the saved `cv_imagenet_v1` fold weights.

**Command:** `python scripts/make_sdb_manifests.py` (manifest sha256: trainonly `109e60d5...`, audit `7a9f8b62...`, holdout `ee59bec0...`), then `python scripts/score_external.py --run runs/cv_imagenet_v1 --manifest external_data/manifests/manifest_sdb_holdout.csv`. Outputs: `runs/cv_imagenet_v1/external_sdb_holdout/`.

**Held-out set:** 64 Saffron-DB originals in 56 groups (Azilal 21, Meknes 22, Taliouine 21), downscaled to 768 px on the short side with EXIF rotation applied. 20 look-alike Taliouine pairs (thumbnail correlation >= 0.98) were merged into shared groups before the split. All images are genuine, so the false-alarm rate is the fraction called fake at each fold's own validation-tuned threshold.

**Results (`false_alarm_summary.csv`, mean +/- std over the 5 fold models):**

| Method | Sample level | Image level |
|---|---|---|
| PROPOSED | 0.089 +/- 0.147 | 0.225 +/- 0.336 |
| single view, hafm | 0.300 +/- 0.426 | 0.184 +/- 0.330 |
| single view, gnn | 0.361 +/- 0.449 | 0.166 +/- 0.227 |
| single view, cnn | 0.482 +/- 0.502 | 0.234 +/- 0.329 |

Correction (added later): the std values in this table are as `score_external.py` printed them at the time, with ddof=1. The CV summaries use ddof=0. With ddof=0 (`paper/tables/v1/false_alarm.csv`) the stds are: PROPOSED 0.132 (sample) and 0.300 (image); hafm 0.381 and 0.295; gnn 0.402 and 0.203; cnn 0.449 and 0.294. The means do not change. `score_external.py` now writes ddof=0.

Per fold, PROPOSED sample level (`false_alarm_by_fold.csv`): 0.000, 0.107, 0.339, 0.000, 0.000. Image level: 0.000, 0.766, 0.344, 0.000, 0.016.

**Interpretation:** five models that each score AUC 1.0 on our test folds disagree strongly on genuine saffron from another source, which fits the earlier finding that the 5-fold 1.0 is capture-confounded. Saffron-DB images also differ in style (a single stigma on a plain background), so part of the false-alarm rate may reflect the style change rather than authenticity.


## 2026-11-17: cv_sdb_trainonly_v1 (Saffron-DB as train-only real images, Colab T4)

**Commit:** e3511be (`git_commit.txt` in the run folder). Versions (`pip_freeze.txt`): tensorflow 2.21.0, keras 3.13.2, numpy 2.4.6, scikit-learn 1.6.1.

**Command:** `python scripts/run_cv.py --manifest external_data/manifests/manifest_sdb_trainonly.csv --audit external_data/manifests/audit_sdb_trainonly.csv --out runs/cv_sdb_trainonly_v1 --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed 42`, then `python scripts/score_external.py --run runs/cv_sdb_trainonly_v1 --manifest external_data/manifests/manifest_sdb_holdout.csv`. Notebook: `notebooks/colab_sdb_trainonly_v1.ipynb`.

**Single change against cv_imagenet_v1:** 254 Saffron-DB originals (251 groups, label real, `fold = -1`) added to the training side of every fold. Our 311 images and the pinned folds are unchanged; validation and test folds hold only our images (checked: each fold's `preds_test.csv` equals our fold, with no Saffron-DB path). Training per fold has 356 to 357 real and 80 to 85 fake images; the pipeline's class weights were about 0.62 (real) and 2.6 (fake), against 0.91 and 1.11 in cv_imagenet_v1.

**Hypothesis:** extra genuine images from another source lower the false-alarm rate on unseen genuine saffron without hurting fake recall on our test folds.

**Results, sample level, mean +/- std over 5 folds (`summary_sample.csv`):**

| Model | AUC | Fake recall | Specificity | Accuracy |
|---|---|---|---|---|
| PROPOSED: Wombat-OA + weighted beam + log-prob fusion | 1.0 +/- 0.0 | 0.967 +/- 0.067 | 1.0 +/- 0.0 | 0.985 +/- 0.031 |
| single view, hafm | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| colour-statistics random forest (baseline) | 0.927 +/- 0.066 | 0.82 +/- 0.107 | 0.771 +/- 0.228 | 0.797 +/- 0.066 |
| exposure iso flash random forest (shortcut) | 0.939 +/- 0.037 | 0.893 +/- 0.088 | 0.81 +/- 0.116 | 0.848 +/- 0.098 |
| size file bpp random forest (shortcut) | 0.907 +/- 0.056 | 0.647 +/- 0.178 | 0.867 +/- 0.194 | 0.763 +/- 0.082 |

For comparison, cv_imagenet_v1: PROPOSED 1.0 on all four; colour baseline AUC 0.909 +/- 0.056, fake recall 0.86 +/- 0.127, specificity 0.805 +/- 0.07. The PROPOSED drop in fake recall is one missed fake sample in fold 2 (fold recall 0.833; pooled out-of-fold fn = 1). Image level (`summary_image.csv`): PROPOSED AUC 1.0 +/- 0.0, fake recall 0.98 +/- 0.04; colour baseline AUC 0.93 +/- 0.064.

**False-alarm rate on the 64 held-out Saffron-DB images (`external_sdb_holdout/false_alarm_summary.csv`):** 0.0 +/- 0.0 for every method, at image and sample level, in all 5 folds (cv_imagenet_v1: PROPOSED 0.089 +/- 0.147 at sample level; 0.089 +/- 0.132 with ddof=0, see the correction above).

**Audit of the 0.0 (rule 5):** the held-out scores are saturated, not near the threshold. The largest PROPOSED fake probability on any held-out image is below 0.0001 in every fold (median about 1e-130), and the single HAFM head's maximum is 0.0002 (`probs_fold*.csv`). The held-out images come from the same three capture sessions, cameras and white background as the 254 training images, and the inspection showed Saffron-DB is separable from our images at AUC 1.0 by colour alone. The most likely explanation is that the model learned to recognise the Saffron-DB style as real. The 0.0 is therefore an in-distribution result: it does not show that the model recognises genuine saffron from an unseen source.

### Verdict vs the colour baseline
PROPOSED (AUC 1.0) stays above the colour baseline (0.927 +/- 0.066) on our test folds, with the same capture-confound caveat as cv_imagenet_v1. Adding Saffron-DB as train-only real data removed the false alarms on held-out Saffron-DB and cost one missed fake sample on our test folds. The false-alarm result does not support a generalisation claim, because the held-out images share sessions and style with the added training images. Status: supported as an in-distribution effect only.

**Caveats:** one seed; 11 to 13 groups per test fold; held-out Saffron-DB is not independent of the training Saffron-DB (same sessions, cameras and background); the inspection scripts are not in the repository; the AUC 1.0 in every fold remains capture-confounded.


## 2026-11-20: cv_sdb_loro_taliouine_v1 (leave-one-region-out: Taliouine held out, Colab T4)

**Commit:** f3d6f2f (`git_commit.txt`; the manifests come from 68360c4, and f3d6f2f differs from it only in `README.md`). Versions (`pip_freeze.txt`): tensorflow 2.21.0, keras 3.13.2, numpy 2.4.6, scikit-learn 1.6.1.

**Command:** `python scripts/run_cv.py --manifest external_data/manifests/manifest_sdb_loro_taliouine_trainonly.csv --audit external_data/manifests/audit_sdb_loro_taliouine_trainonly.csv --out runs/cv_sdb_loro_taliouine_v1 --img-size 256 --batch 16 --epochs-warm 3 --epochs-ft 25 --mc-samples 16 --pop 20 --iters 25 --seed 42`, then `python scripts/score_external.py --run runs/cv_sdb_loro_taliouine_v1 --manifest external_data/manifests/manifest_sdb_loro_taliouine_holdout.csv`. Notebook: `notebooks/colab_sdb_loro_taliouine_v1.ipynb`.

**Single change against cv_sdb_trainonly_v1:** the Saffron-DB images split by region instead of at random. 214 Meknes and Azilal originals (Nikon D3100) are added to the training side of every fold as real images (`fold = -1`); all 104 Taliouine originals (93 groups; iPhone 15 Pro Max, a camera and session absent from training) are held out. Our 311 images and the pinned folds are unchanged. Checked: each fold's `preds_test.csv` holds exactly our images of that fold and no Saffron-DB path; no held-out group appears in the training manifest; the `probs_fold*.csv` rows match the holdout manifest. Training per fold has 316 to 317 real and 80 to 85 fake images (class weights 0.63 and 2.36 to 2.48, `run_log.txt`).

**Two attempts with the same code and configuration.** The first Colab session (attempt 1) finished training, but the false-alarm scoring was interrupted after fold 3, and the session was lost before it could be rerun. The run was then repeated from scratch in a new session (attempt 2). `cv_run.json` and every `fold*/config.json` are identical between the two. Attempt 2 is complete and is the main result, in `runs/cv_sdb_loro_taliouine_v1/`. Attempt 1 is kept unchanged in `runs/cv_sdb_loro_taliouine_v1_attempt1/`.

**Hypothesis:** if the low false-alarm rate in cv_sdb_trainonly_v1 came from sharing sessions with the training Saffron-DB images, holding out a whole region with its own camera and session will raise the false-alarm rate.

**Results, sample level, mean +/- std over 5 folds (`summary_sample.csv`):**

| Model | Attempt 2 AUC | Attempt 2 fake recall | Attempt 2 specificity | Attempt 1 AUC | Attempt 1 fake recall |
|---|---|---|---|---|---|
| PROPOSED: Wombat-OA + weighted beam + log-prob fusion | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 0.983 +/- 0.033 | 0.967 +/- 0.067 |
| colour-statistics random forest (baseline) | 0.932 +/- 0.067 | 0.82 +/- 0.107 | 0.838 +/- 0.183 | 0.932 +/- 0.067 | 0.82 +/- 0.107 |
| exposure iso flash random forest (shortcut) | 0.937 +/- 0.037 | 0.9 +/- 0.133 | 0.743 +/- 0.224 | same | same |
| size file bpp random forest (shortcut) | 0.887 +/- 0.085 | 0.92 +/- 0.098 | 0.667 +/- 0.316 | same | same |

The two attempts differ only in fold 2 (`fold2/ablation_sample_level.csv`): PROPOSED AUC 1.0 and fake recall 1.0 in attempt 2, 0.917 and 0.833 in attempt 1 (one missed fake sample). The baselines are identical in both. Image level, attempt 2 (`summary_image.csv`): PROPOSED AUC 1.0 +/- 0.0; colour baseline AUC 0.931 +/- 0.06.

**False-alarm rate on the 104 held-out Taliouine images (`external_sdb_holdout/false_alarm_summary.csv`, attempt 2):** 0.0 +/- 0.0 for every method (PROPOSED and the cnn, gnn and hafm single views), at image level (104 images) and sample level (93 groups), in all 5 folds. Attempt 1's partial scoring (folds 0 to 3, `probs_fold0-3.csv` with that attempt's thresholds) also gives 0 false alarms in every fold.

**Audit of the 0.0 (rule 5):** the scores are saturated, not near the thresholds (image thresholds 0.2 to 0.303153, sample thresholds 0.5, `false_alarm_by_fold.csv`). The largest PROPOSED fake probability on any Taliouine image is 1.3e-61 (fold 2), and the medians range from 3.1e-146 to 7.5e-83 (`probs_fold*.csv`). The largest single-head value is 0.098 (cnn, fold 1). The camera and session are new, but Taliouine shares the Saffron-DB setup: a single stigma on a plain light background. No fake training image is in that style, so "Saffron-DB style means real" fits these scores as well as "genuine saffron is recognised". This run cannot separate the two explanations, because Saffron-DB has no fake images.

### Verdict vs the colour baseline
PROPOSED (sample AUC 1.0 +/- 0.0 in attempt 2, 0.983 +/- 0.033 in attempt 1) stays above the colour baseline (0.932 +/- 0.067) on our test folds, with the same capture-confound caveat as cv_imagenet_v1. The hypothesis is not supported: holding out a whole region with an unseen camera and session did not raise the false-alarm rate, which stayed at 0.0. Status: the low false-alarm rate holds across a camera and session change within Saffron-DB, but it is not evidence of authenticity recognition, because image style is still shared and no fakes in that style exist.

**Caveats:** one seed, and two attempts with that seed differ by one fake sample in fold 2, so differences of one sample between runs are within run-to-run variation; 11 to 13 groups per test fold; the notebook's input checks (cell 4) were not saved into the run folder; the Meknes and Azilal hold-outs were not run; the AUC 1.0 remains capture-confounded.


## 2026-11-20: paper_tables_v1 (pooled results, matched subsets and CIs from the three finished runs; no training)

**Commit:** 4d219a3 plus uncommitted changes: `scripts/build_paper_tables.py` (new), `scripts/matched_subset_eval.py` (the colour baseline is now evaluated next to Proposed and EXIF whenever a run has it) and `tests/test_build_paper_tables.py`. Run locally on CPU.

**Command:** `python scripts/build_paper_tables.py --setup ours_only=runs/cv_imagenet_v1 --setup sdb_trainonly=runs/cv_sdb_trainonly_v1 --setup sdb_loro_taliouine=runs/cv_sdb_loro_taliouine_v1 --out-dir paper/tables/v1`. Outputs: `paper/tables/v1/` (`results_sample.csv`, `results_image.csv`, `false_alarm.csv`, `pooled_ci.csv`, `matched_subset.csv`, `provenance.csv`). Before writing, the script recomputes each run's fold mean and std and stops unless they match that run's `summary_sample.csv` and `summary_image.csv`; all three runs matched. Fake-type codes are not used: all fakes are one class.

**Pooled out-of-fold sample AUC with group-bootstrap 95% CI (`pooled_ci.csv`, seed 42 only):**

| Setup | PROPOSED | Colour baseline | EXIF shortcut | Size shortcut |
|---|---|---|---|---|
| ours_only (cv_imagenet_v1) | 1.0 [1.0, 1.0] | 0.904378 [0.819523, 0.9662] | 0.940668 [0.875546, 0.986111] | 0.827189 [0.702866, 0.92472] |
| sdb_trainonly | 1.0 [1.0, 1.0] | 0.900922 [0.811754, 0.971068] | 0.93318 [0.85527, 0.983798] | 0.879032 [0.776901, 0.956019] |
| sdb_loro_taliouine | 1.0 [1.0, 1.0] | 0.904378 [0.816455, 0.971068] | 0.906106 [0.821164, 0.967101] | 0.867512 [0.758299, 0.951616] |

**Capture-matched subsets, sample AUC with 95% CI (`matched_subset.csv`; same values in all three setups unless noted):**

| Subset | Samples (fake/real) | PROPOSED | Colour baseline | EXIF-only baseline |
|---|---|---|---|---|
| SM-G973F, ISO 100/125/160, flash off | 16 (8/8) | 1.0 | 0.984375 [0.904762, 1.0] (ours_only); 1.0 (both Saffron-DB setups) | 0.703125 (ours_only); 0.640625 (both Saffron-DB setups) |
| camera SM-G973F | 25 (8/17) | 1.0 | 0.992647 (ours_only); 1.0 (both Saffron-DB setups) | 0.738971 (ours_only), 0.75 (sdb_trainonly), 0.680147 (sdb_loro_taliouine) |
| camera SM-J600G | 32 (20/12) | 1.0 | 0.85 (ours_only), 0.8375 (sdb_trainonly), 0.841667 (sdb_loro_taliouine) | 1.0 |

**Findings:**
- Within the SM-J600G camera, the EXIF-only baseline reaches AUC 1.0: exposure, ISO and flash alone separate real from fake there, so that camera's images carry a complete capture shortcut.
- Within the SM-G973F camera, where EXIF is weak (0.68 to 0.75), the colour baseline reaches 0.984375 to 1.0, so colour statistics alone separate the classes there.
- PROPOSED is 1.0 in every subset, but in each subset one of the two cheap baselines is also at or near 1.0. No subset exists in which both shortcuts fail and the deep model's advantage could be measured.
- The CIs for PROPOSED are [1.0, 1.0] because every bootstrap resample is perfectly separated; this reflects the small sample, not certainty.

**Discrepancy found (std definition):** `run_cv.py` reports std with ddof=0, while `score_external.py` writes `false_alarm_summary.csv` with the pandas default ddof=1. `build_paper_tables.py` uses ddof=0 throughout. The earlier entries that quote false-alarm std (cv_imagenet_v1 external test, cv_sdb_trainonly_v1) use ddof=1: for cv_imagenet_v1 PROPOSED the ddof=1 values are 0.336 (image) and 0.147 (sample), and the ddof=0 values in `paper/tables/v1/false_alarm.csv` are 0.300488 and 0.131708. Means are unaffected. The paper must use one definition; the README also quotes the ddof=1 values.

**Caveats:** one seed per setup (seed repeats are prepared in `notebooks/colab_seed_repeats_v1.ipynb`); 8 to 32 samples per subset; the matched-subset bootstrap uses 5000 group resamples with seed 42; `cv_imagenet_v1` has no `git_commit.txt`.

## 2026-11-21: permutation_v1 (permutation tests on saved out-of-fold predictions; no training)

**Question:** Is each method's sample-level AUC above chance, and is the proposed model's AUC different from the colour and EXIF baselines, pooled and within each camera?

**Command:** `python scripts/permutation_tests.py --run runs/cv_imagenet_v1 --run runs/cv_sdb_trainonly_v1 --run runs/cv_sdb_loro_taliouine_v1 --out-dir runs/permutation_v1` (10000 permutations, seed 42, defaults `data/manifest.csv` and `data/audit_exif.csv`). Run on top of commit 8c234ae with `scripts/permutation_tests.py` not yet committed; it is committed together with this entry. Output: `runs/permutation_v1/permutation_tests.csv`.

**Method:** Sample-level scores are the fold-calibrated, logit-averaged OOF predictions from `matched_subset_eval.sample_predictions` (each sample's shots are combined, so one row is one physical sample). Label test: shuffle the real/fake labels across samples, one-sided, AUC at least as large as observed. Paired test: swap the two methods' scores per sample at random, two-sided, on the AUC difference. p = (1 + count) / (1 + 10000), so the smallest possible p is 0.0001. The tests are conditional on the trained models and do not include seed variance.

**Results (cv_imagenet_v1; the other two runs give the same pattern, see the CSV):**

| Scope | Samples (fake/real) | PROPOSED AUC | Colour AUC | EXIF AUC | PROPOSED minus colour, p | PROPOSED minus EXIF, p |
|---|---|---|---|---|---|---|
| All samples | 59 (28/31) | 1.0 | 0.904378 | 0.940668 | 0.095622, p = 0.0001 | 0.059332, p = 0.0044 |
| SM-G973F | 25 (8/17) | 1.0 | 0.992647 | 0.738971 | 0.007353, p = 0.50105 | 0.261029, p = 0.0001 |
| SM-J600G | 32 (20/12) | 1.0 | 0.85 | 1.0 | 0.15, p = 0.0001 | 0.0, p = 1.0 |

Label-test p-values: 0.0001 for PROPOSED and colour in every scope and run; EXIF on SM-G973F is 0.028497 (cv_imagenet_v1), 0.023198 (cv_sdb_trainonly_v1) and 0.078392 (cv_sdb_loro_taliouine_v1).

**Findings:**
- Pooled over both cameras, PROPOSED is significantly better than each single shortcut baseline in all three runs (largest p = 0.0044).
- Within each camera, PROPOSED is not distinguishable from the stronger shortcut there: colour on SM-G973F (p = 0.50105, and 1.0 in the two Saffron-DB runs, where colour also reaches 1.0) and EXIF on SM-J600G (p = 1.0, both at 1.0). It only beats the weaker shortcut of each camera.
- So the pooled advantage is consistent with the model combining the camera-specific shortcuts, and these tests cannot show that it uses anything beyond them.

**Caveats:** one seed per run; 25 and 32 samples per camera; ties at AUC 1.0 make the paired test uninformative where both methods are perfect.

## 2026-11-21: cv_capinv_v1 prepared (capture-invariant training; not yet run)

**Notebook:** `notebooks/colab_capinv_v1.ipynb`, derived from `notebooks/colab_seed_repeats_v1.ipynb`. One change from `cv_imagenet_v1`: `--capture-invariant`. Same manifest (`data/manifest.csv`), seed 42, 256 px, batch 16, 3 + 25 epochs, 16 MC samples, pop 20, 25 iterations (checked against `runs/cv_imagenet_v1/cv_run.json`), and the same Saffron-DB false-alarm scoring.

**What the option does** (`src/saffron_cnn_gnn.py`, `capture_invariant_augment`, training images only): normalises each image's mean luminance to 127.5 with a uniform RGB scale, then applies a random exposure factor (0.6 to 1.5), a random gamma (0.7 to 1.4) and Gaussian noise (std 4 to 16). Chromaticity (colour ratios) is preserved. The earlier plan described it as colour and brightness normalisation; that was wrong. It weakens exposure and ISO cues (the SM-J600G shortcut) and does not target the colour shortcut (the SM-G973F shortcut). Validation and test images are unchanged.

**Hypothesis:** if the model relies on exposure cues, sample AUC on SM-J600G drops; if it does not, results stay at the cv_imagenet_v1 level. Either outcome is reported.

## 2026-11-21: bgmask_check_v1 (can a colour mask remove the background? no model scored)

**Question:** Before scoring the saved models on background-masked images, does a simple saffron-colour mask remove the background in a way that is comparable across classes and across the two image sources?

**Mask:** `saffron_pixel_mask` in `src/saffron_cnn_gnn.py` keeps pixels with HSV hue <= 0.10 or >= 0.95, saturation >= 0.35 and value >= 0.20; `mask_background` sets every other pixel to grey 127.5. Images are loaded exactly as at test time (centre square crop, 256 px).

**Commands:** `python scripts/bgmask_coverage.py --out-dir runs/bgmask_check_v1` and `python scripts/bgmask_coverage.py --manifest external_data/manifests/manifest_sdb_holdout.csv --out-dir runs/bgmask_check_v1_sdb_holdout`. Outputs: `coverage_by_image.csv`, `coverage_summary_by_sample.csv` and `preview_*.png` (original | masked) in each folder.

**Results (mean kept fraction per sample, `coverage_summary_by_sample.csv`):**

| Images | Samples | Mean kept fraction | Min | Max |
|---|---|---|---|---|
| Our real | 31 | 0.960553 | 0.849347 | 0.999469 |
| Our fake | 28 | 0.931790 | 0.801016 | 0.990018 |
| Saffron-DB hold-out (real) | 56 | 0.009072 | 0.000656 | 0.055344 |

The kept fraction alone separates our fake from real samples with sample AUC 0.6739631336405529 (fake keeps less; computed from `runs/bgmask_check_v1/coverage_by_image.csv`).

**Verdict:** Not usable, so the background-masked stress test was not run. On our images the mask removes almost nothing (about 95% kept), so there is little background to test; on Saffron-DB images it removes almost everything. A colour mask therefore changes the two sources in completely different ways, and the mask fraction itself carries some label information. The previews have not been inspected by a person yet; they would show whether the 95% reflects close-up framing or a reddish background. The difference in framing between the two sources is itself a domain cue that the earlier Saffron-DB results cannot rule out.

**Also measured (stress test cost):** `scripts/stress_test.py` on one fold of `cv_imagenet_v1` with clean images only took 439 seconds on this laptop's CPU (timing run on a copy of the fold folder, output not used as a result). The full test (5 folds x 8 perturbations) would take about 4.5 hours locally, so it was not run here. The capture-invariant notebook now runs it on Colab for `cv_capinv_v1` (cell 9b).

## 2026-11-21: figures_v1 (paper figures from the three finished runs; no training)

**Command:** `python scripts/make_figures.py --setup ours_only=runs/cv_imagenet_v1 --setup sdb_trainonly=runs/cv_sdb_trainonly_v1 --setup sdb_loro_taliouine=runs/cv_sdb_loro_taliouine_v1 --main ours_only --out-dir paper/figures/v1`, run on top of commit 89c8b37 with the script committed together with this entry. Each figure is in `paper/figures/v1/` as PNG (300 dpi) and PDF, with the plotted numbers in a CSV of the same name.

**Figures:** pooled sample-level ROC per setup; ROC within each camera; out-of-fold sample scores by class; sample-level confusion matrices; AUC per test fold for five methods; image-level calibration; capture-matched subset AUC with 95% CIs (from `paper/tables/v1/matched_subset.csv`); Pearson correlation heatmap of 20 capture and colour features with the label (image values averaged per sample, 59 samples); PCA of the frozen ImageNet embeddings (`runs/frozen_embed_v2`); fine-tuning loss per fold; external false-alarm rate per fold model.

**What the figures add beyond the tables:**
- Correlation with the label (`feature_correlation_heatmap.csv`): ISO -0.62, exposure time -0.65, flash fired +0.55, h_mean -0.34. Capture settings correlate more strongly with the label than any single colour statistic.
- PCA of the frozen, untrained-on-saffron embeddings (`pca_frozen_embeddings.csv`): real and fake images form separate clusters, and the real SM-G973F images split into two clusters. Class and capture structure is already present before any fine-tuning.
- Training curves (`training_curves.csv`): early stopping ended the folds at different epochs; test fold 1 has a validation loss far above the others yet a test AUC of 1.0.

**Caveats:** one seed; calibration, score and confusion figures use `cv_imagenet_v1` only; the PCA uses frozen ImageNet features, not the fine-tuned model.

## 2026-11-22: stress_cv_imagenet_v1 (saved cv_imagenet_v1 models re-scored on degraded test images; no training)

**Command:** `bash scripts/run_stress_by_fold.sh runs/cv_imagenet_v1 runs/stress_cv_imagenet_v1`, which runs `python scripts/stress_test.py --manifest data/manifest.csv --run runs/cv_imagenet_v1 --folds k --out runs/stress_cv_imagenet_v1_fold<k>` for k = 0 to 4, on this laptop's CPU (about 6 hours in total), code at commit 9a44e77 plus the `--out` option and the wrapper script committed with this entry. Per-fold results: `runs/stress_cv_imagenet_v1_fold<k>/stress_results.csv`. Mean and population std (ddof=0) over the five folds: `runs/stress_cv_imagenet_v1_summary/stress_summary.csv`, made with a short pandas groupby over the five files.

**Perturbations (test images only, `PERTURB` in `scripts/stress_test.py`):** Gaussian blur; JPEG quality 20; Gaussian noise std 12; 4x downsample and upsample (lowres); greyscale; hue shift +0.08; brightness x0.6 (dark). The models, thresholds and calibration are those of `cv_imagenet_v1`; nothing was refitted.

**Check:** clean sample AUC is 1.0 +/- 0.0 for the proposed method, the same as `runs/cv_imagenet_v1/summary_sample.csv`, so the re-scoring reproduces the run.

**Results (sample level, AUC, mean +/- std over 5 folds; test folds hold 11 to 13 samples):**

| Perturbation | Proposed | Single view, CNN | Single view, HAFM |
|---|---|---|---|
| clean | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| blur | 0.994 +/- 0.011 | 1.0 +/- 0.0 | 0.994 +/- 0.011 |
| jpeg | 0.983 +/- 0.033 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| noise | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| lowres | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| gray | 0.849 +/- 0.138 | 0.955 +/- 0.046 | 0.940 +/- 0.080 |
| hue | 0.744 +/- 0.159 | 0.887 +/- 0.105 | 0.892 +/- 0.092 |
| dark | 1.0 +/- 0.0 | 1.0 +/- 0.0 | 1.0 +/- 0.0 |

Colour-statistics baseline on clean images (from `runs/cv_imagenet_v1/summary_sample.csv`): AUC 0.909 +/- 0.056. The baseline was not stress-tested, because the script only re-scores the saved networks. Accuracy at the fixed threshold falls more than AUC (proposed: 0.732 +/- 0.171 grey, 0.630 +/- 0.160 hue; see the summary CSV).

**Reading:** blur, compression, noise, low resolution and darkening barely change the ranking, so the models do not depend on fine texture or overall brightness at test time. Removing colour or shifting hue lowers AUC and makes it vary much more between folds, and the proposed fusion loses more than the single-view models. This is consistent with colour being a main cue, which matches the colour-statistics shortcut (AUC 0.94 in the data audit). It does not show whether the colour cue is the saffron itself or the capture conditions. Darkening by 0.6 leaves AUC at 1.0, so a global brightness change alone does not remove the exposure shortcut.

**Caveats:** one seed; 11 to 13 test samples per fold, so a single sample moves fold AUC noticeably; one strength per perturbation.

## 2026-11-22: cv_sdb_loro_taliouine_v1_s7 (seed repeat 1 of 2 for the Taliouine leave-out setup)

**Run:** `notebooks/colab_seed_repeats_v1.ipynb` with `SETUP='sdb_loro_taliouine'`, `SEED=7`, on a Colab T4 at code commit 9a44e77 (`git_commit.txt` in the run folder). `cv_run.json` differs from `runs/cv_sdb_loro_taliouine_v1` (seed 42, commit f3d6f2f) only in `seed`; the code between the two commits differs only by two background-mask helpers that training does not call. Results unpacked into `runs/cv_sdb_loro_taliouine_v1_s7`.

**Results (sample level, mean +/- std over 5 folds, `summary_sample.csv`; false alarms from `external_sdb_holdout/false_alarm_summary.csv`):**

| Method | Seed 42 AUC | Seed 7 AUC |
|---|---|---|
| Proposed | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| Single view, CNN | 1.0 +/- 0.0 | 1.0 +/- 0.0 |
| Colour-statistics baseline | 0.932 +/- 0.067 | 0.916 +/- 0.057 |
| Exposure/ISO/flash shortcut | 0.937 +/- 0.037 | 0.913 +/- 0.053 |
| Proposed, Taliouine hold-out false-alarm rate (sample) | 0.0 +/- 0.0 | 0.0 +/- 0.0 |

**Reading:** the seed changes nothing for the networks: every fold of both seeds separates the classes perfectly and none of the held-out Taliouine samples is called fake. The baselines move by about 0.02 AUC because their random forests also use the seed. The mean +/- std over seeds waits for seed 123. Per hard rule 5, a perfect AUC is not taken as evidence of authenticity detection: the capture shortcut audits and the stress test (`stress_cv_imagenet_v1`) apply here too.
